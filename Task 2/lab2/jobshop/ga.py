"""Genetic algorithm for the job-shop instance (minimise the makespan).

Individuals are operation-based permutations with repetition (see ``schedule.py``), fitness is
the makespan of the decoded schedule.  Everything is written from scratch on top of ``random``.

Operators
---------
selection : ``tournament`` (size ``k``), ``roulette`` (fitness-proportional on 1/makespan),
            ``rank`` (linear ranking, pressure 2)
crossover : ``pox`` - precedence/job-based order crossover: a random subset of tasks keeps its
                      positions from parent 1, the remaining genes come in parent-2 order;
            ``ppx`` - precedence preservative crossover: a random 0/1 mask decides from which
                      parent the next not-yet-used gene is taken;
            ``ox``  - order crossover adapted to repeated genes: a random slice of parent 1 is
                      kept, the rest is filled circularly with the missing genes in parent-2 order
mutation  : ``swap`` (two positions), ``insert`` (move one gene), ``invert`` (reverse a slice)
replacement : ``generational`` (elite of ``elite`` individuals survives) or ``plus``
            ((mu + lambda): best ``pop_size`` of parents + offspring survive)
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .data import JobShopInstance
from .heuristics import RULES, dispatch
from .schedule import makespan, random_chromosome

SELECTIONS = ("tournament", "roulette", "rank")
CROSSOVERS = ("pox", "ppx", "ox")
MUTATIONS = ("swap", "insert", "invert")
REPLACEMENTS = ("generational", "plus")
INITS = ("random", "seeded")


@dataclass
class GAConfig:
    pop_size: int = 100
    generations: int = 300
    max_evaluations: Optional[int] = None    # stop after this many fitness evaluations
    time_limit: Optional[float] = None       # seconds
    selection: str = "tournament"
    tournament_k: int = 3
    crossover: str = "pox"
    pc: float = 0.8                          # crossover probability per pair
    mutation: str = "swap"
    pm: float = 0.2                          # mutation probability per child
    mutation_moves: int = 1                  # number of elementary moves per mutation
    elite: int = 2
    replacement: str = "generational"
    decoder: str = "gap"
    init: str = "random"
    seed: int = 0
    label: str = ""

    def validate(self) -> None:
        for name, value, allowed in (("selection", self.selection, SELECTIONS), ("crossover", self.crossover, CROSSOVERS),
                                     ("mutation", self.mutation, MUTATIONS), ("replacement", self.replacement, REPLACEMENTS),
                                     ("init", self.init, INITS), ("decoder", self.decoder, ("gap", "semi"))):
            if value not in allowed:
                raise ValueError(f"{name}='{value}' not in {allowed}")
        if self.pop_size < 2 or self.elite < 0 or self.elite >= self.pop_size or self.tournament_k < 1:
            raise ValueError("bad population/elite/tournament size")

    def describe(self) -> str:
        return (f"pop={self.pop_size} gen={self.generations} evals={self.max_evaluations} sel={self.selection}"
                f"{'(k=' + str(self.tournament_k) + ')' if self.selection == 'tournament' else ''} "
                f"xo={self.crossover}(pc={self.pc}) mut={self.mutation}(pm={self.pm}) elite={self.elite} "
                f"repl={self.replacement} dec={self.decoder} init={self.init} seed={self.seed}")

    def with_(self, **kw) -> "GAConfig":
        return replace(self, **kw)


@dataclass
class GAResult:
    config: GAConfig
    best_makespan: int
    best_chromosome: List[int]
    evaluations: int
    generations: int
    time: float
    # per generation: (generation, evaluations, best so far, mean of population, worst, elapsed s)
    history: List[Tuple[int, int, int, float, int, float]] = field(default_factory=list)
    first_hit: Dict[int, int] = field(default_factory=dict)   # makespan threshold -> evaluations when reached

    def evaluations_to_reach(self, target: int) -> Optional[int]:
        for _, ev, best, _, _, _ in self.history:
            if best <= target:
                return ev
        return None


# --------------------------------------------------------------------------- crossover
def pox(p1: Sequence[int], p2: Sequence[int], rng: random.Random, n_jobs: int) -> Tuple[List[int], List[int]]:
    keep = [rng.random() < 0.5 for _ in range(n_jobs)]
    if all(keep) or not any(keep):
        keep[rng.randrange(n_jobs)] = not keep[0]
    return _pox_child(p1, p2, keep), _pox_child(p2, p1, keep)


def _pox_child(a: Sequence[int], b: Sequence[int], keep: List[bool]) -> List[int]:
    child = [g if keep[g] else -1 for g in a]
    fill = iter(g for g in b if not keep[g])
    for i, g in enumerate(child):
        if g < 0:
            child[i] = next(fill)
    return child


def ppx(p1: Sequence[int], p2: Sequence[int], rng: random.Random, n_jobs: int) -> Tuple[List[int], List[int]]:
    n = len(p1)
    mask = [rng.random() < 0.5 for _ in range(n)]
    return _ppx_child(p1, p2, mask, n_jobs), _ppx_child(p2, p1, mask, n_jobs)


def _ppx_child(a: Sequence[int], b: Sequence[int], mask: List[bool], n_jobs: int) -> List[int]:
    taken = [0] * n_jobs            # how many genes of each task are already in the child
    seen = ([0] * n_jobs, [0] * n_jobs)   # how many genes of each task each parent pointer has passed
    ptr = [0, 0]
    parents = (a, b)
    child: List[int] = []
    for use_b in mask:
        p = 1 if use_b else 0
        par, s = parents[p], seen[p]
        i = ptr[p]
        # skip occurrences that were already taken through the other parent
        while s[par[i]] < taken[par[i]]:
            s[par[i]] += 1
            i += 1
        g = par[i]
        s[g] += 1
        taken[g] += 1
        ptr[p] = i + 1
        child.append(g)
    return child


def ox(p1: Sequence[int], p2: Sequence[int], rng: random.Random, n_jobs: int) -> Tuple[List[int], List[int]]:
    n = len(p1)
    a, b = sorted(rng.sample(range(n + 1), 2))
    return _ox_child(p1, p2, a, b, n_jobs), _ox_child(p2, p1, a, b, n_jobs)


def _ox_child(x: Sequence[int], y: Sequence[int], a: int, b: int, n_jobs: int) -> List[int]:
    n = len(x)
    child = [-1] * n
    need = [0] * n_jobs
    for g in x:
        need[g] += 1
    for i in range(a, b):
        child[i] = x[i]
        need[x[i]] -= 1
    rest = []
    for g in y[b:] + y[:b]:          # start reading parent 2 after the slice, circularly
        if need[g] > 0:
            need[g] -= 1
            rest.append(g)
    k = 0
    for i in list(range(b, n)) + list(range(0, a)):
        child[i] = rest[k]
        k += 1
    return child


CROSSOVER_FUNCS: Dict[str, Callable] = {"pox": pox, "ppx": ppx, "ox": ox}


# ---------------------------------------------------------------------------- mutation
def mutate_swap(c: List[int], rng: random.Random) -> None:
    n = len(c)
    i, j = rng.randrange(n), rng.randrange(n)
    tries = 0
    while c[i] == c[j] and tries < 5:    # swapping equal genes changes nothing
        j = rng.randrange(n)
        tries += 1
    c[i], c[j] = c[j], c[i]


def mutate_insert(c: List[int], rng: random.Random) -> None:
    n = len(c)
    i, j = rng.randrange(n), rng.randrange(n)
    g = c.pop(i)
    c.insert(j, g)


def mutate_invert(c: List[int], rng: random.Random) -> None:
    n = len(c)
    a, b = sorted(rng.sample(range(n + 1), 2))
    c[a:b] = c[a:b][::-1]


MUTATION_FUNCS: Dict[str, Callable] = {"swap": mutate_swap, "insert": mutate_insert, "invert": mutate_invert}


# ---------------------------------------------------------------------------- selection
def make_selector(cfg: GAConfig, rng: random.Random):
    """Return ``select(pop, fit) -> list of parent indices (len pop_size)``."""
    n = cfg.pop_size

    if cfg.selection == "tournament":
        k = cfg.tournament_k

        def select(fit: List[int]) -> List[int]:
            out = []
            for _ in range(n):
                best = rng.randrange(len(fit))
                for _ in range(k - 1):
                    c = rng.randrange(len(fit))
                    if fit[c] < fit[best]:
                        best = c
                out.append(best)
            return out
        return select

    if cfg.selection == "roulette":
        def select(fit: List[int]) -> List[int]:
            weights = [1.0 / f for f in fit]
            return rng.choices(range(len(fit)), weights=weights, k=n)
        return select

    # linear ranking, selection pressure 2: best gets weight m, worst gets 1
    def select(fit: List[int]) -> List[int]:
        order = sorted(range(len(fit)), key=fit.__getitem__)
        m = len(fit)
        weights = [0.0] * m
        for rank, idx in enumerate(order):
            weights[idx] = float(m - rank)
        return rng.choices(range(m), weights=weights, k=n)
    return select


# ------------------------------------------------------------------------------- main
def initial_population(instance: JobShopInstance, cfg: GAConfig, rng: random.Random) -> List[List[int]]:
    pop: List[List[int]] = []
    if cfg.init == "seeded":
        for rule in RULES:
            if rule != "RANDOM":
                pop.append(dispatch(instance, rule))
        while len(pop) < min(cfg.pop_size // 2, 10):
            pop.append(dispatch(instance, "RANDOM", rng))
    while len(pop) < cfg.pop_size:
        pop.append(random_chromosome(instance, rng))
    return pop[: cfg.pop_size]


def run_ga(instance: JobShopInstance, cfg: GAConfig, log: Optional[Callable[[str], None]] = None,
           log_every: int = 25) -> GAResult:
    cfg.validate()
    rng = random.Random(cfg.seed)
    t0 = time.perf_counter()
    n_jobs = instance.n_jobs
    dec = cfg.decoder
    crossover = CROSSOVER_FUNCS[cfg.crossover]
    mutation = MUTATION_FUNCS[cfg.mutation]
    select = make_selector(cfg, rng)

    pop = initial_population(instance, cfg, rng)
    fit = [makespan(instance, c, dec) for c in pop]
    evaluations = len(pop)
    best_i = min(range(len(pop)), key=fit.__getitem__)
    best_f, best_c = fit[best_i], list(pop[best_i])
    history: List[Tuple[int, int, int, float, int, float]] = []

    def record(gen: int) -> None:
        history.append((gen, evaluations, best_f, sum(fit) / len(fit), max(fit), time.perf_counter() - t0))
        if log and (gen % log_every == 0):
            log(f"gen {gen:>5}  evals {evaluations:>7}  best {best_f:>5}  mean {sum(fit) / len(fit):>8.1f}  "
                f"worst {max(fit):>5}  {time.perf_counter() - t0:6.1f}s")

    record(0)
    gen = 0
    while True:
        if gen >= cfg.generations:
            break
        if cfg.max_evaluations is not None and evaluations >= cfg.max_evaluations:
            break
        if cfg.time_limit is not None and time.perf_counter() - t0 >= cfg.time_limit:
            break
        gen += 1
        n_children = cfg.pop_size if cfg.replacement == "plus" else cfg.pop_size - cfg.elite
        parents = select(fit)
        children: List[List[int]] = []
        pi = 0
        while len(children) < n_children:
            a, b = pop[parents[pi % len(parents)]], pop[parents[(pi + 1) % len(parents)]]
            pi += 2
            if rng.random() < cfg.pc:
                c1, c2 = crossover(a, b, rng, n_jobs)
            else:
                c1, c2 = list(a), list(b)
            for c in (c1, c2):
                if rng.random() < cfg.pm:
                    for _ in range(cfg.mutation_moves):
                        mutation(c, rng)
                children.append(c)
        children = children[:n_children]
        child_fit = [makespan(instance, c, dec) for c in children]
        evaluations += len(children)

        if cfg.replacement == "plus":
            merged = list(zip(fit, pop)) + list(zip(child_fit, children))
            merged.sort(key=lambda t: t[0])
            fit = [f for f, _ in merged[: cfg.pop_size]]
            pop = [c for _, c in merged[: cfg.pop_size]]
        else:
            elite_idx = sorted(range(len(pop)), key=fit.__getitem__)[: cfg.elite]
            pop = [pop[i] for i in elite_idx] + children
            fit = [fit[i] for i in elite_idx] + child_fit

        gen_best = min(range(len(pop)), key=fit.__getitem__)
        if fit[gen_best] < best_f:
            best_f, best_c = fit[gen_best], list(pop[gen_best])
        record(gen)

    if log and gen % log_every != 0:
        log(f"gen {gen:>5}  evals {evaluations:>7}  best {best_f:>5}  mean {sum(fit) / len(fit):>8.1f}  "
            f"worst {max(fit):>5}  {time.perf_counter() - t0:6.1f}s")
    return GAResult(cfg, best_f, best_c, evaluations, gen, time.perf_counter() - t0, history)
