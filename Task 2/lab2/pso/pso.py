"""Particle Swarm Optimisation (Kennedy & Eberhart 1995, inertia-weight form of Shi & Eberhart 1998).

For every particle ``i`` and dimension ``d``::

    v[i][d] = w * v[i][d] + c1 * r1 * (pbest[i][d] - x[i][d]) + c2 * r2 * (nbest[i][d] - x[i][d])
    x[i][d] = x[i][d] + v[i][d]

``pbest`` is the best position the particle itself has visited, ``nbest`` the best position in its
neighbourhood (the whole swarm for the ``gbest`` topology, the ``k`` left/right neighbours in a
ring for ``ring``).  Options cover the parameters that are usually studied:

* ``w``            - constant inertia weight, or linearly decreasing from ``w`` to ``w_end``
* ``c1``, ``c2``   - cognitive / social acceleration
* ``vmax_frac``    - velocity clamping as a fraction of the domain width (``None`` = no clamping)
* ``topology``     - ``gbest`` or ``ring`` (neighbourhood radius ``ring_k``)
* ``boundary``     - what to do with a particle that leaves <-4.5, 4.5>:
                     ``clamp`` (set to the bound, zero that velocity component),
                     ``reflect`` (bounce back, reverse the velocity component),
                     ``random`` (re-sample that coordinate uniformly),
                     ``none``   (leave it there, but never evaluate / memorise an infeasible point)
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Sequence, Tuple

from .function import BOUNDS, beale, distance_to_optimum, in_bounds

TOPOLOGIES = ("gbest", "ring")
BOUNDARIES = ("clamp", "reflect", "random", "none")
INF = float("inf")


@dataclass
class PSOConfig:
    swarm_size: int = 30
    iterations: int = 200
    w: float = 0.7298
    w_end: Optional[float] = None       # if set: linear decrease from w to w_end over the run
    c1: float = 1.49618
    c2: float = 1.49618
    vmax_frac: Optional[float] = 0.5    # |v| <= vmax_frac * (upper - lower)
    v_init_frac: float = 0.1            # initial velocities uniform in +-v_init_frac * width
    topology: str = "gbest"
    ring_k: int = 1
    boundary: str = "clamp"
    seed: int = 0
    target: float = 1e-6                # "success" threshold on f for the statistics
    max_evaluations: Optional[int] = None
    snapshot_every: int = 0             # keep positions of the swarm every n iterations (plots)
    label: str = ""

    def validate(self) -> None:
        if self.topology not in TOPOLOGIES or self.boundary not in BOUNDARIES:
            raise ValueError("bad topology/boundary")
        if self.swarm_size < 2 or self.iterations < 1:
            raise ValueError("bad swarm size / iterations")

    def describe(self) -> str:
        w = f"{self.w}->{self.w_end}" if self.w_end is not None else f"{self.w}"
        return (f"swarm={self.swarm_size} iters={self.iterations} w={w} c1={self.c1} c2={self.c2} "
                f"vmax={self.vmax_frac} topology={self.topology}{'(k=' + str(self.ring_k) + ')' if self.topology == 'ring' else ''} "
                f"boundary={self.boundary} seed={self.seed}")

    def with_(self, **kw) -> "PSOConfig":
        return replace(self, **kw)


@dataclass
class PSOResult:
    config: PSOConfig
    best_value: float
    best_position: Tuple[float, ...]
    evaluations: int
    iterations: int
    time: float
    history: List[float] = field(default_factory=list)          # best f after every iteration (index 0 = init)
    diversity: List[float] = field(default_factory=list)        # mean distance of particles to swarm centre
    snapshots: List[Tuple[int, List[Tuple[float, ...]]]] = field(default_factory=list)
    hit_iteration: Optional[int] = None                         # first iteration with best f <= target
    hit_evaluations: Optional[int] = None

    @property
    def success(self) -> bool:
        return self.best_value <= self.config.target

    @property
    def distance(self) -> float:
        return distance_to_optimum(self.best_position)


def run_pso(cfg: PSOConfig, objective: Callable[[Sequence[float]], float] = beale,
            bounds: Sequence[Tuple[float, float]] = BOUNDS, log: Optional[Callable[[str], None]] = None,
            log_every: int = 25) -> PSOResult:
    cfg.validate()
    rng = random.Random(cfg.seed)
    t0 = time.perf_counter()
    dim = len(bounds)
    lo = [b[0] for b in bounds]
    hi = [b[1] for b in bounds]
    width = [h - l for l, h in zip(lo, hi)]
    vmax = [cfg.vmax_frac * wd if cfg.vmax_frac is not None else INF for wd in width]
    n = cfg.swarm_size

    x = [[lo[d] + rng.random() * width[d] for d in range(dim)] for _ in range(n)]
    v = [[(2 * rng.random() - 1) * cfg.v_init_frac * width[d] for d in range(dim)] for _ in range(n)]
    f = [objective(p) for p in x]
    evaluations = n
    pbest = [list(p) for p in x]
    pbest_f = list(f)
    gi = min(range(n), key=pbest_f.__getitem__)
    gbest, gbest_f = list(pbest[gi]), pbest_f[gi]

    if cfg.topology == "ring":
        neigh = [[(i + o) % n for o in range(-cfg.ring_k, cfg.ring_k + 1)] for i in range(n)]
    else:
        neigh = None

    history = [gbest_f]
    diversity = [_diversity(x)]
    snapshots: List[Tuple[int, List[Tuple[float, ...]]]] = []
    if cfg.snapshot_every:
        snapshots.append((0, [tuple(p) for p in x]))
    hit_it = hit_ev = None
    if gbest_f <= cfg.target:
        hit_it, hit_ev = 0, evaluations

    it = 0
    for it in range(1, cfg.iterations + 1):
        if cfg.max_evaluations is not None and evaluations >= cfg.max_evaluations:
            it -= 1
            break
        w = cfg.w if cfg.w_end is None else cfg.w + (cfg.w_end - cfg.w) * (it - 1) / max(1, cfg.iterations - 1)
        for i in range(n):
            if neigh is None:
                nb = gbest
            else:
                bi = min(neigh[i], key=pbest_f.__getitem__)
                nb = pbest[bi]
            xi, vi, pi = x[i], v[i], pbest[i]
            for d in range(dim):
                vd = (w * vi[d] + cfg.c1 * rng.random() * (pi[d] - xi[d]) + cfg.c2 * rng.random() * (nb[d] - xi[d]))
                if vd > vmax[d]:
                    vd = vmax[d]
                elif vd < -vmax[d]:
                    vd = -vmax[d]
                xd = xi[d] + vd
                if xd < lo[d] or xd > hi[d]:
                    if cfg.boundary == "clamp":
                        xd = lo[d] if xd < lo[d] else hi[d]
                        vd = 0.0
                    elif cfg.boundary == "reflect":
                        xd = 2 * lo[d] - xd if xd < lo[d] else 2 * hi[d] - xd
                        xd = min(max(xd, lo[d]), hi[d])
                        vd = -vd
                    elif cfg.boundary == "random":
                        xd = lo[d] + rng.random() * width[d]
                        vd = 0.0
                vi[d], xi[d] = vd, xd
            if cfg.boundary == "none" and not in_bounds(xi):
                continue           # infeasible: no evaluation, no memory update
            fi = objective(xi)
            evaluations += 1
            if fi < pbest_f[i]:
                pbest_f[i] = fi
                pbest[i] = list(xi)
                if fi < gbest_f:
                    gbest_f, gbest = fi, list(xi)
        history.append(gbest_f)
        diversity.append(_diversity(x))
        if cfg.snapshot_every and it % cfg.snapshot_every == 0:
            snapshots.append((it, [tuple(p) for p in x]))
        if hit_it is None and gbest_f <= cfg.target:
            hit_it, hit_ev = it, evaluations
        if log and it % log_every == 0:
            log(f"iter {it:>5}  evals {evaluations:>7}  best f = {gbest_f:.3e}  at ({gbest[0]:.5f}, {gbest[1]:.5f})"
                f"  diversity {diversity[-1]:.3e}")
    return PSOResult(cfg, gbest_f, tuple(gbest), evaluations, it, time.perf_counter() - t0,
                     history, diversity, snapshots, hit_it, hit_ev)


def _diversity(x: List[List[float]]) -> float:
    n, dim = len(x), len(x[0])
    centre = [sum(p[d] for p in x) / n for d in range(dim)]
    return sum(math.sqrt(sum((p[d] - centre[d]) ** 2 for d in range(dim))) for p in x) / n


def random_search(evaluations: int, seed: int = 0, objective: Callable[[Sequence[float]], float] = beale,
                  bounds: Sequence[Tuple[float, float]] = BOUNDS) -> Tuple[float, Tuple[float, ...]]:
    """Uniform random sampling with the same number of evaluations - the 'no intelligence' baseline."""
    rng = random.Random(seed)
    best_f, best = INF, None
    for _ in range(evaluations):
        p = [lo + rng.random() * (hi - lo) for lo, hi in bounds]
        fp = objective(p)
        if fp < best_f:
            best_f, best = fp, tuple(p)
    return best_f, best
