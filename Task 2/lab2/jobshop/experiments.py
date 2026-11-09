"""Parameter study of the GA: one-factor-at-a-time sweeps around a baseline configuration,
several seeds per setting, a fixed budget of fitness evaluations per run.

Outputs (``results/ga/``): ``runs.csv`` (one row per run), ``curves.csv`` (best-so-far at
checkpoints), ``summary.txt`` (tables), ``conv_<decoder>_<sweep>.png`` (mean convergence curve +
final makespans), ``gantt_best.png`` / ``best_schedule.txt`` (best schedule found).

The runs are executed in parallel by independent worker processes (this module run as
``python -m lab2.jobshop.experiments``); every finished run is stored in ``results/ga/runs/`` so
that an interrupted study resumes where it stopped and only new settings are computed later.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..common import fmt, log_print, mean, read_csv, std, write_csv
from .data import JobShopInstance
from .ga import GAConfig, GAResult, run_ga
from .heuristics import RULES, dispatch
from .schedule import decode, makespan

BUDGET = 20000
TIME_BUDGET = 20.0

BASE = GAConfig(pop_size=100, generations=10 ** 9, max_evaluations=BUDGET, selection="tournament", tournament_k=3,
                crossover="pox", pc=0.8, mutation="swap", pm=0.2, elite=2, replacement="generational",
                decoder="gap", init="random")

# sweep name -> list of (value label, overrides)
SWEEPS: Dict[str, List[Tuple[str, dict]]] = {
    "pop_size": [(str(p), dict(pop_size=p)) for p in (20, 50, 100, 200, 400)],
    "pm": [(str(p), dict(pm=p)) for p in (0.0, 0.05, 0.2, 0.5, 1.0)],
    "pc": [(str(p), dict(pc=p)) for p in (0.0, 0.5, 0.8, 1.0)],
    "selection": [("tournament k=2", dict(selection="tournament", tournament_k=2)),
                  ("tournament k=3", dict(selection="tournament", tournament_k=3)),
                  ("tournament k=5", dict(selection="tournament", tournament_k=5)),
                  ("tournament k=10", dict(selection="tournament", tournament_k=10)),
                  ("roulette", dict(selection="roulette")),
                  ("rank", dict(selection="rank"))],
    "crossover": [(x, dict(crossover=x)) for x in ("pox", "ppx", "ox")],
    "mutation": [(m, dict(mutation=m)) for m in ("swap", "insert", "invert")],
    "mutation_moves": [(str(k), dict(mutation_moves=k)) for k in (1, 3, 10)],
    "elitism": [("elite 0", dict(elite=0)), ("elite 1", dict(elite=1)), ("elite 2", dict(elite=2)),
                ("elite 10", dict(elite=10)), ("elite 50", dict(elite=50)), ("mu+lambda", dict(replacement="plus"))],
    "init": [(i, dict(init=i)) for i in ("random", "seeded")],
}
# decoder comparison at equal wall-clock time (the gap decoder is ~15x slower per evaluation)
TIME_SWEEP = [("gap", dict(decoder="gap")), ("semi", dict(decoder="semi"))]

def _config_key(cfg: GAConfig) -> tuple:
    d = asdict(cfg)
    d.pop("label")
    return tuple(sorted(d.items()))


def _config_id(cfg: GAConfig) -> str:
    return hashlib.sha1(json.dumps(_config_key(cfg)).encode()).hexdigest()[:16]


def run_one(instance: JobShopInstance, cfg: GAConfig, x_axis: str, step: float) -> dict:
    """One GA run + the row / curve that go into the CSV files."""
    res = run_ga(instance, cfg)
    lb = instance.lower_bound()
    row = {
        "decoder": cfg.decoder, "seed": cfg.seed, "config": cfg.describe(),
        "best": res.best_makespan, "gap_to_lb": res.best_makespan - lb, "evaluations": res.evaluations,
        "generations": res.generations, "time": round(res.time, 2),
        "evals_to_lb": res.evaluations_to_reach(lb), "evals_to_lb+10": res.evaluations_to_reach(lb + 10),
        "evals_to_lb+50": res.evaluations_to_reach(lb + 50),
        "time_to_lb": _time_to_reach(res, lb), "final_mean": round(res.history[-1][3], 1),
        "chromosome": " ".join(map(str, res.best_chromosome)),
    }
    return {"row": row, "curve": _curve(res, x_axis, step)}


def worker_main(argv: List[str]) -> None:
    """Entry point of one worker process: ``python -m lab2.jobshop.experiments <xlsx> <job.json> <result.json>``."""
    xlsx, job_file, result_file = argv
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    cfg = GAConfig(**job["config"])
    instance = JobShopInstance.from_xlsx(xlsx)
    out = run_one(instance, cfg, job["x_axis"], job["step"])
    tmp = Path(result_file).with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(result_file)


def _time_to_reach(res: GAResult, target: int) -> Optional[float]:
    for _, _, best, _, _, t in res.history:
        if best <= target:
            return round(t, 2)
    return None


def _curve(res: GAResult, x_axis: str, step: float) -> List[Tuple[float, int]]:
    """Best-so-far sampled at regular checkpoints of ``evaluations`` or ``time`` (step function)."""
    idx = 1 if x_axis == "evaluations" else 5
    xs = [h[idx] for h in res.history]
    bests = [h[2] for h in res.history]
    end = xs[-1]
    out: List[Tuple[float, int]] = []
    k, x = 0, 0.0
    while x <= end + 1e-9:
        while k + 1 < len(xs) and xs[k + 1] <= x:
            k += 1
        out.append((round(x, 3), bests[k] if xs[k] <= x else bests[0]))
        x += step
    return out


# ------------------------------------------------------------------------------ driver
def run_experiments(instance_path: str, out_dir: Path, seeds: Sequence[int], decoders: Sequence[str],
                    budget: int = BUDGET, time_budget: float = TIME_BUDGET, workers: Optional[int] = None,
                    sweeps: Optional[Sequence[str]] = None, with_time_sweep: bool = True,
                    log=log_print) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sweeps = list(sweeps or SWEEPS.keys())
    jobs: List[Tuple[int, GAConfig, str, float]] = []
    plan: List[Tuple[str, str, str, int]] = []       # (sweep, value, decoder, run_id)
    keys: Dict[tuple, int] = {}
    unique: List[GAConfig] = []

    def job_for(cfg: GAConfig, x_axis: str, step: float) -> int:
        k = _config_key(cfg)
        if k not in keys:
            keys[k] = len(unique)
            unique.append(cfg)
            jobs.append((keys[k], cfg, x_axis, step))
        return keys[k]

    for decoder in decoders:
        base = BASE.with_(decoder=decoder, max_evaluations=budget)
        for sweep in sweeps:
            for value, over in SWEEPS[sweep]:
                for seed in seeds:
                    cfg = base.with_(seed=seed, **over)
                    plan.append((f"{decoder}/{sweep}", value, decoder, job_for(cfg, "evaluations", max(100, budget / 100))))
    if with_time_sweep:
        for value, over in TIME_SWEEP:
            for seed in seeds:
                cfg = BASE.with_(seed=seed, max_evaluations=None, time_limit=time_budget, **over)
                plan.append(("time-budget", value, cfg.decoder, job_for(cfg, "time", max(0.1, time_budget / 100))))

    # Every run is executed by its own worker process (``python -m lab2.jobshop.experiments``) that
    # writes ``<out>/runs/<config id>.json``.  Finished runs are skipped when the study is restarted,
    # a worker that dies is simply started again.
    run_dir = out_dir / "runs"
    run_dir.mkdir(exist_ok=True)
    result_file = {run_id: run_dir / f"{_config_id(cfg)}.json" for run_id, cfg, _, _ in jobs}
    todo = [j for j in jobs if not result_file[j[0]].exists()]
    workers = workers or os.cpu_count() or 1
    log(f"{len(plan)} (sweep, value, seed) entries, {len(jobs)} distinct GA runs ({len(jobs) - len(todo)} already done, "
        f"{len(todo)} to do), budget {budget} evaluations ({time_budget}s for the time sweep), {workers} workers")
    t0 = time.perf_counter()
    pending = list(todo)
    running: List[Tuple[subprocess.Popen, Tuple[int, GAConfig, str, float], int]] = []
    attempts: Dict[int, int] = {}
    done = 0
    while pending or running:
        while pending and len(running) < workers:
            job = pending.pop(0)
            run_id, cfg, x_axis, step = job
            attempts[run_id] = attempts.get(run_id, 0) + 1
            job_file = run_dir / f"{_config_id(cfg)}.job.json"
            job_file.write_text(json.dumps({"config": asdict(cfg), "x_axis": x_axis, "step": step}), encoding="utf-8")
            proc = subprocess.Popen([sys.executable, "-m", "lab2.jobshop.experiments", str(instance_path), str(job_file),
                                     str(result_file[run_id])], cwd=str(Path(__file__).resolve().parents[2]),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            running.append((proc, job, run_id))
        time.sleep(0.5)
        still = []
        for proc, job, run_id in running:
            if proc.poll() is None:
                still.append((proc, job, run_id))
                continue
            err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
            if proc.returncode == 0 and result_file[run_id].exists():
                done += 1
                r = json.loads(result_file[run_id].read_text(encoding="utf-8"))
                row = r["row"]
                log(f"[{done:>4}/{len(todo)}] {time.perf_counter() - t0:7.1f}s  best {row['best']}  "
                    f"({row['evaluations']} evals, {row['time']}s)  {row['config']}")
                (run_dir / f"{_config_id(job[1])}.job.json").unlink(missing_ok=True)
            elif attempts[run_id] < 3:
                log(f"worker for {job[1].describe()} failed (exit {proc.returncode}) - retrying\n{err.strip()[-500:]}")
                pending.insert(0, job)
            else:
                raise RuntimeError(f"run {job[1].describe()} failed 3 times:\n{err}")
        running = still
    log(f"all runs finished in {time.perf_counter() - t0:.1f}s")

    results = {run_id: json.loads(path.read_text(encoding="utf-8")) for run_id, path in result_file.items()}
    rows, curves = [], []
    for sweep, value, decoder, run_id in plan:
        r = results[run_id]
        row = dict(r["row"])
        row.update({"sweep": sweep, "value": value, "run_id": run_id})
        rows.append(row)
        for x, best in r["curve"]:
            curves.append({"sweep": sweep, "value": value, "decoder": decoder, "seed": row["seed"], "x": x, "best": best})
    fields = ["sweep", "value", "decoder", "seed", "best", "gap_to_lb", "evaluations", "generations", "time",
              "evals_to_lb", "evals_to_lb+10", "evals_to_lb+50", "time_to_lb", "final_mean", "run_id", "config", "chromosome"]
    write_csv(out_dir / "runs.csv", rows, fields)
    write_csv(out_dir / "curves.csv", curves, ["sweep", "value", "decoder", "seed", "x", "best"])
    report(instance_path, out_dir, log=log)


# ------------------------------------------------------------------------------ report
def report(instance_path: str, out_dir: Path, plots: bool = True, log=log_print) -> None:
    instance = JobShopInstance.from_xlsx(instance_path)
    rows = read_csv(out_dir / "runs.csv")
    lb = instance.lower_bound()
    text = [instance.summary(), "", baselines_table(instance), ""]
    text.append(f"GA parameter study - {len(rows)} runs, lower bound {lb}.  Each table: one sweep around the baseline")
    text.append("  " + BASE.describe().replace("gen=1000000000 ", ""))
    text.append("  columns: makespan mean / std / min / max over the seeds, LB% = runs that reached the lower bound,")
    text.append("  evals->LB = mean evaluations until the lower bound was reached (successful runs only), "
                "evals->LB+10 likewise for makespan <= LB+10.")
    sweeps = []
    for r in rows:
        if r["sweep"] not in sweeps:
            sweeps.append(r["sweep"])
    for sweep in sweeps:
        sub = [r for r in rows if r["sweep"] == sweep]
        values = []
        for r in sub:
            if r["value"] not in values:
                values.append(r["value"])
        text.append("")
        text.append(f"=== {sweep} ===")
        text.append(f"{'value':<16}{'mean':>8}{'std':>7}{'min':>6}{'max':>6}{'LB%':>6}{'evals->LB':>11}{'evals->LB+10':>14}"
                    f"{'gens':>7}{'time[s]':>9}{'pop mean':>10}")
        for value in values:
            vr = [r for r in sub if r["value"] == value]
            bests = [int(r["best"]) for r in vr]
            hits = [int(r["evals_to_lb"]) for r in vr if r["evals_to_lb"] not in ("", "None")]
            hits10 = [int(r["evals_to_lb+10"]) for r in vr if r["evals_to_lb+10"] not in ("", "None")]
            text.append(f"{value:<16}{mean(bests):>8.1f}{std(bests):>7.1f}{min(bests):>6}{max(bests):>6}"
                        f"{100 * len(hits) / len(vr):>5.0f}%{(fmt(mean(hits), 0) if hits else '-'):>11}"
                        f"{(fmt(mean(hits10), 0) if hits10 else '-'):>14}"
                        f"{mean([int(r['generations']) for r in vr]):>7.0f}{mean([float(r['time']) for r in vr]):>9.1f}"
                        f"{mean([float(r['final_mean']) for r in vr]):>10.1f}")
    best_row = min(rows, key=lambda r: (int(r["best"]), float(r["time"])))
    chrom = [int(g) for g in best_row["chromosome"].split()]
    sched = decode(instance, chrom, best_row["decoder"])
    sched.validate()
    text.append("")
    text.append(f"Best schedule of the study: makespan {sched.makespan} (lower bound {lb}) from "
                f"{best_row['sweep']} = {best_row['value']}, seed {best_row['seed']}, {best_row['config']}")
    text.append(sched.format())
    (out_dir / "summary.txt").write_text("\n".join(text), encoding="utf-8")
    (out_dir / "best_schedule.txt").write_text(sched.format() + "\n\n" + sched.format_table() +
                                               "\n\nchromosome: " + best_row["chromosome"], encoding="utf-8")
    log("\n".join(text))
    if plots:
        from .plotting import plot_gantt, plot_sweeps
        plot_gantt(sched, out_dir / "gantt_best.png", title=f"Best schedule found by the GA - makespan {sched.makespan} (LB {lb})")
        plot_sweeps(out_dir, lb)
    log(f"written: {out_dir / 'summary.txt'}, {out_dir / 'best_schedule.txt'}, plots in {out_dir}")


def baselines_table(instance: JobShopInstance) -> str:
    import random
    lines = ["Constructive baselines (non-delay dispatching; chromosome decoded with both decoders):",
             f"{'rule':<10}{'semi':>8}{'gap':>8}"]
    for rule in RULES:
        if rule == "RANDOM":
            vals = [dispatch(instance, rule, random.Random(s)) for s in range(10)]
            lines.append(f"{'RANDOM x10':<10}{mean([makespan(instance, c, 'semi') for c in vals]):>8.1f}"
                         f"{mean([makespan(instance, c, 'gap') for c in vals]):>8.1f}")
        else:
            c = dispatch(instance, rule)
            lines.append(f"{rule:<10}{makespan(instance, c, 'semi'):>8}{makespan(instance, c, 'gap'):>8}")
    rng = random.Random(0)
    from .schedule import random_chromosome
    rand = [random_chromosome(instance, rng) for _ in range(50)]
    lines.append(f"{'random x50':<10}{mean([makespan(instance, c, 'semi') for c in rand]):>8.1f}"
                 f"{mean([makespan(instance, c, 'gap') for c in rand]):>8.1f}   (random permutations, mean)")
    return "\n".join(lines)


if __name__ == "__main__":        # worker process, see worker_main
    worker_main(sys.argv[1:])
