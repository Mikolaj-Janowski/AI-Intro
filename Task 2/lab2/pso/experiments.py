"""Parameter study of PSO on the Beale function: one-factor-at-a-time sweeps around a baseline,
many seeds per setting (the algorithm is stochastic, so single runs mean nothing).

Outputs (``results/pso/``): ``runs.csv``, ``curves.csv``, ``summary.txt``, ``conv_<sweep>.png``,
``landscape.png``, ``swarm_<it>.png`` / ``trajectories.png`` for the baseline run.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..common import fmt_sci, log_print, mean, median, quantile, read_csv, write_csv
from .function import OPTIMUM
from .pso import PSOConfig, PSOResult, random_search, run_pso

BASE = PSOConfig(swarm_size=30, iterations=200, w=0.7298, c1=1.49618, c2=1.49618, vmax_frac=0.5,
                 topology="gbest", boundary="clamp", target=1e-6)

SWEEPS: Dict[str, List[Tuple[str, dict]]] = {
    "swarm_size": [(str(n), dict(swarm_size=n)) for n in (5, 10, 20, 30, 50, 100)],
    "inertia": [("w=0", dict(w=0.0)), ("w=0.4", dict(w=0.4)), ("w=0.6", dict(w=0.6)), ("w=0.7298", dict(w=0.7298)),
                ("w=0.9", dict(w=0.9)), ("w=1.0", dict(w=1.0)), ("w=0.9->0.4", dict(w=0.9, w_end=0.4))],
    "acceleration": [("c1=0 c2=2", dict(c1=0.0, c2=2.0)), ("c1=0.5 c2=2.5", dict(c1=0.5, c2=2.5)),
                     ("c1=c2=1.0", dict(c1=1.0, c2=1.0)), ("c1=c2=1.49618", dict(c1=1.49618, c2=1.49618)),
                     ("c1=c2=2.0", dict(c1=2.0, c2=2.0)), ("c1=c2=2.5", dict(c1=2.5, c2=2.5)),
                     ("c1=2.5 c2=0.5", dict(c1=2.5, c2=0.5)), ("c1=2 c2=0", dict(c1=2.0, c2=0.0))],
    "vmax": [("none", dict(vmax_frac=None)), ("0.05", dict(vmax_frac=0.05)), ("0.1", dict(vmax_frac=0.1)),
             ("0.25", dict(vmax_frac=0.25)), ("0.5", dict(vmax_frac=0.5)), ("1.0", dict(vmax_frac=1.0))],
    "topology": [("gbest", dict(topology="gbest")), ("ring k=1", dict(topology="ring", ring_k=1)),
                 ("ring k=2", dict(topology="ring", ring_k=2)), ("ring k=5", dict(topology="ring", ring_k=5))],
    "boundary": [(b, dict(boundary=b)) for b in ("clamp", "reflect", "random", "none")],
    "iterations": [(str(i), dict(iterations=i)) for i in (25, 50, 100, 200, 500, 1000)],
}
TOLERANCES = (1e-2, 1e-6, 1e-10)


def _row(sweep: str, value: str, res: PSOResult) -> dict:
    cfg = res.config
    hits = {}
    for tol in TOLERANCES:
        it = next((i for i, f in enumerate(res.history) if f <= tol), None)
        hits[f"iters_to_{tol:g}"] = it
    return {"sweep": sweep, "value": value, "seed": cfg.seed, "best_f": res.best_value,
            "x": res.best_position[0], "y": res.best_position[1], "dist": res.distance,
            "success": int(res.success), "evaluations": res.evaluations, "iterations": res.iterations,
            "final_diversity": res.diversity[-1], **hits, "time": round(res.time, 4), "config": cfg.describe()}


def run_experiments(out_dir: Path, seeds: Sequence[int], sweeps: Optional[Sequence[str]] = None, log=log_print) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sweeps = list(sweeps or SWEEPS.keys())
    rows, curves = [], []
    t0 = time.perf_counter()
    for sweep in sweeps:
        for value, over in SWEEPS[sweep]:
            results = []
            for seed in seeds:
                res = run_pso(BASE.with_(seed=seed, **over))
                results.append(res)
                rows.append(_row(sweep, value, res))
                for it, f in enumerate(res.history):
                    if it <= 50 or it % 5 == 0 or it == len(res.history) - 1:
                        curves.append({"sweep": sweep, "value": value, "seed": seed, "iteration": it,
                                       "best_f": f, "diversity": res.diversity[it]})
            log(f"{sweep:<13} {value:<16} success {sum(r.success for r in results):>3}/{len(results)}  "
                f"median f {median([r.best_value for r in results]):.2e}  worst f {max(r.best_value for r in results):.2e}  "
                f"({time.perf_counter() - t0:.1f}s)")
    # random search with the same evaluation budget as the baseline
    for seed in seeds:
        f, p = random_search(BASE.swarm_size * (BASE.iterations + 1), seed)
        rows.append({"sweep": "random-search", "value": f"{BASE.swarm_size * (BASE.iterations + 1)} samples", "seed": seed,
                     "best_f": f, "x": p[0], "y": p[1], "dist": ((p[0] - OPTIMUM[0]) ** 2 + (p[1] - OPTIMUM[1]) ** 2) ** 0.5,
                     "success": int(f <= BASE.target), "evaluations": BASE.swarm_size * (BASE.iterations + 1),
                     "iterations": 0, "final_diversity": None, **{f"iters_to_{t:g}": None for t in TOLERANCES},
                     "time": 0, "config": "uniform random sampling"})
    write_csv(out_dir / "runs.csv", rows)
    write_csv(out_dir / "curves.csv", curves)
    report(out_dir, log=log)


def report(out_dir: Path, plots: bool = True, log=log_print) -> None:
    rows = read_csv(out_dir / "runs.csv")
    text = [f"PSO on the Beale function - {len(rows)} runs; baseline: {BASE.describe().replace(' seed=0', '')}",
            f"success = best f <= {BASE.target:g}; 'iters->tol' = mean iteration at which the swarm best first dropped",
            "below tol (successful runs only); dist = distance of the final best position from (3, 0.5)."]
    sweeps: List[str] = []
    for r in rows:
        if r["sweep"] not in sweeps:
            sweeps.append(r["sweep"])
    for sweep in sweeps:
        sub = [r for r in rows if r["sweep"] == sweep]
        values: List[str] = []
        for r in sub:
            if r["value"] not in values:
                values.append(r["value"])
        text.append("")
        text.append(f"=== {sweep} ===")
        text.append(f"{'value':<16}{'succ':>6}{'median f':>11}{'mean f':>11}{'q90 f':>11}{'worst f':>11}{'mean dist':>11}"
                    f"{'it->1e-2':>10}{'it->1e-6':>10}{'it->1e-10':>11}{'evals':>8}{'ms':>7}")
        for value in values:
            vr = [r for r in sub if r["value"] == value]
            fs = [float(r["best_f"]) for r in vr]
            cols = []
            for tol in TOLERANCES:
                hits = [int(r[f"iters_to_{tol:g}"]) for r in vr if r[f"iters_to_{tol:g}"] not in ("", "None")]
                cols.append(f"{mean(hits):.0f} ({len(hits)})" if hits else "-")
            text.append(f"{value:<16}{sum(int(r['success']) for r in vr):>3}/{len(vr):<2}{fmt_sci(median(fs)):>11}"
                        f"{fmt_sci(mean(fs)):>11}{fmt_sci(quantile(fs, 0.9)):>11}{fmt_sci(max(fs)):>11}"
                        f"{mean([float(r['dist']) for r in vr]):>11.4f}{cols[0]:>10}{cols[1]:>10}{cols[2]:>11}"
                        f"{mean([int(r['evaluations']) for r in vr]):>8.0f}{1000 * mean([float(r['time']) for r in vr]):>7.1f}")
    # where do the failed runs end?
    failed = [r for r in rows if not int(r["success"]) and r["sweep"] != "random-search"]
    if failed:
        spots: Dict[Tuple[float, float], int] = {}
        for r in failed:
            key = (round(float(r["x"]), 1), round(float(r["y"]), 1))
            spots[key] = spots.get(key, 0) + 1
        text.append("")
        text.append("Final positions of unsuccessful runs (rounded to 0.1), count:")
        for (x, y), n in sorted(spots.items(), key=lambda kv: -kv[1])[:12]:
            text.append(f"  ({x:>5.1f}, {y:>5.1f}) x{n}")
    (out_dir / "summary.txt").write_text("\n".join(text), encoding="utf-8")
    log("\n".join(text))
    if plots:
        from .plotting import plot_landscape, plot_sweeps, plot_swarm_run
        plot_landscape(out_dir / "landscape.png")
        plot_sweeps(out_dir)
        plot_swarm_run(BASE.with_(seed=0, snapshot_every=1), out_dir)
    log(f"written: {out_dir / 'summary.txt'}, plots in {out_dir}")
