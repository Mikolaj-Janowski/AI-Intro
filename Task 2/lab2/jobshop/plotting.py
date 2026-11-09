"""Figures for exercise 1 (all optional - require matplotlib)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from ..common import get_pyplot, mean, read_csv
from .ga import GAResult
from .schedule import Schedule


def plot_gantt(schedule: Schedule, path: Path, title: str = "") -> Optional[Path]:
    plt = get_pyplot()
    if plt is None:
        return None
    inst = schedule.instance
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(16, 0.55 * inst.n_machines + 1.5))
    for m, ops in enumerate(schedule.by_machine()):
        for op in ops:
            ax.barh(m, op.end - op.start, left=op.start, height=0.8, color=cmap(op.job % 20),
                    edgecolor="black", linewidth=0.3)
            if op.end - op.start >= 25:
                ax.text(op.start + (op.end - op.start) / 2, m, inst.job_labels[op.job], ha="center", va="center", fontsize=6)
    ax.set_yticks(range(inst.n_machines))
    ax.set_yticklabels([f"R{l}" for l in inst.machine_labels])
    ax.invert_yaxis()
    ax.set_xlabel("time")
    ax.axvline(schedule.makespan, color="red", linestyle="--", linewidth=1)
    ax.axvline(inst.lower_bound(), color="green", linestyle=":", linewidth=1)
    ax.set_title(title or f"makespan {schedule.makespan}")
    ax.set_xlim(0, schedule.makespan * 1.01)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_convergence(result: GAResult, path: Path, lb: Optional[int] = None) -> Optional[Path]:
    plt = get_pyplot()
    if plt is None:
        return None
    gens = [h[0] for h in result.history]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(gens, [h[2] for h in result.history], label="best so far")
    ax.plot(gens, [h[3] for h in result.history], label="population mean", alpha=0.8)
    ax.plot(gens, [h[4] for h in result.history], label="population worst", alpha=0.5)
    if lb is not None:
        ax.axhline(lb, color="green", linestyle=":", label=f"lower bound {lb}")
    ax.set_xlabel("generation")
    ax.set_ylabel("makespan")
    ax.set_title("GA convergence - " + result.config.describe().replace("gen=1000000000 ", ""), fontsize=7, wrap=True)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_sweeps(out_dir: Path, lb: int) -> List[Path]:
    """One figure per sweep: mean best-so-far curve (left) and final makespans per seed (right)."""
    plt = get_pyplot()
    if plt is None:
        return []
    curves = read_csv(out_dir / "curves.csv")
    runs = read_csv(out_dir / "runs.csv")
    out: List[Path] = []
    sweeps: List[str] = []
    for r in runs:
        if r["sweep"] not in sweeps:
            sweeps.append(r["sweep"])
    for sweep in sweeps:
        sub_c = [c for c in curves if c["sweep"] == sweep]
        sub_r = [r for r in runs if r["sweep"] == sweep]
        values: List[str] = []
        for r in sub_r:
            if r["value"] not in values:
                values.append(r["value"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]})
        late_values: List[float] = []
        for value in values:
            by_x: Dict[float, List[int]] = {}
            for c in sub_c:
                if c["value"] == value:
                    by_x.setdefault(float(c["x"]), []).append(int(c["best"]))
            xs = sorted(by_x)
            n_seeds = max(len(v) for v in by_x.values()) if by_x else 1
            xs = [x for x in xs if len(by_x[x]) == n_seeds]      # only where every seed is still running
            ys = [mean(by_x[x]) for x in xs]
            ax1.plot(xs, ys, label=value)
            late_values += [y for x, y in zip(xs, ys) if x >= 0.1 * xs[-1]]
        ax1.axhline(lb, color="green", linestyle=":", label=f"lower bound {lb}")
        ax1.set_xlabel("time [s]" if sweep == "time-budget" else "fitness evaluations")
        ax1.set_ylabel("best makespan so far (mean over seeds)")
        ax1.set_title(f"{sweep}: convergence")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)
        ymax = max(late_values) if late_values else max(int(r["best"]) for r in sub_r)
        ax1.set_ylim(lb - 5, max(ymax + 10, lb + 40))
        data = [[int(r["best"]) for r in sub_r if r["value"] == v] for v in values]
        ax2.boxplot(data, labels=values)
        for i, d in enumerate(data, 1):
            ax2.scatter([i] * len(d), d, s=12, color="black", zorder=3)
        ax2.axhline(lb, color="green", linestyle=":")
        ax2.set_ylabel("final makespan")
        ax2.set_title(f"{sweep}: final result per seed")
        ax2.tick_params(axis="x", rotation=30)
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        path = out_dir / f"conv_{sweep.replace('/', '_')}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        out.append(path)
    return out
