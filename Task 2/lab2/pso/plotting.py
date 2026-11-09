"""Figures for exercise 2 (optional - require matplotlib)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

from ..common import get_pyplot, mean, median, read_csv
from .function import LOWER, OPTIMUM, UPPER, beale
from .pso import PSOConfig, PSOResult, run_pso


def _grid(n: int = 300):
    xs = [LOWER + (UPPER - LOWER) * i / (n - 1) for i in range(n)]
    zs = [[math.log10(beale((x, y)) + 1e-12) for x in xs] for y in xs]
    return xs, xs, zs


def _draw_landscape(ax, plt, levels: int = 40):
    xs, ys, zs = _grid()
    cs = ax.contourf(xs, ys, zs, levels=levels, cmap="viridis")
    ax.contour(xs, ys, zs, levels=12, colors="white", linewidths=0.3, alpha=0.5)
    ax.plot(*OPTIMUM, marker="*", color="red", markersize=14, markeredgecolor="white", linestyle="none", label="optimum (3, 0.5)")
    ax.set_xlim(LOWER, UPPER)
    ax.set_ylim(LOWER, UPPER)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return cs


def plot_landscape(path: Path) -> Optional[Path]:
    plt = get_pyplot()
    if plt is None:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    cs = _draw_landscape(ax, plt)
    fig.colorbar(cs, ax=ax, label="log10 f(x, y)")
    ax.set_title("Beale function (log scale)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_swarm_run(cfg: PSOConfig, out_dir: Path, snapshots=(0, 2, 5, 10, 20, 50), result: Optional[PSOResult] = None,
                   prefix: str = "") -> List[Path]:
    """Positions of the swarm at a few iterations plus the trajectory of every particle."""
    plt = get_pyplot()
    if plt is None:
        return []
    cfg = cfg.with_(snapshot_every=1)
    res = result if result is not None and result.snapshots else run_pso(cfg)
    out: List[Path] = []
    snaps = {it: pos for it, pos in res.snapshots}
    wanted = [s for s in snapshots if s in snaps]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, it in zip(axes.ravel(), wanted):
        _draw_landscape(ax, plt, levels=30)
        pts = snaps[it]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], color="orange", edgecolor="black", s=28, zorder=3)
        ax.set_title(f"iteration {it}   best f = {res.history[it]:.2e}")
    fig.suptitle("Swarm positions - " + cfg.describe(), fontsize=9)
    fig.tight_layout()
    p = out_dir / f"{prefix}swarm.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    out.append(p)

    fig, ax = plt.subplots(figsize=(8, 7))
    _draw_landscape(ax, plt)
    its = sorted(snaps)
    for i in range(cfg.swarm_size):
        ax.plot([snaps[it][i][0] for it in its], [snaps[it][i][1] for it in its], linewidth=0.6, alpha=0.7)
    ax.scatter([snaps[its[0]][i][0] for i in range(cfg.swarm_size)], [snaps[its[0]][i][1] for i in range(cfg.swarm_size)],
               color="white", edgecolor="black", s=20, zorder=3, label="start")
    ax.scatter([snaps[its[-1]][i][0] for i in range(cfg.swarm_size)], [snaps[its[-1]][i][1] for i in range(cfg.swarm_size)],
               color="orange", edgecolor="black", s=20, zorder=3, label=f"iteration {its[-1]}")
    ax.set_title(f"Particle trajectories, final best f = {res.best_value:.2e} at ({res.best_position[0]:.4f}, {res.best_position[1]:.4f})",
                 fontsize=9)
    ax.legend(loc="upper left")
    fig.tight_layout()
    p = out_dir / f"{prefix}trajectories.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(p)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.semilogy(range(len(res.history)), [max(f, 1e-30) for f in res.history], label="swarm best f")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("best f (log)")
    ax2 = ax1.twinx()
    ax2.semilogy(range(len(res.diversity)), [max(d, 1e-30) for d in res.diversity], color="gray", alpha=0.7, label="swarm diversity")
    ax2.set_ylabel("mean distance to swarm centre (log)")
    ax1.axhline(cfg.target, color="red", linestyle=":", linewidth=1)
    ax1.set_title("Convergence of one run - " + cfg.describe(), fontsize=8)
    ax1.grid(alpha=0.3)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right")
    fig.tight_layout()
    p = out_dir / f"{prefix}convergence.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(p)
    return out


def plot_sweeps(out_dir: Path) -> List[Path]:
    """Per sweep: median best-f curve per setting (left), final f per seed (middle), success rate (right)."""
    plt = get_pyplot()
    if plt is None:
        return []
    curves = read_csv(out_dir / "curves.csv")
    runs = read_csv(out_dir / "runs.csv")
    out: List[Path] = []
    sweeps: List[str] = []
    for r in runs:
        if r["sweep"] not in sweeps and r["sweep"] != "random-search":
            sweeps.append(r["sweep"])
    for sweep in sweeps:
        sub_c = [c for c in curves if c["sweep"] == sweep]
        sub_r = [r for r in runs if r["sweep"] == sweep]
        values: List[str] = []
        for r in sub_r:
            if r["value"] not in values:
                values.append(r["value"])
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={"width_ratios": [2, 1.3, 1]})
        for value in values:
            by_it: Dict[int, List[float]] = {}
            for c in sub_c:
                if c["value"] == value:
                    by_it.setdefault(int(c["iteration"]), []).append(float(c["best_f"]))
            its = sorted(by_it)
            ax1.semilogy(its, [max(median(by_it[i]), 1e-30) for i in its], label=value)
        ax1.set_xlabel("iteration")
        ax1.set_ylabel("swarm best f (median over seeds, log)")
        ax1.set_title(f"{sweep}: convergence")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)
        data = [[max(float(r["best_f"]), 1e-30) for r in sub_r if r["value"] == v] for v in values]
        ax2.boxplot(data, labels=values)
        for i, d in enumerate(data, 1):
            ax2.scatter([i] * len(d), d, s=10, color="black", alpha=0.6, zorder=3)
        ax2.set_yscale("log")
        ax2.set_ylabel("final best f (log)")
        ax2.set_title(f"{sweep}: final f per seed")
        ax2.tick_params(axis="x", rotation=30)
        ax2.grid(alpha=0.3)
        rates = [100 * mean([int(r["success"]) for r in sub_r if r["value"] == v]) for v in values]
        ax3.bar(range(len(values)), rates, color="tab:blue")
        ax3.set_xticks(range(len(values)))
        ax3.set_xticklabels(values, rotation=30, fontsize=8)
        ax3.set_ylim(0, 105)
        ax3.set_ylabel("runs with f <= 1e-6 [%]")
        ax3.set_title(f"{sweep}: success rate")
        ax3.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        p = out_dir / f"conv_{sweep}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        out.append(p)
    return out
