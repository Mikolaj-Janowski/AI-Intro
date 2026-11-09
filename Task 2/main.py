"""Command-line entry point for laboratory 2.

    python main.py data                     show the instance read from the Excel file
    python main.py ga        [GA options]   one GA run on the job-shop instance (Gantt chart, convergence plot)
    python main.py ga-study  [--seeds 5] [--budget 20000] [--decoders gap,semi] [--workers N] [--quick]
                                            full parameter study of the GA (results/ga)
    python main.py pso       [PSO options]  one PSO run on the Beale function (swarm plots)
    python main.py pso-study [--seeds 30]   full parameter study of PSO (results/pso)
    python main.py report    --which ga|pso rebuild summary tables and plots from the CSV files
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_XLSX = HERE / "data" / "GA_task.xlsx"


# ------------------------------------------------------------------------------- GA
def cmd_data(args: argparse.Namespace) -> None:
    from lab2.jobshop.data import JobShopInstance
    inst = JobShopInstance.from_xlsx(args.xlsx, args.sheet)
    print(inst.summary())
    print()
    print(inst.format_tasks(None if args.all else 10))


def cmd_ga(args: argparse.Namespace) -> None:
    from lab2.jobshop.data import JobShopInstance
    from lab2.jobshop.experiments import baselines_table
    from lab2.jobshop.ga import GAConfig, run_ga
    from lab2.jobshop.plotting import plot_convergence, plot_gantt
    from lab2.jobshop.schedule import decode

    inst = JobShopInstance.from_xlsx(args.xlsx, args.sheet)
    print(inst.summary())
    print()
    print(baselines_table(inst))
    print()
    cfg = GAConfig(pop_size=args.pop, generations=args.generations, max_evaluations=args.evaluations,
                   time_limit=args.time_limit, selection=args.selection, tournament_k=args.k, crossover=args.crossover,
                   pc=args.pc, mutation=args.mutation, pm=args.pm, mutation_moves=args.moves, elite=args.elite,
                   replacement=args.replacement, decoder=args.decoder, init=args.init, seed=args.seed)
    print("GA: " + cfg.describe())
    res = run_ga(inst, cfg, log=print, log_every=args.log_every)
    sched = decode(inst, res.best_chromosome, cfg.decoder)
    sched.validate()
    print()
    print(f"best makespan {res.best_makespan} after {res.generations} generations / {res.evaluations} evaluations "
          f"in {res.time:.1f}s  (lower bound {inst.lower_bound()}, gap {res.best_makespan - inst.lower_bound()})")
    hit = res.evaluations_to_reach(inst.lower_bound())
    if hit is not None:
        print(f"lower bound reached after {hit} evaluations -> the schedule is optimal")
    print()
    print(sched.format())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"ga_{cfg.decoder}_seed{cfg.seed}"
    (out / f"{tag}_schedule.txt").write_text(cfg.describe() + "\n\n" + sched.format() + "\n\n" + sched.format_table()
                                             + "\n\nchromosome: " + " ".join(map(str, res.best_chromosome)), encoding="utf-8")
    print(f"schedule written to {out / (tag + '_schedule.txt')}")
    if not args.no_plots:
        p1 = plot_gantt(sched, out / f"{tag}_gantt.png", title=f"GA schedule - makespan {sched.makespan} (LB {inst.lower_bound()})")
        p2 = plot_convergence(res, out / f"{tag}_convergence.png", inst.lower_bound())
        print("plots:", p1, p2) if p1 else print("matplotlib not installed - no plots")


def cmd_ga_study(args: argparse.Namespace) -> None:
    from lab2.jobshop import experiments as ex
    seeds = list(range(args.seeds))
    budget, time_budget = args.budget, args.time_budget
    if args.quick:
        seeds, budget, time_budget = seeds[:2], min(budget, 4000), min(time_budget, 5.0)
    ex.run_experiments(args.xlsx, Path(args.out), seeds, [d.strip() for d in args.decoders.split(",")], budget=budget,
                       time_budget=time_budget, workers=args.workers,
                       sweeps=None if args.sweeps == "all" else [s.strip() for s in args.sweeps.split(",")],
                       with_time_sweep=not args.no_time_sweep)


# ------------------------------------------------------------------------------ PSO
def cmd_pso(args: argparse.Namespace) -> None:
    from lab2.pso.plotting import plot_swarm_run
    from lab2.pso.pso import PSOConfig, run_pso

    cfg = PSOConfig(swarm_size=args.swarm, iterations=args.iterations, w=args.w, w_end=args.w_end, c1=args.c1, c2=args.c2,
                    vmax_frac=None if args.vmax is None or args.vmax <= 0 else args.vmax, topology=args.topology,
                    ring_k=args.k, boundary=args.boundary, seed=args.seed, target=args.target, snapshot_every=1)
    print("PSO on f(x,y) = (1.5 - x + xy)^2 + (2.25 - x + xy^2)^2 + (2.625 - x + xy^3)^2,  x,y in <-4.5, 4.5>")
    print("global minimum f = 0 at (3, 0.5)")
    print("config: " + cfg.describe())
    res = run_pso(cfg, log=print, log_every=args.log_every)
    print()
    print(f"best f = {res.best_value:.6e} at ({res.best_position[0]:.8f}, {res.best_position[1]:.8f}); "
          f"distance to optimum {res.distance:.3e}; {res.evaluations} evaluations, {res.time * 1000:.1f} ms")
    if res.hit_iteration is not None:
        print(f"f <= {cfg.target:g} first reached at iteration {res.hit_iteration} ({res.hit_evaluations} evaluations)")
    else:
        print(f"f <= {cfg.target:g} NOT reached")
    if not args.no_plots:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        paths = plot_swarm_run(cfg, out, result=res, prefix=(args.tag or f"pso_seed{cfg.seed}") + "_")
        print("plots:", ", ".join(str(p) for p in paths) if paths else "matplotlib not installed")


def cmd_pso_study(args: argparse.Namespace) -> None:
    from lab2.pso import experiments as ex
    ex.run_experiments(Path(args.out), list(range(args.seeds)),
                       sweeps=None if args.sweeps == "all" else [s.strip() for s in args.sweeps.split(",")])


def cmd_report(args: argparse.Namespace) -> None:
    if args.which == "ga":
        from lab2.jobshop import experiments as ex
        ex.report(args.xlsx, Path(args.out or "results/ga"), plots=not args.no_plots)
    else:
        from lab2.pso import experiments as ex
        ex.report(Path(args.out or "results/pso"), plots=not args.no_plots)


# ----------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_xlsx(sp):
        sp.add_argument("--xlsx", default=str(DEFAULT_XLSX), help="Excel file with the tasks")
        sp.add_argument("--sheet", default=None, help="worksheet name (default: first non-empty)")

    s = sub.add_parser("data", help="print the instance")
    add_xlsx(s)
    s.add_argument("--all", action="store_true", help="print every task")
    s.set_defaults(func=cmd_data)

    s = sub.add_parser("ga", help="single GA run")
    add_xlsx(s)
    s.add_argument("--pop", type=int, default=100)
    s.add_argument("--generations", type=int, default=300)
    s.add_argument("--evaluations", type=int, default=None, help="stop after this many fitness evaluations")
    s.add_argument("--time-limit", type=float, default=None, help="seconds")
    s.add_argument("--selection", default="tournament", choices=["tournament", "roulette", "rank"])
    s.add_argument("--k", type=int, default=3, help="tournament size")
    s.add_argument("--crossover", default="pox", choices=["pox", "ppx", "ox"])
    s.add_argument("--pc", type=float, default=0.8)
    s.add_argument("--mutation", default="swap", choices=["swap", "insert", "invert"])
    s.add_argument("--pm", type=float, default=0.2)
    s.add_argument("--moves", type=int, default=1, help="elementary moves per mutation")
    s.add_argument("--elite", type=int, default=2)
    s.add_argument("--replacement", default="generational", choices=["generational", "plus"])
    s.add_argument("--decoder", default="gap", choices=["gap", "semi"])
    s.add_argument("--init", default="random", choices=["random", "seeded"])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--log-every", type=int, default=10)
    s.add_argument("--out", default="results/ga")
    s.add_argument("--tag", default=None, help="file name prefix for the outputs")
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(func=cmd_ga)

    s = sub.add_parser("ga-study", help="GA parameter study")
    add_xlsx(s)
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--budget", type=int, default=20000, help="fitness evaluations per run")
    s.add_argument("--time-budget", type=float, default=20.0, help="seconds per run in the decoder time sweep")
    s.add_argument("--decoders", default="gap,semi")
    s.add_argument("--sweeps", default="all", help="comma list of sweep names or 'all'")
    s.add_argument("--no-time-sweep", action="store_true")
    s.add_argument("--workers", type=int, default=None, help="parallel processes (default: all CPUs)")
    s.add_argument("--quick", action="store_true", help="2 seeds, 4000 evaluations - smoke test")
    s.add_argument("--out", default="results/ga")
    s.set_defaults(func=cmd_ga_study)

    s = sub.add_parser("pso", help="single PSO run")
    s.add_argument("--swarm", type=int, default=30)
    s.add_argument("--iterations", type=int, default=200)
    s.add_argument("--w", type=float, default=0.7298, help="inertia weight")
    s.add_argument("--w-end", type=float, default=None, help="if given: inertia decreases linearly from --w to this value")
    s.add_argument("--c1", type=float, default=1.49618)
    s.add_argument("--c2", type=float, default=1.49618)
    s.add_argument("--vmax", type=float, default=0.5, help="velocity clamp as fraction of the domain width (0 = none)")
    s.add_argument("--topology", default="gbest", choices=["gbest", "ring"])
    s.add_argument("--k", type=int, default=1, help="ring neighbourhood radius")
    s.add_argument("--boundary", default="clamp", choices=["clamp", "reflect", "random", "none"])
    s.add_argument("--target", type=float, default=1e-6)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--log-every", type=int, default=10)
    s.add_argument("--out", default="results/pso")
    s.add_argument("--tag", default=None)
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(func=cmd_pso)

    s = sub.add_parser("pso-study", help="PSO parameter study")
    s.add_argument("--seeds", type=int, default=30)
    s.add_argument("--sweeps", default="all")
    s.add_argument("--out", default="results/pso")
    s.set_defaults(func=cmd_pso_study)

    s = sub.add_parser("report", help="rebuild tables/plots from CSV")
    s.add_argument("--which", required=True, choices=["ga", "pso"])
    add_xlsx(s)
    s.add_argument("--out", default=None)
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(func=cmd_report)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
