# Laboratory 2 - Genetic Algorithm (job-shop scheduling) and Particle Swarm Optimisation (Beale function)

Pure-Python (3.8+) implementation of both exercises of `IAI_2.docx`:

1. **GA** - schedule the 50 tasks of `GA_task.xlsx` (11 operations each, 10 resources, fixed order
   of operations inside a task) so that the time to finish everything (the *makespan*) is minimal.
2. **PSO** - find the minimum of the Beale function
   `f(x,y) = (1.5 - x + xy)^2 + (2.25 - x + xy^2)^2 + (2.625 - x + xy^3)^2` on `<-4.5, 4.5>^2`.

Both algorithms, the operators, the `.xlsx` reader and the parameter studies are written from
scratch on the standard library (`random`, `math`, `zipfile`/`xml`, `csv`, `multiprocessing`).
`matplotlib` is optional and only used for the figures.

```
main.py                         command-line interface (data / ga / ga-study / pso / pso-study / report)
commands.txt                    every option of every subcommand
data/GA_task.xlsx               the instance from the assignment
lab2/common.py                  statistics, CSV, optional matplotlib
lab2/jobshop/data.py            exercise 1 - xlsx reader, instance, lower bound
lab2/jobshop/schedule.py        chromosome -> schedule decoders (semi-active / active), validation, text Gantt
lab2/jobshop/heuristics.py      dispatching-rule baselines (FIFO, SPT, LPT, MWR, LWR, random)
lab2/jobshop/ga.py              the genetic algorithm: selection, crossover, mutation, replacement
lab2/jobshop/experiments.py     parameter study (parallel worker processes, resumable), tables
lab2/jobshop/plotting.py        Gantt chart, convergence and sweep figures
lab2/pso/function.py            exercise 2 - Beale function
lab2/pso/pso.py                 particle swarm optimisation (inertia, clamping, topologies, boundary handling)
lab2/pso/experiments.py         parameter study, tables
lab2/pso/plotting.py            landscape, swarm snapshots, trajectories, sweep figures
results/ga, results/pso         output of the full studies (CSV, tables, figures, logs;
                                results/ga/runs/ = per-run cache used to resume an interrupted study)
```

## Quick start

```powershell
pip install -r requirements.txt      # only matplotlib, for the figures
python main.py data                  # the instance read from the Excel file
python main.py ga                    # one GA run (~1 min): progress, text + PNG Gantt chart, convergence plot
python main.py pso                   # one PSO run (<1 s): progress, swarm snapshots, trajectories
python main.py ga-study              # full GA parameter study (~25 min on 4 cores; --quick for a smoke test)
python main.py pso-study             # full PSO parameter study (~1 min)
python main.py report --which ga     # rebuild tables/figures from the CSV files
```

All options are listed in `commands.txt`.

---

# Exercise 1 - job-shop scheduling with a GA

## 1.1 The instance (`lab2/jobshop/data.py`)

`GA_task.xlsx` is read directly (an `.xlsx` is a zip of XML files, so no library is needed). Every
pair of columns `R`,`T` is one task, the rows below the header are its operations in the order in
which they have to be executed: resource `R` for `T` time units. `python main.py data` prints:

```
Instance 'GA_task': 50 tasks, 10 resources, 550 operations, total work 15623
operations per task: 11..11, operation time: 10..50
resource load  : R1=1698  R2=1544  R3=1758  R4=1503  R5=1427  R6=1375  R7=2073  R8=1451  R9=1205  R10=1589
task length    : min 255, mean 312.5, max 402
lower bound    : 2073  (max resource load 2073, max task length 402)
```

This is a classic job-shop problem (a task may use the same resource several times, which changes
nothing for the algorithm). **Lower bound:** no resource can finish before its total load, and no
task before its own length; additionally resource `m` cannot start before the shortest "head" of
work that precedes any of its operations and must be followed by the shortest "tail"
(`min head + load + min tail`). For this instance the bottleneck resource R7 (load 2073, it both
starts and ends some task) gives **LB = 2073**. Any schedule with makespan 2073 is therefore
provably optimal - which gives the parameter study a hard reference point.

## 1.2 Representation and decoding (`lab2/jobshop/schedule.py`)

* **Chromosome** = *operation-based permutation with repetition* (Bierwirth): a list of 550 task
  numbers in which task `j` occurs exactly 11 times; the `k`-th occurrence stands for the `k`-th
  operation of `j`. The order of operations inside a task can never be violated, every such list is
  a feasible schedule, and the operators only have to preserve the multiset of genes - no repair.
* **Decoder** - the chromosome is scanned left to right and each operation is placed on its resource:
  * `semi` (semi-active): at `max(task ready, resource free)`, i.e. appended to the resource queue;
  * `gap` (active, gap filling): in the earliest idle interval of the resource that starts after
    the task is ready and is long enough; only if none fits is it appended. The result is never
    worse than `semi` for the same chromosome, but decoding costs ~2 ms instead of ~0.13 ms.
* **Fitness** = makespan of the decoded schedule (minimised). Every schedule returned is
  re-validated (`Schedule.validate`: precedence, no overlap on a resource, durations unchanged).

Random chromosomes decode to a makespan of ~2900 with `semi` and ~2215 with `gap`; the decoder
alone already does most of the work on this instance (the bottleneck resource dominates).

## 1.3 The genetic algorithm (`lab2/jobshop/ga.py`)

| component | options |
|---|---|
| selection | `tournament` (size k), `roulette` (fitness-proportional on 1/makespan), `rank` (linear ranking, pressure 2) |
| crossover | `pox` (precedence/job-based order crossover: a random subset of tasks keeps its positions from parent 1, the remaining genes come in parent-2 order), `ppx` (precedence preservative: a random 0/1 mask decides from which parent the next unused gene is taken), `ox` (order crossover adapted to repeated genes: a random slice of parent 1 is kept, the rest filled circularly in parent-2 order) |
| mutation | `swap` (two positions), `insert` (move one gene), `invert` (reverse a slice); `pm` per child, `mutation_moves` moves per mutation |
| replacement | `generational` with `elite` copied survivors, or `plus` = (mu + lambda), the best `pop_size` of parents + children |
| initialisation | `random`, or `seeded` (the FIFO/SPT/LPT/MWR/LWR dispatching schedules + random dispatching schedules make up to 10 individuals, the rest random) |
| termination | generation limit, evaluation budget or time limit |

Baseline: population 100, tournament 3, POX with `pc = 0.8`, swap with `pm = 0.2`, 2 elites,
generational replacement, `gap` decoder, random initialisation.

Constructive baselines for comparison (`lab2/jobshop/heuristics.py`, non-delay dispatching):
FIFO 2195, SPT 2198, LPT 2371, MWR 2137, LWR 2325, random dispatching ~2187 (mean of 10).

## 1.4 Parameter study (`python main.py ga-study`)

One factor is varied at a time around the baseline, **5 seeds** per setting, each run gets a
**budget of 20 000 fitness evaluations** (so settings with different population sizes are compared
fairly). The whole set of sweeps is run with the `gap` decoder and again with the `semi` decoder,
plus one sweep comparing the decoders at an equal **wall-clock budget of 20 s**. Full tables in
`results/ga/summary.txt`, raw data in `results/ga/runs.csv` and `curves.csv`, one figure per sweep
`results/ga/conv_<decoder>_<sweep>.png` (mean best-so-far curve + final makespans per seed),
best schedule in `results/ga/gantt_best.png` / `best_schedule.txt`.

### Results with the `gap` decoder (budget 20 000 evaluations, 5 seeds)

| sweep | setting | mean makespan | runs at LB 2073 | evaluations to LB (mean of successful runs) |
|---|---|---|---|---|
| **baseline** | pop 100, tournament 3, POX 0.8, swap 0.2, elite 2 | **2073.0** | **5/5** | 3 158 |
| pop_size | 20 / 50 / 100 / 200 / 400 | 2083.0 / 2076.8 / 2073.0 / 2073.0 / 2073.0 | 0 / 2 / 5 / 5 / 5 | - / 5 714 / 3 158 / 3 645 / 6 131 |
| pm | 0 / 0.05 / 0.2 / 0.5 / 1.0 | 2073.0 / 2073.8 / 2073.0 / 2073.0 / 2073.0 | 5 / 4 / 5 / 5 / 5 | 1 707 / 1 938 / 3 158 / 1 884 / 4 255 |
| pc | 0 / 0.5 / 0.8 / 1.0 | 2095.6 / 2076.4 / 2073.0 / 2073.0 | 0 / 3 / 5 / 5 | - / 10 031 / 3 158 / 1 903 |
| selection | tournament 2 / 3 / 5 / 10, roulette, rank | 2073.0 / 2073.0 / 2076.4 / 2077.2 / 2083.4 / 2073.0 | 5 / 5 / 3 / 2 / 0 / 5 | 2 805 / 3 158 / 1 995 / 2 697 / - / 2 707 |
| crossover | pox / ppx / ox | 2073.0 / 2084.4 / 2074.8 | 5 / 0 / 2 | 3 158 / - / 7 695 |
| mutation | swap / insert / invert | 2073.0 / 2073.0 / 2073.0 | 5 / 5 / 5 | 3 158 / 2 256 / 4 157 |
| mutation moves | 1 / 3 / 10 | 2073.0 / 2073.0 / 2073.0 | 5 / 5 / 5 | 3 158 / 5 235 / 1 982 |
| elitism | 0 / 1 / 2 / 10 / 50 / (mu+lambda) | 2073.0 / 2073.0 / 2073.0 / 2073.4 / 2076.6 / 2074.6 | 5 / 5 / 5 / 4 / 3 / 4 | 1 820 / 2 159 / 3 158 / 1 698 / 1 717 / 7 075 |
| init | random / seeded | 2073.0 / 2073.0 | 5 / 5 | 3 158 / 2 805 |

### Results with the `semi` decoder (same budget and seeds)

| sweep | setting | mean makespan (std) | best | runs at LB |
|---|---|---|---|---|
| **baseline** | as above, `semi` | **2099.2 (7.5)** | 2089 | 0/5 |
| pop_size | 20 / 50 / 100 / 200 / 400 | 2133 / 2128 / 2099 / 2089 / 2117 | 2089 / 2116 / 2089 / 2073 / 2073 | 0 / 0 / 0 / 2 / 1 |
| pm | 0 / 0.05 / 0.2 / 0.5 / 1.0 | 2151 / 2122 / 2099 / 2104 / 2098 | 2112 / 2082 / 2089 / 2073 / 2086 | 0 / 0 / 0 / 1 / 0 |
| pc | 0 / 0.5 / 0.8 / 1.0 | 2167 / 2114 / 2099 / 2087 | 2116 / 2091 / 2089 / 2073 | 0 / 0 / 0 / 2 |
| selection | tournament 2 / 3 / 5 / 10, roulette, rank | 2099 / 2099 / 2118 / 2128 / 2214 / 2103 | 2073 / 2089 / 2087 / 2110 / 2191 / 2073 | 1 / 0 / 0 / 0 / 0 / 1 |
| crossover | pox / ppx / ox | 2099 / 2108 / 2139 | 2089 / 2094 / 2110 | 0 / 0 / 0 |
| mutation | swap / insert / invert | 2099 / 2105 / 2160 | 2089 / 2086 / 2120 | 0 / 0 / 0 |
| mutation moves | 1 / 3 / 10 | 2099 / 2109 / 2119 | 2089 / 2099 / 2105 | 0 / 0 / 0 |
| elitism | 0 / 1 / 2 / 10 / 50 / (mu+lambda) | 2086 / 2102 / 2099 / 2128 / 2120 / 2116 | 2073 / 2073 / 2089 / 2108 / 2109 / 2099 | 2 / 1 / 0 / 0 / 0 / 0 |
| init | random / seeded | 2099 / 2097 | 2089 / 2089 | 0 / 0 |
| **time budget 20 s** | `gap` (~12 000 evaluations in 20 s) vs `semi` (~110 000) | **2073.0** vs 2088.4 | 2073 vs 2073 | 5/5 vs 1/5 |

### Analysis

* **The GA solves the instance to proven optimality.** With the baseline configuration every one
  of the 5 seeds reaches the lower bound 2073 after ~3 000 evaluations (30 generations, ~6 s);
  resource R7 then works without a single idle unit from time 0 to 2073
  (`results/ga/gantt_best.png`). The best dispatching rule (MWR) gives 2137, random
  dispatching ~2187, so the GA removes the last 3 % that the greedy heuristics leave - and that is
  exactly the hard part, because it requires coordinating the other nine resources so that the
  bottleneck never waits.
* **The decoder is the single most important design decision** - more than any GA parameter.
  The same chromosomes decode to ~2900 with `semi` and ~2215 with `gap` when random, and the GA
  ends at 2099 +- 7 vs 2073 +- 0 with the same 20 000 evaluations. Gap filling costs ~10-15x more
  time per evaluation, yet at an *equal time budget* of 20 s it still wins clearly (2073 in every
  run within 5-12 s vs 2088 +- 11 for `semi` with 9x more evaluations, `conv_time-budget.png`). The
  active-schedule decoder shrinks the search space to schedules in which no operation can be
  started earlier without delaying another, which is where the optimum lives.
* **Population size** at a fixed evaluation budget: too small (20) and the population loses
  diversity after a few hundred generations and stalls at 2074-2091; 100-400 all reach the
  optimum, but larger populations need more evaluations to get there (3 158 -> 6 131) because
  fewer generations fit into the budget. With `semi` the sweet spot moves to 200 (more diversity
  needed for a harder landscape) and 400 is already too few generations (50).
* **Crossover does the work, mutation is secondary (with `gap`).** `pc = 0` never reaches the
  optimum (2095.6), `pc = 1.0` is the fastest of the sweep (1 903 evaluations). Conversely `pm = 0`
  still solves every run - with 100 parents POX alone recombines enough material; mutation mostly
  slows convergence down (`pm = 1.0`: 4 255 evaluations) but keeps the population more diverse
  (population mean 2077.8 vs 2073.5). With the harder `semi` landscape the picture changes:
  `pm = 0` is the worst setting of the sweep (2151) because premature convergence is the main
  failure mode, and `pm` 0.2-1.0 are all similar.
* **POX is clearly the best crossover** for this representation: it keeps whole tasks (all
  11 genes of a task) at their absolute positions, so it preserves the *relative order between
  tasks on the resources*, which is what determines the makespan. PPX mixes the two parents gene by
  gene and destroys this structure (0/5 at the optimum, 2084.4); OX keeps a contiguous slice
  but shifts everything else (2074.8, 2/5).
* **Mutation type**: `swap` and `insert` are equivalent small moves; `invert` reverses a slice of
  up to 550 genes - far too destructive, with `semi` it is the worst setting (2160). More moves
  per mutation (3, 10) also hurt with `semi` (2109, 2119), with `gap` the decoder repairs most of
  the damage.
* **Selection pressure**: binary/ternary tournament and linear ranking are equally good (5/5).
  Larger tournaments (5, 10) converge faster at first (the fastest `evals->LB+10`) but lose
  diversity and get stuck at 2089 in 2-3 of 5 runs. Fitness-proportional roulette on `1/makespan`
  is by far the worst (0/5, 2083.4; with `semi` 2214 - worse than the FIFO rule): all makespans lie
  within a few percent of each other, so the selection probabilities are practically uniform and
  the GA degenerates into a random walk (population mean stays at 2136 / 2488).
* **Elitism / replacement**: 0-2 elites are best; keeping 10 or 50 of 100 individuals, or the
  fully elitist (mu+lambda) scheme, lets copies of the best take over and the search stalls
  (`elite 50`: 2076.6, 3/5; (mu+lambda): 7 075 evaluations when it succeeds). Note that with
  `elite = 0` the best-so-far is still tracked, it just may be lost from the population - which,
  judging by the results, is not a problem at all with this selection pressure.
* **Seeding** the first population with the dispatching schedules helps a little (2 805 vs
  3 158 evaluations to the optimum; with `semi` 2097 vs 2099) - the heuristic individuals are
  quickly recombined away, and a random population is good enough.

![selection](results/ga/conv_gap_selection.png)

![crossover](results/ga/conv_gap_crossover.png)

![pop size semi](results/ga/conv_semi_pop_size.png)

![decoders at equal time](results/ga/conv_time-budget.png)

![best schedule](results/ga/gantt_best.png)

`python main.py ga` (defaults, seed 0, 300 generations, 47 s) reproduces a single baseline run:
the lower bound is reached after 7 058 evaluations (generation 71); the population mean stays a
few units above it because mutation keeps producing slightly worse children.

![single run](results/ga/ga_gap_seed0_convergence.png)

---

# Exercise 2 - PSO on the Beale function

## 2.1 The function (`lab2/pso/function.py`)

`f(x,y) = (1.5 - x + xy)^2 + (2.25 - x + xy^2)^2 + (2.625 - x + xy^3)^2`, `x, y in <-4.5, 4.5>`,
global minimum `f = 0` at `(3, 0.5)`. It is a sum of squares, so `f >= 0`. The landscape
(`results/pso/landscape.png`, log scale) is awkward for a swarm:

* a long, slightly curved, almost flat valley through the optimum towards the right edge;
* a second valley on the left (`x < 0`, `y ~ 1.2`) that ends on the domain boundary in a
  **constrained local minimum `f(-4.5, 1.186) = 0.762`** - a swarm that slides into it never gets out;
* a plateau `f = 14.2` for every `y` at `x = 0` and walls up to `f ~ 1.8e5` in the corners.

![landscape](results/pso/landscape.png)

## 2.2 The algorithm (`lab2/pso/pso.py`)

Inertia-weight PSO: for each particle and dimension
`v = w v + c1 r1 (pbest - x) + c2 r2 (nbest - x)`, `x = x + v`, where `pbest` is the particle's
own best and `nbest` the best of its neighbourhood. Options: constant or linearly decreasing
inertia `w`, acceleration coefficients `c1`/`c2`, velocity clamping `|v| <= vmax_frac * width`,
`gbest` (star) or `ring` topology with radius `k`, and four ways of handling a particle that leaves
the box: `clamp` (set to the bound, zero that velocity component), `reflect` (bounce),
`random` (re-sample the coordinate), `none` (let it fly, but never evaluate / memorise an
infeasible point). The run records the swarm best after every iteration, the swarm *diversity*
(mean distance to the swarm centre) and, optionally, every position for the plots.

Baseline: 30 particles, 200 iterations (6 030 evaluations), `w = 0.7298`, `c1 = c2 = 1.49618`
(Clerc's constriction values), `vmax = 0.5 * width`, `gbest`, `clamp`.

`python main.py pso` (seed 0): `f = 6.9e-18` at `(3.00000, 0.50000)`; `f <= 1e-6` is reached at
iteration 49 (1 500 evaluations). The swarm collapses onto the valley within ~10 iterations and
then creeps along it towards the optimum:

![swarm](results/pso/swarm.png)

![trajectories](results/pso/trajectories.png)

## 2.3 Parameter study (`python main.py pso-study`)

One factor at a time around the baseline, **30 seeds** per setting; "success" = final swarm best
`f <= 1e-6`; "it->tol" = mean iteration at which the swarm best first fell below `tol`
(successful runs only). Full tables in `results/pso/summary.txt`, figures `results/pso/conv_<sweep>.png`
(median convergence curve, final `f` per seed, success rate).

| sweep | setting | success | median f | worst f | it->1e-6 |
|---|---|---|---|---|---|
| baseline | 30 particles, w 0.7298, c 1.496, vmax 0.5, gbest, clamp | 30/30 | 6.5e-19 | 5.6e-16 | 51 |
| swarm size | 5 / 10 / 20 / 30 / 50 / 100 | 21 / 28 / 29 / 30 / 29 / 30 | 6e-13 / 2e-15 / 2e-17 / 7e-19 / 2e-19 / 2e-20 | 0.762 (all failures) | 86 / 67 / 54 / 51 / 50 / 41 |
| inertia w | 0 / 0.4 / 0.6 / 0.7298 / 0.9 / 1.0 / 0.9->0.4 | 29 / 29 / 29 / 30 / 9 / 0 / 30 | 6e-32 / 0 / 1e-29 / 7e-19 / 2e-6 / 9e-4 / 2e-25 | 0.762 / 0.762 / 0.762 / 6e-16 / 1e-4 / 2e-2 / 2e-23 | 18 / 20 / 33 / 51 / 148 / - / 77 |
| c1, c2 | 0,2 / 0.5,2.5 / 1,1 / 1.5,1.5 / 2,2 / 2.5,2.5 / 2.5,0.5 / 2,0 | 26 / 28 / 30 / 30 / 30 / 1 / 30 / 1 | 3e-17 / 2e-14 / 6e-24 / 7e-19 / 6e-11 / 3e-5 / 2e-14 / 1e-2 | 0.762 / 0.762 / 5e-22 / 6e-16 / 6e-8 / 1e-3 / 9e-13 / 0.6 | 55 / 67 / 40 / 51 / 92 / 177 / 58 / 69 |
| vmax (x width) | none / 0.05 / 0.1 / 0.25 / 0.5 / 1.0 | 30 / 29 / 29 / 29 / 30 / 30 | 2e-18 / 3e-19 / 3e-19 / 1e-18 / 7e-19 / 2e-18 | 5e-14 / 0.762 / 0.762 / 0.762 / 6e-16 / 2e-15 | 53 / 42 / 44 / 49 / 51 / 53 |
| topology | gbest / ring k=1 / ring k=2 / ring k=5 | 30 / 30 / 30 / 30 | 7e-19 / 2e-15 / 5e-16 / 3e-17 | 6e-16 / 2e-13 / 1e-13 / 1e-15 | 51 / 67 / 62 / 56 |
| boundary | clamp / reflect / random / none | 30 / 29 / 30 / 30 | 7e-19 / 3e-18 / 2e-18 / 2e-18 | 6e-16 / 0.762 / 2e-16 / 8e-15 | 51 / 51 / 49 / 55 |
| iterations | 25 / 50 / 100 / 200 / 500 / 1000 | 0 / 18 / 30 / 30 / 30 / 30 | 2e-4 / 9e-7 / 1e-10 / 7e-19 / 0 / 0 | 0.79 / 1e-3 / 1e-7 / 6e-16 / 0 / 0 | - / 46 / 51 / 51 / 51 / 51 |
| random search | 6 030 uniform samples | 0/30 | 6.6e-3 | 4.8e-2 | - |

Observations:

* **The baseline is reliable**: 30/30 runs reach `1e-6` after ~50 iterations (1 500 evaluations)
  and `1e-10` after ~100, ending around `1e-18`. Uniform random search with the same 6 030
  evaluations never gets below `1e-3` - the swarm's exploitation of the valley is what matters.
* **Every failure is the same failure**: of the 1 260 runs, every one that did not converge to
  `(3, 0.5)` either ended at the constrained local minimum `(-4.5, 1.19)` with `f = 0.762`, or (for
  the "too explorative" settings) was still somewhere in the valley near the optimum (see the list at
  the end of `summary.txt`). The left valley is a trap: once the whole swarm is in it, the `gbest`
  attractor is on the boundary and clamping keeps it there (`results/pso/stuck_swarm5_seed4_swarm.png`).
* **Swarm size** mostly buys reliability, not precision: 5 particles fail 9/30 times, 10 particles
  2/30, from 30 particles on the trap is practically avoided. Per *evaluation* small swarms are not
  worse (5 particles reach `1e-6` after 86 iterations = 430 evaluations), they are just riskier.
* **Inertia** is the most sensitive parameter. Small `w` (0 - 0.6) converges 2-3x faster and far
  deeper (`1e-29`) but the swarm collapses early, so 1/30 runs is trapped in the left valley.
  `w = 0.9` is too explorative for 200 iterations (9/30 successes, `f ~ 1e-6`), `w = 1.0`
  never converges (velocities do not decay; `f ~ 1e-3`). `w = 0.7298` (Clerc) and the linear
  schedule `0.9 -> 0.4` are the only settings with 30/30 - the schedule explores first and
  exploits later, and ends deeper (`1e-25`) than the constant 0.7298 (`1e-19`).
* **Acceleration**: the sum `c1 + c2` sets the step size, the ratio sets the search character.
  `c1 = c2 = 1.0` is the best setting of the whole study (30/30, `6e-24`, 40 iterations to `1e-6`);
  `c1 = c2 = 2.0` is still fine but slower; `c1 = c2 = 2.5` makes the swarm oscillate - 1/30
  success. This matches the second-order stability condition
  `c1 + c2 < 24(1 - w^2)/(7 - 5w)` (Poli 2009), which for `w = 0.7298` gives `c1 + c2 < 3.35`:
  satisfied by 1.0 and 1.49618, violated by 2.0 (sum 4 - converges only thanks to the velocity
  clamp) and badly by 2.5 (sum 5).
  Social only (`c1 = 0`) is faster per step but collapses on the first good point, so 4/30 are
  trapped; cognitive only (`c2 = 0`) has no swarm cooperation - 30 independent random walks,
  1/30 success. The default 1.49618 and the cognitive-heavy 2.5/0.5 are both robust.
* **Velocity clamping** hardly matters on this 2-D problem: with the baseline `w` the velocities
  decay on their own, so `vmax = none`, 0.5 and 1.0 give the same result; very tight clamps
  (0.05 - 0.25 of the width) speed up the first iterations slightly but cost one trapped run each,
  because a slow swarm cannot jump out of the left valley.
* **Topology**: the ring (`lbest`) topologies are all 30/30 but slower (67 vs 51 iterations to
  `1e-6`) and shallower (`1e-15` vs `1e-19`) - information spreads along the ring instead of
  instantly. With only 200 iterations the slower, more exploratory ring does not pay off; it would
  on a multimodal function where `gbest` gets trapped more often.
* **Boundary handling** is a second-order effect: `clamp`, `random` and `none` all 30/30;
  `reflect` lost one run to the left-valley trap (the bounce keeps particles moving along the
  boundary valley). `none` wastes ~1 % of the evaluations on infeasible positions.
* **Iterations**: the swarm best decreases roughly exponentially with the iteration count
  (`2e-4` at 25, `1e-6` at 50, `1e-10` at 100, `1e-18` at 200, exactly 0 at 500); after the
  valley is found every ~50 iterations buy about 8 orders of magnitude.

![inertia](results/pso/conv_inertia.png)

![acceleration](results/pso/conv_acceleration.png)

![swarm size](results/pso/conv_swarm_size.png)
