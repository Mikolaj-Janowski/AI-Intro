# Laboratory 2 — Full Code Documentation

This document explains **everything** in `Task 2`: what the assignment asked for, what a genetic algorithm is, what particle swarm optimisation is, what every file is for, and **how each function’s code actually works**, with the real code shown and walked through.

You should be able to read this with almost no programming background and still follow what the program is doing.

---

# 1. What this project is supposed to do

The assignment (`IAI_2.docx`) has two exercises.

## Exercise 1 — Genetic Algorithm for job scheduling

You are given an Excel file (`GA_task.xlsx`) with many **tasks** (jobs). Each task is a sequence of **operations**. Each operation says:

- which **resource** (machine) it needs (`R`), and
- how long it takes on that resource (`T`).

Rules:

1. You **cannot** change the order of operations **inside** one task.
2. Different tasks **can** interleave on the same machine, as long as two operations do not use the same machine at the same time.
3. Goal: finish all work as early as possible. That finish time is called the **makespan**.

The program builds a **genetic algorithm** that searches for a good schedule, then tests different parameter settings and reports what happened.

## Exercise 2 — Particle Swarm Optimisation

Find the minimum of this mathematical function (Beale function):

```
f(x, y) = (1.5 - x + x*y)^2
        + (2.25 - x + x*y^2)^2
        + (2.625 - x + x*y^3)^2
```

with `x` and `y` each between `-4.5` and `4.5`.

The known best answer is `f = 0` at `(x, y) = (3, 0.5)`.

The program builds **PSO**, tests parameters, and reports results.

---

# 2. Absolute beginners: what the words mean

## What is a “schedule” / “makespan”?

Imagine 10 workshop machines and 50 products. Each product must visit machines in a fixed order (cut → drill → paint, etc.). The **makespan** is the clock time when the last product’s last step finishes. Smaller is better.

## What is a Genetic Algorithm (GA)?

A GA copies ideas from evolution:

1. Keep a **population** of candidate solutions (here: candidate schedules).
2. Measure how good each one is (**fitness**). Here fitness = makespan; **lower is better**.
3. Prefer better ones as **parents**.
4. Mix parents (**crossover**) to make children.
5. Occasionally change a child a little (**mutation**).
6. Form the next generation.
7. Repeat for many generations.

You do not prove the answer is optimal just by running a GA. In this project we also compute a **lower bound**. If the GA finds a schedule whose makespan equals that lower bound, the schedule is **proven optimal**.

## What is Particle Swarm Optimisation (PSO)?

PSO is inspired by a flock of birds:

1. Many **particles** fly around a search area (here the `(x, y)` plane).
2. Each particle remembers the best place **it** has seen (`pbest`).
3. Each particle is also pulled toward a neighbourhood best (`nbest` / global best).
4. Position and velocity are updated with a physics-like formula each iteration.

## What is a “chromosome” in this code?

For the GA, a candidate solution is stored as a list of integers called a **chromosome**. Each integer is a **task number**. Reading left to right tells the decoder *in what order to place operations*.

---

# 3. Folder map (what each file is for)

```
Task 2/
  main.py                      How you run everything from the terminal
  commands.txt                 List of CLI options
  requirements.txt             Only matplotlib (optional plots)
  data/GA_task.xlsx            The scheduling instance
  DOCUMENTATION.md             This file
  README.md                    Shorter overview + experiment results
  lab2/
    __init__.py                Package marker (“this folder is a Python package”)
    common.py                  Shared helpers (mean, CSV, matplotlib)
    jobshop/                   Exercise 1
      __init__.py
      data.py                  Read Excel + store the problem + lower bound
      schedule.py              Chromosome → schedule, fitness, validation
      heuristics.py            Simple greedy rules (baselines / seeding)
      ga.py                    The genetic algorithm itself
      experiments.py           Parameter sweeps + tables
      plotting.py              Gantt / convergence plots
    pso/                       Exercise 2
      __init__.py
      function.py              Beale function definition
      pso.py                   Particle swarm algorithm
      experiments.py           Parameter sweeps + tables
      plotting.py              Landscape / swarm / trajectory plots
  results/ga, results/pso      Outputs of the full studies
```

---

# 4. How the pieces connect (big picture)

## GA pipeline

```
Excel file
   │
   ▼
JobShopInstance  (data.py)          ← “what must be scheduled”
   │
   ▼
chromosome = [task, task, task, ...] (ga.py creates/evolves these)
   │
   ▼
decoder (schedule.py)               ← turns list into start/end times
   │
   ▼
makespan number                     ← fitness (lower better)
   │
   ▼
selection / crossover / mutation    ← search for better chromosomes
   │
   ▼
best schedule → text + Gantt PNG + CSV study tables
```

## PSO pipeline

```
Beale function f(x,y)
   │
   ▼
swarm of particles with positions and velocities
   │
   ▼
update velocities toward pbest and nbest
   │
   ▼
move, handle boundaries, re-evaluate f
   │
   ▼
best (x,y) + convergence plots + CSV study tables
```

---

# 5. Shared helpers — `lab2/common.py`

Purpose: tiny utilities used by both exercises so we do not duplicate code.

## `log_print`

```python
def log_print(*args, **kwargs) -> None:
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)
```

Normal `print` may buffer when output is redirected to a file. This forces immediate flush so progress lines appear while a long study runs.

## Statistics

```python
def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")

def std(xs):
    # sample standard deviation (divide by n-1)
    ...

def median(xs):
    # middle value after sorting

def quantile(xs, q):
    # value at fraction q (e.g. 0.9 = 90th percentile), with linear interpolation
```

Used when summarising many random seeds.

## CSV helpers

```python
def write_csv(path, rows, fieldnames=None):
    # creates folders if needed, writes header + rows

def read_csv(path):
    # returns list of dicts (all values as strings)
```

## `get_pyplot`

Tries to import matplotlib, forces non-interactive `"Agg"` backend (save PNGs without opening a window). Returns `None` if matplotlib is missing so the algorithms still run without plots.

## `fmt` / `fmt_sci`

Format numbers for tables (`"-"` for missing/NaN; scientific notation for tiny PSO values).

---

# 6. Exercise 1 — `lab2/jobshop/data.py`

## What this file is for

1. Represent one operation and the whole problem instance.
2. Compute a lower bound on the best possible makespan.
3. Read `GA_task.xlsx` using only the standard library.

## Class `Operation`

```python
@dataclass(frozen=True)
class Operation:
    job: int        # which task (0-based index)
    index: int      # which step inside that task (0, 1, 2, ...)
    machine: int    # which resource (0-based)
    duration: int   # how long it takes
```

`frozen=True` means once created it cannot be changed (safer).

Excel says resource `9`; the code stores machine `8` (`int(res) - 1`) because Python lists are 0-based.

## Class `JobShopInstance`

```python
class JobShopInstance:
    def __init__(self, jobs, name="instance", job_labels=None, machine_labels=None):
        self.jobs = jobs
        self.n_jobs = len(jobs)
        self.n_machines = 1 + max(op.machine for job in jobs for op in job)
        self.n_ops = sum(len(job) for job in jobs)
        ...
```

`jobs[j]` is the ordered list of operations of task `j`.

### `machine_loads`

```python
def machine_loads(self) -> List[int]:
    loads = [0] * self.n_machines
    for job in self.jobs:
        for op in job:
            loads[op.machine] += op.duration
    return loads
```

Adds every operation’s duration onto its machine. Machine 7 (R8 in 1-based labels? wait — R7 is index 6) ends up with load 2073 on this instance — a hard lower bound contributor.

### `job_lengths`

Sum of durations inside each task. No task can finish earlier than its own total work.

### `lower_bound` — how the proof-quality bound is computed

```python
def lower_bound(self) -> int:
    best = max(self.job_lengths())
    for m in range(self.n_machines):
        load, min_head, min_tail = 0, None, None
        for job in self.jobs:
            done = 0
            total = sum(op.duration for op in job)
            for op in job:
                if op.machine == m:
                    load += op.duration
                    tail = total - done - op.duration
                    min_head = done if min_head is None else min(min_head, done)
                    min_tail = tail if min_tail is None else min(min_tail, tail)
                done += op.duration
        if load:
            best = max(best, (min_head or 0) + load + (min_tail or 0))
    return best
```

Plain English:

1. Start from “longest task length”.
2. For each machine `m`:
   - `load` = total time that machine must work.
   - For each operation on `m`, `head` = work that job must do **before** that op; `tail` = work **after**.
   - Take the **smallest** head and **smallest** tail among ops on `m`.
   - Bound: machine cannot start before that earliest head, then needs `load`, then at least that earliest leftover tail remains somewhere.
3. Return the maximum of all such bounds.

On `GA_task.xlsx` this returns **2073**. If a schedule has makespan 2073, it is optimal.

### Loading from Excel — `from_xlsx` / `from_cells`

```python
@classmethod
def from_xlsx(cls, path, sheet=None):
    cells = read_xlsx(path, sheet)
    return cls.from_cells(cells, name=Path(path).stem)
```

`from_cells` finds the header row containing `"R"`, then each `R` column is one task. Rows below are pairs `(resource, time)` until empty cells stop the loop.

### `read_xlsx` — reading `.xlsx` without Excel libraries

An `.xlsx` file is a **zip archive** of XML files. The function:

1. Opens the zip (`zipfile.ZipFile`).
2. Reads shared string table if present.
3. Reads workbook + relationships to find sheet file paths.
4. Parses each cell `<c r="A3" t="s">...</c>` into `{(row, col): value}`.
5. Converts Excel column letters (`A`, `B`, …, `AA`) to numbers with `_col_index`.

That is why there is no `openpyxl` dependency for algorithms.

---

# 7. Exercise 1 — `lab2/jobshop/schedule.py`

## What this file is for

This is the bridge between a **list of task IDs** and a **real timetable**.

## The chromosome representation (critical)

A chromosome is a list like:

```
[3, 0, 3, 1, 0, 2, 3, ...]
```

Rules:

- Task `j` appears exactly as many times as it has operations (here always 11).
- The **first** time you see `3`, that means “schedule operation 0 of task 3”.
- The **second** time you see `3`, that means “schedule operation 1 of task 3”.
- And so on.

Because we always take the *next unfinished* operation of that task, **we never break the order inside a task**. Every such list is a feasible schedule candidate. Crossover and mutation only need to keep the correct counts of each task ID.

## `ScheduledOp` and `Schedule`

```python
@dataclass
class ScheduledOp:
    job: int
    index: int
    machine: int
    start: int
    end: int

class Schedule:
    def __init__(self, instance, ops):
        self.instance = instance
        self.ops = ops
        self.makespan = max(op.end for op in ops) if ops else 0
```

Makespan = latest `end` time among all operations.

### `by_machine`

Puts operations into one list per machine and sorts by start time. Needed for Gantt charts and overlap checks.

### `validate` — how we know a schedule is legal

```python
def validate(self) -> None:
    # 1) correct number of operations
    # 2) each (job, index) appears once
    # 3) machine and duration match the instance
    # 4) start >= 0
    # 5) within a job: op k starts only after op k-1 ends
    # 6) on each machine: consecutive ops do not overlap (prev.end <= next.start)
```

If any assert fails, the program crashes loudly — better than silently accepting an illegal timetable.

### `format` / `format_table`

Text Gantt: one character ≈ a chunk of time; letters identify tasks; `.` means idle. Table form lists every op with start/end.

## Fitness function: `makespan(...)`

```python
def makespan(instance, chromosome, decoder="gap") -> int:
    if decoder == "semi":
        return _makespan_semi(instance, chromosome)
    if decoder == "gap":
        return _makespan_gap(instance, chromosome)
```

This number is what the GA minimises.

### Decoder `semi` — append-only (semi-active)

```python
def _makespan_semi(instance, chromosome) -> int:
    job_ready = [0] * instance.n_jobs
    next_op = [0] * instance.n_jobs
    machine_ready = [0] * instance.n_machines
    best = 0
    for j in chromosome:
        op = jobs[j][next_op[j]]
        next_op[j] += 1
        m = op.machine
        start = max(job_ready[j], machine_ready[m])
        end = start + op.duration
        job_ready[j] = end
        machine_ready[m] = end
        best = max(best, end)
    return best
```

Step by step for each gene `j` in the chromosome:

1. Look up the next unfinished operation of task `j`.
2. It cannot start before the previous op of the same task finished (`job_ready[j]`).
3. It cannot start before the machine is free (`machine_ready[m]`).
4. Start at the max of those two; finish at start + duration.
5. Update both ready times.
6. Track the maximum finish time.

It never places work into an earlier idle hole on the machine — it always appends at the end of the machine’s current timeline. Fast, but can leave avoidable idle gaps.

### Decoder `gap` — fill idle holes (active)

```python
def _makespan_gap(instance, chromosome) -> int:
    # for each machine keep sorted lists of busy intervals: starts[m], ends[m]
    for j in chromosome:
        op = ...
        ready = job_ready[j]
        # scan existing intervals on machine m
        # find earliest gap where:
        #   gap_start = max(ready, previous_interval_end)
        #   next_interval_start - gap_start >= duration
        # if found, insert there; else append after the last interval
        job_ready[j] = end
```

Same chromosome, but operations may jump into earlier free slots if they fit. Resulting makespan is **never worse** than `semi` for the same chromosome, often much better. More CPU time because of interval scanning/inserting.

### `decode`

Builds full `ScheduledOp` objects (for plotting/validation). Fitness uses the lighter `_makespan_*` paths.

### Helpers

```python
def random_chromosome(instance, rng):
    genes = [j for j, job in enumerate(instance.jobs) for _ in job]
    rng.shuffle(genes)
    return genes
```

Creates a valid random chromosome: put each task ID in once per operation, then shuffle.

`is_valid_chromosome` checks counts.  
`chromosome_from_schedule` rebuilds a chromosome by sorting scheduled ops by start time (used if you already have a schedule from a heuristic).

---

# 8. Exercise 1 — `lab2/jobshop/heuristics.py`

## What this file is for

Simple **dispatching rules** that build one schedule greedily, without evolution. Used as:

- baselines (“how good is MWR compared to the GA?”),
- optional seeds for the GA’s first population.

## `dispatch`

```python
def dispatch(instance, rule="SPT", rng=None) -> List[int]:
    ...
    for _ in range(instance.n_ops):
        # among all jobs that still have an unfinished next operation:
        #   est = earliest time that op can start
        # choose the job with smallest key = (est, tie-breakers from rule)
        # schedule it; append job id to order
    return order
```

This builds a **non-delay** schedule: whenever something can start, something does start (no intentional waiting if work is ready).

Tie-break rules:

| Rule | Meaning |
|---|---|
| FIFO | Prefer lower job index |
| SPT | Prefer shortest processing time |
| LPT | Prefer longest processing time |
| MWR | Prefer most remaining work |
| LWR | Prefer least remaining work |
| RANDOM | Random among earliest-ready candidates |

Returned list is already a valid chromosome for the GA decoders.

---

# 9. Exercise 1 — `lab2/jobshop/ga.py` (the genetic algorithm)

## What this file is for

Everything that makes the GA: config, selection, crossover, mutation, initialisation, main loop.

## `GAConfig`

Holds every dial you can turn:

```python
@dataclass
class GAConfig:
    pop_size: int = 100
    generations: int = 300
    max_evaluations: Optional[int] = None
    time_limit: Optional[float] = None
    selection: str = "tournament"
    tournament_k: int = 3
    crossover: str = "pox"
    pc: float = 0.8              # probability of crossover
    mutation: str = "swap"
    pm: float = 0.2              # probability a child is mutated
    mutation_moves: int = 1
    elite: int = 2
    replacement: str = "generational"
    decoder: str = "gap"
    init: str = "random"
    seed: int = 0
```

`validate()` checks names and sizes.  
`with_(**kw)` copies the config with some fields changed (used heavily in experiments).  
`describe()` builds a one-line human summary.

## `GAResult`

Stores the outcome of one run: best makespan, best chromosome, how many evaluations/generations, wall time, and a history list:

```
(generation, evaluations, best_so_far, population_mean, population_worst, elapsed_seconds)
```

`evaluations_to_reach(target)` walks history to see when best first became `<= target` (e.g. the lower bound).

---

## Selection — who becomes a parent?

### Tournament

```python
def select(fit):
    out = []
    for _ in range(n):
        best = rng.randrange(len(fit))
        for _ in range(k - 1):
            c = rng.randrange(len(fit))
            if fit[c] < fit[best]:
                best = c
        out.append(best)
    return out
```

Pick `k` random individuals; winner = lowest makespan. Larger `k` = stronger pressure toward elites (can converge faster, but also risk getting stuck).

### Roulette

```python
weights = [1.0 / f for f in fit]
return rng.choices(range(len(fit)), weights=weights, k=n)
```

Better individuals (smaller makespan) get higher weight. If all makespans are close (e.g. 2075 vs 2090), weights are almost equal → selection becomes nearly random. That is why roulette performs poorly on this instance.

### Rank

Sort by fitness; assign weights `n, n-1, ..., 1`. Selection depends on **order**, not on how large the numeric gaps are. More stable than roulette when fitness values are close.

---

## Crossover — how two parents make children

All crossovers return **two** children and preserve the multiset of task IDs.

### POX (Precedence / job-based Order Crossover)

```python
def pox(p1, p2, rng, n_jobs):
    keep = [rng.random() < 0.5 for _ in range(n_jobs)]  # which jobs stay from parent 1
    # ensure keep is not all True or all False
    return _pox_child(p1, p2, keep), _pox_child(p2, p1, keep)

def _pox_child(a, b, keep):
    child = [g if keep[g] else -1 for g in a]   # copy kept jobs from a at same positions
    fill = iter(g for g in b if not keep[g])    # remaining genes from b, in b's order
    for i, g in enumerate(child):
        if g < 0:
            child[i] = next(fill)
    return child
```

Tiny example (3 jobs, 2 ops each):

```
parent A: 0 1 0 2 1 2
parent B: 2 0 1 2 0 1
keep jobs {0, 2} from A:

child starts as: 0 _ 0 2 _ 2
fill non-kept (job 1) from B in B order → B has 1, then 1
child:           0 1 0 2 1 2
```

POX keeps whole jobs’ absolute slots from one parent. That preserves a lot of machine-order structure. Empirically the best crossover here.

### PPX (Precedence Preservative Crossover)

```python
mask = [rng.random() < 0.5 for _ in range(n)]  # for each position: take next gene from A or B
# walk with pointers; skip genes already taken enough times
```

More gene-by-gene mixing. Feasible, but tends to smash useful blocks.

### OX (Order Crossover adapted to repeats)

```python
a, b = sorted(rng.sample(range(n + 1), 2))  # cut points
# copy slice [a:b) from parent X
# fill remaining positions circularly from parent Y using a need[] counter
```

Classic OX idea for permutations, adapted because genes repeat (cannot use a simple “already present?” set; use counts).

---

## Mutation — small random changes

```python
def mutate_swap(c, rng):
    i, j = random positions
    # try not to swap two equal genes (that would do nothing)
    c[i], c[j] = c[j], c[i]

def mutate_insert(c, rng):
    g = c.pop(i)
    c.insert(j, g)

def mutate_invert(c, rng):
    reverse a random slice c[a:b]
```

All keep the multiset intact.  
`invert` can reverse a huge slice → very destructive.  
`pm` decides whether a child is mutated; `mutation_moves` repeats the elementary move.

---

## Initial population

```python
def initial_population(instance, cfg, rng):
    pop = []
    if cfg.init == "seeded":
        # add FIFO, SPT, LPT, MWR, LWR chromosomes
        # plus some RANDOM dispatch chromosomes
    while len(pop) < cfg.pop_size:
        pop.append(random_chromosome(instance, rng))
    return pop[:cfg.pop_size]
```

`seeded` gives the GA a head start with known-good constructive solutions; `random` relies on search alone.

---

## Main loop — `run_ga` (how one generation works)

```python
def run_ga(instance, cfg, log=None, log_every=25) -> GAResult:
    cfg.validate()
    rng = random.Random(cfg.seed)
    ...
    pop = initial_population(...)
    fit = [makespan(instance, c, dec) for c in pop]
    # remember global best
    while True:
        # stop if generations / evaluations / time limit hit
        parents = select(fit)
        children = []
        while len(children) < n_children:
            take two parents
            if random() < pc: crossover else clone
            maybe mutate each child
            append children
        evaluate children
        if replacement == "plus":
            keep best pop_size of (parents + children)
        else:  # generational
            keep elite best parents + all children
        update global best
        record history
    return GAResult(...)
```

### Replacement modes

- **Generational + elitism**: copy the best `elite` individuals unchanged into the next generation; fill the rest with children. Prevents losing the current champion by accident.
- **Plus (μ+λ)**: merge parents and children, keep the best `pop_size`. Strongly elitist; can reduce diversity if overused.

### Stopping conditions

Any of:

- `generations` reached,
- `max_evaluations` reached (fair comparison across population sizes),
- `time_limit` seconds reached.

---

# 10. Exercise 1 — `lab2/jobshop/experiments.py`

## What this file is for

Scientific testing of the GA: change **one** setting at a time, run several random seeds, save numbers, build tables/plots.

## Baseline and sweeps

```python
BASE = GAConfig(pop_size=100, ..., decoder="gap", max_evaluations=20000)
SWEEPS = {
  "pop_size": 20/50/100/200/400,
  "pm": ..., "pc": ..., "selection": ..., "crossover": ...,
  "mutation": ..., "mutation_moves": ..., "elitism": ..., "init": ...,
}
TIME_SWEEP = gap vs semi with equal wall-clock time
```

## Parallel workers (how runs are executed)

Each distinct config gets a SHA1 id. Finished runs are stored as:

```
results/ga/runs/<config_id>.json
```

The driver:

1. Builds the list of jobs (config × seed × sweep).
2. Skips configs that already have a result file (resume support).
3. Starts up to `workers` subprocesses:

```python
subprocess.Popen([
    sys.executable, "-m", "lab2.jobshop.experiments",
    xlsx_path, job_json_path, result_json_path
])
```

4. Each worker loads Excel, runs `run_ga`, writes JSON atomically (write `.tmp` then rename).
5. Failed workers are retried up to 3 times.
6. After all runs: write `runs.csv`, `curves.csv`, call `report()`.

### `run_one`

Runs GA, packages:

- best makespan, gap to LB, evaluations, time,
- evaluations until LB / LB+10 / LB+50,
- the best chromosome as a string of integers,
- a sampled convergence curve.

### `report` / `baselines_table`

Builds `summary.txt`, reconstructs the study’s best schedule, validates it, writes Gantt + schedule text, calls plotting.

---

# 11. Exercise 1 — `lab2/jobshop/plotting.py`

Optional matplotlib figures.

### `plot_gantt`

For each machine, draw horizontal bars (`barh`) from `start` to `end`, colored by job. Red dashed line = makespan; green dotted = lower bound.

### `plot_convergence`

Plots best / mean / worst makespan vs generation from `GAResult.history`.

### `plot_sweeps`

For each sweep name:

- left: mean best-so-far curve over seeds,
- right: boxplot of final makespans per setting.

---

# 12. Exercise 2 — `lab2/pso/function.py`

## Beale function

```python
def beale(p):
    x, y = p[0], p[1]
    a = 1.5 - x + x * y
    b = 2.25 - x + x * y * y
    c = 2.625 - x + x * y * y * y
    return a*a + b*b + c*c
```

Sum of squares ⇒ `f >= 0` everywhere. Zero only at the global minimum `(3, 0.5)`.

Also defines domain bounds `[-4.5, 4.5]`, `distance_to_optimum`, `in_bounds`.

---

# 13. Exercise 2 — `lab2/pso/pso.py`

## What this file is for

Implements inertia-weight Particle Swarm Optimisation from scratch.

## The update formula (heart of PSO)

For each particle `i` and each dimension `d` (x or y):

```
v = w * v
  + c1 * random() * (pbest[d] - x[d])     # pull to personal best
  + c2 * random() * (nbest[d] - x[d])     # pull to neighbourhood best
x = x + v
```

Meaning of parameters:

| Symbol | Meaning |
|---|---|
| `w` | Inertia: keep going in the previous direction |
| `c1` | Cognitive: trust your own memory |
| `c2` | Social: trust the swarm |
| `vmax_frac` | Cap speed so particles do not teleport across the domain |

Optional: `w` decreases linearly from `w` to `w_end` over iterations (explore first, exploit later).

## Topologies

- **`gbest`**: every particle uses the global best as `nbest` → information spreads instantly.
- **`ring`**: particle `i` only looks at neighbours `i-k … i+k` on a ring → slower spread, more exploration.

## Boundary handling

If a move would leave `[-4.5, 4.5]`:

| Mode | Behaviour |
|---|---|
| `clamp` | Stick to the wall; set that velocity component to 0 |
| `reflect` | Bounce back; reverse that velocity component |
| `random` | Re-sample that coordinate uniformly; zero velocity |
| `none` | Allow flying outside, but **do not evaluate** or update memory while outside |

## `run_pso` — full loop

```python
def run_pso(cfg, objective=beale, bounds=BOUNDS, ...):
    # 1) create random positions x and small random velocities v
    # 2) evaluate f; set pbest = x; set gbest = best of pbest
    # 3) for each iteration:
    #      compute current w (constant or decreasing)
    #      for each particle:
    #          choose nbest (gbest or best in ring neighbourhood)
    #          update each dimension's velocity and position
    #          apply vmax clamp and boundary rule
    #          evaluate (unless boundary=none and out of box)
    #          update pbest / gbest if improved
    #      record best f and diversity
    # 4) return PSOResult
```

### Diversity

```python
def _diversity(x):
    # mean Euclidean distance of particles to the swarm centre
```

When diversity collapses, the swarm has clustered (good if near the optimum; bad if stuck in a trap).

### `random_search`

Uniform random points with the same evaluation budget — baseline showing “blind sampling” vs swarm intelligence.

---

# 14. Exercise 2 — `lab2/pso/experiments.py`

Same idea as the GA study, but PSO is fast so runs are sequential in one process.

Sweeps:

- swarm size, inertia, acceleration (`c1`/`c2`), vmax, topology, boundary, iterations,
- plus random-search baseline.

Success = final best `f <= 1e-6`.  
Also records first iteration reaching `1e-2`, `1e-6`, `1e-10`.

`report` builds tables and notes where failed runs ended (often the boundary trap near `(-4.5, 1.2)`).

---

# 15. Exercise 2 — `lab2/pso/plotting.py`

### `_grid` / `_draw_landscape`

Evaluate Beale on a grid; plot `log10(f)` as filled contours; mark optimum with a red star.

### `plot_swarm_run`

1. 2×3 panel of particle positions at iterations 0,2,5,10,20,50.
2. Trajectories of every particle across the landscape.
3. Convergence curve (best `f`) + diversity over iterations.

### `plot_sweeps`

Per sweep: median convergence, boxplot of final `f`, success-rate bars.

---

# 16. CLI — `main.py`

## Purpose

Turn the library into commands a human can run.

### `cmd_data`

Load Excel → print instance summary and tasks.

### `cmd_ga`

1. Load instance.
2. Print dispatching baselines.
3. Build `GAConfig` from CLI flags.
4. `run_ga(...)`.
5. `decode` best chromosome → `validate`.
6. Print text Gantt; save schedule text + optional PNGs.

### `cmd_ga_study`

Calls `jobshop.experiments.run_experiments` with seeds/budget/decoders/sweeps/workers. `--quick` shrinks the study for smoke tests.

### `cmd_pso` / `cmd_pso_study`

Same pattern for PSO.

### `cmd_report`

Rebuild summary/plots from existing CSV without re-running algorithms.

### `build_parser` / `main`

Creates argparse subcommands and dispatches to the matching `cmd_*`.

```python
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))  # so `import lab2...` works when run as a script
    main()
```

---

# 17. Worked micro-example (GA decode)

Suppose 2 tasks, 2 machines:

```
Task 0: R1:3 → R2:2
Task 1: R2:4 → R1:1
```

Chromosome:

```
[0, 1, 0, 1]
```

Meaning:

1. first `0` → Task0 op0 on M1 for 3 → `[0,3)` on M1  
2. `1` → Task1 op0 on M2 for 4 → `[0,4)` on M2  
3. second `0` → Task0 op1 on M2 for 2 → must wait until Task0 ready (3) and M2 free (4) → start 4, `[4,6)`  
4. second `1` → Task1 op1 on M1 for 1 → wait until Task1 ready (4) and M1 free (3) → start 4, `[4,5)`

Makespan = 6.

A different chromosome order can change machine contention and thus the makespan. That is what the GA searches over.

---

# 18. Worked micro-example (PSO update)

Particle at `(x,y) = (0,0)`, `v = (0,0)`,  
`pbest = (1,0)`, `gbest = (3,0.5)`,  
`w=0.7`, `c1=c2=1.5`, suppose random draws `r1=r2=1`.

For x-dimension:

```
v_x = 0.7*0 + 1.5*1*(1-0) + 1.5*1*(3-0) = 1.5 + 4.5 = 6.0
x   = 0 + 6 = 6
```

Then boundary handling may clamp `x` back into `[-4.5, 4.5]` (e.g. clamp → `4.5`, `v_x=0`). Next iterations continue pulling toward remembered good points.

---

# 19. What “testing different parameters” means in this code

Neither exercise is “run once and stop”. Both include **parameter studies**:

1. Fix a baseline configuration.
2. Change one knob (population size, mutation rate, inertia `w`, …).
3. Repeat with several random seeds (because algorithms are stochastic).
4. Compare mean/median/success/time-to-target.
5. Save CSV + plots so the behaviour is evidence-based, not anecdotal.

That is exactly what `ga-study` and `pso-study` automate.

---

# 20. How to run it (practical)

From the `Task 2` folder:

```powershell
python main.py data
python main.py ga
python main.py ga-study --quick
python main.py pso
python main.py pso-study
python main.py report --which ga
python main.py report --which pso
```

Full option list: `commands.txt`.

---

# 21. Mental model checklist (if you are completely new)

1. **Problem data** lives in `data.py` / `function.py`.
2. **Candidate solutions** are chromosomes (GA) or particle positions (PSO).
3. **Quality** is makespan or `f(x,y)`.
4. **Search operators** change candidates (crossover/mutation or velocity updates).
5. **Experiments** repeat with many seeds and settings.
6. **Plots/tables** are just reports of those numbers.

If you understand those six sentences, you understand the architecture of this repository.

---

# 22. File-by-file function index

## `lab2/common.py`
| Function | Role |
|---|---|
| `log_print` | Flushing print |
| `mean` / `std` / `median` / `quantile` | Stats |
| `write_csv` / `read_csv` | Persist/load tables |
| `get_pyplot` | Optional matplotlib |
| `fmt` / `fmt_sci` | Pretty numbers |

## `lab2/jobshop/data.py`
| Name | Role |
|---|---|
| `Operation` | One step of a job |
| `JobShopInstance` | Whole problem |
| `machine_loads` / `job_lengths` / `lower_bound` / `total_work` | Metrics/bound |
| `summary` / `format_tasks` | Printing |
| `from_xlsx` / `from_cells` | Build instance |
| `read_xlsx` / `_col_index` | Raw Excel parse |

## `lab2/jobshop/schedule.py`
| Name | Role |
|---|---|
| `ScheduledOp` / `Schedule` | Timetable objects |
| `validate` / `by_machine` / `format*` / `idle_time` | Check & display |
| `decode` / `makespan` | Chromosome → quality |
| `_makespan_semi` / `_makespan_gap` / `_decode_starts` | Decoders |
| `random_chromosome` / `is_valid_chromosome` / `ops_count` / `chromosome_from_schedule` | Chromosome utilities |

## `lab2/jobshop/heuristics.py`
| Name | Role |
|---|---|
| `dispatch` | Greedy non-delay schedule as chromosome |

## `lab2/jobshop/ga.py`
| Name | Role |
|---|---|
| `GAConfig` / `GAResult` | Settings & outcome |
| `pox` / `ppx` / `ox` (+ helpers) | Crossover |
| `mutate_swap` / `mutate_insert` / `mutate_invert` | Mutation |
| `make_selector` | Selection factory |
| `initial_population` | Start population |
| `run_ga` | Full evolutionary loop |

## `lab2/jobshop/experiments.py`
| Name | Role |
|---|---|
| `run_one` / `worker_main` | One measured GA run (worker) |
| `run_experiments` | Parallel study driver |
| `report` / `baselines_table` | Tables & best schedule |
| `_curve` / `_config_key` / `_config_id` | Support |

## `lab2/jobshop/plotting.py`
| Name | Role |
|---|---|
| `plot_gantt` / `plot_convergence` / `plot_sweeps` | GA figures |

## `lab2/pso/function.py`
| Name | Role |
|---|---|
| `beale` / `distance_to_optimum` / `in_bounds` | Objective & domain |

## `lab2/pso/pso.py`
| Name | Role |
|---|---|
| `PSOConfig` / `PSOResult` | Settings & outcome |
| `run_pso` | Swarm loop |
| `_diversity` | Spread metric |
| `random_search` | Baseline sampler |

## `lab2/pso/experiments.py`
| Name | Role |
|---|---|
| `run_experiments` / `report` / `_row` | PSO study |

## `lab2/pso/plotting.py`
| Name | Role |
|---|---|
| `_grid` / `_draw_landscape` | Contour background |
| `plot_landscape` / `plot_swarm_run` / `plot_sweeps` | PSO figures |

## `main.py`
| Name | Role |
|---|---|
| `cmd_data` / `cmd_ga` / `cmd_ga_study` / `cmd_pso` / `cmd_pso_study` / `cmd_report` | Commands |
| `build_parser` / `main` | CLI wiring |

---

# 23. Final “what did we actually implement?” answer

We implemented, from scratch:

1. A **job-shop scheduler searcher** using a genetic algorithm with a repetition-permutation encoding and two schedule builders (`semi` and `gap`), plus baselines, a lower bound, parallel parameter studies, and plots.
2. A **continuous optimiser** using particle swarm optimisation on Beale’s function, with inertia/acceleration/topology/boundary/vmax knobs, multi-seed studies, and landscape/swarm visualisations.

Everything is driven through `main.py`. Algorithms do not depend on Excel libraries or scientific stacks beyond optional matplotlib for figures.
