"""Chromosome -> schedule decoding, schedule validation and text output.

Representation (operation-based / "permutation with repetition", Bierwirth 1995): a chromosome
is a list of task numbers in which task ``j`` appears exactly ``len(jobs[j])`` times.  Reading
the list from left to right, the ``k``-th occurrence of ``j`` stands for the ``k``-th operation of
task ``j``.  Every such list is a feasible schedule (the order of operations inside a task can
never be violated), so crossover and mutation only have to preserve the multiset of genes.

Two decoders are available:

* ``semi``  - semi-active schedule: each operation starts at
  ``max(task ready, resource free)`` i.e. is appended at the end of the resource queue;
* ``gap``   - active schedule by gap filling: the operation is placed in the *earliest* idle
  interval of its resource that is long enough and starts after the task is ready; only if no
  gap fits is it appended at the end.  Every chromosome still maps to a feasible schedule and
  the makespan is never worse than with ``semi``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .data import JobShopInstance

DECODERS = ("gap", "semi")


@dataclass
class ScheduledOp:
    job: int
    index: int
    machine: int
    start: int
    end: int


class Schedule:
    def __init__(self, instance: JobShopInstance, ops: List[ScheduledOp]):
        self.instance = instance
        self.ops = ops
        self.makespan = max(op.end for op in ops) if ops else 0

    def by_machine(self) -> List[List[ScheduledOp]]:
        out: List[List[ScheduledOp]] = [[] for _ in range(self.instance.n_machines)]
        for op in self.ops:
            out[op.machine].append(op)
        for lst in out:
            lst.sort(key=lambda o: o.start)
        return out

    def validate(self) -> None:
        """Raise ``AssertionError`` if the schedule breaks a constraint."""
        inst = self.instance
        assert len(self.ops) == inst.n_ops, "wrong number of operations"
        seen = set()
        last_end = {}
        for op in sorted(self.ops, key=lambda o: (o.job, o.index)):
            key = (op.job, op.index)
            assert key not in seen, f"operation {key} scheduled twice"
            seen.add(key)
            spec = inst.jobs[op.job][op.index]
            assert op.machine == spec.machine and op.end - op.start == spec.duration, f"operation {key} altered"
            assert op.start >= 0
            if op.index > 0:
                assert op.start >= last_end[op.job], f"task {op.job}: operation {op.index} starts before {op.index - 1} ends"
            last_end[op.job] = op.end
        for m, lst in enumerate(self.by_machine()):
            for a, b in zip(lst, lst[1:]):
                assert a.end <= b.start, f"resource {m}: overlap between {(a.job, a.index)} and {(b.job, b.index)}"

    def idle_time(self) -> int:
        return self.instance.n_machines * self.makespan - self.instance.total_work()

    def format(self, width: int = 100) -> str:
        """Text Gantt chart: one row per resource, one character per ``makespan / width`` time units."""
        inst = self.instance
        scale = self.makespan / width if self.makespan > width else 1.0
        lines = [f"makespan {self.makespan}  (lower bound {inst.lower_bound()}, "
                 f"idle time {self.idle_time()} = {self.idle_time() / (inst.n_machines * self.makespan):.1%})",
                 f"one character = {scale:.1f} time units; letters/digits identify the task, '.' = idle"]
        symbols = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for m, lst in enumerate(self.by_machine()):
            row = ["."] * (int(self.makespan / scale) + 1)
            for op in lst:
                a, b = int(op.start / scale), max(int(op.start / scale) + 1, int(op.end / scale))
                sym = symbols[op.job % len(symbols)]
                for i in range(a, min(b, len(row))):
                    row[i] = sym
            lines.append(f"R{inst.machine_labels[m]:>2} |" + "".join(row))
        return "\n".join(lines)

    def format_table(self) -> str:
        inst = self.instance
        lines = ["resource  task  op  start    end  time"]
        for m, lst in enumerate(self.by_machine()):
            for op in lst:
                lines.append(f"R{inst.machine_labels[m]:<7} {inst.job_labels[op.job]:>5} {op.index + 1:>3} "
                             f"{op.start:>6} {op.end:>6} {op.end - op.start:>5}")
        return "\n".join(lines)


# ------------------------------------------------------------------------- decoding
def decode(instance: JobShopInstance, chromosome: Sequence[int], decoder: str = "gap") -> Schedule:
    """Build the full schedule of a chromosome (used for output / validation)."""
    starts = _decode_starts(instance, chromosome, decoder)
    ops = [ScheduledOp(op.job, op.index, op.machine, s, s + op.duration)
           for job, js in zip(instance.jobs, starts) for op, s in zip(job, js)]
    return Schedule(instance, ops)


def makespan(instance: JobShopInstance, chromosome: Sequence[int], decoder: str = "gap") -> int:
    """Fitness function of the GA: makespan of the decoded chromosome (lower is better)."""
    if decoder == "semi":
        return _makespan_semi(instance, chromosome)
    if decoder == "gap":
        return _makespan_gap(instance, chromosome)
    raise ValueError(f"unknown decoder '{decoder}'")


def _makespan_semi(instance: JobShopInstance, chromosome: Sequence[int]) -> int:
    jobs = instance.jobs
    job_ready = [0] * instance.n_jobs
    next_op = [0] * instance.n_jobs
    machine_ready = [0] * instance.n_machines
    best = 0
    for j in chromosome:
        op = jobs[j][next_op[j]]
        next_op[j] += 1
        m = op.machine
        start = job_ready[j] if job_ready[j] > machine_ready[m] else machine_ready[m]
        end = start + op.duration
        job_ready[j] = end
        machine_ready[m] = end
        if end > best:
            best = end
    return best


def _makespan_gap(instance: JobShopInstance, chromosome: Sequence[int]) -> int:
    jobs = instance.jobs
    job_ready = [0] * instance.n_jobs
    next_op = [0] * instance.n_jobs
    # per machine: parallel sorted lists of interval starts and ends
    starts: List[List[int]] = [[] for _ in range(instance.n_machines)]
    ends: List[List[int]] = [[] for _ in range(instance.n_machines)]
    best = 0
    for j in chromosome:
        op = jobs[j][next_op[j]]
        next_op[j] += 1
        m = op.machine
        d = op.duration
        ready = job_ready[j]
        ms, me = starts[m], ends[m]
        prev_end = 0
        pos = len(ms)
        for i in range(len(ms)):
            s = ms[i]
            if s - (ready if ready > prev_end else prev_end) >= d:
                pos = i
                break
            prev_end = me[i]
        else:
            prev_end = me[-1] if me else 0
        start = ready if ready > prev_end else prev_end
        end = start + d
        ms.insert(pos, start)
        me.insert(pos, end)
        job_ready[j] = end
        if end > best:
            best = end
    return best


def _decode_starts(instance: JobShopInstance, chromosome: Sequence[int], decoder: str) -> List[List[int]]:
    if decoder not in DECODERS:
        raise ValueError(f"unknown decoder '{decoder}'")
    jobs = instance.jobs
    job_ready = [0] * instance.n_jobs
    next_op = [0] * instance.n_jobs
    starts_out: List[List[int]] = [[0] * len(job) for job in jobs]
    starts: List[List[int]] = [[] for _ in range(instance.n_machines)]
    ends: List[List[int]] = [[] for _ in range(instance.n_machines)]
    for j in chromosome:
        k = next_op[j]
        op = jobs[j][k]
        next_op[j] += 1
        m, d, ready = op.machine, op.duration, job_ready[j]
        ms, me = starts[m], ends[m]
        pos = len(ms)
        prev_end = me[-1] if me else 0
        if decoder == "gap":
            prev = 0
            for i in range(len(ms)):
                if ms[i] - max(ready, prev) >= d:
                    pos, prev_end = i, prev
                    break
                prev = me[i]
        start = max(ready, prev_end)
        ms.insert(pos, start)
        me.insert(pos, start + d)
        job_ready[j] = start + d
        starts_out[j][k] = start
    return starts_out


def chromosome_from_schedule(schedule: Schedule) -> List[int]:
    """Sequence of tasks ordered by operation start time (ties: task index) - converting any
    schedule back into a chromosome, e.g. after a dispatching heuristic."""
    return [op.job for op in sorted(schedule.ops, key=lambda o: (o.start, o.job, o.index))]


def random_chromosome(instance: JobShopInstance, rng) -> List[int]:
    genes = [j for j, job in enumerate(instance.jobs) for _ in job]
    rng.shuffle(genes)
    return genes


def is_valid_chromosome(instance: JobShopInstance, chromosome: Sequence[int]) -> bool:
    counts = [0] * instance.n_jobs
    for g in chromosome:
        counts[g] += 1
    return counts == [len(job) for job in instance.jobs]


def ops_count(instance: JobShopInstance) -> Tuple[int, ...]:
    return tuple(len(job) for job in instance.jobs)
