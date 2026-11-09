"""Simple constructive baselines (priority dispatching rules) to compare the GA against and,
optionally, to seed part of its initial population.

``dispatch`` simulates a non-delay list schedule: among the next operations of all tasks the
one that can start earliest is scheduled; ties are broken by the priority rule.  The result is
returned as a chromosome (sequence of tasks in scheduling order) so that it can be decoded with
the same decoder as the GA individuals.
"""
from __future__ import annotations

import random
from typing import List, Optional

from .data import JobShopInstance

RULES = ("FIFO", "SPT", "LPT", "MWR", "LWR", "RANDOM")


def dispatch(instance: JobShopInstance, rule: str = "SPT", rng: Optional[random.Random] = None) -> List[int]:
    rule = rule.upper()
    if rule not in RULES:
        raise ValueError(f"unknown rule '{rule}', choose from {RULES}")
    rng = rng or random.Random(0)
    jobs = instance.jobs
    remaining = instance.job_lengths()
    job_ready = [0] * instance.n_jobs
    next_op = [0] * instance.n_jobs
    machine_ready = [0] * instance.n_machines
    order: List[int] = []
    for _ in range(instance.n_ops):
        best_key, best_j = None, -1
        for j in range(instance.n_jobs):
            k = next_op[j]
            if k >= len(jobs[j]):
                continue
            op = jobs[j][k]
            est = max(job_ready[j], machine_ready[op.machine])
            if rule == "FIFO":
                tie = (j,)
            elif rule == "SPT":
                tie = (op.duration, j)
            elif rule == "LPT":
                tie = (-op.duration, j)
            elif rule == "MWR":        # most work remaining first
                tie = (-remaining[j], j)
            elif rule == "LWR":        # least work remaining first
                tie = (remaining[j], j)
            else:
                tie = (rng.random(),)
            key = (est,) + tie
            if best_key is None or key < best_key:
                best_key, best_j = key, j
        j = best_j
        op = jobs[j][next_op[j]]
        start = max(job_ready[j], machine_ready[op.machine])
        job_ready[j] = machine_ready[op.machine] = start + op.duration
        remaining[j] -= op.duration
        next_op[j] += 1
        order.append(j)
    return order
