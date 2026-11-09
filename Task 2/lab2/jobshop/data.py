"""Problem instance: tasks (jobs) made of ordered operations, each needing one resource for some time.

The instance is read directly from the ``.xlsx`` workbook with the standard library only
(an ``.xlsx`` file is a zip archive of XML documents).  Layout of ``GA_task.xlsx``::

    row 1 :  1       2       3      ...   (task number, in the 'R' column of every pair)
    row 2 :  R   T   R   T   R   T  ...   (header of every column pair)
    row 3+:  9  22   3  49   1  47  ...   (operation k of every task: resource R, time T)

so every pair of columns is one task and the rows below the header are its operations in the
order in which they have to be executed.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_CELL_RE = re.compile(r"([A-Z]+)(\d+)")


@dataclass(frozen=True)
class Operation:
    job: int        # task index 0..n_jobs-1
    index: int      # position inside the task 0..len(task)-1
    machine: int    # resource index 0..n_machines-1
    duration: int


class JobShopInstance:
    """``jobs[j]`` is the ordered list of operations of task ``j``."""

    def __init__(self, jobs: List[List[Operation]], name: str = "instance",
                 job_labels: Optional[List[str]] = None, machine_labels: Optional[List[str]] = None):
        self.jobs = jobs
        self.name = name
        self.n_jobs = len(jobs)
        self.n_machines = 1 + max(op.machine for job in jobs for op in job)
        self.n_ops = sum(len(job) for job in jobs)
        self.job_labels = job_labels or [str(j + 1) for j in range(self.n_jobs)]
        self.machine_labels = machine_labels or [str(m + 1) for m in range(self.n_machines)]

    # ----------------------------------------------------------------- bounds
    def machine_loads(self) -> List[int]:
        loads = [0] * self.n_machines
        for job in self.jobs:
            for op in job:
                loads[op.machine] += op.duration
        return loads

    def job_lengths(self) -> List[int]:
        return [sum(op.duration for op in job) for job in self.jobs]

    def lower_bound(self) -> int:
        """Lower bound on the makespan.  No task can finish before its own total time, and no
        resource ``m`` can finish before ``min head + load(m) + min tail`` where *head* (*tail*) of
        an operation is the work of its task that has to be done before (after) it - the resource
        cannot start before the earliest head is done and something has to follow its last job."""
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

    def total_work(self) -> int:
        return sum(self.job_lengths())

    # ------------------------------------------------------------------- text
    def summary(self) -> str:
        loads = self.machine_loads()
        lengths = self.job_lengths()
        lines = [
            f"Instance '{self.name}': {self.n_jobs} tasks, {self.n_machines} resources, "
            f"{self.n_ops} operations, total work {self.total_work()}",
            f"operations per task: {min(len(j) for j in self.jobs)}..{max(len(j) for j in self.jobs)}, "
            f"operation time: {min(op.duration for j in self.jobs for op in j)}.."
            f"{max(op.duration for j in self.jobs for op in j)}",
            "resource load  : " + "  ".join(f"R{self.machine_labels[m]}={loads[m]}" for m in range(self.n_machines)),
            f"task length    : min {min(lengths)}, mean {sum(lengths) / len(lengths):.1f}, max {max(lengths)}",
            f"lower bound    : {self.lower_bound()}  (max resource load {max(loads)}, max task length {max(lengths)})",
        ]
        return "\n".join(lines)

    def format_tasks(self, limit: Optional[int] = None) -> str:
        rows = []
        for j, job in enumerate(self.jobs[: limit or self.n_jobs]):
            ops = " -> ".join(f"R{self.machine_labels[op.machine]}:{op.duration}" for op in job)
            rows.append(f"task {self.job_labels[j]:>3}: {ops}")
        if limit and limit < self.n_jobs:
            rows.append(f"... ({self.n_jobs - limit} more tasks)")
        return "\n".join(rows)

    # --------------------------------------------------------------- loading
    @classmethod
    def from_xlsx(cls, path: str, sheet: Optional[str] = None) -> "JobShopInstance":
        cells = read_xlsx(path, sheet)
        return cls.from_cells(cells, name=Path(path).stem)

    @classmethod
    def from_cells(cls, cells: Dict[Tuple[int, int], object], name: str = "instance") -> "JobShopInstance":
        # header row = the row that contains the 'R'/'T' labels
        header_rows = sorted({r for (r, c), v in cells.items() if isinstance(v, str) and v.strip().upper() == "R"})
        if not header_rows:
            raise ValueError("could not find the 'R'/'T' header row in the sheet")
        header = header_rows[0]
        r_cols = sorted(c for (r, c), v in cells.items()
                        if r == header and isinstance(v, str) and v.strip().upper() == "R")
        jobs: List[List[Operation]] = []
        labels: List[str] = []
        for j, col in enumerate(r_cols):
            label = cells.get((header - 1, col))
            labels.append(str(int(label)) if isinstance(label, (int, float)) else (str(label) if label else str(j + 1)))
            ops: List[Operation] = []
            row = header + 1
            while True:
                res, dur = cells.get((row, col)), cells.get((row, col + 1))
                if res is None or dur is None or res == "" or dur == "":
                    break
                ops.append(Operation(job=j, index=len(ops), machine=int(res) - 1, duration=int(dur)))
                row += 1
            if not ops:
                raise ValueError(f"task in column {col} has no operations")
            jobs.append(ops)
        return cls(jobs, name=name, job_labels=labels)


# ---------------------------------------------------------------------- xlsx reader
def _col_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch) - 64)
    return n


def read_xlsx(path: str, sheet: Optional[str] = None) -> Dict[Tuple[int, int], object]:
    """Return ``{(row, col): value}`` (1-based) of one worksheet, numbers as int/float, text as str."""
    with zipfile.ZipFile(path) as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_target = {r.get("Id"): r.get("Target") for r in rels}
        sheets = []
        for s in wb.find("m:sheets", _NS):
            rid = s.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            target = rel_target[rid]
            target = target.lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            sheets.append((s.get("name"), target))
        if sheet is not None:
            matches = [t for n, t in sheets if n == sheet]
            if not matches:
                raise ValueError(f"sheet '{sheet}' not found, available: {[n for n, _ in sheets]}")
            target = matches[0]
        else:
            # prefer the first sheet that actually has data
            target = sheets[0][1]
            for _, t in sheets:
                if b"<c " in zf.read(t):
                    target = t
                    break
        root = ET.fromstring(zf.read(target))
    cells: Dict[Tuple[int, int], object] = {}
    for c in root.iter(f"{{{_NS['m']}}}c"):
        ref = c.get("r")
        m = _CELL_RE.fullmatch(ref)
        if not m:
            continue
        col, row = _col_index(m.group(1)), int(m.group(2))
        t = c.get("t")
        v = c.find("m:v", _NS)
        if t == "s" and v is not None:
            value: object = shared[int(v.text)]
        elif t == "inlineStr":
            value = "".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t"))
        elif v is not None and v.text is not None:
            txt = v.text
            try:
                value = int(txt)
            except ValueError:
                try:
                    value = float(txt)
                except ValueError:
                    value = txt
        else:
            continue
        cells[(row, col)] = value
    return cells
