"""Iris data set: reader, stratified train/test split, standardisation, one-hot encoding."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

FEATURES = ["sepal length", "sepal width", "petal length", "petal width"]      # all in cm


@dataclass
class Dataset:
    X: np.ndarray                  # (n, 4) float64 - the four measurements in cm
    y: np.ndarray                  # (n,)   int     - class index into ``classes``
    classes: List[str]
    features: List[str]

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def summary(self) -> str:
        lines = [f"Iris data set: {self.n_samples} samples, {self.n_features} features, {self.n_classes} classes"]
        counts = np.bincount(self.y, minlength=self.n_classes)
        lines.append("classes : " + ", ".join(f"{c} ({n})" for c, n in zip(self.classes, counts)))
        lines.append("")
        lines.append(f"{'feature [cm]':<14}{'min':>7}{'mean':>7}{'max':>7}{'std':>7}   "
                     + "".join(f"{'mean ' + c:>17}" for c in self.classes))
        for j, name in enumerate(self.features):
            col = self.X[:, j]
            per_class = "".join(f"{self.X[self.y == k, j].mean():>17.2f}" for k in range(self.n_classes))
            lines.append(f"{name:<14}{col.min():>7.2f}{col.mean():>7.2f}{col.max():>7.2f}{col.std():>7.2f}   {per_class}")
        return "\n".join(lines)


def load_iris(path: Path) -> Dataset:
    """Read the UCI ``iris.data`` file: ``sepal length,sepal width,petal length,petal width,class`` per line."""
    rows: List[List[float]] = []
    labels: List[int] = []
    classes: List[str] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for line_no, rec in enumerate(csv.reader(fh), start=1):
            if not rec or all(not cell.strip() for cell in rec):
                continue                                         # the file ends with an empty line
            if len(rec) != len(FEATURES) + 1:
                raise ValueError(f"{path}:{line_no}: expected {len(FEATURES) + 1} columns, got {len(rec)}")
            name = rec[-1].strip()
            if name.startswith("Iris-"):
                name = name[len("Iris-"):]
            if name not in classes:
                classes.append(name)                             # class index = order of first appearance
            rows.append([float(v) for v in rec[:-1]])
            labels.append(classes.index(name))
    if not rows:
        raise ValueError(f"{path}: no data")
    return Dataset(np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int64), classes, list(FEATURES))


def stratified_split(y: np.ndarray, test_fraction: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Random split that keeps the class proportions: returns (train indices, test indices)."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    train: List[int] = []
    test: List[int] = []
    for k in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == k))
        n_test = int(round(len(idx) * test_fraction))
        n_test = min(max(n_test, 1), len(idx) - 1)               # at least one sample of the class on each side
        test.extend(idx[:n_test].tolist())
        train.extend(idx[n_test:].tolist())
    return np.sort(np.asarray(train)), np.sort(np.asarray(test))


@dataclass
class Standardizer:
    """z = (x - mean) / std with the statistics of the *training* set only (no information leaks from the test set)."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        std = X.std(axis=0)
        return cls(X.mean(axis=0), np.where(std > 0, std, 1.0))

    @classmethod
    def identity(cls, n_features: int) -> "Standardizer":
        return cls(np.zeros(n_features), np.ones(n_features))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.std


def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out
