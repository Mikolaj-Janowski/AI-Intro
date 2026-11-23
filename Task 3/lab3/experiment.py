"""One complete experiment: split the data, standardise, train the network, evaluate it; text reports."""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .data import Dataset, Standardizer, one_hot, stratified_split
from .network import History, NeuralNetwork


@dataclass
class TrainConfig:
    hidden: Tuple[int, int] = (8, 8)       # neurons in the two hidden layers
    epochs: int = 500
    learning_rate: float = 0.1
    test_fraction: float = 0.2
    standardize: bool = True
    seed: int = 0                          # controls both the train/test split and the initial weights

    def describe(self) -> str:
        return (f"hidden layers {self.hidden[0]}+{self.hidden[1]}, epochs {self.epochs}, learning rate {self.learning_rate:g}, "
                f"test fraction {self.test_fraction:g}, standardisation {'on' if self.standardize else 'off'}, seed {self.seed}")


@dataclass
class TrainResult:
    config: TrainConfig
    network: NeuralNetwork
    scaler: Standardizer
    history: History
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_pred: np.ndarray                  # predicted class of every test sample
    test_proba: np.ndarray                 # class probabilities of every test sample
    confusion: np.ndarray                  # test set, [true class, predicted class]
    time: float                            # seconds spent in training

    @property
    def train_loss(self) -> float:
        return self.history.train_loss[-1]

    @property
    def train_acc(self) -> float:
        return self.history.train_acc[-1]

    @property
    def test_loss(self) -> float:
        return self.history.test_loss[-1]

    @property
    def test_acc(self) -> float:
        return self.history.test_acc[-1]

    @property
    def test_errors(self) -> int:
        return int(self.confusion.sum() - np.trace(self.confusion))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m


def split_and_scale(ds: Dataset, cfg: TrainConfig):
    """Returns (train idx, test idx, scaler, initial-weights seed); split and weights use independent random streams."""
    seed_split, seed_init = np.random.SeedSequence(cfg.seed).spawn(2)
    train_idx, test_idx = stratified_split(ds.y, cfg.test_fraction, np.random.default_rng(seed_split))
    scaler = Standardizer.fit(ds.X[train_idx]) if cfg.standardize else Standardizer.identity(ds.n_features)
    return train_idx, test_idx, scaler, seed_init


def train_once(ds: Dataset, cfg: TrainConfig, log: Optional[Callable[[str], None]] = None, log_every: int = 50) -> TrainResult:
    train_idx, test_idx, scaler, seed_init = split_and_scale(ds, cfg)
    x_train, x_test = scaler.transform(ds.X[train_idx]), scaler.transform(ds.X[test_idx])
    y_train, y_test = one_hot(ds.y[train_idx], ds.n_classes), one_hot(ds.y[test_idx], ds.n_classes)

    net = NeuralNetwork([ds.n_features, cfg.hidden[0], cfg.hidden[1], ds.n_classes], seed=seed_init)
    t0 = time.perf_counter()
    hist = net.fit(x_train, y_train, cfg.epochs, cfg.learning_rate, x_test, y_test, log=log, log_every=log_every)
    elapsed = time.perf_counter() - t0

    proba = net.predict_proba(x_test)
    pred = np.argmax(proba, axis=1)
    return TrainResult(cfg, net, scaler, hist, train_idx, test_idx, pred, proba,
                       confusion_matrix(ds.y[test_idx], pred, ds.n_classes), elapsed)


# ------------------------------------------------------------------------------ reports
def format_confusion(matrix: np.ndarray, classes: Sequence[str]) -> str:
    width = max(max(len(c) for c in classes), 5) + 2
    lines = [f"{'true / predicted':<18}" + "".join(f"{c:>{width}}" for c in classes)]
    for i, c in enumerate(classes):
        lines.append(f"{c:<18}" + "".join(f"{int(v):>{width}}" for v in matrix[i]))
    return "\n".join(lines)


def format_class_metrics(matrix: np.ndarray, classes: Sequence[str]) -> str:
    """Precision (how many predictions of the class are right) and recall (how many samples of the class are found)."""
    lines = [f"{'class':<14}{'precision':>10}{'recall':>10}{'F1':>10}{'samples':>10}"]
    for k, c in enumerate(classes):
        tp = float(matrix[k, k])
        predicted, actual = float(matrix[:, k].sum()), float(matrix[k, :].sum())
        precision = tp / predicted if predicted else float("nan")
        recall = tp / actual if actual else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        lines.append(f"{c:<14}{precision:>10.3f}{recall:>10.3f}{f1:>10.3f}{int(actual):>10}")
    return "\n".join(lines)


def format_misclassified(ds: Dataset, res: TrainResult) -> str:
    wrong = [i for i, (idx, p) in enumerate(zip(res.test_idx, res.test_pred)) if ds.y[idx] != p]
    if not wrong:
        return "no misclassified test samples"
    headers = [f"P({c})" for c in ds.classes]
    lines = [f"misclassified test samples ({len(wrong)} of {len(res.test_idx)}):",
             f"{'line in file':>12}  {'sepal l.':>8}{'sepal w.':>9}{'petal l.':>9}{'petal w.':>9}   {'true':<12}{'predicted':<12}"
             + "".join(f"{h:>{len(h) + 2}}" for h in headers)]
    for i in wrong:
        idx = int(res.test_idx[i])
        x = ds.X[idx]
        lines.append(f"{idx + 1:>12}  {x[0]:>8.1f}{x[1]:>9.1f}{x[2]:>9.1f}{x[3]:>9.1f}   {ds.classes[ds.y[idx]]:<12}"
                     f"{ds.classes[res.test_pred[i]]:<12}"
                     + "".join(f"{p:>{len(h) + 2}.3f}" for h, p in zip(headers, res.test_proba[i])))
    return "\n".join(lines)


def format_result(ds: Dataset, res: TrainResult) -> str:
    n_train, n_test = len(res.train_idx), len(res.test_idx)
    correct = n_test - res.test_errors
    return "\n".join([
        f"network : {res.network.describe()}",
        f"settings: {res.config.describe()}",
        f"data    : {n_train} training samples, {n_test} test samples (stratified split)",
        f"training: {res.config.epochs} epochs of full-batch gradient descent in {res.time:.2f} s",
        "",
        f"training set: loss {res.train_loss:.4f}, accuracy {res.train_acc * 100:.2f}%",
        f"test set    : loss {res.test_loss:.4f}, accuracy {res.test_acc * 100:.2f}%  ({correct} of {n_test} correct)",
        "",
        "confusion matrix on the test set:",
        format_confusion(res.confusion, ds.classes),
        "",
        format_class_metrics(res.confusion, ds.classes),
        "",
        format_misclassified(ds, res),
    ])


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------ repeated runs
def repeat(ds: Dataset, base: TrainConfig, seeds: Sequence[int],
           log: Optional[Callable[[str], None]] = None) -> Tuple[List[Dict[str, object]], np.ndarray, str]:
    """Train from scratch once per seed (new split + new initial weights each time).

    A single test set has only 30 samples, so one run can only give accuracies in steps of 3.3 points and
    depends on which samples happened to land in the test set; the mean over many seeds is the honest figure.
    Returns (one row per run, summed confusion matrix, text summary).
    """
    rows: List[Dict[str, object]] = []
    total = np.zeros((ds.n_classes, ds.n_classes), dtype=np.int64)
    for seed in seeds:
        cfg = TrainConfig(base.hidden, base.epochs, base.learning_rate, base.test_fraction, base.standardize, seed)
        res = train_once(ds, cfg)
        total += res.confusion
        rows.append({"seed": seed, "train_loss": f"{res.train_loss:.6f}", "train_acc": f"{res.train_acc:.6f}",
                     "test_loss": f"{res.test_loss:.6f}", "test_acc": f"{res.test_acc:.6f}",
                     "test_errors": res.test_errors, "test_samples": len(res.test_idx), "time_s": f"{res.time:.3f}"})
        if log is not None:
            log(f"seed {seed:>3}   train loss {res.train_loss:.4f}  acc {res.train_acc * 100:6.2f}%   |   "
                f"test loss {res.test_loss:.4f}  acc {res.test_acc * 100:6.2f}%  "
                f"({res.test_errors} error{'' if res.test_errors == 1 else 's'})")

    def stats(key: str, scale: float = 1.0) -> str:
        v = np.asarray([float(r[key]) for r in rows]) * scale
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        return f"mean {v.mean():8.4f}   std {sd:7.4f}   min {v.min():8.4f}   median {np.median(v):8.4f}   max {v.max():8.4f}"

    errors = np.asarray([int(r["test_errors"]) for r in rows])
    n_test = int(rows[0]["test_samples"])
    dist = ", ".join(f"{k} wrong: {int((errors == k).sum())}x" for k in sorted(set(errors.tolist())))
    summary = "\n".join([
        f"{len(rows)} independent runs (seeds {seeds[0]}..{seeds[-1]}), each with its own stratified split and initial weights",
        f"settings per run: {base.describe().rsplit(', seed', 1)[0]}",
        "",
        f"test accuracy  [%]: {stats('test_acc', 100.0)}",
        f"train accuracy [%]: {stats('train_acc', 100.0)}",
        f"test loss         : {stats('test_loss')}",
        f"train loss        : {stats('train_loss')}",
        "",
        f"misclassified test samples per run (of {n_test}), number of runs: {dist}",
        "",
        f"confusion matrix summed over all runs ({int(total.sum())} test predictions):",
        format_confusion(total, ds.classes),
        "",
        format_class_metrics(total, ds.classes),
    ])
    return rows, total, summary
