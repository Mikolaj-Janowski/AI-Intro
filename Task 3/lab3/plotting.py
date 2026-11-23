"""Figures (optional - require matplotlib): learning curves and the confusion matrix."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from .network import History


def get_pyplot():
    """Return ``matplotlib.pyplot`` with a non-interactive backend, or ``None`` if not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:            # pragma: no cover - optional dependency
        return None


def plot_history(hist: History, path: Path, title: str = "") -> Optional[Path]:
    """Cross-entropy and accuracy on the training and the test set after every epoch."""
    plt = get_pyplot()
    if plt is None:
        return None
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax_loss.plot(hist.epoch, hist.train_loss, label="training set", color="tab:blue")
    if hist.test_loss:
        ax_loss.plot(hist.epoch, hist.test_loss, label="test set", color="tab:orange")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("epoch (= one gradient-descent step on the whole training set)")
    ax_loss.set_ylabel("cross-entropy loss (log scale)")
    ax_loss.set_title("Loss")
    ax_loss.grid(True, which="both", alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(hist.epoch, [a * 100 for a in hist.train_acc], label="training set", color="tab:blue")
    if hist.test_acc:
        ax_acc.plot(hist.epoch, [a * 100 for a in hist.test_acc], label="test set", color="tab:orange")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy [%]")
    ax_acc.set_ylim(0, 101)
    ax_acc.set_title("Accuracy")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(loc="lower right")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_confusion(matrix: np.ndarray, classes: List[str], path: Path, title: str = "") -> Optional[Path]:
    """``matrix[i, j]`` = number of samples of true class i predicted as class j."""
    plt = get_pyplot()
    if plt is None:
        return None
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", fontsize=13,
                    color="white" if matrix[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
