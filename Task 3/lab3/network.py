"""Fully connected feed-forward network: ReLU hidden layers, softmax output, cross-entropy loss.

Everything is written by hand with NumPy matrices: the forward pass, backpropagation and the weight
update.  According to the assignment there is

* no regularisation  - the loss is the plain cross-entropy (no weight decay, dropout, early stopping, ...),
* no optimiser       - plain gradient descent with a constant learning rate (no momentum, Adam, schedules, ...),
* no batching        - the whole training set goes through the network at once, one weight update per epoch.

Notation (one row of a matrix = one sample, N samples):

    A0 = X                               input                    (N, n_in)
    Zl = A(l-1) @ Wl + bl                pre-activation of layer l
    Al = relu(Zl)                        hidden layers
    P  = softmax(ZL)                     output layer             (N, n_classes), rows sum to 1
    L  = -1/N * sum_i sum_k Y_ik * log(P_ik)                      cross-entropy, Y one-hot
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------- functions
def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(z.dtype)


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax.  Subtracting the row maximum does not change the result and avoids overflow in exp."""
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(p: np.ndarray, y_onehot: np.ndarray) -> float:
    """Mean categorical cross-entropy of the predicted probabilities ``p`` against one-hot targets."""
    return float(-np.sum(y_onehot * np.log(np.clip(p, 1e-12, 1.0))) / p.shape[0])


# ------------------------------------------------------------------------------ history
@dataclass
class History:
    """Loss / accuracy after every epoch (index 0 = the randomly initialised network before training)."""
    epoch: List[int] = field(default_factory=list)
    train_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    test_loss: List[float] = field(default_factory=list)
    test_acc: List[float] = field(default_factory=list)

    def rows(self) -> List[dict]:
        has_test = bool(self.test_loss)
        out = []
        for i, e in enumerate(self.epoch):
            row = {"epoch": e, "train_loss": f"{self.train_loss[i]:.6f}", "train_acc": f"{self.train_acc[i]:.6f}"}
            if has_test:
                row.update(test_loss=f"{self.test_loss[i]:.6f}", test_acc=f"{self.test_acc[i]:.6f}")
            out.append(row)
        return out


# ------------------------------------------------------------------------------ network
class NeuralNetwork:
    """``layer_sizes = [n_inputs, hidden 1, hidden 2, n_classes]`` (any number of hidden layers works)."""

    def __init__(self, layer_sizes: Sequence[int], seed: Optional[int] = 0):
        if len(layer_sizes) < 2 or any(int(n) < 1 for n in layer_sizes):
            raise ValueError("layer_sizes needs at least an input and an output size, all >= 1")
        self.layer_sizes = [int(n) for n in layer_sizes]
        rng = np.random.default_rng(seed)
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        n_layers = len(self.layer_sizes) - 1
        for l, (n_in, n_out) in enumerate(zip(self.layer_sizes[:-1], self.layer_sizes[1:])):
            # He initialisation for the layers followed by ReLU, Glorot for the softmax layer:
            # keeps the size of the signal roughly constant from layer to layer at the start.
            scale = np.sqrt(2.0 / n_in) if l < n_layers - 1 else np.sqrt(2.0 / (n_in + n_out))
            self.weights.append(rng.normal(0.0, scale, size=(n_in, n_out)))
            self.biases.append(np.zeros(n_out))

    # ------------------------------------------------------------------ description
    @property
    def n_parameters(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))

    def describe(self) -> str:
        parts = [f"input({self.layer_sizes[0]})"]
        for l, n in enumerate(self.layer_sizes[1:], start=1):
            last = l == len(self.layer_sizes) - 1
            parts.append(f"dense({n}, {'softmax' if last else 'relu'})")
        return " -> ".join(parts) + f"   [{self.n_parameters} trainable parameters]"

    # ---------------------------------------------------------------------- forward
    def forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Return ``(activations, pre_activations)``: ``activations[0]`` is X, ``activations[-1]`` the class probabilities."""
        activations = [np.asarray(X, dtype=np.float64)]
        pre_activations = []
        last = len(self.weights) - 1
        for l, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ w + b
            pre_activations.append(z)
            activations.append(softmax(z) if l == last else relu(z))
        return activations, pre_activations

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(np.atleast_2d(X))[0][-1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def loss(self, X: np.ndarray, y_onehot: np.ndarray) -> float:
        return cross_entropy(self.predict_proba(X), y_onehot)

    def evaluate(self, X: np.ndarray, y_onehot: np.ndarray) -> Tuple[float, float]:
        """(cross-entropy, accuracy)."""
        p = self.predict_proba(X)
        return cross_entropy(p, y_onehot), float(np.mean(np.argmax(p, axis=1) == np.argmax(y_onehot, axis=1)))

    # --------------------------------------------------------------------- backward
    def backward(self, activations: List[np.ndarray], pre_activations: List[np.ndarray],
                 y_onehot: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Backpropagation: gradients of the mean cross-entropy with respect to every weight matrix and bias vector.

        Softmax together with cross-entropy gives the simple output error  dL/dZL = (P - Y) / N.
        Going backwards through layer l:

            dL/dWl     = A(l-1)^T @ dL/dZl
            dL/dbl     = column sums of dL/dZl
            dL/dA(l-1) = dL/dZl @ Wl^T
            dL/dZ(l-1) = dL/dA(l-1) * relu'(Z(l-1))
        """
        n = y_onehot.shape[0]
        grads_w: List[np.ndarray] = [np.empty(0)] * len(self.weights)
        grads_b: List[np.ndarray] = [np.empty(0)] * len(self.biases)
        delta = (activations[-1] - y_onehot) / n
        for l in range(len(self.weights) - 1, -1, -1):
            grads_w[l] = activations[l].T @ delta
            grads_b[l] = delta.sum(axis=0)
            if l > 0:
                delta = (delta @ self.weights[l].T) * relu_derivative(pre_activations[l - 1])
        return grads_w, grads_b

    # ------------------------------------------------------------------------ train
    def train_step(self, X: np.ndarray, y_onehot: np.ndarray, learning_rate: float) -> None:
        """One step of plain gradient descent on the given samples:  theta <- theta - learning_rate * dL/dtheta."""
        activations, pre_activations = self.forward(X)
        grads_w, grads_b = self.backward(activations, pre_activations, y_onehot)
        for l in range(len(self.weights)):
            self.weights[l] -= learning_rate * grads_w[l]
            self.biases[l] -= learning_rate * grads_b[l]

    def fit(self, X: np.ndarray, y_onehot: np.ndarray, epochs: int, learning_rate: float,
            X_test: Optional[np.ndarray] = None, y_test_onehot: Optional[np.ndarray] = None,
            log: Optional[Callable[[str], None]] = None, log_every: int = 100) -> History:
        """Full-batch gradient descent: every epoch is one forward + backward pass over the whole training set.

        The test set (if given) is only *measured* after each epoch for the learning curves - it never
        influences the weights or the moment at which training stops.
        """
        with_test = X_test is not None and y_test_onehot is not None
        hist = History()

        def record(epoch: int) -> None:
            tr_loss, tr_acc = self.evaluate(X, y_onehot)
            hist.epoch.append(epoch)
            hist.train_loss.append(tr_loss)
            hist.train_acc.append(tr_acc)
            msg = f"epoch {epoch:>5}   train loss {tr_loss:.4f}  acc {tr_acc * 100:6.2f}%"
            if with_test:
                te_loss, te_acc = self.evaluate(X_test, y_test_onehot)
                hist.test_loss.append(te_loss)
                hist.test_acc.append(te_acc)
                msg += f"   |   test loss {te_loss:.4f}  acc {te_acc * 100:6.2f}%"
            if log is not None and (epoch % max(1, log_every) == 0 or epoch == epochs):
                log(msg)

        record(0)
        for epoch in range(1, epochs + 1):
            self.train_step(X, y_onehot, learning_rate)
            record(epoch)
        return hist

    # ------------------------------------------------------------------- persistence
    def save(self, path: Path, **extra: np.ndarray) -> None:
        """Store the weights (plus anything in ``extra``, e.g. the standardisation statistics) in an ``.npz`` file."""
        arrays = {"layer_sizes": np.asarray(self.layer_sizes)}
        for l, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{l}"] = w
            arrays[f"b{l}"] = b
        arrays.update(extra)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> Tuple["NeuralNetwork", dict]:
        """Return the network and a dict with the extra arrays that were saved along with it."""
        with np.load(path, allow_pickle=False) as data:
            net = cls(data["layer_sizes"].tolist(), seed=0)
            n_layers = len(net.weights)
            net.weights = [data[f"W{l}"] for l in range(n_layers)]
            net.biases = [data[f"b{l}"] for l in range(n_layers)]
            known = {"layer_sizes"} | {f"W{l}" for l in range(n_layers)} | {f"b{l}" for l in range(n_layers)}
            extra = {k: data[k] for k in data.files if k not in known}
        return net, extra


# ---------------------------------------------------------------------- gradient check
def gradient_check(net: NeuralNetwork, X: np.ndarray, y_onehot: np.ndarray, eps: float = 1e-6) -> Tuple[float, float, int]:
    """Compare backpropagation with central finite differences  (L(theta + eps) - L(theta - eps)) / (2 eps).

    Every single parameter is perturbed.  Returns ``(relative error, largest absolute difference, number of
    parameters)`` where the relative error is  ||numeric - analytic|| / (||numeric|| + ||analytic||)  over the
    whole gradient vector; values around 1e-7 or smaller mean that the hand-written backward pass computes
    the true gradient (a wrong formula typically gives 1e-2 ... 1).
    """
    activations, pre_activations = net.forward(X)
    grads_w, grads_b = net.backward(activations, pre_activations, y_onehot)
    numeric: List[float] = []
    analytic: List[float] = []
    for params, grads in list(zip(net.weights, grads_w)) + list(zip(net.biases, grads_b)):
        for idx in np.ndindex(params.shape):
            old = params[idx]
            params[idx] = old + eps
            plus = net.loss(X, y_onehot)
            params[idx] = old - eps
            minus = net.loss(X, y_onehot)
            params[idx] = old
            numeric.append((plus - minus) / (2.0 * eps))
            analytic.append(float(grads[idx]))
    num, ana = np.asarray(numeric), np.asarray(analytic)
    denom = np.linalg.norm(num) + np.linalg.norm(ana)
    rel = float(np.linalg.norm(num - ana) / denom) if denom > 0 else 0.0
    return rel, float(np.max(np.abs(num - ana))), len(numeric)
