"""Command-line entry point for laboratory 3 - a simple neural network that classifies iris plants.

    python main.py data                         show the data set
    python main.py train     [options]          train one network, evaluate it on the test set, save model + figures
    python main.py predict   SL SW PL PW        classify one plant with the saved model (four measurements in cm)
    python main.py repeat    [--runs 30]        repeat the training with different seeds: mean / spread of the accuracy
    python main.py gradcheck                    verify the hand-written backpropagation against finite differences
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "iris.data"
DEFAULT_OUT = HERE / "results"


def _config(args: argparse.Namespace, seed=None):
    from lab3.experiment import TrainConfig
    if min(args.hidden) < 1:
        sys.exit("--hidden: both layers need at least one neuron")
    if args.epochs < 0 or args.lr <= 0:
        sys.exit("--epochs must be >= 0 and --lr > 0")
    return TrainConfig(hidden=(args.hidden[0], args.hidden[1]), epochs=args.epochs, learning_rate=args.lr,
                       test_fraction=args.test_size, standardize=not args.no_standardize,
                       seed=args.seed if seed is None else seed)


# --------------------------------------------------------------------------------- data
def cmd_data(args: argparse.Namespace) -> None:
    from lab3.data import load_iris
    ds = load_iris(Path(args.data))
    print(ds.summary())
    if args.all:
        print()
        print(f"{'#':>4}  " + "".join(f"{f:>14}" for f in ds.features) + "   class")
        for i in range(ds.n_samples):
            print(f"{i + 1:>4}  " + "".join(f"{v:>14.1f}" for v in ds.X[i]) + f"   {ds.classes[ds.y[i]]}")


# -------------------------------------------------------------------------------- train
def cmd_train(args: argparse.Namespace) -> None:
    import numpy as np
    from lab3.data import load_iris
    from lab3.experiment import format_result, train_once, write_csv
    from lab3.plotting import plot_confusion, plot_history

    ds = load_iris(Path(args.data))
    cfg = _config(args)
    print(ds.summary())
    print()
    print("settings: " + cfg.describe())
    res = train_once(ds, cfg, log=print, log_every=args.log_every)
    print()
    report = format_result(ds, res)
    print(report)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"seed{cfg.seed}"
    (out / f"{tag}_report.txt").write_text(report + "\n", encoding="utf-8")
    write_csv(out / f"{tag}_history.csv", res.history.rows())
    res.network.save(out / f"{tag}_model.npz", scaler_mean=res.scaler.mean, scaler_std=res.scaler.std,
                     classes=np.asarray(ds.classes), features=np.asarray(ds.features))
    print()
    print(f"written: {out / (tag + '_report.txt')}, {tag}_history.csv, {tag}_model.npz")
    if not args.no_plots:
        title = (f"{cfg.hidden[0]}+{cfg.hidden[1]} hidden neurons, learning rate {cfg.learning_rate:g}, seed {cfg.seed}: "
                 f"test accuracy {res.test_acc * 100:.1f}%")
        p1 = plot_history(res.history, out / f"{tag}_curves.png", title)
        p2 = plot_confusion(res.confusion, ds.classes, out / f"{tag}_confusion.png",
                            f"Test set ({len(res.test_idx)} samples)")
        print(f"plots  : {p1}, {p2}" if p1 else "matplotlib not installed - no plots")


# ------------------------------------------------------------------------------ predict
def cmd_predict(args: argparse.Namespace) -> None:
    import numpy as np
    from lab3.data import Standardizer
    from lab3.network import NeuralNetwork

    path = Path(args.model)
    if not path.exists():
        sys.exit(f"model file {path} not found - run 'python main.py train' first")
    net, extra = NeuralNetwork.load(path)
    scaler = Standardizer(extra["scaler_mean"], extra["scaler_std"])
    classes = [str(c) for c in extra["classes"]]
    features = [str(f) for f in extra["features"]]
    x = np.asarray([args.measurements], dtype=np.float64)
    if np.any(x <= 0):
        sys.exit("the measurements are lengths in cm and must be positive")
    proba = net.predict_proba(scaler.transform(x))[0]
    print("plant   : " + ", ".join(f"{f} {v:g} cm" for f, v in zip(features, x[0])))
    print("network : " + net.describe())
    for c, p in zip(classes, proba):
        print(f"  P({c:<10}) = {p:.4f}")
    print(f"predicted class: Iris {classes[int(np.argmax(proba))]}")


# ------------------------------------------------------------------------------- repeat
def cmd_repeat(args: argparse.Namespace) -> None:
    from lab3.data import load_iris
    from lab3.experiment import repeat, write_csv
    from lab3.plotting import plot_confusion

    if args.runs < 1:
        sys.exit("--runs must be >= 1")
    ds = load_iris(Path(args.data))
    cfg = _config(args, seed=0)
    rows, total, summary = repeat(ds, cfg, list(range(args.runs)), log=print)
    print()
    print(summary)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "repeat_runs.csv", rows)
    (out / "repeat_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print()
    print(f"written: {out / 'repeat_runs.csv'}, repeat_summary.txt")
    if not args.no_plots:
        p = plot_confusion(total, ds.classes, out / "repeat_confusion.png",
                           f"Test predictions summed over {args.runs} runs")
        print(f"plot   : {p}" if p else "matplotlib not installed - no plots")


# ---------------------------------------------------------------------------- gradcheck
def cmd_gradcheck(args: argparse.Namespace) -> None:
    import numpy as np
    from lab3.data import load_iris, one_hot
    from lab3.experiment import split_and_scale
    from lab3.network import NeuralNetwork, gradient_check

    ds = load_iris(Path(args.data))
    cfg = _config(args)
    train_idx, _, scaler, seed_init = split_and_scale(ds, cfg)
    x, y = scaler.transform(ds.X[train_idx]), one_hot(ds.y[train_idx], ds.n_classes)
    net = NeuralNetwork([ds.n_features, cfg.hidden[0], cfg.hidden[1], ds.n_classes], seed=seed_init)
    # The biases start at exactly 0.  A sample for which a whole hidden layer is inactive then gives the next
    # layer a pre-activation of exactly 0 - the kink of ReLU, where the derivative does not exist and finite
    # differences cannot be compared with anything.  Small random biases move every value off the kink.
    rng = np.random.default_rng(12345)
    net.biases = [rng.normal(0.0, 0.1, size=b.shape) for b in net.biases]
    rel, worst, n = gradient_check(net, x, y, eps=args.eps)
    print("network : " + net.describe())
    print(f"data    : {x.shape[0]} training samples, eps = {args.eps:g}")
    print(f"checked : {n} parameters (every weight and bias)")
    print(f"relative error ||numeric - analytic|| / (||numeric|| + ||analytic||) = {rel:.3e}")
    print(f"largest absolute difference of a single derivative               = {worst:.3e}")
    ok = rel < 1e-6
    print("backpropagation agrees with the numerical gradient" if ok else "MISMATCH - backpropagation is wrong")
    if not ok:
        sys.exit(1)


# ------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_data(sp):
        sp.add_argument("--data", default=str(DEFAULT_DATA), help="iris.data file (UCI format)")

    def add_model(sp, with_seed=True):
        sp.add_argument("--hidden", type=int, nargs=2, default=[8, 8], metavar=("H1", "H2"),
                        help="neurons in the two hidden layers")
        sp.add_argument("--epochs", type=int, default=500, help="gradient-descent steps (each on the whole training set)")
        sp.add_argument("--lr", type=float, default=0.1, help="learning rate (constant)")
        sp.add_argument("--test-size", type=float, default=0.2, help="fraction of the data kept for testing")
        sp.add_argument("--no-standardize", action="store_true", help="feed the raw centimetres to the network")
        if with_seed:
            sp.add_argument("--seed", type=int, default=0, help="seed of the split and of the initial weights")

    s = sub.add_parser("data", help="print the data set")
    add_data(s)
    s.add_argument("--all", action="store_true", help="print every sample")
    s.set_defaults(func=cmd_data)

    s = sub.add_parser("train", help="train and evaluate one network")
    add_data(s)
    add_model(s)
    s.add_argument("--log-every", type=int, default=50, help="progress line every N epochs")
    s.add_argument("--out", default=str(DEFAULT_OUT))
    s.add_argument("--tag", default=None, help="file name prefix for the outputs (default: seed<seed>)")
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("predict", help="classify one plant with a saved model")
    s.add_argument("measurements", type=float, nargs=4, metavar=("SEPAL_LENGTH", "SEPAL_WIDTH", "PETAL_LENGTH", "PETAL_WIDTH"),
                   help="the four measurements in cm")
    s.add_argument("--model", default=str(DEFAULT_OUT / "seed0_model.npz"), help="model written by 'train'")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("repeat", help="train with many seeds, report mean / spread of the accuracy")
    add_data(s)
    add_model(s, with_seed=False)
    s.add_argument("--runs", type=int, default=30, help="number of runs (seeds 0 .. runs-1)")
    s.add_argument("--out", default=str(DEFAULT_OUT))
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(func=cmd_repeat)

    s = sub.add_parser("gradcheck", help="compare backpropagation with finite differences")
    add_data(s)
    add_model(s)
    s.add_argument("--eps", type=float, default=1e-6, help="finite-difference step")
    s.set_defaults(func=cmd_gradcheck)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
