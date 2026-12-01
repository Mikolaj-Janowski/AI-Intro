# Laboratory 3 - a simple neural network that classifies iris plants

Implementation of the exercise of `IAI_3.docx`: a neural network that predicts the class of an iris
plant (*setosa*, *versicolor*, *virginica*) from its four measurements (sepal length, sepal width,
petal length, petal width).

* **2 hidden layers**, all layers **fully connected**
* **ReLU** activation in the hidden layers, **softmax** in the output layer
* **no regularisation, no optimiser, no batching** - plain gradient descent with a constant learning
  rate, the whole training set is used for every weight update

The network is written from scratch with NumPy matrices - forward pass, backpropagation and the
weight update are in `lab3/network.py`; no machine-learning library is used. `matplotlib` is
optional and only used for the figures.

```
main.py                 command-line interface (data / train / predict / repeat / gradcheck)
commands.txt            every option of every subcommand
DOCUMENTATION.md        full walkthrough: the concepts from zero and every function with its code
data/iris.data          the Iris data set (unmodified file from the UCI Machine Learning Repository)
lab3/data.py            reader, stratified train/test split, standardisation, one-hot encoding
lab3/network.py         the neural network: forward pass, backpropagation, gradient descent, gradient check
lab3/experiment.py      one experiment (split -> train -> evaluate), repeated runs, text reports
lab3/plotting.py        learning curves, confusion matrix
results/                output of the runs described below (reports, CSV, figures, the trained model)
```

## Quick start

```powershell
pip install -r requirements.txt          # numpy (+ matplotlib for the figures)
python main.py data                      # the data set
python main.py train                     # train one network (<1 s), test it, save model + figures
python main.py predict 5.1 3.5 1.4 0.2   # classify one plant with the saved model
python main.py repeat                    # 30 runs with different seeds: mean and spread of the accuracy
python main.py gradcheck                 # check the hand-written backpropagation numerically
```

All options are listed in `commands.txt`.

---

## 1. Data (`lab3/data.py`)

`data/iris.data` is Fisher's Iris data set as published by the UCI Machine Learning Repository
(<https://archive.ics.uci.edu/dataset/53/iris>): 150 plants, 50 of each class, four measurements in
centimetres. `python main.py data` prints:

```
Iris data set: 150 samples, 4 features, 3 classes
classes : setosa (50), versicolor (50), virginica (50)

feature [cm]      min   mean    max    std         mean setosa  mean versicolor   mean virginica
sepal length     4.30   5.84   7.90   0.83                5.01             5.94             6.59
sepal width      2.00   3.05   4.40   0.43                3.42             2.77             2.97
petal length     1.00   3.76   6.90   1.76                1.46             4.26             5.55
petal width      0.10   1.20   2.50   0.76                0.24             1.33             2.03
```

Preparation of the data:

* **Train / test split** - stratified and random: 80 % of every class for training (120 plants),
  20 % for testing (30 plants, 10 per class). The test plants are never used to compute a gradient.
* **Standardisation** - every feature is shifted and scaled to mean 0 and standard deviation 1,
  with the mean and deviation of the *training* set only. This is preprocessing of the inputs, not
  a regularisation or optimisation technique; it can be switched off with `--no-standardize`
  (section 5 shows what happens then).
* **One-hot targets** - class `k` becomes a vector with a 1 at position `k`, e.g. versicolor = `[0, 1, 0]`.

## 2. The network (`lab3/network.py`)

```
input (4)  ->  dense (8, ReLU)  ->  dense (8, ReLU)  ->  dense (3, softmax)        139 parameters
```

The sizes of the two hidden layers are a free choice (`--hidden H1 H2`, default 8 and 8); the input
has to have 4 neurons (measurements) and the output 3 (classes).

**Forward pass.** One row of a matrix is one plant, `N` plants at once:

```
A0 = X
Z1 = A0 @ W1 + b1      A1 = relu(Z1)        relu(z) = max(z, 0)
Z2 = A1 @ W2 + b2      A2 = relu(Z2)
Z3 = A2 @ W3 + b3      P  = softmax(Z3)     softmax(z)_k = exp(z_k) / sum_j exp(z_j)
```

Row `i` of `P` contains the three class probabilities of plant `i` (they sum to 1); the predicted
class is the one with the highest probability.

**Loss.** Categorical cross-entropy against the one-hot targets `Y`, averaged over the plants:
`L = -1/N * sum_i sum_k Y_ik * log(P_ik)`. Nothing else is added to it (no weight penalty).

**Backpropagation.** Softmax combined with cross-entropy gives a very simple error of the output
layer, and each earlier layer gets its error from the next one through the chain rule:

```
dZ3 = (P - Y) / N
dW3 = A2^T @ dZ3       db3 = column sums of dZ3       dZ2 = (dZ3 @ W3^T) * relu'(Z2)
dW2 = A1^T @ dZ2       db2 = column sums of dZ2       dZ1 = (dZ2 @ W2^T) * relu'(Z1)
dW1 = A0^T @ dZ1       db1 = column sums of dZ1                 relu'(z) = 1 if z > 0 else 0
```

**Training.** Plain gradient descent: `W <- W - learning_rate * dW`, `b <- b - learning_rate * db`
with a constant learning rate (default 0.1). One epoch = one forward pass + one backward pass over
all 120 training plants + one update; default 500 epochs.

**Initial weights.** Random, normally distributed with standard deviation `sqrt(2 / n_in)` in the
ReLU layers (He initialisation) and `sqrt(2 / (n_in + n_out))` in the softmax layer (Glorot); the
biases start at 0. The weights must not start at zero - all neurons of a layer would then compute
the same thing and receive the same update forever.

### How the requirements of the assignment are met

| requirement | implementation |
|---|---|
| predicts the class of an iris plant from its parameters | 4 inputs -> 3 class probabilities; `python main.py predict SL SW PL PW` |
| 2 hidden layers | `[4, H1, H2, 3]`, the command line always takes exactly two hidden sizes |
| fully connected layers | every layer is `A @ W + b` with a full weight matrix |
| ReLU activation, softmax in the output layer | `relu` after layers 1 and 2, `softmax` after layer 3 |
| no regularisation | loss = cross-entropy only; no weight decay, dropout or early stopping - training always runs the full number of epochs |
| no optimisation | plain gradient descent with a constant learning rate; no momentum, Adam or learning-rate schedule |
| no batching | the whole training set goes through the network at once (full-batch gradient descent), there are no mini-batches |

## 3. Is the backpropagation correct? (`python main.py gradcheck`)

Because the gradients are derived and coded by hand, they are compared with numerical derivatives:
each of the 139 parameters is changed by `+eps` and `-eps` and `(L(+eps) - L(-eps)) / (2 eps)` is
compared with the value from backpropagation.

```
network : input(4) -> dense(8, relu) -> dense(8, relu) -> dense(3, softmax)   [139 trainable parameters]
data    : 120 training samples, eps = 1e-06
checked : 139 parameters (every weight and bias)
relative error ||numeric - analytic|| / (||numeric|| + ||analytic||) = 2.875e-10
largest absolute difference of a single derivative               = 2.592e-10
backpropagation agrees with the numerical gradient
```

A wrong formula would give an error of the order of 0.01 - 1.

One detail: the check is done with small random biases instead of the zero biases used at the start
of training. With zero biases there can be plants for which the whole first hidden layer is
inactive; the second layer then receives a pre-activation of *exactly* 0, which is the kink of ReLU
where the derivative does not exist, so a numerical derivative taken there (the average of the
slopes 0 and 1) cannot agree with backpropagation, which uses `relu'(0) = 0`. Whether this happens
depends on the random initial weights: it does not for the network of seed 0, but it did for one
initialisation tried during development (21 of the 120 training plants), where the check then
reported an error of 0.02 that came only from the gradient of `b2`, while all other gradients agreed
to 1e-10. It is a property of the check, not an error in the gradients.

## 4. Results

### One run (`python main.py train`, seed 0) - `results/seed0_*`

Excerpt of the output (final report in `results/seed0_report.txt`, every epoch in `results/seed0_history.csv`):

```
epoch     0   train loss 1.6887  acc  11.67%   |   test loss 1.7608  acc  20.00%
epoch    50   train loss 0.3858  acc  87.50%   |   test loss 0.4590  acc  80.00%
epoch   100   train loss 0.2041  acc  95.00%   |   test loss 0.3003  acc  93.33%
epoch   200   train loss 0.0705  acc  97.50%   |   test loss 0.1378  acc  93.33%
epoch   300   train loss 0.0530  acc  97.50%   |   test loss 0.1425  acc  93.33%
epoch   400   train loss 0.0463  acc  97.50%   |   test loss 0.1600  acc  93.33%
epoch   500   train loss 0.0429  acc  97.50%   |   test loss 0.1795  acc  93.33%

training set: loss 0.0429, accuracy 97.50%
test set    : loss 0.1795, accuracy 93.33%  (28 of 30 correct)

true / predicted        setosa  versicolor   virginica
setosa                      10           0           0
versicolor                   0           9           1
virginica                    0           1           9

misclassified test samples (2 of 30):
line in file  sepal l. sepal w. petal l. petal w.   true        predicted     P(setosa)  P(versicolor)  P(virginica)
          78       6.7      3.0      5.0      1.7   versicolor  virginica         0.000          0.347         0.653
         107       4.9      2.5      4.5      1.7   virginica   versicolor        0.000          0.979         0.021
```

![learning curves](results/seed0_curves.png)

![confusion matrix](results/seed0_confusion.png)

Training 500 epochs takes about 0.15 s. The saved model can then be asked about any plant:

```
> python main.py predict 6.0 2.9 4.5 1.5
plant   : sepal length 6 cm, sepal width 2.9 cm, petal length 4.5 cm, petal width 1.5 cm
network : input(4) -> dense(8, relu) -> dense(8, relu) -> dense(3, softmax)   [139 trainable parameters]
  P(setosa    ) = 0.0001
  P(versicolor) = 0.9867
  P(virginica ) = 0.0132
predicted class: Iris versicolor
```

### 30 runs (`python main.py repeat`) - `results/repeat_*`

A test set of 30 plants can only give accuracies in steps of 3.3 percentage points, and the result
depends on which plants happen to land in it and on the random initial weights. The training was
therefore repeated 30 times (seeds 0..29), each time with a new split and new initial weights:

```
test accuracy  [%]: mean  95.0000   std  3.5826   min  86.6667   median  95.0000   max 100.0000
train accuracy [%]: mean  98.7778   std  0.7170   min  97.5000   median  99.1667   max 100.0000
test loss         : mean   0.1127   std  0.0734   min   0.0184   median   0.1033   max   0.3387
train loss        : mean   0.0400   std  0.0093   min   0.0207   median   0.0403   max   0.0536

misclassified test samples per run (of 30), number of runs: 0 wrong: 6x, 1 wrong: 9x, 2 wrong: 10x, 3 wrong: 4x, 4 wrong: 1x

confusion matrix summed over all runs (900 test predictions):
true / predicted        setosa  versicolor   virginica
setosa                     300           0           0
versicolor                   0         281          19
virginica                    0          26         274
```

![confusion matrix of 30 runs](results/repeat_confusion.png)

The network classifies **95.0 % of unseen plants correctly on average (standard deviation 3.6
points, 86.7 % in the worst and 100 % in the best of the 30 runs)**; the seed-0 run shown above
(93.3 %) is a slightly below-average one.

## 5. Observations

* **Setosa is never confused** (300 of 300): its petals are much smaller than those of the other
  two species, so it is separated by a wide margin. **All 45 errors are between versicolor and
  virginica**, whose measurements overlap - e.g. the misclassified versicolor in line 78 of the file
  (petal 5.0 x 1.7 cm) is larger than the misclassified virginica in line 107 (4.5 x 1.7 cm).
* **Overfitting is visible, as expected without regularisation.** In the seed-0 run the training
  loss keeps falling until the end, while the test loss reaches its minimum of 0.136 at epoch 230
  and then rises to 0.180: the network becomes more and more confident, also about the two test
  plants it gets wrong (the virginica in line 107 is called versicolor with probability 0.98). The
  test *accuracy* does not change in that phase (constant from epoch 100). On average the
  training accuracy is 98.8 % and the test accuracy 95.0 %. Stopping at the minimum of the test loss
  would be early stopping, i.e. a regularisation technique, and is deliberately not done.
* **Standardising the inputs matters for plain gradient descent.** With the raw centimetres
  (`python main.py repeat --no-standardize`) the mean test accuracy over the same 30 seeds drops
  from 95.0 % to 86.9 % (median 93.3 %), and 3 of the 30 runs (seeds 9, 19, 29) end at 33.3 % with
  a loss of exactly ln 3 = 1.0986. In these runs every neuron of the second hidden layer is
  inactive for all training plants within the first five epochs - in two of them right after the
  loss jumps *up* (to 7.7 and 9.8), which points to weight updates that are too large for the
  unscaled, all-positive inputs. An inactive ReLU outputs 0 and has gradient 0, so the layer can
  never recover ("dead ReLU") and the network answers 1/3 for every class regardless of the input.
* **The exact settings are not critical.** Mean test accuracy over the same 30 seeds with one
  setting changed: `--hidden 16 16` 93.9 %, `--lr 0.3` 94.7 %, `--epochs 2000` 94.6 %; all three
  together 93.9 % (with 100 % on the training set in every run). The differences from the default
  (95.0 %) are far smaller than the run-to-run standard deviation of about 3.6 points, so they say
  nothing about which setting is better - a bigger or longer-trained network fits the training set
  more exactly but does not classify unseen plants better. These variants are not stored in
  `results/`; any of them can be reproduced with `python main.py repeat ...`.

## Reproducibility

Every run is determined by `--seed` (it drives both the split and the initial weights through two
independent NumPy random streams), so the commands above reproduce the numbers in this file and in
`results/` exactly.
