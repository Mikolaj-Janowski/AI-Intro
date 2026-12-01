# Laboratory 3 — Full Code Documentation

This document explains **everything** in `Task 3`: what the assignment asked for, what a neural
network is and how it learns, what every file is for, and **how the code of every function actually
works** — with the real code shown and walked through line by line.

It is written so that you can follow it with almost no programming or machine-learning background.
Every number that appears in an example was produced by running the real code; nothing is made up.

How to read it:

* Sections 1–3 give the background: the task, the ideas (neuron, layer, ReLU, softmax, loss,
  gradient descent, backpropagation) and the small amount of Python/NumPy needed to read the code.
* Sections 4–5 show the map of the project and how the pieces call each other.
* Sections 6–11 go through every file and every function, with the code.
* Section 8 computes one complete training step **by hand** on a tiny network, so you can check
  each formula with a calculator.
* Sections 12–14 follow a real plant through the trained network, explain how we know the program
  is correct, and explain every output file.
* Sections 15–18: reasons for the design decisions, how to run it, an index of every function, a glossary.

Contents:

1. What this project is supposed to do
2. Background from zero: what the words mean
3. The Python and NumPy used in this code
4. Folder map
5. Big picture: how the pieces work together
6. `lab3/data.py` — reading and preparing the data
7. `lab3/network.py` — the neural network (the heart of the project)
8. One training step computed by hand
9. `lab3/experiment.py` — one complete experiment, reports, repeated runs
10. `lab3/plotting.py` — the figures
11. `main.py` — the command line
12. One real plant followed through the trained network
13. How we know it works: the three checks and their results
14. The files in `results/`
15. Why it was done this way (questions and answers)
16. How to run it
17. Index of every function
18. Glossary

---

# 1. What this project is supposed to do

## 1.1 The assignment

`IAI_3.docx` contains one exercise:

> **Exercise 1 Simple neural network.** Implement a simple neural network that predicts the class of
> iris plant basing on its parameters. Use 2 hidden layers. The layers should be fully connected with
> RELu activation function, except for the output layer, which should use softmax function. No
> regularisation or optimalisation are needed. No batching is needed.

## 1.2 What the program does, in one paragraph

There is a famous table of 150 iris flowers. For each flower four lengths were measured with a ruler
(sepal length, sepal width, petal length, petal width, in centimetres) and a botanist wrote down
which of three species it is (*setosa*, *versicolor*, *virginica*). The program reads this table,
puts 30 flowers aside, and shows the other 120 to a neural network 500 times. Each time, the network
guesses the species of all 120 flowers, the program measures how wrong the guesses are, and nudges
the network's internal numbers so that the guesses become a little less wrong. Afterwards the
program asks the network about the 30 flowers it has **never seen** and counts how many it gets
right. On average (over 30 repetitions of the whole experiment) it gets **95.0 %** of unseen flowers
right. The trained network is saved to a file, and you can then type in the four measurements of any
flower and get the predicted species.

## 1.3 Each requirement and where it is fulfilled

| requirement in the assignment | how the code fulfils it | where |
|---|---|---|
| "predicts the class of iris plant basing on its parameters" | 4 numbers go in, 3 probabilities (one per species) come out, the highest wins | `NeuralNetwork.forward`, `cmd_predict` |
| "Use 2 hidden layers" | the network is built as `[4, H1, H2, 3]`: input, hidden 1, hidden 2, output | `train_once` in `experiment.py` |
| "fully connected" | every layer computes `A @ W + b` with a full weight matrix: every neuron is connected to every neuron of the previous layer | `NeuralNetwork.forward` |
| "RELu activation function" | `relu` is applied after hidden layer 1 and hidden layer 2 | `relu`, `NeuralNetwork.forward` |
| "output layer … softmax" | `softmax` is applied after the last layer | `softmax`, `NeuralNetwork.forward` |
| "No regularisation" | the loss is the plain cross-entropy and nothing else; training always runs the full number of epochs | `cross_entropy`, `NeuralNetwork.fit` |
| "No … optimalisation" | plain gradient descent with a constant learning rate: `weight = weight - learning_rate * gradient` | `NeuralNetwork.train_step` |
| "No batching" | all 120 training flowers go through the network together for every update; the data is never cut into small batches | `NeuralNetwork.fit` |

What the three "no …" phrases mean exactly is explained in section 2.12.

Two things were not dictated by the assignment and are my choices (reasons in section 15): the
network is written **by hand with NumPy** instead of using a ready-made library such as Keras, and
the inputs are **standardised** before they enter the network.

---

# 2. Background from zero: what the words mean

## 2.1 The data: samples, features, classes

* A **sample** is one flower = one line of the file `data/iris.data`, for example
  `5.1,3.5,1.4,0.2,Iris-setosa`.
* A **feature** is one measured property. There are four: sepal length, sepal width, petal length,
  petal width (a *sepal* is one of the green leaves under the flower, a *petal* is one of the
  coloured leaves).
* The **class** (also called *label* or *target*) is the species: setosa, versicolor or virginica.
  There are 50 flowers of each.

Inside the program the species are numbers: setosa = 0, versicolor = 1, virginica = 2.

## 2.2 What "learning" means here

Nobody tells the program a rule like "if the petal is shorter than 2.5 cm it is a setosa". Instead
the program has a formula with **139 adjustable numbers** in it (the *parameters*). With random
parameters the formula gives nonsense. *Training* means: change the 139 numbers little by little
until the formula gives the right species for the flowers whose species we know. The hope — which
we then test — is that the formula will also be right for flowers it has not seen. Assigning one of
several categories to an input is called **classification**.

## 2.3 A neuron

A neuron is a very small calculation. It receives some numbers (its *inputs*), multiplies each one
by its own **weight**, adds everything up, and adds one more number called the **bias**:

```
z = input1 * weight1 + input2 * weight2 + ... + bias
```

Example with two inputs 4.5 and 1.5, weights 0.8 and −0.5, bias 0.1:

```
z = 4.5 * 0.8 + 1.5 * (-0.5) + 0.1 = 3.6 - 0.75 + 0.1 = 2.95
```

A large positive weight means "this input pushes my output up strongly", a negative weight means
"this input pushes my output down", a weight near zero means "I ignore this input". The bias shifts
the result up or down regardless of the inputs. **The weights and biases are the adjustable numbers
that training changes.** The result `z` is called the *pre-activation*. It is then passed through an
*activation function* (section 2.5) to give the neuron's output, the *activation* `a`.

## 2.4 Layers and the network

* A **layer** is a group of neurons that all look at the same inputs, each with its own weights and bias.
* **Fully connected** (also called *dense*) means every neuron of a layer receives *all* outputs of
  the previous layer. Nothing is left out.
* A **network** is several layers in a row: the outputs of one layer are the inputs of the next.
* The **input layer** is not really a layer of neurons — it is just the 4 measurements.
* The **output layer** is the last one; here it has 3 neurons, one per species.
* **Hidden layers** are the ones in between. They are called hidden because you never see their
  values directly — they are intermediate results. The assignment asks for 2 of them; this program
  uses 8 neurons in each by default.

```
4 measurements --> [ 8 neurons, ReLU ] --> [ 8 neurons, ReLU ] --> [ 3 neurons, softmax ] --> 3 probabilities
   (input)            hidden layer 1          hidden layer 2            output layer
```

How many adjustable numbers is that? Each neuron has one weight per input plus one bias:

```
hidden layer 1:  8 neurons x 4 inputs = 32 weights  + 8 biases = 40
hidden layer 2:  8 neurons x 8 inputs = 64 weights  + 8 biases = 72
output layer  :  3 neurons x 8 inputs = 24 weights  + 3 biases = 27
                                                         total = 139
```

## 2.5 The activation function ReLU

**ReLU** ("rectified linear unit") is the rule: *if the number is negative, replace it by 0;
otherwise keep it.*

```
relu(z) = max(z, 0)          relu(-2) = 0     relu(-0.5) = 0     relu(0.5) = 0.5     relu(3) = 3
```

A neuron whose `z` is negative therefore outputs 0 — we say it is **inactive** for that flower.

Why is it needed? Without an activation function a layer only multiplies and adds. Two such layers
in a row can always be replaced by one single layer that multiplies and adds (multiplying and adding
twice is still just multiplying and adding). So a network of any depth would be no more capable
than one layer and could only draw straight dividing lines between the species. The "bend" in ReLU
at zero breaks this: different neurons switch on for different flowers, and the network can form
bent, piecewise boundaries.

## 2.6 The output function softmax

The three output neurons produce three arbitrary numbers, e.g. `2.0, 1.0, 0.1` (called *scores* or
*logits*). We want **probabilities**: three numbers between 0 and 1 that add up to 1. Softmax does
this in two steps: (1) replace each score by `e` raised to that score (`e` ≈ 2.718; this makes
everything positive and makes larger scores much larger), (2) divide each by the total.

```
scores          2.0      1.0      0.1
e^score         7.389    2.718    1.105        total = 11.213
divided         0.659    0.242    0.099        (sum = 1)
```

So this network would say: 65.9 % setosa, 24.2 % versicolor, 9.9 % virginica — and the prediction
is the class with the highest probability, setosa.

## 2.7 One-hot encoding

To compare the network's three probabilities with the truth, the truth is also written as three
numbers: 1 at the position of the correct species and 0 elsewhere.

```
setosa     = [1, 0, 0]
versicolor = [0, 1, 0]
virginica  = [0, 0, 1]
```

This is called *one-hot* (one position is "hot").

## 2.8 The loss: cross-entropy

To improve the network we need **one number that says how wrong it currently is**. That number is
the **loss**. For one flower the *cross-entropy* loss is

```
loss = -ln(probability that the network gave to the CORRECT species)
```

(`ln` is the natural logarithm.) Look at what this does:

| probability given to the correct species | loss = −ln(p) |
|---|---|
| 0.99 | 0.010 |
| 0.90 | 0.105 |
| 0.50 | 0.693 |
| 0.333 (pure guessing among 3) | 1.099 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |

Confident and right → loss near 0. Unsure → medium loss. Confident and **wrong** → very large loss.
The loss of the whole data set is the average over all flowers. Training = making this number small.
A useful reference: a network that knows nothing and says 1/3 for everything has loss
`ln 3 = 1.0986`.

## 2.9 Gradient descent and the learning rate

Imagine the loss as the height of a landscape, and the 139 parameters as your position in it. You
want to walk to the lowest point, but you are in fog: you can only feel the slope where you stand.
The sensible strategy: take a small step downhill, feel the slope again, repeat.

* The **gradient** is the slope: for every one of the 139 parameters it says "if you increase this
  parameter a tiny bit, the loss changes by this much". Positive gradient = increasing the parameter
  makes things worse.
* **Gradient descent**: move every parameter a little in the direction that makes the loss smaller,
  i.e. against its gradient:

```
new value = old value - learning_rate * gradient
```

* The **learning rate** is the step length (0.1 in this program).

A one-parameter example. Let the loss be `L(w) = (w - 3)²`; its lowest point is obviously `w = 3`,
and its slope is `2 * (w - 3)`. Start at `w = 0` with learning rate 0.1:

```
w = 0      slope = -6      new w = 0     - 0.1 * (-6)    = 0.6
w = 0.6    slope = -4.8    new w = 0.6   - 0.1 * (-4.8)  = 1.08
w = 1.08   slope = -3.84   new w = 1.08  - 0.1 * (-3.84) = 1.464      ... approaches 3
```

If the learning rate is too large the steps overshoot: with 1.1 the same example gives
`0 → 6.6 → -1.32 → 8.184`, getting further from 3 every time. If it is too small, training takes
forever. "Plain" gradient descent means exactly the formula above and nothing more.

## 2.10 Backpropagation

Gradient descent needs the gradient: 139 slopes. **Backpropagation** is the method that computes all
of them at once. It starts at the output ("the probability for versicolor was too low by 0.64") and
works **backwards** layer by layer, asking at each step: "how much did each neuron of the previous
layer contribute to this error, and through which weights?" Mathematically it is the *chain rule*
of derivatives applied repeatedly. Section 7.9 shows the formulas and the code, and section 8
computes an example by hand.

The two halves of every training step are therefore:

* **forward pass**: put the flowers in, compute layer after layer, get the probabilities;
* **backward pass**: compute the gradient from the output back to the input, then update the parameters.

## 2.11 Epoch, training set, test set, accuracy, overfitting

* An **epoch** is one pass over the training data. In this program one epoch = one forward pass +
  one backward pass + one update, using all 120 training flowers. The default is 500 epochs.
* The **training set** (120 flowers, 80 %) is what the network learns from.
* The **test set** (30 flowers, 20 %) is locked away during learning and only used to measure how
  good the network is on flowers it has never seen. This is the honest measure: a student who has
  memorised the answers to last year's exam should be tested on a new exam.
* **Accuracy** = fraction of flowers classified correctly (28 of 30 = 93.33 %).
* **Overfitting** = the network starts to learn the peculiarities of the 120 training flowers
  instead of general rules: the result on the training set keeps improving while the result on the
  test set stops improving or gets worse.
* A **confusion matrix** is a table that shows, for each true species, how many flowers were
  predicted as each species. The diagonal holds the correct predictions.

## 2.12 What "no regularisation", "no optimisation", "no batching" mean

* **Regularisation** = extra tricks against overfitting: penalising large weights ("weight decay"),
  randomly switching neurons off during training ("dropout"), stopping the training when the test
  result stops improving ("early stopping"). *None of these is in the code.*
* **Optimisation** (in the sense of *optimisers*) = cleverer versions of gradient descent that adapt
  the step: momentum, RMSProp, Adam, learning-rate schedules. *None of these is in the code*; the
  step is always `learning_rate * gradient` with a constant learning rate.
* **Batching** = cutting the training set into small groups (mini-batches, e.g. 16 flowers) and
  updating the parameters after each group. *This is not done*: all 120 flowers are used for every
  update ("full-batch" gradient descent). The gradient is the average over all of them.

## 2.13 Standardisation

The four measurements have different sizes (sepal length is around 5.8 cm, petal width around
1.2 cm). Before they enter the network each feature is shifted and scaled so that, over the training
flowers, its average is 0 and its spread (standard deviation) is 1:

```
standardised value = (value - average of that feature) / standard deviation of that feature
```

This does not change what information is in the data, only the units. It makes plain gradient
descent much better behaved (section 15 shows what happens without it).

## 2.14 Random seed

The program uses random numbers in two places: to choose which 30 flowers become the test set, and
to choose the starting weights. A computer's "random" numbers come from a formula that is started
from a number called the **seed**. The same seed always gives the same sequence, so a run with
`--seed 0` gives exactly the same result every time, on every computer. A different seed gives a
different split and different starting weights.

---

# 3. The Python and NumPy used in this code

Only what is needed to read the code below.

## 3.1 Plain Python

```python
def add(a, b):          # "def" defines a function named add with two inputs
    return a + b        # "return" hands the result back to whoever called it

numbers = [3, 1, 2]     # a list
numbers[0]              # 3     - counting starts at 0
numbers[-1]             # 2     - a negative index counts from the end
numbers[1:]             # [1, 2]  - "slice": from position 1 to the end
numbers[:-1]            # [3, 1]  - everything except the last

for n in numbers:       # a loop: the indented lines run once per element
    print(n)

squares = [n * n for n in numbers]      # "list comprehension": build a list in one line -> [9, 1, 4]

for i, n in enumerate(numbers):         # enumerate gives position and element: (0, 3), (1, 1), (2, 2)
    ...
for a, b in zip([1, 2], ["x", "y"]):    # zip walks through two lists side by side: (1, "x"), (2, "y")
    ...

name = "setosa"
f"class {name} has {50} flowers"        # f-string: text with values inserted -> "class setosa has 50 flowers"
f"{3.14159:.2f}"                        # format: 2 decimals -> "3.14"
f"{'ab':>6}"                            # right-aligned in 6 characters -> "    ab"   (:<6 = left-aligned)
```

* `import numpy as np` loads the NumPy library and calls it `np`.
* `x: float`, `-> str`, `List[int]`, `Optional[...]` are **type hints**: notes for the reader saying
  what kind of value is expected. Python ignores them when running.
* A **class** is a blueprint for objects that bundle data and functions. Functions inside a class
  are called *methods*; their first parameter `self` is the object itself. `__init__` is the method
  that runs when a new object is created.
* `@dataclass` above a class means "this class is mainly a bundle of named values"; Python then
  writes the `__init__` for you.
* `@property` above a method lets you use it without brackets, like a value (`ds.n_samples`
  instead of `ds.n_samples()`).
* `@classmethod` above a method means it is called on the class itself and usually creates a new
  object (`Standardizer.fit(X)` creates a `Standardizer`).
* A text in triple quotes `"""..."""` directly under a `def` or `class` line is a *docstring*: a
  description for the reader.

## 3.2 NumPy arrays

NumPy provides the **array**: a table of numbers on which arithmetic works on all elements at once.
A table with rows and columns is a *2-D array* or **matrix**; a simple list of numbers is a *1-D
array* or **vector**. The **shape** is the size: `(120, 4)` means 120 rows and 4 columns.

```python
A = np.array([[1, 2, 3],
              [4, 5, 6]])       # shape (2, 3): 2 rows, 3 columns

A[0]            # [1, 2, 3]      row 0
A[:, 1]         # [2, 5]         column 1   (":" means "all rows")
A[1, 2]         # 6              row 1, column 2
A * 2           # every element doubled
A > 2           # [[False, False, True], [True, True, True]]   a table of yes/no
A[A > 2]        # [3, 4, 5, 6]   "boolean mask": only the elements where the answer is yes

A.sum(axis=0)   # [5, 7, 9]      axis=0 -> go DOWN the rows: one result per column
A.sum(axis=1)   # [6, 15]        axis=1 -> go ACROSS the columns: one result per row
A.sum(axis=1, keepdims=True)    # [[6], [15]]  same, but kept as a column (shape (2, 1))
A.T             # transpose: rows become columns -> shape (3, 2)
np.argmax([0.1, 0.7, 0.2])      # 1    the POSITION of the largest element
```

**Broadcasting**: when a matrix and a vector are combined, NumPy applies the vector to every row.

```python
np.array([[7, -1], [16, -1]]) + np.array([10, 20])    # [[17, 19], [26, 19]]
```

**Matrix multiplication** is written `@`. `A @ W` takes every row of `A` and every column of `W`,
multiplies them element by element and adds up. With `A` of shape `(2, 3)` and `W` of shape `(3, 2)`:

```
A = [[1, 2, 3],        W = [[1,  0],
     [4, 5, 6]]             [0,  1],
                            [2, -1]]

A @ W = [[1*1 + 2*0 + 3*2,   1*0 + 2*1 + 3*(-1)],  =  [[ 7, -1],
         [4*1 + 5*0 + 6*2,   4*0 + 5*1 + 6*(-1)]]      [16, -1]]
```

The rule for shapes: `(rows, k) @ (k, columns)` gives `(rows, columns)`; the two inner numbers must
be equal.

**This is exactly what a layer of neurons computes.** If each row of `A` is one flower (its 3 input
values) and each column of `W` holds the 3 weights of one neuron, then `A @ W` contains, for every
flower (row) and every neuron (column), the sum "input × weight". One `@` computes all neurons for
all flowers at once. Adding the bias vector with `+ b` (broadcasting) completes the neuron formula
of section 2.3. That is the reason the whole network can be written with a handful of matrix
operations.

---

# 4. Folder map

```
Task 3/
  main.py                 what you run from the terminal; turns typed commands into function calls
  commands.txt            list of all commands and options
  requirements.txt        libraries needed: numpy (required), matplotlib (only for figures)
  README.md               shorter overview + results
  DOCUMENTATION.md        this file
  data/
    iris.data             the 150 flowers, unmodified file from the UCI Machine Learning Repository
  lab3/                   the actual program (a Python "package" = folder of code files)
    __init__.py           marks the folder as a package; contains only a one-line description
    data.py               read the file, split into training/test, standardise, one-hot
    network.py            THE NEURAL NETWORK: forward pass, backpropagation, gradient descent, gradient check
    experiment.py         one full experiment (split -> train -> evaluate), text reports, repeated runs
    plotting.py           the two kinds of figures
  results/                everything the runs produced (section 14)
```

The split into files follows one idea: **`network.py` knows nothing about flowers.** It only knows
matrices of numbers. `data.py` knows about the flower file but nothing about networks.
`experiment.py` connects the two. `main.py` only deals with what the user typed and with printing
and saving. `plotting.py` only draws.

---

# 5. Big picture: how the pieces work together

## 5.1 What happens when you type `python main.py train`

```
main()                                         main.py
 └─ build_parser() reads the words typed after "main.py" -> args
 └─ cmd_train(args)                            main.py
     ├─ load_iris("data/iris.data")            data.py        -> Dataset: X (150 x 4 numbers), y (150 class numbers)
     ├─ _config(args)                          main.py        -> TrainConfig: 8+8 neurons, 500 epochs, rate 0.1, 20 % test, seed 0
     ├─ train_once(ds, cfg)                    experiment.py
     │    ├─ split_and_scale(ds, cfg)          experiment.py
     │    │    ├─ stratified_split(...)        data.py        -> which 120 rows train, which 30 rows test
     │    │    └─ Standardizer.fit(...)        data.py        -> average and spread of each feature (training rows only)
     │    ├─ scaler.transform(...)             data.py        -> standardised inputs
     │    ├─ one_hot(...)                      data.py        -> correct answers as rows of 0/1
     │    ├─ NeuralNetwork([4, 8, 8, 3])       network.py     -> 139 random starting parameters
     │    ├─ net.fit(...)                      network.py     -> 500 times:
     │    │    └─ train_step(...)                                  forward()  -> probabilities
     │    │                                                        backward() -> gradient
     │    │                                                        parameters -= 0.1 * gradient
     │    │       + evaluate() after every epoch -> History (loss and accuracy curves)
     │    ├─ net.predict_proba(test inputs)    network.py     -> probabilities for the 30 unseen flowers
     │    └─ confusion_matrix(...)             experiment.py  -> 3 x 3 table of true vs predicted
     ├─ format_result(ds, res)                 experiment.py  -> the text report
     ├─ write report .txt, history .csv        experiment.py (write_csv)
     ├─ net.save(... .npz)                     network.py     -> the trained network as a file
     └─ plot_history(...), plot_confusion(...) plotting.py    -> two .png figures
```

## 5.2 The other commands

* `python main.py data` → `cmd_data` → `load_iris` → `Dataset.summary()` → print.
* `python main.py predict 6.0 2.9 4.5 1.5` → `cmd_predict` → `NeuralNetwork.load` (read the saved
  file) → `Standardizer.transform` (same scaling as in training) → `predict_proba` → print the three
  probabilities and the winner. No training happens.
* `python main.py repeat` → `cmd_repeat` → `repeat(...)`, which simply calls `train_once` 30 times
  with seeds 0, 1, …, 29 and then computes the average, spread, etc.
* `python main.py gradcheck` → `cmd_gradcheck` → `gradient_check(...)`, which compares the gradient
  from `backward()` with a slow but obviously correct numerical estimate.

## 5.3 The shapes of everything during training

`N` = number of flowers going through at once (120 in training). A row is always a flower.

| name in code | meaning | shape | example value of shape |
|---|---|---|---|
| `X` = `A0` | standardised inputs | (N, 4) | (120, 4) |
| `W1` (`weights[0]`) | weights of hidden layer 1 | (4, 8) | row = input feature, column = neuron |
| `b1` (`biases[0]`) | biases of hidden layer 1 | (8,) | one per neuron |
| `Z1`, `A1` | pre-activations / activations of hidden layer 1 | (N, 8) | (120, 8) |
| `W2`, `b2` | hidden layer 2 | (8, 8), (8,) | |
| `Z2`, `A2` | hidden layer 2 values | (N, 8) | (120, 8) |
| `W3`, `b3` | output layer | (8, 3), (3,) | |
| `Z3` | output scores | (N, 3) | (120, 3) |
| `P` = `A3` | probabilities | (N, 3) | each row sums to 1 |
| `Y` | one-hot correct answers | (N, 3) | |

In the text and formulas the layers are numbered 1, 2, 3. In the code they sit in Python lists,
which count from 0: `weights[0]` is `W1`, `weights[1]` is `W2`, `weights[2]` is `W3`.

---

# 6. `lab3/data.py` — reading and preparing the data

## 6.1 What this file is for

Everything that happens to the flower table **before** it reaches the network: read the file, decide
which flowers are for training and which for testing, standardise the measurements, and write the
correct answers in one-hot form.

A note that applies to sections 6–11: the code is quoted exactly as it stands in the files. The
only thing left out is the descriptive text in triple quotes (`"""..."""`, the docstring) that some
functions carry directly under their first line — it describes the function but does nothing.

The top of the file:

```python
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

FEATURES = ["sepal length", "sepal width", "petal length", "petal width"]      # all in cm
```

`csv` is Python's built-in reader for comma-separated files, `Path` represents a file location,
`FEATURES` is the list of the four column names, in the order in which they appear in the file.

## 6.2 Class `Dataset` — the table in memory

```python
@dataclass
class Dataset:
    X: np.ndarray                  # (n, 4) float64 - the four measurements in cm
    y: np.ndarray                  # (n,)   int     - class index into ``classes``
    classes: List[str]
    features: List[str]
```

A bundle of four things:

* `X` — a matrix with one row per flower and one column per feature: shape `(150, 4)`. Row 0 is
  `[5.1, 3.5, 1.4, 0.2]`. (Capital `X` is the conventional name for "the inputs".)
* `y` — a vector with the class number of every flower: 150 numbers, each 0, 1 or 2. (Small `y` is
  the conventional name for "the correct answers".)
* `classes` — `["setosa", "versicolor", "virginica"]`: position in this list = class number.
* `features` — the four feature names.

Three small conveniences read sizes off the arrays:

```python
    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.classes)
```

`X.shape` is `(150, 4)`: `shape[0]` is the number of rows (150 flowers), `shape[1]` the number of
columns (4 features); `len(self.classes)` is 3. The rest of the program never contains the literal numbers 4 or 3 for the network's input and output
size; it asks the data set (`ds.n_features`, `ds.n_classes`).

### `summary` — the text printed by `python main.py data`

```python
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
```

How it works:

1. `lines` is a list of text lines that is joined with line breaks (`"\n".join(lines)`) at the end.
2. `np.bincount(self.y, ...)` counts how often each class number occurs → `[50, 50, 50]`.
3. The header line uses alignment codes: `:<14` = left-aligned in 14 characters, `:>7` =
   right-aligned in 7 characters. That is how the columns line up.
4. The loop runs once per feature. `self.X[:, j]` is column `j` (all 150 values of that feature);
   `.min()`, `.mean()`, `.max()`, `.std()` are its smallest value, average, largest value and
   standard deviation.
5. `self.X[self.y == k, j]` is a boolean mask: "the rows where the class is `k`, column `j`", i.e.
   that feature for one species only; `.mean()` gives the per-species average.

Output:

```
Iris data set: 150 samples, 4 features, 3 classes
classes : setosa (50), versicolor (50), virginica (50)

feature [cm]      min   mean    max    std         mean setosa  mean versicolor   mean virginica
sepal length     4.30   5.84   7.90   0.83                5.01             5.94             6.59
sepal width      2.00   3.05   4.40   0.43                3.42             2.77             2.97
petal length     1.00   3.76   6.90   1.76                1.46             4.26             5.55
petal width      0.10   1.20   2.50   0.76                0.24             1.33             2.03
```

This table already tells you what the network will find easy and hard: setosa petals (1.46 cm) are
far smaller than the others (4.26, 5.55), while versicolor and virginica are close to each other.

## 6.3 `load_iris` — reading the file

The file `data/iris.data` looks like this (150 such lines, then one empty line):

```
5.1,3.5,1.4,0.2,Iris-setosa
4.9,3.0,1.4,0.2,Iris-setosa
...
5.9,3.0,5.1,1.8,Iris-virginica
```

```python
def load_iris(path: Path) -> Dataset:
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
```

Step by step:

1. Three empty lists are prepared: `rows` (the measurements), `labels` (the class numbers),
   `classes` (the species names found so far).
2. `with open(path, ...) as fh:` opens the file and guarantees it is closed again afterwards.
3. `csv.reader(fh)` hands out one line at a time, already cut at the commas into a list of texts:
   `["5.1", "3.5", "1.4", "0.2", "Iris-setosa"]`. `enumerate(..., start=1)` also gives the line
   number, used only for error messages.
4. Empty lines are skipped (`continue` = go to the next line).
5. A line that does not have exactly 5 columns stops the program with a message that names the file
   and line (`raise ValueError(...)`). Better to stop than to silently train on broken data.
6. `rec[-1]` is the last column, the species. The prefix `Iris-` is cut off so that the names are
   short (`setosa`).
7. If this species has not been seen before, it is appended to `classes`. Because the file lists all
   setosa first, then versicolor, then virginica, the result is setosa = 0, versicolor = 1,
   virginica = 2.
8. `rec[:-1]` is everything except the last column; `float(v)` turns the text `"5.1"` into the
   number 5.1. `classes.index(name)` is the position of the species in `classes`, i.e. its number.
9. At the end the lists are turned into NumPy arrays (`np.asarray`) and packed into a `Dataset`.

## 6.4 `stratified_split` — which flowers train, which test

```python
def stratified_split(y: np.ndarray, test_fraction: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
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
```

**Purpose:** return two lists of row numbers — the training rows and the test rows — chosen at
random, but so that each species has the same share in both (*stratified*). A purely random draw of
30 flowers could by bad luck contain 16 setosa and 5 virginica, which would make the test unfair.

**How:**

1. `np.unique(y)` gives the different class numbers: `[0, 1, 2]`. The loop handles one species at a time.
2. `y == k` marks the flowers of species `k`; `np.flatnonzero(...)` turns the marks into row
   numbers. For `k = 0` that is `[0, 1, 2, ..., 49]`.
3. `rng.permutation(...)` shuffles these row numbers. `rng` is the random-number generator that was
   created from the seed.
4. `n_test = round(50 * 0.2) = 10`. The next line only matters for extreme settings: it forces at
   least 1 test flower and at least 1 training flower per species.
5. The first 10 shuffled row numbers go to `test`, the other 40 to `train`.
6. After all three species: 30 test rows, 120 training rows. Both lists are sorted so that they are
   in file order.

**Real example (seed 0):** for setosa the shuffled order begins `12, 21, 7, 15, 29, 43, 5, 9, 16, 0,
2, 10, …`. The first ten become test rows; counted from 1 as in the file these are lines 13, 22, 8,
16, 30, 44, 6, 10, 17, 1. The complete test set of seed 0 is the flowers in lines

```
1, 6, 8, 10, 13, 16, 17, 22, 30, 44,            (10 setosa)
52, 59, 62, 68, 74, 78, 89, 90, 97, 98,         (10 versicolor)
105, 107, 108, 113, 118, 123, 129, 135, 140, 143 (10 virginica)
```

## 6.5 Class `Standardizer` — bringing all features to the same scale

```python
@dataclass
class Standardizer:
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
```

The object stores two vectors of 4 numbers: the average (`mean`) and the standard deviation (`std`)
of each feature.

* **`fit(X)`** computes them. `X.mean(axis=0)` goes down the rows and gives one average per column;
  `X.std(axis=0)` likewise for the spread. `np.where(std > 0, std, 1.0)` means "keep the value where
  it is greater than 0, otherwise use 1" — a guard against dividing by zero if some feature had the
  same value for every flower (does not happen with this data).
* **`transform(X)`** applies `(value − mean) / std`. Thanks to broadcasting, the 4 means are
  subtracted from every row and every row is divided by the 4 spreads.
* **`identity(n)`** creates a standardiser with mean 0 and spread 1, i.e. one that changes nothing.
  It is used when you run with `--no-standardize`, so that the rest of the code does not need a
  special case.

**Important:** `fit` is called with the **training rows only** (see `split_and_scale`, section 9.4).
The same mean and std are then used to transform the test rows and, later, any flower you type in
for `predict`. If the test flowers took part in computing the averages, a little information about
them would leak into training, and the test would no longer be about truly unseen data.

**Real values (seed 0):**

```
mean = [5.8233, 3.0367, 3.7325, 1.1992]
std  = [0.8223, 0.4264, 1.7445, 0.7730]

flower in line 1:  [5.1, 3.5, 1.4, 0.2]   ->   [-0.8797, 1.0866, -1.3370, -1.2925]
e.g. sepal length: (5.1 - 5.8233) / 0.8223 = -0.8797
```

Read: "this flower's sepal length is 0.88 spreads below average, its petal length 1.34 spreads below average".

## 6.6 `one_hot` — the correct answers as rows of 0 and 1

```python
def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out
```

1. `np.zeros((len(y), n_classes))` makes a matrix full of zeros with one row per flower and one
   column per species.
2. `np.arange(len(y))` is `[0, 1, 2, ...]`, the row numbers. `out[rows, y] = 1.0` sets, in row 0 the
   column `y[0]`, in row 1 the column `y[1]`, and so on, to 1.

```
one_hot([0, 1, 2, 1], 3)  =  [[1, 0, 0],
                              [0, 1, 0],
                              [0, 0, 1],
                              [0, 1, 0]]
```

---

# 7. `lab3/network.py` — the neural network

## 7.1 What this file is for

This is the heart of the project and the part the assignment is about. It contains

* four small mathematical functions: `relu`, `relu_derivative`, `softmax`, `cross_entropy`;
* `History`, a record of the loss and accuracy after every epoch;
* the class `NeuralNetwork` with the starting weights (`__init__`), the **forward pass**
  (`forward`), **backpropagation** (`backward`), the **gradient-descent update** (`train_step`), the
  training loop (`fit`), and saving/loading;
* `gradient_check`, a test that proves `backward` is correct.

The text at the top of the file states the notation that the code follows:

```
A0 = X                               input                    (N, n_in)
Zl = A(l-1) @ Wl + bl                pre-activation of layer l
Al = relu(Zl)                        hidden layers
P  = softmax(ZL)                     output layer             (N, n_classes), rows sum to 1
L  = -1/N * sum_i sum_k Y_ik * log(P_ik)                      cross-entropy, Y one-hot
```

Read: `A0` is the input. For each layer `l`, the pre-activation `Zl` is "previous activations times
weights plus bias". In hidden layers the activation `Al` is ReLU of `Zl`; in the last layer (`L`)
it is softmax, and the result is called `P` (probabilities). The last line is the loss.

## 7.2 `relu`

```python
def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(z, 0.0)
```

`np.maximum(z, 0.0)` compares every element of `z` with 0 and keeps the larger one. So negatives
become 0 and everything else is unchanged:

```
relu([-2, -0.5, 0, 0.5, 3])  =  [0, 0, 0, 0.5, 3]
```

`z` can be a whole matrix (all neurons of a layer for all flowers); the function handles every
element at once.

## 7.3 `relu_derivative`

```python
def relu_derivative(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(z.dtype)
```

The *derivative* is the slope: "if the input grows by a tiny amount, by how much does the output
grow?" For ReLU: where `z` is positive the output equals the input, so the slope is 1; where `z` is
negative the output is stuck at 0, so the slope is 0. `z > 0.0` gives True/False for every element
and `.astype(z.dtype)` turns True/False into the numbers 1.0/0.0:

```
relu_derivative([-2, -0.5, 0, 0.5, 3])  =  [0, 0, 0, 1, 1]
```

Exactly at `z = 0` the curve has a corner and the slope is not defined; the code uses 0 there (the
usual convention). This function is needed in backpropagation (section 7.11).

## 7.4 `softmax`

```python
def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
```

`z` is the matrix of output scores: one row per flower, three columns.

1. `z.max(axis=1, keepdims=True)` is the largest score **of each row**, kept as a column so that it
   can be subtracted from that row. After the subtraction the largest score in every row is 0 and
   the others are negative.
2. `np.exp(...)` computes `e` to the power of each element.
3. `e.sum(axis=1, keepdims=True)` is the total of each row; dividing by it makes each row sum to 1.

Why subtract the maximum? It does not change the result — subtracting the same number from all
scores of a row multiplies all the `e^score` values by the same factor, which cancels in the
division. But it protects against numbers too large for the computer: `e^1000` cannot be stored
(NumPy gives `inf`, infinity), and `inf / inf` is not a number. With the subtraction the largest
exponent is always `e^0 = 1`:

```
softmax([1000, 999, 998])  =  softmax([0, -1, -2])  =  [0.6652, 0.2447, 0.0900]    (same as softmax([2, 1, 0]))
```

## 7.5 `cross_entropy`

```python
def cross_entropy(p: np.ndarray, y_onehot: np.ndarray) -> float:
    return float(-np.sum(y_onehot * np.log(np.clip(p, 1e-12, 1.0))) / p.shape[0])
```

`p` = predicted probabilities (N rows, 3 columns), `y_onehot` = correct answers in one-hot form.
Reading from the inside out:

1. `np.clip(p, 1e-12, 1.0)` — any probability smaller than 0.000000000001 is raised to that value.
   `ln(0)` is minus infinity; this guard keeps the loss a finite number even if the network gives a
   probability of exactly 0 to the correct class.
2. `np.log(...)` — natural logarithm of every probability.
3. `y_onehot * ...` — multiply element by element with the one-hot matrix. All positions where the
   one-hot matrix is 0 disappear; **only the logarithm of the probability of the correct class
   survives** in each row.
4. `np.sum(...)` — add everything up; the minus sign makes it positive; `/ p.shape[0]` divides by
   the number of flowers → the average.

Example with two flowers:

```
p = [[0.7, 0.2, 0.1],      y_onehot = [[1, 0, 0],       flower 1 is class 0 -> the network gave it 0.7
     [0.1, 0.3, 0.6]]                  [0, 1, 0]]       flower 2 is class 1 -> the network gave it 0.3

loss = ( -ln(0.7) + -ln(0.3) ) / 2 = (0.3567 + 1.2040) / 2 = 0.7803
```

## 7.6 Class `History` — the learning curve

```python
@dataclass
class History:
    epoch: List[int] = field(default_factory=list)
    train_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    test_loss: List[float] = field(default_factory=list)
    test_acc: List[float] = field(default_factory=list)
```

Five lists that grow by one entry per epoch: the epoch number, the loss and accuracy on the training
set, the loss and accuracy on the test set. Entry 0 describes the network *before* any training.
`field(default_factory=list)` means "every new History starts with its own empty lists".

```python
    def rows(self) -> List[dict]:
        has_test = bool(self.test_loss)
        out = []
        for i, e in enumerate(self.epoch):
            row = {"epoch": e, "train_loss": f"{self.train_loss[i]:.6f}", "train_acc": f"{self.train_acc[i]:.6f}"}
            if has_test:
                row.update(test_loss=f"{self.test_loss[i]:.6f}", test_acc=f"{self.test_acc[i]:.6f}")
            out.append(row)
        return out
```

`rows()` turns the five lists into one dictionary ("column name → value") per epoch, with the
numbers written with 6 decimals. This is the form the CSV writer needs; it becomes
`results/seed0_history.csv`.

## 7.7 `NeuralNetwork.__init__` — creating the network with random starting weights

```python
class NeuralNetwork:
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
```

The network is created with `NeuralNetwork([4, 8, 8, 3], seed=...)`.

1. The first two lines reject nonsense (fewer than two sizes, or a layer with 0 neurons).
2. `rng = np.random.default_rng(seed)` creates the random-number generator.
3. `self.weights` and `self.biases` are two lists that will hold one weight matrix and one bias
   vector per layer. **These two lists are the entire "knowledge" of the network.**
4. `zip(self.layer_sizes[:-1], self.layer_sizes[1:])` pairs each size with the next one:
   `[4, 8, 8]` with `[8, 8, 3]` → `(4, 8)`, `(8, 8)`, `(8, 3)`. Each pair is "number of inputs,
   number of neurons" of one layer. The loop runs three times.
5. `rng.normal(0.0, scale, size=(n_in, n_out))` draws a matrix of random numbers from the bell-shaped
   (normal) distribution with average 0 and spread `scale`. Row `i`, column `j` of this matrix is
   the weight on the connection from input `i` to neuron `j`.
6. `np.zeros(n_out)` — the biases all start at 0.

| layer | `n_in`, `n_out` | weight matrix | `scale` | biases |
|---|---|---|---|---|
| hidden 1 (`l = 0`) | 4, 8 | 4 × 8 = 32 numbers | √(2/4) = 0.707 | 8 zeros |
| hidden 2 (`l = 1`) | 8, 8 | 8 × 8 = 64 numbers | √(2/8) = 0.500 | 8 zeros |
| output (`l = 2`) | 8, 3 | 8 × 3 = 24 numbers | √(2/(8+3)) = 0.426 | 3 zeros |

**Why random, and why not zero?** If all weights started equal (for example 0), every neuron of a
layer would compute exactly the same value, receive exactly the same gradient, and be changed in
exactly the same way — forever. The 8 neurons would stay 8 copies of one neuron. Random starting
values make the neurons different so that they can specialise.

**Why these spreads?** If the starting weights are too small, the numbers shrink from layer to layer
until nothing is left; if too large, they grow out of control. The spread `√(2 / n_in)` (called *He
initialisation*) is the value that keeps the typical size of the numbers about the same after a ReLU
layer; `√(2 / (n_in + n_out))` (*Glorot initialisation*) is the corresponding standard choice for
the final layer. The line `scale = ... if l < n_layers - 1 else ...` picks the first formula for the
two hidden layers and the second for the last layer.

**Why can the biases start at 0?** The random weights already make the neurons different, so there
is no symmetry problem.

For seed 0 the first row of the starting `W1` (the 8 weights that leave "sepal length") is
`[0.5693, -1.3520, -2.4725, 0.6603, 0.9147, -0.2460, 0.2232, -0.7342]`.

## 7.8 `n_parameters` and `describe`

```python
    @property
    def n_parameters(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))
```

`.size` is the number of elements in an array. Summed over the three layers: (32 + 8) + (64 + 8) +
(24 + 3) = **139**.

```python
    def describe(self) -> str:
        parts = [f"input({self.layer_sizes[0]})"]
        for l, n in enumerate(self.layer_sizes[1:], start=1):
            last = l == len(self.layer_sizes) - 1
            parts.append(f"dense({n}, {'softmax' if last else 'relu'})")
        return " -> ".join(parts) + f"   [{self.n_parameters} trainable parameters]"
```

Builds the one-line description that the program prints:

```
input(4) -> dense(8, relu) -> dense(8, relu) -> dense(3, softmax)   [139 trainable parameters]
```

("dense" is the usual word for a fully connected layer.)

## 7.9 `forward` — the forward pass

```python
    def forward(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        activations = [np.asarray(X, dtype=np.float64)]
        pre_activations = []
        last = len(self.weights) - 1
        for l, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ w + b
            pre_activations.append(z)
            activations.append(softmax(z) if l == last else relu(z))
        return activations, pre_activations
```

**Purpose:** take the inputs `X` (one row per flower) and compute the output of every layer, ending
with the class probabilities. This is "the network making its prediction".

**How:**

1. `activations` starts as a list containing only the input `X` (that is `A0`).
   `pre_activations` starts empty. `last` is the number of the last layer (2).
2. The loop goes through the layers in order, `l = 0, 1, 2`, each time with that layer's weight
   matrix `w` and bias vector `b`.
3. `activations[-1]` is the most recent entry of the list — the output of the previous layer (or `X`
   for the first layer). `activations[-1] @ w + b` is the neuron formula for **all neurons of the
   layer and all flowers at once** (section 3.2): matrix product with the weights, then the bias
   vector added to every row.
4. The result `z` is stored in `pre_activations`.
5. If this is the last layer, softmax is applied; otherwise ReLU. The result is appended to
   `activations`, where the next round of the loop will pick it up.

With 120 flowers the three rounds are:

| round | computation | shapes |
|---|---|---|
| `l = 0` | `Z1 = X @ W1 + b1`, `A1 = relu(Z1)` | (120, 4) @ (4, 8) → (120, 8) |
| `l = 1` | `Z2 = A1 @ W2 + b2`, `A2 = relu(Z2)` | (120, 8) @ (8, 8) → (120, 8) |
| `l = 2` | `Z3 = A2 @ W3 + b3`, `P = softmax(Z3)` | (120, 8) @ (8, 3) → (120, 3) |

**What is returned:** both lists. `activations` = `[X, A1, A2, P]`, `pre_activations` =
`[Z1, Z2, Z3]`. The final answer is the last element of `activations`. The intermediate values are
returned too because backpropagation needs every one of them.

## 7.10 `predict_proba`, `predict`, `loss`, `evaluate` — convenient ways to use the forward pass

```python
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(np.atleast_2d(X))[0][-1]
```

Returns only the probabilities. `np.atleast_2d(X)` turns a single flower `[a, b, c, d]` into a
matrix with one row, so that one flower and many flowers are handled the same way. `forward`
returns two lists; `[0]` selects the first (`activations`), `[-1]` its last element (`P`).

```python
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
```

Returns the class number for every flower: `np.argmax(..., axis=1)` is the position of the largest
probability in each row. (The rest of the program does this same `argmax` directly where it needs
it, so `predict` itself is a convenience that is not called anywhere at the moment.)

```python
    def loss(self, X: np.ndarray, y_onehot: np.ndarray) -> float:
        return cross_entropy(self.predict_proba(X), y_onehot)
```

Forward pass, then cross-entropy: "how wrong is the network on these flowers?" Used by the gradient check.

```python
    def evaluate(self, X: np.ndarray, y_onehot: np.ndarray) -> Tuple[float, float]:
        p = self.predict_proba(X)
        return cross_entropy(p, y_onehot), float(np.mean(np.argmax(p, axis=1) == np.argmax(y_onehot, axis=1)))
```

Returns two numbers: the loss and the **accuracy**. `np.argmax(p, axis=1)` is the predicted class
of each flower; `np.argmax(y_onehot, axis=1)` is the true class (the position of the 1). `==`
compares them flower by flower and gives True/False; `np.mean` of True/False values is the fraction
of True, i.e. the fraction of correct predictions.

## 7.11 `backward` — backpropagation

This is the most important and least obvious function. First the idea, then the formulas, then the code.

### The question it answers

After a forward pass we have the loss `L`. We want, for **every** weight and bias, the number
"how much does `L` change if this parameter is increased a tiny bit?" Notation: `dW3` means "the
slopes of `L` with respect to all elements of `W3`" — a matrix of the same shape as `W3`. Likewise
`dZ3` means "how much does `L` change if the scores `Z3` change".

### Step 1 — the error at the output: `dZ3 = (P - Y) / N`

Take one flower whose correct class is `c`. Its loss is `L = -ln(p_c)` and softmax says
`p_c = e^(z_c) / S`, where `S` is the sum of `e^(z_k)` over the three scores. Therefore

```
L = -ln( e^(z_c) / S ) = -z_c + ln(S)
```

Now the slope with respect to one score `z_k`: the term `-z_c` contributes −1 if `k` is the correct
class and 0 otherwise — that is exactly `-y_k`, minus the one-hot value. The term `ln(S)` contributes
`e^(z_k) / S`, which is exactly `p_k`. So

```
dL/dz_k = p_k - y_k
```

**The error of each output neuron is simply "the probability it gave minus the probability it should
have given".** Because the loss is the *average* over N flowers, each flower's part is divided by N.

### Step 2 — from the error of a layer to the slopes of its weights and biases

A layer computes `z_j = a_1 * w_1j + a_2 * w_2j + ... + b_j` for each of its neurons `j`, where the
`a_i` are its inputs. If `w_ij` grows by a tiny amount, `z_j` grows by `a_i` times that amount. So
the slope of the loss with respect to `w_ij` is "input `a_i`" × "error of neuron `j`", added up over
all flowers. For the whole matrix at once:

```
dW = A_in^T @ dZ          (A_in = the inputs of this layer, ^T = transpose)
```

Shape check: `A_in` is (N, n_in), its transpose (n_in, N); times `dZ` (N, n_out) gives
(n_in, n_out) — the same shape as `W`, as it must be.

If the bias `b_j` grows by a tiny amount, `z_j` grows by exactly the same amount, for every flower. So

```
db = sum of dZ over all flowers  (column sums)
```

### Step 3 — passing the error back to the previous layer

Input `a_i` feeds every neuron `j` of the layer through the weight `w_ij`. So the "blame" that
reaches `a_i` is the sum over the neurons of (error of neuron `j`) × (weight `w_ij`):

```
dA_in = dZ @ W^T
```

`a_i` itself came out of a ReLU: `a_i = relu(z_i)` in the previous layer. If that neuron was active
(`z_i > 0`), a change in `z_i` passes straight through (slope 1). If it was inactive, changing `z_i`
a little changes nothing (slope 0). So the blame is multiplied by ReLU's slope:

```
dZ_previous = dA_in * relu'(Z_previous)        (element by element)
```

In words: **an inactive neuron receives no blame**, and consequently its weights are not changed by
that flower. Then step 2 is repeated for the previous layer, and so on back to the first layer.

### The code

```python
    def backward(self, activations: List[np.ndarray], pre_activations: List[np.ndarray],
                 y_onehot: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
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
```

Line by line:

* The inputs `activations` and `pre_activations` are the two lists that `forward` returned;
  `y_onehot` is the correct answers.
* `n = y_onehot.shape[0]` — the number of flowers.
* `grads_w` and `grads_b` are lists with three placeholder entries. They are filled by position,
  because the layers are visited in reverse order.
* `delta = (activations[-1] - y_onehot) / n` — **step 1**: `activations[-1]` is `P`, so this is
  `dZ3 = (P − Y) / N`. Throughout the function, `delta` always means "the error `dZ` of the layer
  currently being handled".
* `range(len(self.weights) - 1, -1, -1)` counts down: `l = 2, 1, 0` (output layer first).
* `grads_w[l] = activations[l].T @ delta` — **step 2**. `activations[l]` is the *input* of layer `l`
  (remember `activations[0]` is `X`, so the list is shifted by one: the input of layer 2 is `A2` =
  `activations[2]`).
* `grads_b[l] = delta.sum(axis=0)` — **step 2** for the biases: add up down the rows.
* `if l > 0:` — there is nothing before the first layer, so for `l = 0` we stop.
* `delta = (delta @ self.weights[l].T) * relu_derivative(pre_activations[l - 1])` — **step 3**: pass
  the error back through the weights of this layer and through the ReLU of the previous layer
  (`pre_activations[l - 1]` is the previous layer's `Z`). The new `delta` is the error of the
  previous layer, and the loop continues with it.

The three rounds, written out:

| round | `grads_w[l]` | `grads_b[l]` | new `delta` |
|---|---|---|---|
| start | | | `dZ3 = (P − Y) / N` |
| `l = 2` | `dW3 = A2ᵀ @ dZ3` | `db3 = column sums of dZ3` | `dZ2 = (dZ3 @ W3ᵀ) * relu'(Z2)` |
| `l = 1` | `dW2 = A1ᵀ @ dZ2` | `db2 = column sums of dZ2` | `dZ1 = (dZ2 @ W2ᵀ) * relu'(Z1)` |
| `l = 0` | `dW1 = Xᵀ @ dZ1` | `db1 = column sums of dZ1` | (finished) |

**What is returned:** `grads_w` = `[dW1, dW2, dW3]` and `grads_b` = `[db1, db2, db3]` — for every
parameter of the network, its slope. Nothing has been changed yet; `backward` only measures.

## 7.12 `train_step` — one step of gradient descent

```python
    def train_step(self, X: np.ndarray, y_onehot: np.ndarray, learning_rate: float) -> None:
        activations, pre_activations = self.forward(X)
        grads_w, grads_b = self.backward(activations, pre_activations, y_onehot)
        for l in range(len(self.weights)):
            self.weights[l] -= learning_rate * grads_w[l]
            self.biases[l] -= learning_rate * grads_b[l]
```

The whole learning rule in five lines:

1. forward pass → what does the network currently say?
2. backward pass → in which direction should each parameter move?
3. for every layer: `weights -= learning_rate * gradient` (`-=` means "subtract from itself"), and
   the same for the biases.

This is exactly the formula of section 2.9, `new = old − learning_rate × gradient`, applied to all
139 parameters at once. **This is where "no optimiser" is visible**: there is no momentum term, no
per-parameter step size, nothing remembered from previous steps. **"No regularisation"** is visible
too: the gradient is the gradient of the cross-entropy only; nothing is added that would pull the
weights towards zero.

## 7.13 `fit` — the training loop

```python
    def fit(self, X: np.ndarray, y_onehot: np.ndarray, epochs: int, learning_rate: float,
            X_test: Optional[np.ndarray] = None, y_test_onehot: Optional[np.ndarray] = None,
            log: Optional[Callable[[str], None]] = None, log_every: int = 100) -> History:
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
```

**Purpose:** train the network for a given number of epochs and write down how the loss and
accuracy develop.

**The parameters:** `X`, `y_onehot` are the training flowers and their answers; `epochs` and
`learning_rate` as explained; `X_test`, `y_test_onehot` are optional test flowers (only measured);
`log` is an optional function that is given progress messages (the program passes `print`, so they
appear on the screen); `log_every` says how often.

**How:**

1. `record` is a small helper function defined inside `fit`. It measures the current network with
   `evaluate` on the training set (and on the test set if one was given), appends the numbers to the
   `History`, and builds a progress message. The message is only passed to `log` every `log_every`
   epochs and at the very last epoch (`epoch % log_every == 0` means "the epoch number is divisible
   by `log_every`").
2. `record(0)` — measure the untrained network. For seed 0: loss 1.6887, accuracy 11.67 %. That is
   worse than blind guessing (33 %, loss 1.0986): the random starting weights happen to point in a
   wrong direction — for example the first three training flowers, all setosa, get about 60 %
   "versicolor". Nothing has been learned yet.
3. The actual training is the last three lines: for epoch 1, 2, …, 500: one `train_step` **on the
   whole training set `X`**, then `record`.

**"No batching" is visible here:** `train_step` is always called with the complete `X` — all 120
flowers. There is no inner loop that would cut `X` into pieces.

**The test set never influences training.** Follow where `X_test` goes: only into `evaluate` inside
`record`, which only computes two numbers for the curve. `train_step` never sees it, and the loop
always runs the full number of epochs — it does not stop early when the test numbers look good
(that would be "early stopping", a form of regularisation).

The first lines of the recorded history of seed 0 show the loss falling from the first step:

```
epoch  train_loss  train_acc  test_loss  test_acc
0      1.688661    0.116667   1.760769   0.200000
1      1.307506    0.108333   1.354053   0.200000
2      1.137615    0.200000   1.169846   0.266667
...
500    0.042916    0.975000   0.179523   0.933333
```

## 7.14 `save` and `load` — the trained network as a file

```python
    def save(self, path: Path, **extra: np.ndarray) -> None:
        arrays = {"layer_sizes": np.asarray(self.layer_sizes)}
        for l, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{l}"] = w
            arrays[f"b{l}"] = b
        arrays.update(extra)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
```

A trained network *is* its weights and biases, so saving it means saving those arrays.

1. `arrays` is a dictionary "name → array". It gets the layer sizes, then `W0`, `b0`, `W1`, `b1`,
   `W2`, `b2` (numbered from 0 as in the code's lists).
2. `**extra` in the first line collects any additional named arrays the caller passes.
   `cmd_train` passes four: `scaler_mean`, `scaler_std` (the standardisation numbers — without them
   a saved network would be useless, because new flowers must be scaled exactly like the training
   flowers), `classes` and `features` (the names).
3. `path.parent.mkdir(parents=True, exist_ok=True)` creates the output folder if it does not exist.
4. `np.savez(path, **arrays)` writes all arrays into one `.npz` file (NumPy's format for several
   named arrays in one file).

```python
    @classmethod
    def load(cls, path: Path) -> Tuple["NeuralNetwork", dict]:
        with np.load(path, allow_pickle=False) as data:
            net = cls(data["layer_sizes"].tolist(), seed=0)
            n_layers = len(net.weights)
            net.weights = [data[f"W{l}"] for l in range(n_layers)]
            net.biases = [data[f"b{l}"] for l in range(n_layers)]
            known = {"layer_sizes"} | {f"W{l}" for l in range(n_layers)} | {f"b{l}" for l in range(n_layers)}
            extra = {k: data[k] for k in data.files if k not in known}
        return net, extra
```

The reverse:

1. `np.load` opens the file. `allow_pickle=False` is a safety setting: only plain arrays of
   numbers/text are accepted, never stored program objects.
2. `cls(data["layer_sizes"].tolist(), seed=0)` creates a network of the right size (`cls` is the
   class itself, `NeuralNetwork`). It has random weights for a moment …
3. … which the next two lines replace by the saved `W0…W2` and `b0…b2`.
4. `known` is the set of names that belong to the network itself; `extra` is a dictionary of
   everything else in the file (the scaler numbers and the names).
5. Returns the network and the extras.

## 7.15 `gradient_check` — proving that `backward` is right

The backward pass is hand-derived mathematics. If one formula were wrong, the network might still
learn *something*, just badly, and you would not notice. So the gradient is checked against a method
that is slow but cannot be wrong: **try it out.** To find the slope of the loss with respect to one
parameter, increase the parameter by a tiny `eps`, measure the loss; decrease it by `eps`, measure
the loss; the slope is

```
(loss with +eps  -  loss with -eps) / (2 * eps)
```

This needs only the forward pass, no derivative formulas at all.

```python
def gradient_check(net: NeuralNetwork, X: np.ndarray, y_onehot: np.ndarray, eps: float = 1e-6) -> Tuple[float, float, int]:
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
```

1. The first two lines compute the gradient the fast way, with `backward` (called the *analytic*
   gradient).
2. The outer loop goes through six pairs: (`W1`, `dW1`), (`W2`, `dW2`), (`W3`, `dW3`), (`b1`,
   `db1`), (`b2`, `db2`), (`b3`, `db3`).
3. `np.ndindex(params.shape)` produces every position in the array, one after another: `(0, 0)`,
   `(0, 1)`, … So the inner loop visits **every single parameter** — all 139.
4. For each one: remember the old value, set it to `old + eps` and compute the loss, set it to
   `old - eps` and compute the loss, **put the old value back**, and store the slope estimate in
   `numeric`. (`params` is the very same array that the network uses, so changing it changes the
   network; that is why it must be restored.) The value from `backward` for the same parameter goes
   into `analytic`.
5. Finally the two lists of 139 numbers are compared. `np.linalg.norm` is the length of a list of
   numbers seen as a vector (square root of the sum of squares). `rel` is "length of the difference
   divided by the sum of the lengths" — a relative error: about 0.000 000 000 3 in this project
   (the two agree to nine decimal places), whereas a wrong formula typically gives something
   between 0.01 and 1.
6. Returned: the relative error, the largest difference found for any single parameter, and the
   number of parameters checked.

`eps = 1e-6` means 0.000001. The check costs 2 × 139 forward passes, which is why this method is used
only for testing and not for training — backpropagation gets all 139 slopes from a single backward pass.

---

# 8. One training step computed by hand

To make sections 7.9–7.12 concrete, here is a complete training step on a network small enough for
a calculator. It has the same structure as the real one (two hidden ReLU layers, softmax output),
only smaller: **2 inputs → 2 neurons → 2 neurons → 3 outputs**, and one single flower. All numbers
below were produced by the real `NeuralNetwork` code with these weights put in by hand.

## 8.1 The setup

```
input           x = [1, 2]
correct class   the second one   ->   Y = [0, 1, 0]
N = 1 flower

W1 = [[0.5 , -1.0],      b1 = [0, -0.5]        (row = input, column = neuron)
      [0.25,  0.5]]

W2 = [[1.0, -0.5],       b2 = [0.5, 1.0]
      [0.5,  1.0]]

W3 = [[1.0, 0.0, -1.0],  b3 = [0, 0, 0]
      [0.0, 2.0,  1.0]]
```

## 8.2 Forward pass

**Hidden layer 1** — `Z1 = x @ W1 + b1`: each neuron takes the inputs times its column of `W1`, plus its bias.

```
neuron 1:  1 * 0.5    + 2 * 0.25 + 0      =  1.0
neuron 2:  1 * (-1.0) + 2 * 0.5  + (-0.5) = -0.5

Z1 = [1.0, -0.5]      A1 = relu(Z1) = [1.0, 0]         (neuron 2 is negative -> inactive -> 0)
```

**Hidden layer 2** — `Z2 = A1 @ W2 + b2`:

```
neuron 1:  1.0 * 1.0    + 0 * 0.5 + 0.5 = 1.5
neuron 2:  1.0 * (-0.5) + 0 * 1.0 + 1.0 = 0.5

Z2 = [1.5, 0.5]       A2 = relu(Z2) = [1.5, 0.5]       (both positive -> unchanged)
```

**Output layer** — `Z3 = A2 @ W3 + b3`, then softmax:

```
output 1:  1.5 * 1.0    + 0.5 * 0.0 =  1.5
output 2:  1.5 * 0.0    + 0.5 * 2.0 =  1.0
output 3:  1.5 * (-1.0) + 0.5 * 1.0 = -1.0

Z3      = [1.5   ,  1.0   , -1.0  ]
e^Z3    = [4.4817,  2.7183, 0.3679]      total = 7.5679
P       = [0.5922,  0.3592, 0.0486]      (each divided by the total)
```

The network says class 1 with 59 %, but the correct class is the second one, which got only 36 %.

**Loss** = −ln(probability of the correct class) = −ln(0.3592) = **1.0239**.

## 8.3 Backward pass

**Output error** — `dZ3 = (P − Y) / N`:

```
dZ3 = [0.5922 - 0, 0.3592 - 1, 0.0486 - 0] = [0.5922, -0.6408, 0.0486]
```

Read: output 1 is 0.59 too high, output 2 is 0.64 too low, output 3 is 0.05 too high.

**Output layer weights** — `dW3 = A2ᵀ @ dZ3` (each input of the layer times each error), `db3 = dZ3`:

```
dW3 = [[1.5 * 0.5922, 1.5 * (-0.6408), 1.5 * 0.0486],   =  [[0.8883, -0.9612, 0.0729],
       [0.5 * 0.5922, 0.5 * (-0.6408), 0.5 * 0.0486]]       [0.2961, -0.3204, 0.0243]]
db3 = [0.5922, -0.6408, 0.0486]
```

**Back to hidden layer 2** — `dA2 = dZ3 @ W3ᵀ` (each neuron collects the errors of the outputs it
feeds, weighted by the connecting weights), then times ReLU's slope:

```
neuron 1:  0.5922 * 1.0 + (-0.6408) * 0.0 + 0.0486 * (-1.0) =  0.5436
neuron 2:  0.5922 * 0.0 + (-0.6408) * 2.0 + 0.0486 * 1.0    = -1.2330

relu'(Z2) = [1, 1]   (both were active)        dZ2 = [0.5436, -1.2330]
```

**Hidden layer 2 weights** — `dW2 = A1ᵀ @ dZ2`, `db2 = dZ2`:

```
dW2 = [[1.0 * 0.5436, 1.0 * (-1.2330)],   =  [[0.5436, -1.2330],
       [0   * 0.5436, 0   * (-1.2330)]]       [0     ,  0     ]]
db2 = [0.5436, -1.2330]
```

The second row is zero: it belongs to the connections coming *from* neuron 2 of hidden layer 1,
whose output was 0. A connection that carried nothing cannot be blamed.

**Back to hidden layer 1** — `dA1 = dZ2 @ W2ᵀ`, then times ReLU's slope:

```
neuron 1:  0.5436 * 1.0 + (-1.2330) * (-0.5) =  1.1601
neuron 2:  0.5436 * 0.5 + (-1.2330) * 1.0    = -0.9612

relu'(Z1) = [1, 0]   (neuron 2 was inactive)   dZ1 = [1.1601, 0]
```

Neuron 2 would have received a blame of −0.9612, but because it was inactive (its `Z1` was −0.5) the
ReLU slope 0 wipes it out.

**Hidden layer 1 weights** — `dW1 = xᵀ @ dZ1`, `db1 = dZ1`:

```
dW1 = [[1 * 1.1601, 1 * 0],   =  [[1.1601, 0],
       [2 * 1.1601, 2 * 0]]       [2.3202, 0]]
db1 = [1.1601, 0]
```

## 8.4 The update (learning rate 0.1)

`new = old − 0.1 × gradient` for every parameter:

```
W3: [[1.0 - 0.0888, 0.0 + 0.0961, -1.0 - 0.0073],   =  [[ 0.9112, 0.0961, -1.0073],
     [0.0 - 0.0296, 2.0 + 0.0320,  1.0 - 0.0024]]       [-0.0296, 2.0320,  0.9976]]
b3: [-0.0592, 0.0641, -0.0049]

W2: [[0.9456, -0.3767],      b2: [0.4456, 1.1233]
     [0.5   ,  1.0   ]]

W1: [[0.3840, -1.0],         b1: [-0.1160, -0.5]
     [0.0180,  0.5]]
```

Look at the direction of the changes in `W3`: the column of output 2 (the correct class, which was
too low) went **up** (0.0 → 0.0961, 2.0 → 2.0320), the column of output 1 (too high) went **down**.

## 8.5 Did it help?

Running the forward pass again with the new parameters:

```
before:          P = [0.5922, 0.3592, 0.0486]     loss = 1.0239
after 1 step:    P = [0.1490, 0.7423, 0.1087]     loss = 0.2980
after 10 steps:  P = [0.0389, 0.8997, 0.0613]     loss = 0.1057
```

After one step the correct class has 74 %, after ten steps 90 %. That is learning. The real program
does exactly this, only with 120 flowers at once (the gradients are averaged over them) and 139
parameters instead of 21.

## 8.6 The gradient check on one of these numbers

Take the weight `W3[2, 2]` (second row, second column; value 2.0), whose slope from backpropagation
is −0.3204. Try it out as in section 7.15 with `eps = 0.000001`:

```
loss with the weight at 2.000001  =  1.0239087358
loss with the weight at 1.999999  =  1.0239093766

(1.0239087358 - 1.0239093766) / 0.000002  =  -0.32040595          backpropagation: -0.32040595
```

Identical to eight decimals. `gradient_check` does this for every parameter (here 21) and reports a
relative error of 4 × 10⁻¹¹ for this little network.

---

# 9. `lab3/experiment.py` — one complete experiment, reports, repeated runs

## 9.1 What this file is for

`data.py` prepares data and `network.py` is a network. This file puts them together into one
experiment — split, standardise, create the network, train, test — and turns the result into
readable text. It also contains the loop that repeats the experiment with many seeds.

## 9.2 `TrainConfig` — all settings of one experiment in one object

```python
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
```

Six settings with their default values. `hidden` is a pair — exactly two numbers, because the
assignment asks for exactly two hidden layers. `describe()` produces the line

```
hidden layers 8+8, epochs 500, learning rate 0.1, test fraction 0.2, standardisation on, seed 0
```

that appears at the top of every report, so that every result states how it was obtained.

## 9.3 `TrainResult` — everything one experiment produced

```python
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
```

The settings used, the trained network, the standardiser, the learning curves, which rows were
training/test rows, the predictions and probabilities for the test flowers, the confusion matrix,
and the training time. Five shortcuts read the final values:

```python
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
```

The first four take the last entry (`[-1]`) of the corresponding list in the history, i.e. the value
after the final epoch. `test_errors`: `confusion.sum()` is the number of all test flowers; `np.trace` is the sum of the
diagonal = the correctly classified ones; the difference is the number of mistakes.

## 9.4 `confusion_matrix`

```python
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m
```

Starts with a 3 × 3 table of zeros. For every test flower, `t` is its true class and `p` the
predicted class; the cell in **row `t`, column `p`** is increased by 1. Result for seed 0:

```
true / predicted        setosa  versicolor   virginica
setosa                      10           0           0
versicolor                   0           9           1      <- one versicolor was called virginica
virginica                    0           1           9      <- one virginica was called versicolor
```

## 9.5 `split_and_scale`

```python
def split_and_scale(ds: Dataset, cfg: TrainConfig):
    seed_split, seed_init = np.random.SeedSequence(cfg.seed).spawn(2)
    train_idx, test_idx = stratified_split(ds.y, cfg.test_fraction, np.random.default_rng(seed_split))
    scaler = Standardizer.fit(ds.X[train_idx]) if cfg.standardize else Standardizer.identity(ds.n_features)
    return train_idx, test_idx, scaler, seed_init
```

1. `np.random.SeedSequence(cfg.seed).spawn(2)` takes the one seed number and derives **two
   independent child seeds** from it: one for the split, one for the starting weights. Both are
   fully determined by `cfg.seed`, but they produce unrelated random numbers (for seed 0 the first
   stream starts 0.9429, 0.3163, 0.7223 and the second 0.6772, 0.2430, 0.6118). This way the
   starting weights do not depend on how many random numbers the split happened to use.
2. `stratified_split` (section 6.4) gets a generator made from the first child seed.
3. `Standardizer.fit(ds.X[train_idx])` — `ds.X[train_idx]` selects **only the training rows**; the
   averages and spreads are computed from those alone. With `--no-standardize` the do-nothing
   standardiser is used instead.
4. The second child seed is returned so that the caller can create the network with it.

This is a separate function because two commands need exactly the same preparation: `train` (via
`train_once`) and `gradcheck`.

## 9.6 `train_once` — one complete experiment

```python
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
```

1. Split and prepare the standardiser (previous section).
2. `x_train`, `x_test`: the training rows and the test rows, both standardised **with the same
   scaler** (the one fitted on the training rows).
3. `y_train`, `y_test`: the correct answers in one-hot form.
4. **The network is created here**: `[ds.n_features, cfg.hidden[0], cfg.hidden[1], ds.n_classes]` =
   `[4, 8, 8, 3]`. This line is where "2 hidden layers" is fixed: the list always has exactly four
   entries — input, hidden 1, hidden 2, output.
5. `time.perf_counter()` reads a stopwatch before and after `net.fit(...)` → training time.
6. After training: probabilities for the 30 test flowers, the predicted class of each (`argmax`),
   and the confusion matrix against the true classes `ds.y[test_idx]`.
7. Everything is packed into a `TrainResult`.

## 9.7 `format_confusion`

```python
def format_confusion(matrix: np.ndarray, classes: Sequence[str]) -> str:
    width = max(max(len(c) for c in classes), 5) + 2
    lines = [f"{'true / predicted':<18}" + "".join(f"{c:>{width}}" for c in classes)]
    for i, c in enumerate(classes):
        lines.append(f"{c:<18}" + "".join(f"{int(v):>{width}}" for v in matrix[i]))
    return "\n".join(lines)
```

Turns the 3 × 3 array into the aligned text table shown in 9.4. `width` is the column width: the
longest class name (`versicolor`, 10 letters) plus 2. The first line is the header; then one line
per true class with the class name left-aligned and the three counts right-aligned.

## 9.8 `format_class_metrics` — precision, recall, F1

```python
def format_class_metrics(matrix: np.ndarray, classes: Sequence[str]) -> str:
    lines = [f"{'class':<14}{'precision':>10}{'recall':>10}{'F1':>10}{'samples':>10}"]
    for k, c in enumerate(classes):
        tp = float(matrix[k, k])
        predicted, actual = float(matrix[:, k].sum()), float(matrix[k, :].sum())
        precision = tp / predicted if predicted else float("nan")
        recall = tp / actual if actual else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
        lines.append(f"{c:<14}{precision:>10.3f}{recall:>10.3f}{f1:>10.3f}{int(actual):>10}")
    return "\n".join(lines)
```

Three standard per-class quality numbers, computed from the confusion matrix:

* `tp` ("true positives") = `matrix[k, k]`, the diagonal cell: flowers of class `k` that were
  recognised as class `k`.
* `predicted` = sum of **column** `k` = how many flowers the network *called* class `k`.
* `actual` = sum of **row** `k` = how many flowers *really are* class `k`.
* **precision** = `tp / predicted`: "when the network says versicolor, how often is it right?"
* **recall** = `tp / actual`: "of all real versicolor, how many did the network find?"
* **F1** = a combined score (the harmonic mean of the two); 1.0 is perfect.

The `if predicted else float("nan")` parts avoid a division by zero if a class was never predicted.

Example with the matrix summed over the 30 runs (section 13), class versicolor: `tp` = 281, column
sum = 281 + 26 = 307, row sum = 281 + 19 = 300 → precision 281 / 307 = 0.915, recall 281 / 300 =
0.937, F1 = 0.926.

## 9.9 `format_misclassified` — which test flowers were wrong

```python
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
```

1. `wrong` collects the positions (within the test set) of the flowers whose true class `ds.y[idx]`
   differs from the prediction `p`.
2. If there are none, a one-line message is returned.
3. Otherwise a table is built: for every wrong flower its line number in the file (`idx + 1`,
   because the program counts rows from 0 and a text editor counts lines from 1), its four **original**
   measurements in cm (`ds.X[idx]`, not the standardised values), its true and predicted species,
   and the three probabilities the network gave.

Output for seed 0:

```
misclassified test samples (2 of 30):
line in file  sepal l. sepal w. petal l. petal w.   true        predicted     P(setosa)  P(versicolor)  P(virginica)
          78       6.7      3.0      5.0      1.7   versicolor  virginica         0.000          0.347         0.653
         107       4.9      2.5      4.5      1.7   virginica   versicolor        0.000          0.979         0.021
```

You can open `data/iris.data`, go to lines 78 and 107, and see these two flowers.

## 9.10 `format_result` — the complete report

```python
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
```

No new logic: it glues together the description of the network, the settings, the sizes, the final
loss and accuracy on both sets, and the three tables from the previous sections. This text is
printed and also saved as `results/seed0_report.txt`.

## 9.11 `write_csv`

```python
def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
```

Writes a list of dictionaries as a CSV file (a table that Excel can open). The column names are
taken from the keys of the first dictionary; `writeheader()` writes the header line, `writerows`
all the data lines. Used for `seed0_history.csv` and `repeat_runs.csv`.

## 9.12 `repeat` — the same experiment with many seeds

```python
def repeat(ds: Dataset, base: TrainConfig, seeds: Sequence[int],
           log: Optional[Callable[[str], None]] = None) -> Tuple[List[Dict[str, object]], np.ndarray, str]:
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
```

**Why this exists:** with only 30 test flowers, one mistake more or less changes the accuracy by
3.3 percentage points, and which 30 flowers are in the test set is luck. One run is therefore a
noisy measurement. Repeating the whole experiment with different seeds and averaging gives a
trustworthy number.

**How (first half):** for every seed in the list (0, 1, …, 29):

1. make a copy of the settings with this seed;
2. run the complete experiment with `train_once` — a **new split and new starting weights** each time;
3. add this run's confusion matrix to the running total `total`;
4. store one row of results (for the CSV file);
5. print one progress line.

```python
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
```

**How (second half):**

* `stats(key)` collects one column (e.g. all 30 test accuracies) and computes the **mean**
  (average), the **standard deviation** (typical distance from the average; `ddof=1` is the usual
  formula for a sample of runs), the smallest value, the **median** (the middle value) and the
  largest. `scale = 100` turns fractions into percent.
* `dist` counts how many runs had 0, 1, 2, … wrong test flowers.
* `summary` is the final text; `base.describe().rsplit(', seed', 1)[0]` is the settings line with
  the ", seed 0" at the end cut off, because here the seed differs from run to run.
* Returned: the rows (for the CSV), the summed confusion matrix (for the figure), the summary text.

---

# 10. `lab3/plotting.py` — the figures

Drawing uses the library `matplotlib`. The program works without it; only the pictures are skipped.

## 10.1 `get_pyplot`

```python
def get_pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:            # pragma: no cover - optional dependency
        return None
```

Tries to load matplotlib. `try: ... except:` means "attempt this; if anything fails, do the other
thing instead of crashing" — here: return `None` ("nothing") if matplotlib is not installed.
`matplotlib.use("Agg")` selects the mode that draws straight into image files without opening a
window, so the program also works on a machine without a display.

## 10.2 `plot_history` — the learning curves

```python
def plot_history(hist: History, path: Path, title: str = "") -> Optional[Path]:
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
```

The lines starting with `set_`, `grid` and `legend` only add the axis labels, titles, the grey grid
and the box that says which colour is which.

1. If matplotlib is missing, return `None` and do nothing.
2. `plt.subplots(1, 2, ...)` creates one picture with two drawing areas side by side.
3. Left area: epoch on the horizontal axis, loss on the vertical axis; blue = training set, orange =
   test set. `set_yscale("log")` uses a logarithmic vertical axis, so that the fall from 1.7 to 0.04
   is visible in one picture.
4. Right area: accuracy in percent (the stored fractions times 100).
5. `savefig` writes the PNG file; `plt.close` frees the memory. The path is returned so that the
   caller can print where the file is.

Result: `results/seed0_curves.png`. What to see in it: the blue loss curve falls all the way; the
orange one falls until about epoch 230 and then slowly rises (overfitting, section 13.2).

## 10.3 `plot_confusion` — the confusion matrix as a picture

```python
def plot_confusion(matrix: np.ndarray, classes: List[str], path: Path, title: str = "") -> Optional[Path]:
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
```

1. `ax.imshow(matrix, cmap="Blues", vmin=0)` draws the 3 × 3 table as coloured squares: the larger
   the number, the darker the blue.
2. The tick labels put the species names on both axes (rows = true class, columns = predicted).
3. The double loop writes the number into every square — in white on dark squares and in black on
   light ones (`threshold` = half of the largest number) so that it is always readable.
4. `colorbar` adds the colour scale at the side; `bbox_inches="tight"` makes sure the axis labels
   are not cut off in the saved image.

Used twice: for one run (`seed0_confusion.png`) and for the sum over 30 runs (`repeat_confusion.png`).

---

# 11. `main.py` — the command line

## 11.1 What this file is for

`main.py` is the only file you run. It reads what you typed after `python main.py`, decides which
of the five commands you want, calls the functions of `lab3`, prints the results and saves the
files. It contains **no** neural-network logic.

```python
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data" / "iris.data"
DEFAULT_OUT = HERE / "results"
```

* `argparse` is Python's built-in tool for reading command-line options such as `--epochs 1000`.
* `HERE` is the folder in which `main.py` itself lies (`__file__` is the path of the current file).
  The default data file and output folder are defined relative to it, so the program finds
  `data/iris.data` no matter from which folder you start it.

You will notice that the functions below contain their `import` lines **inside** the function (for
example `from lab3.data import load_iris`). This way each command loads only what it needs: asking
for help (`python main.py --help`) or mistyping an option gives an answer immediately, without
loading NumPy or matplotlib first.

## 11.2 `_config` — from typed options to a `TrainConfig`

```python
def _config(args: argparse.Namespace, seed=None):
    from lab3.experiment import TrainConfig
    if min(args.hidden) < 1:
        sys.exit("--hidden: both layers need at least one neuron")
    if args.epochs < 0 or args.lr <= 0:
        sys.exit("--epochs must be >= 0 and --lr > 0")
    return TrainConfig(hidden=(args.hidden[0], args.hidden[1]), epochs=args.epochs, learning_rate=args.lr,
                       test_fraction=args.test_size, standardize=not args.no_standardize,
                       seed=args.seed if seed is None else seed)
```

`args` is the object in which `argparse` delivers the typed options (`args.epochs`, `args.lr`, …).
The function first rejects impossible values — `sys.exit("message")` prints the message and ends the
program — and then copies the options into a `TrainConfig` (section 9.2). `not args.no_standardize`
turns the switch "`--no-standardize` was given" into "standardise: yes/no". The extra parameter
`seed` exists for the `repeat` command, which has no `--seed` option: it passes `seed=0` here and
then sets the real seed for each run itself.

## 11.3 `cmd_data` — `python main.py data`

```python
def cmd_data(args: argparse.Namespace) -> None:
    from lab3.data import load_iris
    ds = load_iris(Path(args.data))
    print(ds.summary())
    if args.all:
        print()
        print(f"{'#':>4}  " + "".join(f"{f:>14}" for f in ds.features) + "   class")
        for i in range(ds.n_samples):
            print(f"{i + 1:>4}  " + "".join(f"{v:>14.1f}" for v in ds.X[i]) + f"   {ds.classes[ds.y[i]]}")
```

Reads the file and prints the summary of section 6.2. With `--all` it additionally prints a header
line and then all 150 flowers, one per line: number, four measurements, species name
(`ds.classes[ds.y[i]]` translates the class number back into the name).

## 11.4 `cmd_train` — `python main.py train`

```python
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
```

First half — do the work:

1. read the data, build the settings, print both;
2. `train_once(ds, cfg, log=print, ...)` runs the complete experiment (section 9.6). Passing
   `log=print` is what makes the progress lines appear on the screen: `fit` calls `log(msg)`, and
   `log` is the ordinary `print` function;
3. `format_result` builds the report, which is printed.

Second half — save everything:

4. `out` is the output folder (created if missing). `tag` is the prefix of the file names: the
   `--tag` option if given, otherwise `seed0`, `seed1`, … (`a or b` means "a, unless a is empty,
   then b").
5. The report goes to `<tag>_report.txt`, the learning curve to `<tag>_history.csv`.
6. `res.network.save(...)` writes `<tag>_model.npz`: the weights and biases plus the four extras —
   the standardiser's mean and std, the class names and the feature names. With these the file is
   self-contained: `predict` needs nothing else.
7. Unless `--no-plots` was given, the two figures are drawn. If matplotlib is not installed,
   `plot_history` returns `None` and a note is printed instead.

## 11.5 `cmd_predict` — `python main.py predict 6.0 2.9 4.5 1.5`

```python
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
```

This is the command that does literally what the assignment says: predict the class of an iris
plant from its parameters.

1. If the model file does not exist, stop with a helpful message.
2. `NeuralNetwork.load` returns the trained network and the extras (section 7.14).
3. The standardiser is rebuilt from the saved mean and std — **the same numbers that were used in
   training**. Feeding the network raw centimetres would give nonsense, because it learned on
   standardised values.
4. `args.measurements` is the list of the four numbers you typed; wrapped in `[...]` it becomes a
   matrix with one row. Lengths that are zero or negative are rejected.
5. `net.predict_proba(scaler.transform(x))[0]` — standardise, forward pass, take row 0 (the only
   row): three probabilities.
6. Print the flower, the network, the three probabilities, and the species with the highest one
   (`np.argmax(proba)` is its position, `classes[...]` its name).

No training happens here; the forward pass on one flower takes a fraction of a millisecond.

## 11.6 `cmd_repeat` — `python main.py repeat`

```python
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
```

`list(range(args.runs))` is the list of seeds `[0, 1, …, 29]`. `repeat` (section 9.12) does the
work and returns the per-run rows, the summed confusion matrix and the summary text; these are
printed and saved as `repeat_runs.csv`, `repeat_summary.txt`, `repeat_confusion.png`.

## 11.7 `cmd_gradcheck` — `python main.py gradcheck`

```python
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
```

1. Prepare exactly the same data and network as `train` would (same split, same standardisation,
   same starting weights) — but do not train. (`_` is the conventional name for "a returned value I
   do not need", here the test rows.)
2. Replace the zero biases by small random numbers. The comment in the code says why, and section
   13.1 explains it in detail: with biases of exactly 0 a value can land exactly on the corner of
   ReLU, where a slope does not exist and the "try it out" method cannot give a meaningful number.
3. Run `gradient_check` (section 7.15) and print the result.
4. `ok = rel < 1e-6`: the check passes if the relative error is below one millionth. If not, the
   program prints `MISMATCH` and ends with exit code 1 (the conventional signal "this failed").

A detail: because this command shares its options with `train`, it also accepts `--epochs` and
`--lr`, but they have no effect here — nothing is trained.

## 11.8 `build_parser` — defining the commands and options

```python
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
```

This function only *describes* the command line; nothing is computed.

* `p` is the main parser. `add_subparsers` says "the first word after `main.py` is a command".
* Each `sub.add_parser("name", ...)` defines one command; the `add_argument` lines after it define
  that command's options:
  * `type=int` / `type=float` — the typed text is converted to a whole number / a decimal number;
  * `default=...` — the value used if the option is not typed;
  * `nargs=2` — the option takes exactly two values. **`--hidden` always takes exactly two numbers:
    the command line cannot build a network with one or three hidden layers.** Likewise `nargs=4`
    for the four measurements of `predict`;
  * `action="store_true"` — a switch without a value (`--no-plots`, `--all`): present = yes.
* `add_data` and `add_model` are two small helpers that add the options several commands have in
  common, so that they are written only once. `with_seed=False` leaves out `--seed` for `repeat`.
* `s.set_defaults(func=cmd_train)` attaches to each command the function that carries it out.

## 11.9 `main` and the last lines

```python
def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
```

* `parse_args` reads what was typed and returns `args`. If a command or value is wrong (for example
  `--hidden 8` with only one number), `argparse` itself prints an explanation and stops.
* `args.func(args)` calls the function that was attached to the chosen command — `cmd_train`,
  `cmd_predict`, …
* `if __name__ == "__main__":` is true only when the file is run directly (`python main.py ...`).
* `sys.path.insert(0, str(HERE))` puts the `Task 3` folder first in the list of places where Python
  looks for code, so that `from lab3... import ...` finds the `lab3` folder next to `main.py` even
  if you start the program from another folder. (Python normally does this by itself for the file
  it is asked to run; the line makes it explicit.)

---

# 12. One real plant followed through the trained network

What exactly happens for `python main.py predict 6.0 2.9 4.5 1.5`? These are the real numbers from
the saved model `results/seed0_model.npz`.

**1. Standardise** with the saved mean `[5.8233, 3.0367, 3.7325, 1.1992]` and std
`[0.8223, 0.4264, 1.7445, 0.7730]`:

```
[6.0, 2.9, 4.5, 1.5]   ->   [0.2149, -0.3205, 0.4399, 0.3892]
e.g. (6.0 - 5.8233) / 0.8223 = 0.2149
```

A flower slightly above average in everything except sepal width.

**2. Hidden layer 1** (`Z1 = x @ W1 + b1`, then ReLU). For the first neuron, whose trained weights
are `[0.3703, -0.4232, 0.0003, 1.7610]` with bias −0.5665:

```
0.2149 * 0.3703 + (-0.3205) * (-0.4232) + 0.4399 * 0.0003 + 0.3892 * 1.7610 - 0.5665 = 0.3342
```

All eight neurons:

```
Z1 = [0.3342, -1.1176, -0.9201, -0.5456, 0.8506, 0.2700, 0.0350, 1.5250]
A1 = [0.3342,  0     ,  0     ,  0     , 0.8506, 0.2700, 0.0350, 1.5250]     (three neurons inactive)
```

**3. Hidden layer 2** (`Z2 = A1 @ W2 + b2`, then ReLU):

```
Z2 = [0.3181, 1.7020, -1.2387, 1.1206, -0.4328, 0.9353, 0.1689, 2.8061]
A2 = [0.3181, 1.7020,  0     , 1.1206,  0     , 0.9353, 0.1689, 2.8061]     (two neurons inactive)
```

**4. Output layer** (`Z3 = A2 @ W3 + b3`, then softmax):

```
Z3    = [-4.0611,   5.0729, 0.7598]          scores for setosa, versicolor, virginica
e^Z3  = [ 0.0172, 159.64  , 2.138 ]          total = 161.79
P     = [ 0.0001,   0.9867, 0.0132]
```

**5. Answer:** the highest probability is at position 1 → **versicolor**, with 98.67 %.

```
plant   : sepal length 6 cm, sepal width 2.9 cm, petal length 4.5 cm, petal width 1.5 cm
network : input(4) -> dense(8, relu) -> dense(8, relu) -> dense(3, softmax)   [139 trainable parameters]
  P(setosa    ) = 0.0001
  P(versicolor) = 0.9867
  P(virginica ) = 0.0132
predicted class: Iris versicolor
```

Nobody can say what an individual hidden neuron "means"; the 139 numbers were found by gradient
descent, not designed. What can be said is that the calculation is nothing more than the three
matrix operations above.

---

# 13. How we know it works: the three checks and their results

There are three different questions, and one check for each:

| question | check | command |
|---|---|---|
| Is the mathematics of backpropagation coded correctly? | gradient check | `python main.py gradcheck` |
| Does the network learn, and does it work on unseen flowers? | training log + test set | `python main.py train` |
| Is that result reliable or luck? | 30 repetitions | `python main.py repeat` |

## 13.1 Gradient check

```
network : input(4) -> dense(8, relu) -> dense(8, relu) -> dense(3, softmax)   [139 trainable parameters]
data    : 120 training samples, eps = 1e-06
checked : 139 parameters (every weight and bias)
relative error ||numeric - analytic|| / (||numeric|| + ||analytic||) = 2.875e-10
largest absolute difference of a single derivative               = 2.592e-10
backpropagation agrees with the numerical gradient
```

`2.875e-10` means 0.000 000 000 2875. For all 139 parameters, the slope computed by `backward` and
the slope found by trying it out agree to about nine decimal places. The backward pass is correct.

**Why the check uses small random biases.** While developing, the first version of this check ran
on a freshly created network (biases exactly 0) and reported an error of 0.02 — which looks like a
bug. It was investigated parameter group by parameter group: five of the six groups agreed to
1e-10, only `b2` did not. The cause: for 21 of the 120 training flowers, every neuron of hidden
layer 1 happened to be inactive, so hidden layer 2 received exactly `0 @ W2 + 0 = 0` — a
pre-activation sitting precisely on the corner of ReLU. There the slope to the left is 0 and to the
right 1; the "try it out" method averages the two, backpropagation uses 0 by convention, and neither
is "the" slope, because at a corner there is none. With biases that are not exactly 0 no value sits
on the corner and all 139 slopes agree. So that was a property of the check, not an error in
`backward`. (Whether it occurs depends on the random starting weights; with the starting weights of
`--seed 0` it does not.)

## 13.2 One training run (seed 0)

```
epoch     0   train loss 1.6887  acc  11.67%   |   test loss 1.7608  acc  20.00%
epoch    50   train loss 0.3858  acc  87.50%   |   test loss 0.4590  acc  80.00%
epoch   100   train loss 0.2041  acc  95.00%   |   test loss 0.3003  acc  93.33%
epoch   150   train loss 0.0999  acc  97.50%   |   test loss 0.1605  acc  93.33%
epoch   200   train loss 0.0705  acc  97.50%   |   test loss 0.1378  acc  93.33%
epoch   250   train loss 0.0591  acc  97.50%   |   test loss 0.1369  acc  93.33%
epoch   300   train loss 0.0530  acc  97.50%   |   test loss 0.1425  acc  93.33%
epoch   350   train loss 0.0488  acc  97.50%   |   test loss 0.1489  acc  93.33%
epoch   400   train loss 0.0463  acc  97.50%   |   test loss 0.1600  acc  93.33%
epoch   450   train loss 0.0444  acc  97.50%   |   test loss 0.1698  acc  93.33%
epoch   500   train loss 0.0429  acc  97.50%   |   test loss 0.1795  acc  93.33%

training set: loss 0.0429, accuracy 97.50%
test set    : loss 0.1795, accuracy 93.33%  (28 of 30 correct)
```

How to read it:

* **It learns.** The training loss falls from 1.69 (worse than guessing) to 0.04, the training
  accuracy rises from 12 % to 97.5 %.
* **It generalises.** On the 30 flowers it never saw, it gets 28 right (93.33 %).
* **It overfits a little — as expected without regularisation.** The training loss falls until the
  end. The test loss reaches its lowest value, 0.136, at epoch 230 and then *rises* to 0.180, while
  the test accuracy stays the same from epoch 100 on. What happens in that phase: the network
  becomes ever more confident about everything, including the two test flowers it gets wrong (the
  virginica in line 107 is called versicolor with probability 0.979), and being confidently wrong
  is punished heavily by the loss (section 2.8). Stopping at epoch 230 would be "early stopping", a
  regularisation technique that the assignment says is not needed, so the program does not do it.
* The two mistakes are the flowers in lines 78 and 107 of the file (table in section 9.9).

## 13.3 Thirty runs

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

* **The answer to "how good is this network?" is: 95.0 % on unseen flowers on average**, with a
  standard deviation of 3.6 points; the worst of the 30 runs had 86.7 % (4 mistakes), the best six
  had 100 %. The seed-0 run shown above (93.3 %) is a slightly below-average one.
* The training accuracy (98.8 %) is higher than the test accuracy (95.0 %) — the gap is the overfitting.
* **Setosa is never confused** (300 of 300). **All 45 mistakes are between versicolor and
  virginica.**

## 13.4 Why not 100 %?

Because versicolor and virginica overlap in their measurements; some flowers of one species simply
look like the other. The two mistakes of seed 0 show it: the *versicolor* in line 78 has petals of
5.0 × 1.7 cm, larger than the average versicolor (4.26 × 1.33) and close to the average virginica
(5.55 × 2.03); the *virginica* in line 107 has petals of 4.5 × 1.7 cm — smaller than that
versicolor. From these four measurements alone such flowers are genuinely ambiguous. Setosa, with
petals around 1.46 × 0.24 cm, is far away from both and is always recognised.

## 13.5 What happens with other settings

Each line: 30 runs (seeds 0–29), one thing changed from the defaults.

| setting | mean test accuracy | note |
|---|---|---|
| default (8+8 neurons, rate 0.1, 500 epochs) | 95.0 % | stored in `results/` |
| `--hidden 16 16` | 93.9 % | |
| `--lr 0.3` | 94.7 % | |
| `--epochs 2000` | 94.6 % | |
| `--hidden 16 16 --lr 0.3 --epochs 2000` | 93.9 % | 100 % training accuracy in every run |
| `--no-standardize` | 86.9 % (median 93.3 %) | 3 runs stuck at 33.3 % |

The first five differ by far less than the run-to-run spread of 3.6 points, so they are equally
good: a bigger or longer-trained network fits the training flowers more exactly but does not get
better on unseen ones. (These variants were run once to check; their output files are not kept in
`results/`. Any of them can be reproduced with `python main.py repeat ...`.)

The last line is different in kind. Without standardisation, in 3 of the 30 runs (seeds 9, 19, 29)
the network ends with a loss of exactly 1.0986 = ln 3 and 33.3 % accuracy: it answers 1/3, 1/3, 1/3
for every flower. Looking inside those runs shows that **all 8 neurons of hidden layer 2 are
inactive for all training flowers** within the first five epochs — in two of the three runs right
after the loss jumped *up* (to 7.7 and 9.8), a sign of a step that was too large for the unscaled
inputs. An inactive ReLU neuron outputs 0 and has slope 0, so no gradient flows through it and it
can never be switched on again. This is known as the **dead ReLU** problem. With standardised
inputs it did not happen in any of the 30 runs.

---

# 14. The files in `results/`

| file | written by | content |
|---|---|---|
| `seed0_report.txt` | `train` | the final report: network, settings, loss and accuracy, confusion matrix, per-class precision/recall, misclassified flowers |
| `seed0_history.csv` | `train` | one line per epoch (0 to 500): `epoch, train_loss, train_acc, test_loss, test_acc`. Open it in Excel to plot your own curves |
| `seed0_model.npz` | `train` | the trained network: `layer_sizes`, `W0`, `b0`, `W1`, `b1`, `W2`, `b2`, plus `scaler_mean`, `scaler_std`, `classes`, `features`. Read by `predict` |
| `seed0_curves.png` | `train` | loss (left) and accuracy (right) on the training and the test set after every epoch |
| `seed0_confusion.png` | `train` | the test-set confusion matrix as a picture |
| `repeat_runs.csv` | `repeat` | one line per run: `seed, train_loss, train_acc, test_loss, test_acc, test_errors, test_samples, time_s` |
| `repeat_summary.txt` | `repeat` | mean / std / min / median / max over the runs, the summed confusion matrix, per-class precision/recall |
| `repeat_confusion.png` | `repeat` | the summed confusion matrix as a picture |

The prefix `seed0` is the `--tag`; a run with `--seed 3` writes `seed3_*`, and `--tag wide` writes `wide_*`.

---

# 15. Why it was done this way (questions and answers)

**Why is the network written by hand with NumPy instead of using Keras or PyTorch?**
The assignment says "implement a simple neural network". With a library the whole network is five
lines and nothing of what happens inside is visible; written by hand, every step — the forward
pass, the gradients, the update — is in the code and can be explained and checked. The phrases "no
optimisation" and "no batching" also fit this reading: a library always requires you to choose an
optimiser and uses mini-batches by default, whereas here leaving them out is the simplest thing to
do. NumPy is used only for matrix arithmetic and random numbers; it knows nothing about neural
networks. This is an interpretation of the assignment, not something the assignment states; if the
course expects a library, the same architecture could be rebuilt there.

**Why 8 neurons in each hidden layer?**
The assignment fixes the number of hidden layers (2) but not their size. The problem is small (4
inputs, 3 classes, 150 flowers), so a small network is enough; 16 neurons per layer give the same
result (section 13.5). It can be changed with `--hidden H1 H2`.

**Why learning rate 0.1 and 500 epochs?**
With these values the training loss has fallen from 1.69 to 0.04 and the accuracies have long
stopped changing (the test accuracy from epoch 100). A three times larger rate or four times more
epochs give the same test accuracy (section 13.5).

**Why are the inputs standardised — is that not "optimisation"?**
It is preparation of the data, done once before training; it does not change the training rule
(still `weight −= rate × gradient`) and adds nothing to the loss. It is included because plain
gradient descent with one fixed step size works poorly when the inputs are all positive and of
different sizes — section 13.5 shows the measured difference (95.0 % vs 86.9 %, with three failed
runs). It can be switched off with `--no-standardize`.

**Why is the standardiser fitted on the training flowers only?**
So that the test flowers stay completely unseen. Their values must not influence anything the
network is trained with, not even the averages.

**Why a *stratified* split?**
So that each species has exactly 10 flowers in the test set and 40 in the training set. An
unbalanced test set would make the accuracy depend on luck even more.

**Why is the gradient divided by N (the number of flowers)?**
Because the loss is the *average* over the flowers. This keeps the size of a step independent of how
many flowers are used: the same learning rate works for 120 flowers or 1200.

**Why are the starting weights random but the biases zero?**
Random weights make the neurons different from each other (section 7.7). Once the weights differ,
the biases can start anywhere; 0 is the simplest.

**Why does the test loss go up while the test accuracy stays the same?**
Accuracy only counts right/wrong. The loss also measures confidence. Late in training the network
pushes its probabilities towards 0 and 1; for the flowers it gets wrong this makes the loss larger
although the number of mistakes does not change (section 13.2).

**Is the test set really not used for training?**
Yes. It is passed to `fit` only to be measured after each epoch for the curves (section 7.13). It
never enters `train_step`, and no decision (when to stop, which settings to use in a run) is taken
from it inside the program.

**What is deliberately *not* in the program?**
Weight decay, dropout, early stopping (regularisation); momentum, Adam, learning-rate schedules
(optimisers); mini-batches and shuffling between epochs (batching) — all because the assignment says
they are not needed. Also not included: a search for the best settings, and a separate validation
set (it would only be needed for such a search or for early stopping).

**Two small leftovers worth knowing about.** `NeuralNetwork.predict` exists but is not called by
any command (the commands take the `argmax` of the probabilities themselves). The `gradcheck`
command accepts `--epochs` and `--lr` although it trains nothing.

---

# 16. How to run it

Open a terminal in the `Task 3` folder.

```powershell
pip install -r requirements.txt          # once: installs numpy and matplotlib

python main.py data                      # show the data set          (add --all for all 150 flowers)
python main.py train                     # train + test one network, write results/seed0_*
python main.py predict 5.1 3.5 1.4 0.2   # classify a flower: sepal length, sepal width, petal length, petal width
python main.py repeat                    # 30 runs with seeds 0..29, write results/repeat_*
python main.py gradcheck                 # verify backpropagation
```

Useful variations:

```powershell
python main.py train --seed 3                              # another split and other starting weights
python main.py train --hidden 16 16 --lr 0.3 --epochs 1000 --tag wide
python main.py predict 6.9 3.1 5.4 2.1 --model results/wide_model.npz
python main.py repeat --runs 100
python main.py repeat --no-standardize --out results/raw   # see the effect of standardisation
python main.py train --help                                # list of options of a command
```

Every option of every command is listed in `commands.txt`. Because everything random is controlled
by the seed, repeating a command gives exactly the same numbers again.

---

# 17. Index of every function

## `lab3/data.py`

| name | what it does | section |
|---|---|---|
| `FEATURES` | the four feature names | 6.1 |
| `Dataset` | the data in memory: `X`, `y`, `classes`, `features` | 6.2 |
| `Dataset.n_samples`, `.n_features`, `.n_classes` | sizes: 150, 4, 3 | 6.2 |
| `Dataset.summary` | text table of the data set | 6.2 |
| `load_iris` | read `iris.data` into a `Dataset` | 6.3 |
| `stratified_split` | random training/test row numbers with equal class shares | 6.4 |
| `Standardizer` | stores mean and std of each feature | 6.5 |
| `Standardizer.fit` | compute mean and std from given rows | 6.5 |
| `Standardizer.identity` | a standardiser that changes nothing | 6.5 |
| `Standardizer.transform` | apply `(x − mean) / std` | 6.5 |
| `one_hot` | class numbers → rows of 0/1 | 6.6 |

## `lab3/network.py`

| name | what it does | section |
|---|---|---|
| `relu` | negative → 0, rest unchanged | 7.2 |
| `relu_derivative` | slope of ReLU: 1 where positive, else 0 | 7.3 |
| `softmax` | scores → probabilities that sum to 1 (per row) | 7.4 |
| `cross_entropy` | the loss: average of −ln(probability of the correct class) | 7.5 |
| `History` | loss and accuracy after every epoch | 7.6 |
| `History.rows` | the history as rows for a CSV file | 7.6 |
| `NeuralNetwork.__init__` | create the layers with random starting weights | 7.7 |
| `NeuralNetwork.n_parameters` | count the weights and biases (139) | 7.8 |
| `NeuralNetwork.describe` | one-line description of the architecture | 7.8 |
| `NeuralNetwork.forward` | **forward pass**: inputs → all layer values → probabilities | 7.9 |
| `NeuralNetwork.predict_proba` | probabilities only | 7.10 |
| `NeuralNetwork.predict` | class numbers only (not used by the commands) | 7.10 |
| `NeuralNetwork.loss` | forward pass + cross-entropy | 7.10 |
| `NeuralNetwork.evaluate` | loss and accuracy | 7.10 |
| `NeuralNetwork.backward` | **backpropagation**: the gradient of every weight and bias | 7.11 |
| `NeuralNetwork.train_step` | **one gradient-descent step**: forward, backward, update | 7.12 |
| `NeuralNetwork.fit` | the training loop over all epochs, records the history | 7.13 |
| `NeuralNetwork.save` | write weights, biases and extras to an `.npz` file | 7.14 |
| `NeuralNetwork.load` | read them back | 7.14 |
| `gradient_check` | compare `backward` with numerically estimated slopes | 7.15 |

## `lab3/experiment.py`

| name | what it does | section |
|---|---|---|
| `TrainConfig` | the settings of one experiment | 9.2 |
| `TrainConfig.describe` | the settings as one line of text | 9.2 |
| `TrainResult` | everything one experiment produced | 9.3 |
| `TrainResult.train_loss`, `.train_acc`, `.test_loss`, `.test_acc` | final values | 9.3 |
| `TrainResult.test_errors` | number of misclassified test flowers | 9.3 |
| `confusion_matrix` | count true class vs predicted class | 9.4 |
| `split_and_scale` | split + fit the standardiser + seed for the weights | 9.5 |
| `train_once` | **one complete experiment** | 9.6 |
| `format_confusion` | confusion matrix as a text table | 9.7 |
| `format_class_metrics` | precision, recall, F1 per class | 9.8 |
| `format_misclassified` | table of the wrongly classified test flowers | 9.9 |
| `format_result` | the complete text report | 9.10 |
| `write_csv` | write rows to a CSV file | 9.11 |
| `repeat` | run the experiment once per seed, compute statistics | 9.12 |

## `lab3/plotting.py`

| name | what it does | section |
|---|---|---|
| `get_pyplot` | load matplotlib if available | 10.1 |
| `plot_history` | figure with the loss and accuracy curves | 10.2 |
| `plot_confusion` | figure of a confusion matrix | 10.3 |

## `main.py`

| name | what it does | section |
|---|---|---|
| `HERE`, `DEFAULT_DATA`, `DEFAULT_OUT` | folder of the program, default data file, default output folder | 11.1 |
| `_config` | typed options → `TrainConfig`, with validity checks | 11.2 |
| `cmd_data` | command `data` | 11.3 |
| `cmd_train` | command `train` | 11.4 |
| `cmd_predict` | command `predict` | 11.5 |
| `cmd_repeat` | command `repeat` | 11.6 |
| `cmd_gradcheck` | command `gradcheck` | 11.7 |
| `build_parser` | definition of all commands and options | 11.8 |
| `main` | read the command line, call the chosen command | 11.9 |

---

# 18. Glossary

| word | meaning |
|---|---|
| accuracy | fraction of flowers classified correctly |
| activation | the output of a neuron (after the activation function) |
| activation function | the function applied to a neuron's sum: ReLU in the hidden layers, softmax at the output |
| backpropagation | computing the gradient layer by layer from the output back to the input |
| batch / mini-batch | a subset of the training set used for one update; not used here (always the full set) |
| bias | the number a neuron adds to its weighted sum; adjustable |
| class | the category to predict: setosa, versicolor, virginica |
| confusion matrix | table of true class (rows) against predicted class (columns) |
| cross-entropy | the loss used here: −ln of the probability given to the correct class |
| dead ReLU | a ReLU neuron that is inactive for every input and therefore can never change again |
| dense / fully connected | a layer in which every neuron receives every output of the previous layer |
| epoch | one pass over the training set; here = one update |
| feature | one measured property of a flower (4 of them) |
| forward pass | computing the network's output from its input |
| gradient | for every parameter, the slope of the loss with respect to it |
| gradient check | test that compares backpropagation with slopes found by trying small changes |
| gradient descent | repeatedly moving every parameter a small step against its gradient |
| hidden layer | a layer between input and output |
| learning rate | the step length of gradient descent (0.1) |
| logit / score | an output neuron's value before softmax |
| loss | one number saying how wrong the network is; training makes it small |
| matrix | a table of numbers with rows and columns |
| neuron | weighted sum of inputs plus bias, followed by an activation function |
| one-hot | writing class `k` as a row of zeros with a 1 at position `k` |
| optimiser | a refined update rule (momentum, Adam, …); not used here |
| overfitting | learning peculiarities of the training data that do not carry over to new data |
| parameter | a weight or a bias; the 139 numbers that training adjusts |
| pre-activation | a neuron's weighted sum plus bias, before the activation function (`Z`) |
| precision / recall | of the flowers called class k, the share that is right / of the real class-k flowers, the share that was found |
| regularisation | techniques against overfitting (weight decay, dropout, early stopping); not used here |
| ReLU | activation function `max(z, 0)` |
| sample | one flower = one row of the data |
| seed | the starting number of the random-number generator; same seed, same result |
| softmax | turns the three output scores into probabilities that sum to 1 |
| standardisation | rescaling each feature to mean 0 and standard deviation 1 |
| test set | the 30 flowers kept away from training and used only to measure the result |
| training set | the 120 flowers the network learns from |
| weight | the number by which a neuron multiplies one of its inputs; adjustable |
