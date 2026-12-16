# Neural-Network-from-Scratch
Multi-layer neural network built from scratch in NumPy for MNIST, with a comparison to spiking neural networks.

## Project structure

```
neuralnet/                      the library: NumPy only (sklearn only to download MNIST)
    config.py                   seed, paths, random generator
    data.py                     loading MNIST, 50k / 10k / 10k split
    preprocessing.py            centering and normalization (train statistics only)
    initialization.py           zeros, small random, Xavier, He, large
    layers.py                   forward and backward: affine, ReLU, Sigmoid, Tanh
    losses.py                   softmax cross-entropy, multiclass SVM, L2 penalty
    models.py                   MLP: score function (forward) and backpropagation (backward)
    optimizers.py               SGD, Momentum, Nesterov, Adam
    training.py                 the generic train() loop, returns a history dict
    evaluation.py               accuracy, confusion matrix, result tables
    gradient_check.py           numerical gradients and relative error
    baselines.py                NumPy SGDClassifier for the preprocessing comparison
    plotting.py                 shared figures

experiments/                    one script per task, in project order
    data_split.py               1  load and split MNIST, sanity checks
    preprocessing_comparison.py 2  raw / scaled / centered / standardized inputs
    linear_baseline.py          3  linear softmax classifier (~92% val)
    gradient_verification.py    5  numerical gradient check (the gate)
    initialization_study.py     6  weight initialization schemes
    activation_comparison.py    7  architecture, Sigmoid / Tanh / ReLU
    loss_regularization.py      8  softmax vs SVM, λ sweep
    optimizer_comparison.py     9  SGD, Momentum, Nesterov, Adam
    hyperparameter_sensitivity.py 10  LR, λ, batch size, width, depth
    final_evaluation.py         11  final model, one-time test evaluation

results/figures/                saved plots
results/tables/                 saved results (JSON), collected by the final evaluation
```

Task 4 (building blocks) is the library itself: `layers.py`, `losses.py`, `models.py`.

## Running

From the project root, with the virtual environment:

```
pip install -r requirements.txt
python -m experiments.data_split
python -m experiments.linear_baseline
```
