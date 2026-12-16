"""10 - Hyperparameter sensitivity

Change one factor at a time around the best configuration:
learning rate 1e-4 … 1, λ 0 … 1e-2, batch size 16 … 256, width 64 … 512, depth 1 … 3 hidden layers.
Plots: loss vs iterations, train/val accuracy vs epochs, LR sweep and λ sweep charts.
Run sweeps on a 10k training subset (data.subset) for 5-10 epochs.

Run from the project root:  python -m experiments.hyperparameter_sensitivity
"""


def main():
    raise NotImplementedError("10 - Hyperparameter sensitivity: not written yet")


if __name__ == "__main__":
    main()
