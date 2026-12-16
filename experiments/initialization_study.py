"""6 - Weight initialization study

Compare zeros, 0.01·N(0,1), Xavier and He (optionally 1.0·N(0,1)) on the same network and data.
(1) Deep diagnostic net (5-6 hidden layers of 256): one batch forward, histogram + mean/std of the
    activations per layer for each scheme (MLP.hidden_activations).
(2) Training loss curves for each scheme. Biases start at 0.
Expected: zeros stays near chance (~10-11%), small random vanishes in deep nets, He is best for ReLU.

Run from the project root:  python -m experiments.initialization_study
"""


def main():
    raise NotImplementedError("6 - Weight initialization study: not written yet")


if __name__ == "__main__":
    main()
