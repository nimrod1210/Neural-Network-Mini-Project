"""
Trains and evaluates multi-layer neural networks (`arch="mlp"`) and residual
networks (`arch="resnet"`) on `PeaksData.mat`, `GMMData.mat`, and
`SwissRollData.mat` using Part 1 `sgd` (Vanilla / Momentum) and `rmsprop`.

Saves loss/accuracy curves and architecture comparison figures to `figures/part2/`.
"""

import os
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_data
from sgd import sgd
from rmsprop import rmsprop
from neural_net import NeuralNetwork

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_PART2_DIR = os.path.join(BASE_DIR, "figures", "part2")


def train_single_network(
    dataset_name: str,
    arch: str = "mlp",
    activation: str = "tanh",
    hidden_dim: int = 32,
    num_hidden_layers: int = 3,
    optimizer: str = "rmsprop",
    lr: float = 0.005,
    batch_size: int = 64,
    num_epochs: int = 100,
    gamma: float = 0.9,
    rho: float = 0.9,
    seed: int = 42,
) -> Tuple[NeuralNetwork, np.ndarray, Dict[str, List[float]]]:
    """
    Load a dataset, instantiate a `NeuralNetwork`, and optimize its flattened
    parameters `theta` using Part 1 `sgd` or `rmsprop`.

    Args:
        dataset_name (str): Dataset filename (`"PeaksData.mat"`, `"GMMData.mat"`,
            or `"SwissRollData.mat"`).
        arch (str, optional): `"mlp"` or `"resnet"`. Defaults to `"mlp"`.
        activation (str, optional): `"tanh"` or `"relu"`. Defaults to `"tanh"`.
        hidden_dim (int, optional): Width of each hidden layer. Defaults to 32.
        num_hidden_layers (int, optional): Number of hidden layers/blocks. Defaults to 3.
        optimizer (str, optional): `"sgd"` or `"rmsprop"`. Defaults to `"rmsprop"`.
        lr (float, optional): Step size. Defaults to 0.005.
        batch_size (int, optional): Mini-batch size. Defaults to 64.
        num_epochs (int, optional): Training epochs. Defaults to 100.
        gamma (float, optional): Momentum factor when `optimizer == "sgd"`. Defaults to 0.9.
        rho (float, optional): Decay rate when `optimizer == "rmsprop"`. Defaults to 0.9.
        seed (int, optional): Random seed. Defaults to 42.

    Returns:
        net (NeuralNetwork): Trained network instance (with best/final `theta` unpacked).
        theta_opt (np.ndarray, shape (P, 1)): Trained flattened parameter vector.
        history (dict[str, list[float]]): Per-epoch `"train_loss"`, `"val_loss"`,
            `"train_acc"`, and `"val_acc"`.
    """
    # TODO:
    # 1. Yt, Ct, Yv, Cv = load_data(os.path.join(BASE_DIR, dataset_name))
    # 2. Instantiate NeuralNetwork(d_in=Yt.shape[0], n_classes=Ct.shape[0], ...)
    # 3. theta0 = net.pack_params()
    # 4. Call sgd(net.loss_and_grad, Yt, Ct, theta0, ..., Xv=Yv, Cv=Cv, acc_fn=net.predict_accuracy)
    #    or rmsprop(net.loss_and_grad, Yt, Ct, theta0, ..., Xv=Yv, Cv=Cv, acc_fn=net.predict_accuracy)
    # 5. net.unpack_params(theta_opt) and return net, theta_opt, history
    raise NotImplementedError


def plot_part2_comparison(
    dataset_name: str,
    runs: Dict[str, Dict[str, List[float]]],
    out_filename: str,
    out_dir: str = FIG_PART2_DIR,
) -> None:
    """
    Plot and save a 2-panel comparison figure (Training Loss on left, Validation
    Accuracy on right) across multiple Part 2 configurations (e.g., Linear baseline
    vs. MLP vs. ResNet).

    Args:
        dataset_name (str): Dataset title shown in subplots.
        runs (dict[str, dict[str, list[float]]]): Mapping from legend label to
            the `history` dictionary returned by `train_single_network`.
        out_filename (str): Output PNG filename saved inside `out_dir`.
        out_dir (str, optional): Target output folder. Defaults to `FIG_PART2_DIR`.

    Returns:
        None: Saves the figure to disk and closes the Matplotlib handle.
    """
    # TODO: Create 1x2 subplots plotting `train_loss` and `val_acc` for each entry in `runs`
    #       and save to os.path.join(out_dir, out_filename).
    raise NotImplementedError


if __name__ == "__main__":
    os.makedirs(FIG_PART2_DIR, exist_ok=True)
    DATASETS = ["PeaksData.mat", "GMMData.mat", "SwissRollData.mat"]

    # TODO: Run Part 2 experiments across DATASETS:
    #   (a) Architecture comparison: MLP vs. ResNet (varying depth / hidden_dim)
    #   (b) Activation comparison: tanh vs. relu
    #   (c) Optimizer & hyperparameter comparison: Momentum vs. RMSProp
    print("Skeleton ready: implement TODO blocks in activations.py, layers.py, neural_net.py, and train_nn_part2.py.")
