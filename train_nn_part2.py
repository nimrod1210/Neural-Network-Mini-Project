"""
Trains and evaluates multi-layer neural networks (`arch="mlp"`) and residual
networks (`arch="resnet"`) on `PeaksData.mat`, `GMMData.mat`, and
`SwissRollData.mat` using Part 1 `sgd` (Vanilla / Momentum) and `rmsprop`.

Saves loss/accuracy curves and architecture comparison figures to `figures/part2/`.
"""

import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_data
from sgd import sgd
from rmsprop import rmsprop
from neural_net import NeuralNetwork

#_______________________________________________________________________________
#------------------------------------globals-----------------------------------
#_______________________________________________________________________________
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_PART2_DIR = os.path.join(BASE_DIR, "figures", "part2", "neural_net_training_results")
#_______________________________________________________________________________
#------------------------------------globals-----------------------------------
#_______________________________________________________________________________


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
    subsample_size: Optional[int] = None,
    lr_decay: float = 1.0,
    nesterov: bool = False,
    eps: float = 1e-8,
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
        subsample_size (int, optional): Random subset size for per-epoch metric
            evaluation. Defaults to None.
        lr_decay (float, optional): Multiplicative decay applied to `current_lr`
            after each epoch. Defaults to 1.0.
        nesterov (bool, optional): Use Nesterov momentum when `optimizer == "sgd"`.
            Defaults to False.
        eps (float, optional): Numerical stability constant when
            `optimizer == "rmsprop"`. Defaults to 1e-8.

    Returns:
        net (NeuralNetwork): Trained network instance (with best/final `theta` unpacked).
        theta_opt (np.ndarray, shape (P, 1)): Trained flattened parameter vector.
        history (dict[str, list[float]]): Per-epoch `"train_loss"`, `"val_loss"`,
            `"train_acc"`, and `"val_acc"`.
    """
    Yt, Ct, Yv, Cv = load_data(os.path.join(BASE_DIR, dataset_name))
    Neural_net = NeuralNetwork(
        d_in=Yt.shape[0],
        hidden_dim=hidden_dim,
        n_classes=Ct.shape[0],
        num_hidden_layers=num_hidden_layers,
        arch=arch,
        activation=activation,
        seed=seed,
    )
    theta0 = Neural_net.pack_params()

    if optimizer == "sgd":
        theta_opt, history = sgd(
            Neural_net.loss_and_grad,
            Yt,
            Ct,
            theta0,
            lr=lr,
            batch_size=batch_size,
            num_epochs=num_epochs,
            Xv=Yv,
            Cv=Cv,
            acc_fn=Neural_net.predict_accuracy,
            subsample_size=subsample_size,
            lr_decay=lr_decay,
            gamma=gamma,
            seed=seed,
            nesterov=nesterov,
        )
    elif optimizer == "rmsprop":
        theta_opt, history = rmsprop(
            Neural_net.loss_and_grad,
            Yt,
            Ct,
            theta0,
            lr=lr,
            batch_size=batch_size,
            num_epochs=num_epochs,
            rho=rho,
            eps=eps,
            Xv=Yv,
            Cv=Cv,
            acc_fn=Neural_net.predict_accuracy,
            subsample_size=subsample_size,
            lr_decay=lr_decay,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown optimizer '{optimizer}'. Expected 'sgd' or 'rmsprop'.")

    Neural_net.unpack_params(theta_opt)
    return Neural_net, theta_opt, history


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
    os.makedirs(out_dir, exist_ok=True)
    title_name = os.path.splitext(dataset_name)[0]
    fig,(ax_loss,ax_acc) = plt.subplots(1,2,figsize=(12,4.5))
    for label, history in runs.items():
        train_loss = history["train_loss"]
        epochs_loss = np.arange(1,len(train_loss)+1)
        ax_loss.plot(epochs_loss,train_loss,linewidth =2,label=label)
        val_acc = history.get("val_acc", [])
        if val_acc:
            epochs_acc = np.arange(1, len(val_acc) + 1)
            ax_acc.plot(epochs_acc, val_acc, linewidth=2, label=label)
    ax_loss.set_title(f"{title_name} — Training Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8)

    ax_acc.set_title(f"{title_name} — Validation Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(fontsize=8)

    fig.tight_layout()
    save_path = os.path.join(out_dir, out_filename)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot -> {save_path}")

def run_experiment(
    dataset_name: str,
    title_tag: str,
    configs: List[Tuple[str, dict]],
    shared_kwargs: dict,
    out_filename: str,
) -> None:
    """Train a list of `(label, overrides)` configs, print final metrics, and save one 2-panel plot."""
    print(f"\n--- {title_tag} ---")
    runs: Dict[str, Dict[str, List[float]]] = {}

    for label, overrides in configs:
        # Merge dicts so any key in `overrides` replaces its default in `shared_kwargs`
        cfg = {**shared_kwargs, **overrides}
        _, _, history = train_single_network(dataset_name, **cfg)
        runs[label] = history

        print(
            f"  {label:30s} | final loss={history['train_loss'][-1]:.4f} "
            f"| final val_acc={history['val_acc'][-1]:.2f}% "
            f"| best val_acc={max(history['val_acc']):.2f}%"
        )

    plot_part2_comparison(dataset_name, runs, out_filename=out_filename)

if __name__ == "__main__":
    os.makedirs(FIG_PART2_DIR, exist_ok=True)
    DATASETS = ["PeaksData.mat", "GMMData.mat", "SwissRollData.mat"]

    # TODO: Run Part 2 experiments across DATASETS:
    #   (a) Architecture comparison: MLP vs. ResNet (varying depth / hidden_dim)
    #   (b) Activation comparison: tanh vs. relu
    #   (c) Optimizer & hyperparameter comparison: Momentum vs. RMSProp
    #   (d) Optimizer & hyperparameter comparsion: Momentum vs. RMSProp vs. sgd
    # might cut d not sure if it still needed
    os.makedirs(FIG_PART2_DIR, exist_ok=True)
    DATASETS = ["PeaksData.mat", "GMMData.mat", "SwissRollData.mat"]

    # Held constant across every run unless explicitly overridden
    BASE_CFG = dict(batch_size=64, num_epochs=100, seed=42)

    for dataset_name in DATASETS:
        stem = os.path.splitext(dataset_name)[0].lower()  # "PeaksData.mat" -> "peaksdata"
        print(f"\n================ {dataset_name} ================")
        
        
        """ 
        # (a) Architecture: MLP vs. ResNet across depth (L) and width (H)
        arch_configs = [
                            ("MLP (L=3, H=32)",    dict(arch="mlp",    num_hidden_layers=3, hidden_dim=32)),
                            ("MLP (L=6, H=32)",    dict(arch="mlp",    num_hidden_layers=6, hidden_dim=32)),
                            ("ResNet (L=3, H=32)", dict(arch="resnet", num_hidden_layers=3, hidden_dim=32)),
                            ("ResNet (L=6, H=32)", dict(arch="resnet", num_hidden_layers=6, hidden_dim=32)),
                            ("ResNet (L=3, H=64)", dict(arch="resnet", num_hidden_layers=3, hidden_dim=64)),
                        ]
        run_experiment(
            dataset_name,
            "(a) Architecture (MLP vs. ResNet, depth & width)",
            arch_configs,
            {**BASE_CFG, "activation": "tanh", "optimizer": "rmsprop", "lr": 0.005},
            f"{stem}_arch_comparison.png",
        )

        # (b) Activation: tanh vs. relu (same depth, width, and optimizer)
        act_configs = [
            ("MLP (tanh)",    dict(arch="mlp",    activation="tanh")),
            ("MLP (relu)",    dict(arch="mlp",    activation="relu")),
            ("ResNet (tanh)", dict(arch="resnet", activation="tanh")),
            ("ResNet (relu)", dict(arch="resnet", activation="relu")),
        ]
        run_experiment(
            dataset_name,
            "(b) Activation (tanh vs. relu)",
            act_configs,
            {**BASE_CFG, "hidden_dim": 32, "num_hidden_layers": 3, "optimizer": "rmsprop", "lr": 0.005},
            f"{stem}_activation_comparison.png",
        )

        # (c) Optimizer & hyperparameters: Vanilla SGD vs. Momentum vs. Nesterov vs. RMSProp
        # Note: with gamma=0.9, SGD's effective step is ~lr / (1 - gamma) = 10 * lr,
        # so Vanilla SGD (gamma=0.0) uses a larger lr to keep the comparison fair.
        opt_configs = [
            ("Vanilla SGD (lr=0.05)",          dict(optimizer="sgd",     lr=0.05,  gamma=0.0)),
            ("SGD+Momentum (lr=0.005, g=0.9)", dict(optimizer="sgd",     lr=0.005, gamma=0.9)),
            ("SGD+Nesterov (lr=0.005, g=0.9)", dict(optimizer="sgd",     lr=0.005, gamma=0.9, nesterov=True)),
            ("RMSProp (lr=0.001, r=0.9)",      dict(optimizer="rmsprop", lr=0.001, rho=0.9)),
            ("RMSProp (lr=0.005, r=0.9)",      dict(optimizer="rmsprop", lr=0.005, rho=0.9)),
        ]
        run_experiment(
            dataset_name,
            "(c) Optimizer (Vanilla SGD vs. Momentum vs. RMSProp)",
            opt_configs,
            {**BASE_CFG, "arch": "resnet", "activation": "tanh", "hidden_dim": 32, "num_hidden_layers": 3},
            f"{stem}_optimizer_comparison.png",
        ) """
        arch_configs = [
                    ("MLP (L=3, H=32)",    dict(arch="mlp",    num_hidden_layers=3, hidden_dim=32)),
                    ("MLP (L=6, H=32)",    dict(arch="mlp",    num_hidden_layers=6, hidden_dim=32)),
                    ("ResNet (L=3, H=32)", dict(arch="resnet", num_hidden_layers=3, hidden_dim=32)),
                    ("ResNet (L=6, H=32)", dict(arch="resnet", num_hidden_layers=6, hidden_dim=32)),
                    ("ResNet (L=3, H=64)", dict(arch="resnet", num_hidden_layers=3, hidden_dim=64)),
                ]
        # (a) Architecture — Round 2 (lr=0.001, lr_decay=0.98)
        run_experiment(
            dataset_name,
            "(a) Architecture R2 (lr=0.001, decay=0.98)",
            arch_configs,
            {**BASE_CFG, "activation": "tanh", "optimizer": "rmsprop", "lr": 0.001, "lr_decay": 0.98},
            f"{stem}_arch_comparison_r2.png",
        )

        # (b) Activation — Round 2 (lr=0.001, lr_decay=0.98)
        act_configs = [
                    ("MLP (tanh)",    dict(arch="mlp",    activation="tanh")),
                    ("MLP (relu)",    dict(arch="mlp",    activation="relu")),
                    ("ResNet (tanh)", dict(arch="resnet", activation="tanh")),
                    ("ResNet (relu)", dict(arch="resnet", activation="relu")),
                ]
        run_experiment(
            dataset_name,
            "(b) Activation R2 (lr=0.001, decay=0.98)",
            act_configs,
            {**BASE_CFG, "hidden_dim": 32, "num_hidden_layers": 3, "optimizer": "rmsprop", "lr": 0.001, "lr_decay": 0.98},
            f"{stem}_activation_comparison_r2.png",
        )
        """ 
        # (c) Optimizer & Hyperparameters — Round 2 (decay + stronger momentum + rho=0.99)
        opt_configs_r2 = [
            ("Vanilla SGD (lr=0.05, d=0.98)",        dict(optimizer="sgd",     lr=0.05,  gamma=0.0,  lr_decay=0.98)),
            ("SGD+Mom (lr=0.005, g=0.9, d=0.98)",      dict(optimizer="sgd",     lr=0.005, gamma=0.9,  lr_decay=0.98)),
            ("SGD+Mom (lr=0.01, g=0.9, d=0.98)",       dict(optimizer="sgd",     lr=0.01,  gamma=0.9,  lr_decay=0.98)),
            ("SGD+Nest (lr=0.005, g=0.95, d=0.98)",    dict(optimizer="sgd",     lr=0.005, gamma=0.95, lr_decay=0.98, nesterov=True)),
            ("RMSProp (lr=0.001, r=0.9, d=0.98)",      dict(optimizer="rmsprop", lr=0.001, rho=0.9,    lr_decay=0.98)),
            ("RMSProp (lr=0.003, r=0.99, d=0.97)",     dict(optimizer="rmsprop", lr=0.003, rho=0.99,   lr_decay=0.97)),
        ]
        run_experiment(
            dataset_name,
            "(c) Optimizer R2 (decay, momentum & rho)",
            opt_configs_r2,
            {**BASE_CFG, "arch": "resnet", "activation": "tanh", "hidden_dim": 32, "num_hidden_layers": 3},
            f"{stem}_optimizer_comparison_r2.png",
        ) """
        # (c) Optimizer — Round 3: isolate rho=0.99 vs. lr_decay=0.97 on RMSProp,
        # and test gentler decay (d=0.99) on the weaker SGD configs.
        opt_configs_r3 = [
            ("Vanilla SGD (lr=0.05, d=0.99)",      dict(optimizer="sgd",     lr=0.05,  gamma=0.0,  lr_decay=0.99)),
            ("SGD+Mom (lr=0.005, g=0.9, d=0.99)",  dict(optimizer="sgd",     lr=0.005, gamma=0.9,  lr_decay=0.99)),
            ("RMSProp (lr=0.003, r=0.9, d=0.97)",  dict(optimizer="rmsprop", lr=0.003, rho=0.9,    lr_decay=0.97)),
            ("RMSProp (lr=0.003, r=0.9, d=0.99)",  dict(optimizer="rmsprop", lr=0.003, rho=0.9,    lr_decay=0.99)),
            ("RMSProp (lr=0.003, r=0.99, d=0.97)", dict(optimizer="rmsprop", lr=0.003, rho=0.99,   lr_decay=0.97)),
            ("RMSProp (lr=0.003, r=0.99, d=0.99)", dict(optimizer="rmsprop", lr=0.003, rho=0.99,   lr_decay=0.99)),
        ]
        run_experiment(
            dataset_name,
            "(c) Optimizer R3 (isolate rho & decay)",
            opt_configs_r3,
            {**BASE_CFG, "arch": "resnet", "activation": "tanh", "hidden_dim": 32, "num_hidden_layers": 3},
            f"{stem}_optimizer_comparison_r3.png",
        )

