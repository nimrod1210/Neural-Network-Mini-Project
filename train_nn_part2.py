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

#**********************************************************************************
#*********************************helper for plot*********************************
#**********************************************************************************

def _warn_missing_splits(run_label: str, dataset_name: str, history: Dict[str, List[float]]) -> None:
    missing = [k for k in ("train_loss", "val_loss", "train_acc", "val_acc") if not history.get(k)]
    if missing:
        print(f"[WARN] '{run_label}' on {dataset_name} is missing {', '.join(missing)} " f"— check that the optimizer populates all 4 history keys.")
        
def plot_train_val_curves(
    dataset_name: str,
    run_label: str,
    history: Dict[str, List[float]],
    out_filename: str,
    out_dir: str = FIG_PART2_DIR,
) -> None:
    """
    Plot Part I §2.3-style Train vs. Validation learning curves for a single run:
      - Left panel:  train_loss (solid) & val_loss (dashed) per epoch
      - Right panel: train_acc  (solid) & val_acc  (dashed) per epoch
    """
    os.makedirs(out_dir, exist_ok=True)
    _warn_missing_splits(run_label, dataset_name, history)    
    title_name = os.path.splitext(dataset_name)[0]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
    for key, ls, lbl in [("train_loss", "--", "Train Loss"), ("val_loss", "-", "Val Loss")]:
        vals = history.get(key, [])
        if vals:
            ax_loss.plot(np.arange(1, len(vals) + 1), vals, linewidth=2, linestyle=ls, label=lbl)
    ax_loss.set_title(f"{title_name} — Loss ({run_label})")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=10)
    for key, ls, lbl in [("train_acc", "--", "Train Acc"), ("val_acc", "-", "Val Acc")]:
        vals = history.get(key, [])
        if vals:
            ax_acc.plot(np.arange(1, len(vals) + 1), vals, linewidth=2, linestyle=ls, label=lbl)
    ax_acc.set_title(f"{title_name} — Accuracy ({run_label})")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(fontsize=10)
    fig.tight_layout()
    save_path = os.path.join(out_dir, out_filename)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot -> {save_path}")
        
        
def plot_train_val_comparison_grid(
    dataset_name: str,
    runs: Dict[str, Dict[str, List[float]]],
    out_filename: str,
    out_dir: str = FIG_PART2_DIR,
    subtitle: str = "Train vs. Validation",  
) -> None:
    """
    Compare multiple configs side-by-side without clutter:
      - 1 row per config, shared y-axes across rows
      - Solid = Train, Dashed = Validation
    """
    os.makedirs(out_dir, exist_ok=True)
    n_rows = len(runs)
    title_name = os.path.splitext(dataset_name)[0]
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 3.6 * n_rows), sharex=True, sharey="col", squeeze=False)

    for row_idx, (label, history) in enumerate(runs.items()):
        _warn_missing_splits(label, dataset_name, history)
        ax_loss, ax_acc = axes[row_idx]
        for key, ls, lbl in [("train_loss", "--", "Train Loss"), ("val_loss", "-", "Val Loss")]:
            vals = history.get(key, [])
            if vals:
                ax_loss.plot(np.arange(1, len(vals) + 1), vals, linewidth=2, linestyle=ls, label=lbl)
        ax_loss.set_title(f"{label} — Loss")
        ax_loss.set_ylabel("Cross-Entropy Loss")
        ax_loss.grid(True, alpha=0.3)
        ax_loss.legend(fontsize=8)
        for key, ls, lbl in [("train_acc", "--", "Train Acc"), ("val_acc", "-", "Val Acc")]:
            vals = history.get(key, [])
            if vals:
                ax_acc.plot(np.arange(1, len(vals) + 1), vals, linewidth=2, linestyle=ls, label=lbl)
        ax_acc.set_title(f"{label} — Accuracy")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(True, alpha=0.3)
        ax_acc.legend(fontsize=8)
        if row_idx == n_rows - 1:
            ax_loss.set_xlabel("Epoch")
            ax_acc.set_xlabel("Epoch")
    fig.suptitle(f"{title_name} — {subtitle}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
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
) -> Dict[str, Dict[str, List[float]]]:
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
    return runs

if __name__ == "__main__":
    os.makedirs(FIG_PART2_DIR, exist_ok=True)
    DATASETS = ["PeaksData.mat", "GMMData.mat", "SwissRollData.mat"]

    # Held constant across every run unless explicitly overridden
    BASE_CFG = dict(batch_size=64, num_epochs=100, seed=42)

    # Best shared RMSProp configuration from prior rounds for (a) and (b)
    BEST_RMSPROP = dict(optimizer="rmsprop", lr=0.001, rho=0.9, lr_decay=0.98)
     # Optimizer finalists plotted in the Train vs. Validation diagnostic grid
    FINALIST_LABELS = [
        "RMSProp (lr=0.001, r=0.9, d=0.98)",
        "RMSProp (lr=0.003, r=0.9, d=0.97)",
        "SGD+Mom (lr=0.01, g=0.9, d=0.98)",
    ]

    BATCH_SIZES = [16, 64, 256]
    for dataset_name in DATASETS:
        stem = os.path.splitext(dataset_name)[0].lower()  # "PeaksData.mat" -> "peaksdata"
        print(f"\n================ {dataset_name} ================")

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
            {**BASE_CFG, "activation": "tanh", **BEST_RMSPROP},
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
            {**BASE_CFG, "hidden_dim": 32, "num_hidden_layers": 3, **BEST_RMSPROP},
            f"{stem}_activation_comparison.png",
        )

        # (c) Optimizer comparison: best verified hyperparameters per optimizer family
        opt_configs = [
            ("Vanilla SGD (lr=0.05, d=1.0)",      dict(optimizer="sgd",     lr=0.05,  gamma=0.0,  lr_decay=1.0)),
            ("SGD+Mom (lr=0.01, g=0.9, d=0.98)",  dict(optimizer="sgd",     lr=0.01,  gamma=0.9,  lr_decay=0.98)),
            ("SGD+Nest (lr=0.005, g=0.95, d=0.98)", dict(optimizer="sgd",   lr=0.005, gamma=0.95, lr_decay=0.98, nesterov=True)),
            ("RMSProp (lr=0.001, r=0.9, d=0.98)", dict(optimizer="rmsprop", lr=0.001, rho=0.9,    lr_decay=0.98)),
            ("RMSProp (lr=0.003, r=0.9, d=0.97)", dict(optimizer="rmsprop", lr=0.003, rho=0.9,    lr_decay=0.97)),
        ]
        opt_runs = run_experiment(
            dataset_name,
            "(c) Optimizer (best per family)",
            opt_configs,
            {**BASE_CFG, "arch": "resnet", "activation": "tanh", "hidden_dim": 32, "num_hidden_layers": 3},
            f"{stem}_optimizer_comparison.png",
        )
        # Reuse (c) histories for the Part I §2.3-style Train vs. Val finalists grid (no retraining)
        finalist_runs = {lbl: opt_runs[lbl] for lbl in FINALIST_LABELS}
        plot_train_val_comparison_grid(
            dataset_name,
            finalist_runs,
            f"{stem}_train_val_finalists.png",
            subtitle="Train vs. Validation (Optimizer Finalists)",
        )

        # (d) Batch-size sweep matching Part 1 (train_softmax_all.py): 16, 64, 256
        batch_configs = [(f"batch_size={bs}", dict(batch_size=bs)) for bs in BATCH_SIZES]
        batch_runs = run_experiment(
            dataset_name,
            "(d) Batch Size Sweep (Part 1 sizes: 16, 64, 256)",
            batch_configs,
            {
                **BASE_CFG,
                "arch": "resnet",
                "activation": "tanh",
                "hidden_dim": 32,
                "num_hidden_layers": 3,
                **BEST_RMSPROP,
            },
            f"{stem}_batch_size_comparison.png",
        )
        plot_train_val_comparison_grid(
            dataset_name,
            batch_runs,
            f"{stem}_batch_size_train_val.png",
            subtitle="Train vs. Validation (Batch Size Sweep, RMSProp lr=0.001)",
        )

