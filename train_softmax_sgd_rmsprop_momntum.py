"""
Trains a single-layer Softmax classifier sequentially using:
  (1) Vanilla Mini-Batch SGD (`gamma=0.0`)
  (2) Classical Momentum (`gamma=0.9`)
  (3) Mini-Batch RMSProp (`rho=0.9`)

Evaluates a grid of `(learning_rate, batch_size)` combinations on each dataset,
prints summary tables of final train/validation loss and accuracy, and saves
convergence and hyperparameter sensitivity plots into dedicated subfolders under
`figures/part1/` (`sgd/`, `momentum/`, `rmsprop/`).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_data
from SoftMax import add_bias, softmax_loss, softmax_accuracy
from sgd import sgd
from rmsprop import rmsprop

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_BASE_DIR = os.path.join(BASE_DIR, "figures", "part1")


def prepare_dataset(filename: str):
    """
    Load a .mat dataset and append a row of ones to incorporate the bias term.

    Args:
        filename (str): Name of the .mat file inside the project directory
            (e.g., "PeaksData.mat", "SwissRollData.mat", or "GMMData.mat").

    Returns:
        Xt (np.ndarray, shape (d + 1, m_train)): Bias-augmented training inputs.
        Ct (np.ndarray, shape (l, m_train)): One-hot encoded training labels.
        Xv (np.ndarray, shape (d + 1, m_val)): Bias-augmented validation inputs.
        Cv (np.ndarray, shape (l, m_val)): One-hot encoded validation labels.
    """
    filepath = os.path.join(BASE_DIR, filename)
    Yt, Ct, Yv, Cv = load_data(filepath)

    # Append a bottom row of 1s so W^T X computes W_weights^T Y + b in one matrix multiply
    Xt = add_bias(Yt)
    Xv = add_bias(Yv)
    return Xt, Ct, Xv, Cv


def optimizer_label(optimizer: str, gamma: float = 0.0, nesterov: bool = False, rho: float = 0.9) -> str:
    """
    Return a formatted display label describing the active optimizer configuration.

    Args:
        optimizer (str): Either `"sgd"` or `"rmsprop"`.
        gamma (float, optional): Momentum factor used when `optimizer == "sgd"`. Defaults to 0.0.
        nesterov (bool, optional): Whether Nesterov momentum is enabled. Defaults to False.
        rho (float, optional): Moving-average decay factor used when `optimizer == "rmsprop"`. Defaults to 0.9.

    Returns:
        str: Human-readable optimizer label for console tables and plot titles.

    Raises:
        ValueError: If `optimizer` is not `"sgd"` or `"rmsprop"`.
    """
    opt = optimizer.lower()
    if opt == "rmsprop":
        return f"RMSProp (rho={rho})"
    if opt == "sgd":
        if gamma == 0.0:
            return "SGD"
        return f"Nesterov (gamma={gamma})" if nesterov else f"Momentum (gamma={gamma})"
    raise ValueError(f"Unsupported optimizer '{optimizer}'. Expected 'sgd' or 'rmsprop'.")


def run_optimizer_sweep(
    dataset_name: str,
    optimizer: str = "sgd",
    learning_rates=(0.5, 0.1, 0.01),
    batch_sizes=(16, 64, 256),
    num_epochs: int = 100,
    seed: int = 42,
    gamma: float = 0.0,
    nesterov: bool = False,
    rho: float = 0.9,
    avg_last: int=10
):
    """
    Run a hyperparameter grid search over `learning_rates` and `batch_sizes` for
    either `sgd` (Vanilla / Momentum / Nesterov) or `rmsprop`.

    Args:
        dataset_name (str): Dataset filename ("PeaksData.mat", "SwissRollData.mat", or "GMMData.mat").
        optimizer (str, optional): Optimizer backend (`"sgd"` or `"rmsprop"`). Defaults to `"sgd"`.
        learning_rates (tuple[float, ...], optional): Step sizes to compare. Defaults to (0.5, 0.1, 0.01).
        batch_sizes (tuple[int, ...], optional): Mini-batch sizes to compare. Defaults to (16, 64, 256).
        num_epochs (int, optional): Number of full passes over the training set per run. Defaults to 100.
        seed (int, optional): Random seed for reproducible mini-batch shuffling. Defaults to 42.
        gamma (float, optional): Momentum factor for `"sgd"`. Defaults to 0.0.
        nesterov (bool, optional): Nesterov flag for `"sgd"`. Defaults to False.
        rho (float, optional): Decay rate for `"rmsprop"`. Defaults to 0.9.

    Returns:
        best_cfg (tuple[float, int]): `(best_lr, best_batch_size)` achieving highest validation accuracy.
        best_W (np.ndarray, shape (n, l)): Learned weight matrix from the best run.
        best_history (dict[str, list[float]]): Per-epoch train/val loss and accuracy logs from the best run.
        results (list[tuple[float, int, dict]]): All `(lr, batch_size, history)` tuples for comparison plots.
    """
    Xt, Ct, Xv, Cv = prepare_dataset(dataset_name)
    n = Xt.shape[0]
    l = Ct.shape[0]
    W0 = np.zeros((n, l))
    label = optimizer_label(optimizer, gamma=gamma, nesterov=nesterov, rho=rho)

    print(f"\n{'=' * 72}")
    print(f"Dataset: {dataset_name} | Optimizer: {label} | features(+bias)={n}, classes={l}, train={Xt.shape[1]}, val={Xv.shape[1]}")
    print(f"{'=' * 72}")
    print(f"{'LR':>8} | {'Batch':>6} | {'Train Loss':>10} | {'Val Loss':>10} | {'Train Acc':>10} | {'Val Acc':>10}")
    print(f"{'-' * 72}")

    results = []
    best_cfg = None
    best_val_acc = -1.0
    best_W = None
    best_history = None

    for lr in learning_rates:
        for bs in batch_sizes:
            if optimizer.lower() == "rmsprop":
                W, history = rmsprop(
                    softmax_loss,
                    Xt,
                    Ct,
                    W0,
                    lr=lr,
                    batch_size=bs,
                    num_epochs=num_epochs,
                    rho=rho,
                    Xv=Xv,
                    Cv=Cv,
                    acc_fn=softmax_accuracy,
                    seed=seed,
                )
            else:
                W, history = sgd(
                    softmax_loss,
                    Xt,
                    Ct,
                    W0,
                    lr=lr,
                    batch_size=bs,
                    num_epochs=num_epochs,
                    Xv=Xv,
                    Cv=Cv,
                    acc_fn=softmax_accuracy,
                    seed=seed,
                    gamma=gamma,
                    nesterov=nesterov,
                )

            t_loss = history["train_loss"][-1]
            v_loss = history["val_loss"][-1]
            t_acc = history["train_acc"][-1]
            v_acc = history["val_acc"][-1]
            # mean validation accuracy over the last `avg_last` epochs
            v_acc_avg = float(np.mean(history["val_acc"][-avg_last:]))
            results.append((lr, bs, history))
            print(f"{lr:8.3f} | {bs:6d} | {t_loss:10.4f} | {v_loss:10.4f} | {t_acc:9.2f}% | {v_acc:9.2f}% | {v_acc_avg:9.2f}%")

            if v_acc_avg > best_val_acc:
                best_val_acc = v_acc_avg
                best_cfg = (lr, bs)
                best_W = W
                best_history = history

    print(f"{'-' * 72}")
    print(f"Best config for {dataset_name} ({label}): lr={best_cfg[0]}, batch_size={best_cfg[1]} (Val Acc = {best_val_acc:.2f}%)")
    return best_cfg, best_W, best_history, results


def plot_best_training_curves(
    dataset_name: str,
    best_cfg,
    history: dict,
    save_prefix: str,
    variant: str = "SGD",
    out_dir: str = FIG_BASE_DIR,
):
    """
    Generate and save a 2-panel figure showing Train vs. Validation Loss (left)
    and Train vs. Validation Accuracy (right) over epochs for the best model.

    Args:
        dataset_name (str): Name of the dataset displayed in subplot titles.
        best_cfg (tuple[float, int]): Winning `(lr, batch_size)` pair.
        history (dict[str, list[float]]): Per-epoch metrics dictionary returned by the optimizer.
        save_prefix (str): Filename prefix used when saving `<save_prefix>_loss_acc.png`.
        variant (str, optional): Optimizer label shown in plot titles. Defaults to "SGD".
        out_dir (str, optional): Target directory where the plot is saved. Defaults to `FIG_BASE_DIR`.

    Returns:
        None: Saves the figure to `out_dir` and closes the figure handle.
    """
    os.makedirs(out_dir, exist_ok=True)
    lr, bs = best_cfg
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, history["train_loss"],color="indigo", label="Train Loss", linewidth=1.8)
    axes[0].plot(epochs, history["val_loss"], "--",color="teal", label="Validation Loss", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Softmax Cross-Entropy Loss")
    axes[0].set_title(f"{dataset_name} — {variant} — Loss (lr={lr}, batch={bs})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], color ="darkorange",label="Train Accuracy", linewidth=1.8)
    axes[1].plot(epochs, history["val_acc"], "--",  color = "royalblue", label="Validation Accuracy", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"{dataset_name} — {variant} — Accuracy (lr={lr}, batch={bs})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{save_prefix}_loss_acc.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_hyperparameter_comparison(
    dataset_name: str,
    results: list,
    fixed_batch: int,
    fixed_lr: float,
    save_prefix: str,
    variant: str = "SGD",
    out_dir: str = FIG_BASE_DIR,
):
    """
    Isolate the effect of each hyperparameter on validation accuracy:
      - Left panel: varies learning rate while holding `batch_size == fixed_batch`
      - Right panel: varies mini-batch size while holding `lr` close to `fixed_lr`

    Args:
        dataset_name (str): Name of the dataset displayed in subplot titles.
        results (list[tuple[float, int, dict]]): Grid results `(lr, batch_size, history)` from `run_optimizer_sweep`.
        fixed_batch (int): Mini-batch size held constant when comparing learning rates.
        fixed_lr (float): Learning rate held constant when comparing mini-batch sizes.
        save_prefix (str): Filename prefix used when saving `<save_prefix>_hyperparams.png`.
        variant (str, optional): Optimizer label shown in plot titles. Defaults to "SGD".
        out_dir (str, optional): Target directory where the plot is saved. Defaults to `FIG_BASE_DIR`.

    Returns:
        None: Saves the figure to `out_dir` and closes the figure handle.
    """
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for lr, bs, hist in results:
        if bs == fixed_batch:
            epochs = np.arange(1, len(hist["val_acc"]) + 1)
            axes[0].plot(epochs, hist["val_acc"], label=f"lr = {lr}", linewidth=1.6)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].set_title(f"{dataset_name} — {variant} — Effect of Learning Rate (batch={fixed_batch})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for lr, bs, hist in results:
        if np.isclose(lr, fixed_lr, atol=1e-8, rtol=0):
            epochs = np.arange(1, len(hist["val_acc"]) + 1)
            axes[1].plot(epochs, hist["val_acc"], label=f"batch = {bs}", linewidth=1.6)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].set_title(f"{dataset_name} — {variant} — Effect of Mini-Batch Size (lr={fixed_lr})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{save_prefix}_hyperparams.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    OPTIMIZERS = [
        {
            "subfolder": "sgd",
            "optimizer": "sgd",
            "gamma": 0.0,
            "nesterov": False,
            "rho": 0.9,
            "learning_rates": (0.5, 0.1, 0.01),
            "fixed_lr": 0.1,
        },
        {
            "subfolder": "momentum",
            "optimizer": "sgd",
            "gamma": 0.9,
            "nesterov": False,
            "rho": 0.9,
            "learning_rates": (0.05, 0.01, 0.001),
            "fixed_lr": 0.01,
        },
        {
            "subfolder": "rmsprop",
            "optimizer": "rmsprop",
            "gamma": 0.0,
            "nesterov": False,
            "rho": 0.9,
            "learning_rates": (0.05, 0.01, 0.001),
            "fixed_lr": 0.01,
        },
    ]

    DATASETS = [
        ("PeaksData.mat", "peaks"),
        ("GMMData.mat", "gmm"),
        ("SwissRollData.mat", "SwissData"),
    ]

    for cfg in OPTIMIZERS:
        opt_dir = os.path.join(FIG_BASE_DIR, cfg["subfolder"])
        os.makedirs(opt_dir, exist_ok=True)
        label = optimizer_label(
            cfg["optimizer"], gamma=cfg["gamma"], nesterov=cfg["nesterov"], rho=cfg["rho"]
        )

        print(f"\n{'#' * 72}")
        print(f"RUNNING OPTIMIZER: {label} -> Output folder: figures/part1/{cfg['subfolder']}/")
        print(f"{'#' * 72}")

        for dataset_name, prefix in DATASETS:
            best_cfg, _, best_hist, results = run_optimizer_sweep(
                dataset_name,
                optimizer=cfg["optimizer"],
                learning_rates=cfg["learning_rates"],
                batch_sizes=(16, 64, 256),
                num_epochs=100,
                seed=42,
                gamma=cfg["gamma"],
                nesterov=cfg["nesterov"],
                rho=cfg["rho"],
            )
            plot_best_training_curves(
                dataset_name,
                best_cfg,
                best_hist,
                save_prefix=prefix,
                variant=label,
                out_dir=opt_dir,
            )
            plot_hyperparameter_comparison(
                dataset_name,
                results,
                fixed_batch=64,
                fixed_lr=cfg["fixed_lr"],
                save_prefix=prefix,
                variant=label,
                out_dir=opt_dir,
            )
