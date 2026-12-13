"""file summary
Step 3 (Section 2.1): Linear Softmax Classification Experiments.

Trains a single-layer Softmax classifier using mini-batch SGD(vanilla/momentum/nesterov) on:
  (1) One 2D dataset (n = 2): "PeaksData.mat" (5 classes) or "SwissRollData.mat" (2 classes)
  (2) The 5D dataset (n = 5): "GMMData.mat" (5 classes)
Evaluates a grid of (learning_rate, batch_size) combinations, prints a summary
table of final train/validation loss and accuracy, and saves convergence and
hyperparameter sensitivity plots to the `figures/` folder
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_data
from SoftMax import add_bias, softmax_loss, softmax_accuracy
from sgd import sgd

#ensures `.mat` files and `figures/` are always resolved relative
# Ensures `.mat` files and `figures/` are always resolved relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_BASE_DIR = os.path.join(BASE_DIR, "figures", "part1")
def prepare_dataset(filename: str):
    """_summary_
    load a file.mat dataset and append a row of ones to incorporate the bias term
    Args:
        filename (str): Name of the .mat file inside the project directory
    Return values
    Xt : np.ndarray, shape (d + 1, m_train) Bias-augmented training inputs.
    Ct : np.ndarray, shape (l, m_train) One-hot encoded training labels.
    Xv : np.ndarray, shape (d + 1, m_val) Bias-augmented validation inputs.
    Cv : np.ndarray, shape (l, m_val) One-hot encoded validation labels.
    """
    filepath = os.path.join(BASE_DIR, filename)
    Yt, Ct, Yv, Cv = load_data(filepath)

    # Append a bottom row of 1s so W^T X computes W_weights^T Y + b in one matrix multiply
    Xt = add_bias(Yt)
    Xv = add_bias(Yv)
    return Xt, Ct, Xv, Cv


def variant_name(gamma, nesterov):
    """_summary_
    Returns a string describing the variant of SGD used for this run.
    Args:
        gamma (float): Momentum factor (0.0 = no momentum)
        nesterov (bool): Whether to use Nesterov momentum
    Returns:
        str: Description of the SGD variant
    """
    if gamma == 0.0:
        return "SGD"
    return f"Nesterov (gamma={gamma})" if nesterov else f"Momentum (gamma={gamma})"


def run_hyperparameter_sweep(dataset_name: str,learning_rates=(0.5, 0.1, 0.01),batch_sizes=(16, 64, 256),num_epochs=100,seed=42,gamma=0.0, nesterov=False):
    """_summary_
    Run mini-batch SGD across all combinations of `learning_rates` and `batch_sizes`
    Args:
        dataset_name (str): Dataset filename ("PeaksData.mat", "SwissRollData.mat", or "GMMData.mat")
        learning_rates (tuple, optional): Step sizes to compare. Defaults to (0.5, 0.1, 0.01).
        batch_sizes (tuple, optional): Mini-batch sizes to compare. Defaults to (16, 64, 256).
        num_epochs (int, optional): Number of full passes over the training set per run. Defaults to 100.
        seed (int, optional): Random seed passed to `sgd` so every hyperparameter pair sees fair shuffling. Defaults to 42.
        gamma (float, optional): Momentum factor. Defaults to 0.0.
        nesterov (bool, optional): Whether to use Nesterov momentum. Defaults to False.
    Returns
    -------
    best_cfg : tuple[float, int] (best_lr, best_batch_size) achieving the highest final validation accuracy
    best_W : np.ndarray, shape (n, l) Trained weight matrix from the best run
    best_history : dict[str, list[float]] Per-epoch train/val loss and accuracy logs from the best run
    results : list[tuple[float, int, dict]] All (lr, batch_size, history) tuples for comparison plotting
    """
    Xt, Ct, Xv, Cv = prepare_dataset(dataset_name)
    n = Xt.shape[0]  # Number of features + 1 (bias row)
    l = Ct.shape[0]  # Number of target classes

    # starting at W0 = 0 gives equal initial scores (0) for all classes, meaning
    # predicted probabilities are uniform (1/l) and initial loss is exact ln(l).
    W0 = np.zeros((n, l))

    # print table header
    print(f"\n{'=' * 72}")
    print(f"Dataset: {dataset_name} |Variant: {variant_name(gamma, nesterov)} | features(+bias)={n}, classes={l}, train={Xt.shape[1]}, val={Xv.shape[1]}")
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
                nesterov=nesterov
            )

            # extract final-epoch metrics for the summary table
            t_loss = history["train_loss"][-1]
            v_loss = history["val_loss"][-1]
            t_acc = history["train_acc"][-1]
            v_acc = history["val_acc"][-1]
            results.append((lr, bs, history))
            print(f"{lr:8.3f} | {bs:6d} | {t_loss:10.4f} | {v_loss:10.4f} | {t_acc:9.2f}% | {v_acc:9.2f}%")

            # track whichever hyperparameter combination generalizes best on validation data
            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_cfg = (lr, bs)
                best_W = W
                best_history = history

    print(f"{'-' * 72}")
    print(f"Best config for {dataset_name} ({variant_name(gamma, nesterov)}): lr={best_cfg[0]}, batch_size={best_cfg[1]} (Val Acc = {best_val_acc:.2f}%)")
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
        history (dict[str, list[float]]): Per-epoch metrics dictionary returned by `sgd`.
        save_prefix (str): Filename prefix used when saving `<save_prefix>_loss_acc.png`.
        variant (str, optional): Optimizer variant label shown in plot titles. Defaults to "SGD".
        out_dir (str, optional): Target directory where the plot is saved. Defaults to `FIG_BASE_DIR`.

    Returns:
        None: Saves the figure to `out_dir` and displays it.
    """
    os.makedirs(out_dir, exist_ok=True)
    lr, bs = best_cfg
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=1.8)
    axes[0].plot(epochs, history["val_loss"], "--", label="Validation Loss", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Softmax Cross-Entropy Loss")
    axes[0].set_title(f"{dataset_name} — {variant} — Loss (lr={lr}, batch={bs})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=1.8)
    axes[1].plot(epochs, history["val_acc"], "--", label="Validation Accuracy", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"{dataset_name} — {variant} — Accuracy (lr={lr}, batch={bs})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{save_prefix}_loss_acc.png")
    plt.savefig(out_path, dpi=150)
    #plt.show()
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
        results (list[tuple[float, int, dict]]): Grid results `(lr, batch_size, history)` from `run_hyperparameter_sweep`.
        fixed_batch (int): Mini-batch size held constant when comparing learning rates.
        fixed_lr (float): Learning rate held constant when comparing mini-batch sizes.
        save_prefix (str): Filename prefix used when saving `<save_prefix>_hyperparams.png`.
        variant (str, optional): Optimizer variant label shown in plot titles. Defaults to "SGD".
        out_dir (str, optional): Target directory where the plot is saved. Defaults to `FIG_BASE_DIR`.

    Returns:
        None: Saves the figure to `out_dir` and displays it.
    """
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Compare learning rates at a fixed mini-batch size
    for lr, bs, hist in results:
        if bs == fixed_batch:
            epochs = np.arange(1, len(hist["val_acc"]) + 1)
            axes[0].plot(epochs, hist["val_acc"], label=f"lr = {lr}", linewidth=1.6)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].set_title(f"{dataset_name} — {variant} — Effect of Learning Rate (batch={fixed_batch})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right panel: Compare mini-batch sizes at a fixed learning rate
    # `np.isclose` avoids floating-point equality pitfalls like 0.1 != 0.10000000000000002
    # just like we were warned in class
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
    #plt.show()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    # Sequential schedule: Vanilla SGD -> Classical Momentum -> Nesterov Momentum
    # Note: Momentum amplifies effective step size by ~1 / (1 - gamma), so smaller
    # learning rates (0.1, 0.01, 0.001) are used when gamma > 0.
    variants = [
        {
            "subfolder": "sgd",
            "gamma": 0.0,
            "nesterov": False,
            "learning_rates": (0.5, 0.1, 0.01),
            "fixed_lr": 0.1,
        },
        {
            "subfolder": "momentum",
            "gamma": 0.9,
            "nesterov": False,
            "learning_rates": (0.1, 0.01, 0.001),
            "fixed_lr": 0.01,
        },
        {
            "subfolder": "nesterov",
            "gamma": 0.9,
            "nesterov": True,
            "learning_rates": (0.1, 0.01, 0.001),
            "fixed_lr": 0.01,
        },
    ]

    datasets = [
        ("PeaksData.mat", "peaks"),
        ("GMMData.mat", "gmm"),
        ("SwissRollData.mat","SwissData")
    ]

    for cfg in variants:
        variant_dir = os.path.join(FIG_BASE_DIR, cfg["subfolder"])
        os.makedirs(variant_dir, exist_ok=True)
        v_label = variant_name(gamma=cfg["gamma"], nesterov=cfg["nesterov"])

        print(f"\n{'#' * 72}")
        print(f"RUNNING VARIANT: {v_label} -> Output folder: figures/{cfg['subfolder']}/")
        print(f"{'#' * 72}")

        for dataset_name, prefix in datasets:
            best_cfg, _, best_hist, results = run_hyperparameter_sweep(
                dataset_name,
                learning_rates=cfg["learning_rates"],
                batch_sizes=(16, 64, 256),
                num_epochs=100,
                seed=42,
                gamma=cfg["gamma"],
                nesterov=cfg["nesterov"],
            )
            plot_best_training_curves(
                dataset_name,
                best_cfg,
                best_hist,
                save_prefix=prefix,
                variant=v_label,
                out_dir=variant_dir,
            )
            plot_hyperparameter_comparison(
                dataset_name,
                results,
                fixed_batch=64,
                fixed_lr=cfg["fixed_lr"],
                save_prefix=prefix,
                variant=v_label,
                out_dir=variant_dir,
            )