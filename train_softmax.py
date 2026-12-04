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
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures", "sgd")
os.makedirs(FIG_DIR, exist_ok=True) # Create `figures/sgd` if it does not exist yet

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
def plot_best_training_curves(dataset_name: str, best_cfg, history: dict, save_prefix: str,variant: str = "SGD"):
    """
    Generate a 2-panel figure showing Train vs. Validation Loss (left)
    and Train vs. Validation Accuracy (right) over epochs for the best model.
    """ 
    lr, bs = best_cfg
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Cross-entropy loss curves (helps spot underfitting or overfitting)
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=1.8)
    axes[0].plot(epochs, history["val_loss"], "--", label="Validation Loss", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Softmax Cross-Entropy Loss")
    axes[0].set_title(f"{dataset_name} — {variant} — Loss (lr={lr}, batch={bs})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right panel: Classification accuracy (%) curves
    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=1.8)
    axes[1].plot(epochs, history["val_acc"], "--", label="Validation Accuracy", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"{dataset_name} — {variant} — Accuracy (lr={lr}, batch={bs})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, f"{save_prefix}_loss_acc.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")


def plot_hyperparameter_comparison(
    dataset_name: str,
    results: list,
    fixed_batch: int,
    fixed_lr: float,
    save_prefix: str,
    variant: str = "SGD",
):
    """
    Isolate the effect of each hyperparameter on validation accuracy:
      - Left panel: varies learning rate while holding batch_size == fixed_batch
      - Right panel: varies batch_size while holding learning rate == fixed_lr
    """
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
    #just like we were warned in class 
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
    out_path = os.path.join(FIG_DIR, f"{save_prefix}_hyperparams.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")
    

if __name__ == "__main__":
    # -----------------------------------------------------------------------
    # Experiment 1: 2D Dataset (n = 2)
    # Section 2.1 requires ONE of the two 2D datasets:
    #   - Option 1: "SwissRollData.mat" (2 classes)
    #   - Option 2: "PeaksData.mat" (5 classes)
    # -----------------------------------------------------------------------
    peaks_cfg, _, peaks_hist, peaks_results = run_hyperparameter_sweep(
        "PeaksData.mat",
        learning_rates=(0.5, 0.1, 0.01),
        batch_sizes=(16, 64, 256),
        num_epochs=100,
        seed=42,
    )
    name = variant_name(gamma=0.0, nesterov=False)
    plot_best_training_curves("PeaksData.mat", peaks_cfg, peaks_hist, save_prefix="peaks", variant=name)
    plot_hyperparameter_comparison(
        "PeaksData.mat", peaks_results, fixed_batch=64, fixed_lr=0.1, save_prefix="peaks", variant=name)

    # -----------------------------------------------------------------------
    # Experiment 2: 5D Dataset (n = 5) — Option 3 ("GMMData.mat", 5 classes)
    # -----------------------------------------------------------------------
    gmm_cfg, _, gmm_hist, gmm_results = run_hyperparameter_sweep(
        "GMMData.mat",
        learning_rates=(0.5, 0.1, 0.01),
        batch_sizes=(16, 64, 256),
        num_epochs=100,
        seed=42,
    )
    name = variant_name(gamma=0.0, nesterov=False)
    plot_best_training_curves("GMMData.mat", gmm_cfg, gmm_hist, save_prefix="gmm", variant=name)
    plot_hyperparameter_comparison(
        "GMMData.mat", gmm_results, fixed_batch=64, fixed_lr=0.1, save_prefix="gmm", variant=name)