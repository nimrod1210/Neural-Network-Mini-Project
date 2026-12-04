"""
Trains a single-layer Softmax classifier with `rmsprop` on:
  (1) One 2D dataset (n = 2): "PeaksData.mat" (5 classes) or "SwissRollData.mat" (2 classes)
  (2) The 5D dataset (n = 5): "GMMData.mat" (5 classes)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_data
from SoftMax import add_bias, softmax_loss, softmax_accuracy
from rmsprop import rmsprop

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def prepare_dataset(filename: str):
    """Load a .mat dataset and append a row of ones to incorporate the bias term."""
    filepath = os.path.join(BASE_DIR, filename)
    Yt, Ct, Yv, Cv = load_data(filepath)
    Xt = add_bias(Yt)
    Xv = add_bias(Yv)
    return Xt, Ct, Xv, Cv


def run_hyperparameter_sweep(
    dataset_name: str,
    learning_rates=(0.1, 0.01, 0.001),
    batch_sizes=(16, 64, 256),
    num_epochs=100,
    rho=0.9,
    seed=42,
):
    """Run RMSProp across all combinations of `learning_rates` and `batch_sizes`."""
    Xt, Ct, Xv, Cv = prepare_dataset(dataset_name)
    n = Xt.shape[0]
    l = Ct.shape[0]
    W0 = np.zeros((n, l))

    print(f"\n{'=' * 72}")
    print(f"[RMSProp] Dataset: {dataset_name} | features(+bias)={n}, classes={l}, train={Xt.shape[1]}, val={Xv.shape[1]}")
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

            t_loss = history["train_loss"][-1]
            v_loss = history["val_loss"][-1]
            t_acc = history["train_acc"][-1]
            v_acc = history["val_acc"][-1]
            results.append((lr, bs, history))
            print(f"{lr:8.3f} | {bs:6d} | {t_loss:10.4f} | {v_loss:10.4f} | {t_acc:9.2f}% | {v_acc:9.2f}%")

            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_cfg = (lr, bs)
                best_W = W
                best_history = history

    print(f"{'-' * 72}")
    print(f"Best RMSProp config for {dataset_name}: lr={best_cfg[0]}, batch_size={best_cfg[1]} (Val Acc = {best_val_acc:.2f}%)")
    return best_cfg, best_W, best_history, results


def plot_best_training_curves(dataset_name: str, best_cfg, history: dict, save_prefix: str):
    """Plot Train vs. Validation Loss and Accuracy over epochs for the best RMSProp run."""
    lr, bs = best_cfg
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=1.8)
    axes[0].plot(epochs, history["val_loss"], "--", label="Validation Loss", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Softmax Cross-Entropy Loss")
    axes[0].set_title(f"{dataset_name} (RMSProp) — Loss (lr={lr}, batch={bs})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=1.8)
    axes[1].plot(epochs, history["val_acc"], "--", label="Validation Accuracy", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"{dataset_name} (RMSProp) — Accuracy (lr={lr}, batch={bs})")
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
):
    """Compare RMSProp validation accuracy across learning rates and mini-batch sizes."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for lr, bs, hist in results:
        if bs == fixed_batch:
            epochs = np.arange(1, len(hist["val_acc"]) + 1)
            axes[0].plot(epochs, hist["val_acc"], label=f"lr = {lr}", linewidth=1.6)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].set_title(f"{dataset_name} (RMSProp) — Effect of LR (batch={fixed_batch})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for lr, bs, hist in results:
        if np.isclose(lr, fixed_lr, atol=1e-8, rtol=0):
            epochs = np.arange(1, len(hist["val_acc"]) + 1)
            axes[1].plot(epochs, hist["val_acc"], label=f"batch = {bs}", linewidth=1.6)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].set_title(f"{dataset_name} (RMSProp) — Effect of Batch Size (lr={fixed_lr})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, f"{save_prefix}_hyperparams.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    # Experiment 1: 2D Dataset ("PeaksData.mat" or "SwissRollData.mat")
    peaks_cfg, _, peaks_hist, peaks_results = run_hyperparameter_sweep(
        "PeaksData.mat",
        learning_rates=(0.1, 0.01, 0.001),
        batch_sizes=(16, 64, 256),
        num_epochs=100,
        rho=0.9,
        seed=42,
    )
    plot_best_training_curves("PeaksData.mat", peaks_cfg, peaks_hist, save_prefix="peaks_rmsprop")
    plot_hyperparameter_comparison("PeaksData.mat", peaks_results, fixed_batch=64, fixed_lr=0.01, save_prefix="peaks_rmsprop")

    # Experiment 2: 5D Dataset ("GMMData.mat")
    gmm_cfg, _, gmm_hist, gmm_results = run_hyperparameter_sweep(
        "GMMData.mat",
        learning_rates=(0.1, 0.01, 0.001),
        batch_sizes=(16, 64, 256),
        num_epochs=100,
        rho=0.9,
        seed=42,
    )
    plot_best_training_curves("GMMData.mat", gmm_cfg, gmm_hist, save_prefix="gmm_rmsprop")
    plot_hyperparameter_comparison( "GMMData.mat", gmm_results, fixed_batch=64, fixed_lr=0.01, save_prefix="gmm_rmsprop")