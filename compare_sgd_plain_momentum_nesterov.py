import os
import numpy as np
import matplotlib.pyplot as plt
from train_softmax import (run_hyperparameter_sweep, plot_best_training_curves,
                           plot_hyperparameter_comparison, variant_name, FIG_BASE_DIR)

"""file summary
Compares vanilla SGD, Momentum and Nesterov on the softmax classifier ...
"""

def get_run(results: list, lr: float, batch_size: int):
    """_summary_
    Retrieve the training history of a specific (lr, batch_size) run from a sweep's results.
    Used for controlled comparisons, where we want a specific configuration from each
    variant rather than its best one.
    Args:
        results (list[tuple[float, int, dict]]): The `results` list returned by
            `run_hyperparameter_sweep`, holding (lr, batch_size, history) tuples
        lr (float): Learning rate of the requested run
        batch_size (int): Mini-batch size of the requested run
    Returns:
        dict[str, list[float]]: Per-epoch history ('train_loss', 'val_loss', 'train_acc', 'val_acc')
    Raises:
        ValueError: If no run with the given (lr, batch_size) exists in `results`
    """
    for run_lr, run_bs, hist in results:
        # np.isclose avoids floating-point equality pitfalls when matching the learning rate
        if np.isclose(run_lr, lr, atol=1e-8, rtol=0) and run_bs == batch_size:
            return hist
    available = [(run_lr, run_bs) for run_lr, run_bs, _ in results]
    raise ValueError(f"No run with lr={lr}, batch_size={batch_size}. Available runs: {available}")


def plot_sgd_variants_comparison(dataset_name: str, variant_runs: dict, save_prefix: str,
                                 title_suffix: str = "", log_loss: bool = False):
    """_summary_
    Compare SGD variants (plain / Momentum / Nesterov) on shared axes:
      - Left panel: training loss per epoch (convergence speed and stability)
      - Right panel: validation accuracy per epoch (generalization)
    The caller decides which run represents each variant (e.g. each variant's best
    config, or a controlled setting with a fixed batch size and matched effective step).
    Args:
        dataset_name (str): Dataset filename, used in titles
        variant_runs (dict[str, tuple[tuple[float, int], dict]]): Maps a variant label to
            ((lr, batch_size), history), where history is the dict returned by `sgd`
        save_prefix (str): Output filename prefix; the figure is saved to `{save_prefix}_variants.png`
        title_suffix (str, optional): Extra text appended to the titles, e.g. "best config per variant".
            Defaults to "".
        log_loss (bool, optional): Use a log scale for the loss axis, which separates curves
            that flatten near the bottom of the plot. Defaults to False.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for name, ((lr, bs), hist) in variant_runs.items():
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        label = f"{name} (lr={lr}, batch={bs})"
        axes[0].plot(epochs, hist["train_loss"], label=label, linewidth=1.8)
        axes[1].plot(epochs, hist["val_acc"], label=label, linewidth=1.8)

    suffix = f"\n{title_suffix}" if title_suffix else ""

    # Left panel: training loss, where differences in convergence speed show up
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Softmax Cross-Entropy Loss (train)")
    axes[0].set_title(f"{dataset_name} — Training Loss{suffix}")
    if log_loss:
        axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right panel: validation accuracy, to check that faster convergence doesn't hurt generalization
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].set_title(f"{dataset_name} — Validation Accuracy{suffix}")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(FIG_BASE_DIR, f"{save_prefix}_variants.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    # Momentum variants use learning rates scaled by (1 - gamma), so each value in their grid
    # has the same effective step lr / (1 - gamma) as the matching value in the SGD grid
    VARIANTS = {
        "sgd":      dict(gamma=0.0, nesterov=False, learning_rates=(0.5, 0.1, 0.01)),
        "momentum": dict(gamma=0.9, nesterov=False, learning_rates=(0.05, 0.01, 0.001)),
        "nesterov": dict(gamma=0.9, nesterov=True,  learning_rates=(0.05, 0.01, 0.001)),
    }
    DATASETS = {"PeaksData.mat": "peaks", "GMMData.mat": "gmm"}
    BATCH_SIZES = (16, 64, 256)
    NUM_EPOCHS = 100
    SEED = 42

    # Controlled comparison settings: fixed batch size and a shared effective step
    CONTROLLED_BATCH = 256
    CONTROLLED_EFFECTIVE_LR = 0.01

    for dataset, ds_prefix in DATASETS.items():
        best_runs = {}        # variant label -> (best_cfg, best_history)
        results_by_key = {}   # variant key -> full sweep results

        for key, params in VARIANTS.items():
            gamma, nesterov = params["gamma"], params["nesterov"]
            name = variant_name(gamma, nesterov)

            best_cfg, _, best_hist, results = run_hyperparameter_sweep(dataset, learning_rates=params["learning_rates"], batch_sizes=BATCH_SIZES, num_epochs=NUM_EPOCHS, seed=SEED, gamma=gamma, nesterov=nesterov)
            best_runs[name] = (best_cfg, best_hist)
            results_by_key[key] = results
            
        # Comparison 1: each variant at its own best configuration (final performance)
        plot_sgd_variants_comparison(dataset, best_runs,
                                     save_prefix=f"{ds_prefix}_best",
                                     title_suffix="best config per variant")

        # Comparison 2: controlled (convergence speed). lr = effective_lr * (1 - gamma)
        controlled_runs = {}
        for key, params in VARIANTS.items():
            gamma = params["gamma"]
            lr = CONTROLLED_EFFECTIVE_LR * (1 - gamma)
            hist = get_run(results_by_key[key], lr, CONTROLLED_BATCH)
            controlled_runs[variant_name(gamma, params["nesterov"])] = ((round(lr, 6), CONTROLLED_BATCH), hist)

        plot_sgd_variants_comparison(dataset, controlled_runs,save_prefix=f"{ds_prefix}_controlled", title_suffix=f"batch={CONTROLLED_BATCH}, effective step={CONTROLLED_EFFECTIVE_LR}")
