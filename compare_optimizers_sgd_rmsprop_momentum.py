"""
Side-by-Side Optimizer Comparison on Linear Softmax Classification.

Compares Vanilla SGD, Classical Momentum, and RMSProp on shared axes:
  (1) Best-configuration comparison: each optimizer at its winning `(lr, batch_size)`
  (2) Controlled comparison: fixed mini-batch size (`batch_size=256`) with matched
      step scale (`SGD lr=0.1`, `Momentum lr=0.01` -> effective step `0.1`, `RMSProp lr=0.01`)

Saves comparison figures to `figures/part1/`.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from train_softmax_sgd_rmsprop_momntum import run_optimizer_sweep, optimizer_label, FIG_BASE_DIR


def get_run(results: list, lr: float, batch_size: int) -> dict:
    """
    Retrieve the training history of a specific `(lr, batch_size)` run from a sweep's results.

    Used for controlled comparisons where a specific configuration is selected from
    each optimizer rather than its highest-accuracy configuration.

    Args:
        results (list[tuple[float, int, dict]]): The `results` list returned by
            `run_optimizer_sweep`, holding `(lr, batch_size, history)` tuples.
        lr (float): Learning rate of the requested run.
        batch_size (int): Mini-batch size of the requested run.

    Returns:
        dict[str, list[float]]: Per-epoch history (`'train_loss'`, `'val_loss'`, `'train_acc'`, `'val_acc'`).

    Raises:
        ValueError: If no run matching `(lr, batch_size)` exists in `results`.
    """
    for run_lr, run_bs, hist in results:
        if np.isclose(run_lr, lr, atol=1e-8, rtol=0) and run_bs == batch_size:
            return hist
    available = [(run_lr, run_bs) for run_lr, run_bs, _ in results]
    raise ValueError(f"No run with lr={lr}, batch_size={batch_size}. Available runs: {available}")


def plot_optimizer_comparison(
    dataset_name: str,
    optimizer_runs: dict,
    save_prefix: str,
    title_suffix: str = "",
    log_loss: bool = False,
):
    """
    Compare Vanilla SGD, Momentum, and RMSProp on shared axes:
      - Left panel: training loss per epoch (convergence speed and stability)
      - Right panel: validation accuracy per epoch (generalization)

    Args:
        dataset_name (str): Dataset filename displayed in subplot titles.
        optimizer_runs (dict[str, tuple[tuple[float, int], dict]]): Maps an optimizer label
            to `((lr, batch_size), history)`.
        save_prefix (str): Output filename prefix; saved to `figures/part1/{save_prefix}_optimizers.png`.
        title_suffix (str, optional): Extra subtitle text (e.g., `"best config per optimizer"`). Defaults to `""`.
        log_loss (bool, optional): Use a logarithmic y-axis for training loss. Defaults to False.

    Returns:
        None: Saves the figure to `FIG_BASE_DIR` and displays it.
    """
    os.makedirs(FIG_BASE_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for name, ((lr, bs), hist) in optimizer_runs.items():
        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        label = f"{name} (lr={lr}, batch={bs})"
        axes[0].plot(epochs, hist["train_loss"], label=label, linewidth=1.8)
        axes[1].plot(epochs, hist["val_acc"], label=label, linewidth=1.8)

    suffix = f"\n{title_suffix}" if title_suffix else ""

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Softmax Cross-Entropy Loss (train)")
    axes[0].set_title(f"{dataset_name} — Training Loss{suffix}")
    if log_loss:
        axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].set_title(f"{dataset_name} — Validation Accuracy{suffix}")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(FIG_BASE_DIR, f"{save_prefix}_optimizers.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    OPTIMIZERS = {
        "sgd": {
            "optimizer": "sgd",
            "gamma": 0.0,
            "nesterov": False,
            "rho": 0.9,
            "learning_rates": (0.5, 0.1, 0.01),
            "controlled_lr": 0.1,
        },
        "momentum": {
            "optimizer": "sgd",
            "gamma": 0.9,
            "nesterov": False,
            "rho": 0.9,
            "learning_rates": (0.05, 0.01, 0.001),
            "controlled_lr": 0.01,
        },
        "rmsprop": {
            "optimizer": "rmsprop",
            "gamma": 0.0,
            "nesterov": False,
            "rho": 0.9,
            "learning_rates": (0.01, 0.001, 0.0001),
            "controlled_lr": 0.01,
        },
    }

    DATASETS = {
        "PeaksData.mat": "peaks",
        "GMMData.mat": "gmm",
        "SwissRollData.mat": "SwissData",
    }
    BATCH_SIZES = (16, 64, 256)
    NUM_EPOCHS = 100
    SEED = 42
    CONTROLLED_BATCH = 256

    for dataset, ds_prefix in DATASETS.items():
        best_runs = {}
        results_by_key = {}

        for key, params in OPTIMIZERS.items():
            label = optimizer_label(params["optimizer"],gamma=params["gamma"],nesterov=params["nesterov"],rho=params["rho"],)
            best_cfg, _, best_hist, results = run_optimizer_sweep(
                dataset,
                optimizer=params["optimizer"],
                learning_rates=params["learning_rates"],
                batch_sizes=BATCH_SIZES,
                num_epochs=NUM_EPOCHS,
                seed=SEED,
                gamma=params["gamma"],
                nesterov=params["nesterov"],
                rho=params["rho"],
            )
            best_runs[label] = (best_cfg, best_hist)
            results_by_key[key] = results

        # Comparison 1: Each optimizer at its own best hyperparameter configuration
        plot_optimizer_comparison(dataset,best_runs,save_prefix=f"{ds_prefix}_best",title_suffix="best config per optimizer",)

        # Comparison 2: Controlled batch size and matched step scale
        controlled_runs = {}
        for key, params in OPTIMIZERS.items():
            label = optimizer_label(params["optimizer"],gamma=params["gamma"],nesterov=params["nesterov"],rho=params["rho"],)
            lr = params["controlled_lr"]
            hist = get_run(results_by_key[key], lr, CONTROLLED_BATCH)
            controlled_runs[label] = ((lr, CONTROLLED_BATCH), hist)

        plot_optimizer_comparison(dataset,controlled_runs,save_prefix=f"{ds_prefix}_controlled",title_suffix=f"batch={CONTROLLED_BATCH}, matched step scale",)
