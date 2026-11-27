import os
import numpy as np
import matplotlib.pyplot as plt
from src.hedging.simulator import delta_hedge


def plot_hedging_error(step_list=(4, 12, 52, 252), n_paths=500,
                       save_path="images/hedging_error.png", show=True):
    """Histogram of hedging P&L for different rebalancing frequencies."""
    fig, axes = plt.subplots(1, len(step_list), figsize=(14, 3.5), sharex=True)
    for ax, steps in zip(axes, step_list):
        pnls = [delta_hedge(100, 100, 1, 0.05, 0.2, steps=steps, seed=i)[0]
                for i in range(n_paths)]
        ax.hist(pnls, bins=30)
        ax.axvline(0, color="k", linewidth=1)
        ax.set_title(f"{steps} rebalances\nstd={np.std(pnls):.2f}")
        ax.set_xlabel("Hedging P&L")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    if show:
        plt.show()