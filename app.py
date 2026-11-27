import numpy as np
from src.hedging.simulator import delta_hedge
from src.visualization.plots import plot_hedging_error

# One path
plot_hedging_error()
pnl, path = delta_hedge(S0=100, K=100, T=1, r=0.05, sigma=0.2, seed=42)
print(f"Hedging P&L (252 steps): {pnl:.4f}")

# Hedging error vs. rebalancing frequency, over 500 paths each
for steps in [4, 12, 52, 252, 1000]:
    pnls = [delta_hedge(100, 100, 1, 0.05, 0.2, steps=steps, seed=i)[0]
            for i in range(500)]
    print(f"steps={steps:5d}  mean={np.mean(pnls):7.4f}  std={np.std(pnls):7.4f}")

