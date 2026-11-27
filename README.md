## Overview

This project explores how European option pricing and delta hedging behave once you move past textbook assumptions into discrete rebalancing and trading frictions. It combines analytical Black-Scholes-Merton valuation with path-level hedging simulations so you can test parameter sensitivity, implied volatility inversion, and P&L spread across rebalancing frequencies.

### What's Inside
* **Pricing & Implied Volatility (`src/pricing/`):** European call/put pricing with dividend yield support, input validation, analytical Greeks (`delta`, `gamma`, `vega`, `theta`, `rho`), and implied volatility solving using Newton-Raphson with a bisection fallback.
* **Delta-Hedging Simulator (`src/hedging/`):** Geometric Brownian Motion (GBM) spot paths with discrete delta rebalancing, P&L tracking, and transaction costs (basis points and/or per-share fees).
* **Visualizations & App (`src/visualization/`, `app.py`):** Plots and interactive exploration of hedging P&L distributions, rebalancing impact, and option behavior.
* **Unit Tests (`tests/`):** `pytest` coverage for pricing accuracy, put-call parity, finite-difference Greek checks, implied volatility round-trips, and hedging behavior.

### Hedging Error Visual
![Hedging P&L Across Rebalancing Frequencies](images/hedging_error.png)

### Running Tests & Generating Visuals
```bash
python -m pytest
python -c "from src.visualization.plots import plot_hedging_error; plot_hedging_error(show=False)"
