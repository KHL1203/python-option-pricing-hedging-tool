## Overview

This project examines what happens to option pricing and delta hedging when you step out of idealized formulas and into real-world trading details like periodic rebalancing and transaction fees. It pairs analytical Black-Scholes-Merton pricing with simulated price paths so you can see how inputs affect value, back out implied volatility, and watch how hedging profit and loss tightens or spreads out as you trade more or less often.

### What's Inside
* **Pricing & Implied Volatility (`src/pricing/`):** call/put pricing with dividend yield support, input validation, analytical Greeks (`delta`, `gamma`, `vega`, `theta`, `rho`), and implied volatility solving using Newton-Raphson with a bisection fallback.
* **Delta-Hedging Simulator (`src/hedging/`):** Simulates stock paths with Geometric Brownian Motion and steps through periodic delta rebalances, tracking profit and loss while factoring in trading fees in basis points, per-share costs, or both.
* **Visualizations & App (`src/visualization/`, `app.py`):** Generates charts and interactive views to inspect hedging P&L spread, how often you rebalance, and how option prices and sensitivities behave.
* **Unit Tests (`tests/`):** `pytest` coverage for pricing accuracy, put-call parity, finite-difference Greek checks, implied volatility round-trips, and hedging behavior.

### Hedging Error Visual
![Hedging P&L Across Rebalancing Frequencies](images/hedging_error.png)

### Running Tests & Generating Visuals
```bash
python -m pytest

