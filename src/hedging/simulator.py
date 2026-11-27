import numpy as np
from src.pricing.black_scholes import BlackScholes
from src.pricing.greeks import delta, gamma, vega, theta, rho

def simulate_gbm(S0, mu, sigma, T, steps, seed=None):
    """Simulate one stock price path under GBM."""
    rng = np.random.default_rng(seed)
    dt = T / steps
    z = rng.standard_normal(steps)
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return S0 * np.exp(np.concatenate(([0.0], np.cumsum(increments))))

def delta_hedge(S0, K, T, r, sigma, q=0.0, mu=0.08, steps=252,
                option_type="call", seed=None):
    """
    Sell one option, then delta-hedge it at every step.
    Returns the final hedging P&L and the path data.
    """
    path = simulate_gbm(S0, mu, sigma, T, steps, seed)
    dt = T / steps
    times = np.linspace(0, T, steps + 1)

    # Sell the option and receive the premium
    premium = BlackScholes(S0, K, T, r, sigma, q).price(option_type)
    d = delta(S0, K, T, r, sigma, q, option_type)
    cash = premium - d * S0          # buy `d` shares, funded from cash
    shares = d

    for i in range(1, steps):
        cash *= np.exp(r * dt)  # cash earns interest
        cash += shares * q * path[i] * dt   # dividends received
        new_d = delta(path[i], K, T - times[i], r, sigma, q, option_type)
        cash -= (new_d - shares) * path[i]  # rebalance
        shares = new_d

    # Expiry
    cash *= np.exp(r * dt)
    payoff = max(path[-1] - K, 0) if option_type == "call" else max(K - path[-1], 0)
    pnl = cash + shares * path[-1] - payoff
    return pnl, path