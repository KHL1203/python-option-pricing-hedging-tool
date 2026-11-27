import numpy as np
from src.pricing.black_scholes import BlackScholes
from src.pricing.greeks import delta
from src.pricing.stats import norm_cdf


def simulate_gbm(S0: float, mu: float, sigma: float, T: float, steps: int, seed=None) -> np.ndarray:
    """Simulate one stock price path under GBM."""
    if S0 <= 0:
        raise ValueError("S0 must be positive")
    if T <= 0:
        raise ValueError("T must be positive")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if sigma < 0:
        raise ValueError("sigma cannot be negative")

    rng = np.random.default_rng(seed)
    dt = T / steps
    z = rng.standard_normal(steps)
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return S0 * np.exp(np.concatenate(([0.0], np.cumsum(increments))))


def delta_hedge(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    mu: float = 0.08,
    steps: int = 252,
    option_type: str = "call",
    cost_bps: float = 0.0,
    cost_per_share: float = 0.0,
    seed=None,
):
    """
    Sell one option, then delta-hedge it at every step.
    Transaction costs are charged on absolute share trades:
      - cost_bps: basis points of traded notional (e.g., 10.0 => 0.10%)
      - cost_per_share: fixed currency cost per share traded
    Returns (pnl, path, details) where details includes total transaction cost.
    """
    path = simulate_gbm(S0, mu, sigma, T, steps, seed)
    dt = T / steps
    times = np.linspace(0.0, T, steps + 1)

    def trade_cost(traded_shares: float, price: float) -> float:
        abs_shares = abs(traded_shares)
        return abs_shares * price * (cost_bps * 1e-4) + abs_shares * cost_per_share

    premium = BlackScholes(S0, K, T, r, sigma, q).price(option_type)
    d = delta(S0, K, T, r, sigma, q, option_type)
    total_cost = trade_cost(d, S0)
    cash = premium - d * S0 - total_cost
    shares = d

    for i in range(1, steps):
        cash *= np.exp(r * dt)
        cash += shares * q * path[i] * dt
        new_d = delta(path[i], K, T - times[i], r, sigma, q, option_type)
        traded = new_d - shares
        step_cost = trade_cost(traded, path[i])
        total_cost += step_cost
        cash -= traded * path[i] + step_cost
        shares = new_d

    # Expiry
    cash *= np.exp(r * dt)
    payoff = max(path[-1] - K, 0.0) if option_type.lower() == "call" else max(K - path[-1], 0.0)
    pnl = cash + shares * path[-1] - payoff
    details = {
        "premium": premium,
        "payoff": payoff,
        "final_shares": shares,
        "final_cash": cash,
        "transaction_costs": total_cost,
    }
    return pnl, path, details

def test_transaction_costs_reduce_pnl():
    no_cost_pnl, _, no_cost_info = delta_hedge(100, 100, 1, 0.05, 0.2, steps=100, cost_bps=0.0, seed=42)
    cost_pnl, _, cost_info = delta_hedge(100, 100, 1, 0.05, 0.2, steps=100, cost_bps=25.0, seed=42)
    assert cost_info["transaction_costs"] > 0
    assert no_cost_info["transaction_costs"] == 0.0
    assert cost_pnl < no_cost_pnl