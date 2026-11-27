import numpy as np
from src.pricing.stats import norm_cdf, norm_pdf



def validate_inputs(S: float, K: float, T: float, sigma: float) -> None:
    if S <= 0:
        raise ValueError("Spot price S must be positive")
    if K <= 0:
        raise ValueError("Strike price K must be positive")
    if T < 0:
        raise ValueError("Time to expiry T cannot be negative")
    if sigma <= 0:
        raise ValueError("Volatility sigma must be positive")


def calculate_d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float):
    """Calculates d1 and d2 for Black-Scholes-Merton formulas."""
    validate_inputs(S, K, T, sigma)
    if T == 0.0:
        return np.nan, np.nan
    sqrt_t = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    return d1, d2


def delta(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, option_type: str = "call") -> float:
    """Calculates the Delta of an option."""
    validate_inputs(S, K, T, sigma)
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if T == 0.0:
        if opt == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1, _ = calculate_d1_d2(S, K, T, r, sigma, q)
    disc_q = np.exp(-q * T)
    return float(disc_q * norm_cdf(d1)) if opt == "call" else float(disc_q * (norm_cdf(d1) - 1.0))


def gamma(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Calculates the Gamma of an option."""
    validate_inputs(S, K, T, sigma)
    if T == 0.0:
        return 0.0
    d1, _ = calculate_d1_d2(S, K, T, r, sigma, q)
    return float((np.exp(-q * T) * norm_pdf(d1)) / (S * sigma * np.sqrt(T)))


def vega(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Calculates the Vega of an option (per 1% vol change)."""
    validate_inputs(S, K, T, sigma)
    if T == 0.0:
        return 0.0
    d1, _ = calculate_d1_d2(S, K, T, r, sigma, q)
    return float((S * np.exp(-q * T) * norm_pdf(d1) * np.sqrt(T)) * 0.01)


def theta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
    days_per_year: float = 365.0,
) -> float:
    """Calculates Theta per day using the specified day-count basis."""
    validate_inputs(S, K, T, sigma)
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if T == 0.0 or days_per_year <= 0:
        return 0.0
    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    sqrt_t = np.sqrt(T)
    term1 = -(S * sigma * np.exp(-q * T) * norm_pdf(d1)) / (2.0 * sqrt_t)
    if opt == "call":
        term2 = -r * K * np.exp(-r * T) * norm_cdf(d2)
        term3 = q * S * np.exp(-q * T) * norm_cdf(d1)
    else:
        term2 = r * K * np.exp(-r * T) * norm_cdf(-d2)
        term3 = -q * S * np.exp(-q * T) * norm_cdf(-d1)
    return float((term1 + term2 + term3) / days_per_year)


def rho(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, option_type: str = "call") -> float:
    """Calculates the Rho of an option (per 1% rate change)."""
    validate_inputs(S, K, T, sigma)
    opt = option_type.lower()
    if opt not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if T == 0.0:
        return 0.0
    _, d2 = calculate_d1_d2(S, K, T, r, sigma, q)
    if opt == "call":
        return float((K * T * np.exp(-r * T) * norm_cdf(d2)) * 0.01)
    return float((-K * T * np.exp(-r * T) * norm_cdf(-d2)) * 0.01)
