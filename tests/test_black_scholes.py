
import numpy as np
import pytest
from src.pricing.black_scholes import BlackScholes
from src.pricing import greeks


def test_known_call_price():
    bs = BlackScholes(100, 100, 1, 0.05, 0.2)
    assert np.isclose(bs.price("call"), 10.4506, atol=1e-3)


def test_put_call_parity():
    S, K, T, r, sigma, q = 100, 95, 0.5, 0.03, 0.25, 0.01
    bs = BlackScholes(S, K, T, r, sigma, q)
    lhs = bs.price("call") - bs.price("put")
    rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert np.isclose(lhs, rhs)


def test_delta_matches_finite_difference():
    h = 1e-4
    up = BlackScholes(100 + h, 100, 1, 0.05, 0.2).price("call")
    down = BlackScholes(100 - h, 100, 1, 0.05, 0.2).price("call")
    fd = (up - down) / (2 * h)
    assert np.isclose(BlackScholes(100, 100, 1, 0.05, 0.2).delta("call"), fd, atol=1e-5)


def test_gamma_matches_finite_difference():
    h = 1e-2
    p = lambda s: BlackScholes(s, 100, 1, 0.05, 0.2).price("call")
    fd = (p(100 + h) - 2 * p(100) + p(100 - h)) / h**2
    assert np.isclose(BlackScholes(100, 100, 1, 0.05, 0.2).gamma(), fd, atol=1e-4)


def test_greeks_module_matches_class():
    S, K, T, r, sigma, q = 100, 105, 0.75, 0.04, 0.3, 0.02
    bs = BlackScholes(S, K, T, r, sigma, q)
    for opt in ("call", "put"):
        assert np.isclose(greeks.delta(S, K, T, r, sigma, q, opt), bs.delta(opt))
        assert np.isclose(greeks.theta(S, K, T, r, sigma, q, opt), bs.theta(opt))
        assert np.isclose(greeks.rho(S, K, T, r, sigma, q, opt), bs.rho(opt))
    assert np.isclose(greeks.gamma(S, K, T, r, sigma, q), bs.gamma())
    assert np.isclose(greeks.vega(S, K, T, r, sigma, q), bs.vega())


def test_invalid_option_type():
    with pytest.raises(ValueError):
        BlackScholes(100, 100, 1, 0.05, 0.2).price("straddle")

def test_implied_vol_roundtrip():
    bs = BlackScholes(100, 105, 0.5, 0.04, 0.28, q=0.01)
    mkt_price = bs.price("call")
    solved = bs.implied_vol(mkt_price, "call")
    assert abs(solved - 0.28) < 1e-6


def test_invalid_params_raise():
    with pytest.raises(ValueError):
        BlackScholes(100, 100, -0.1, 0.05, 0.2)
    with pytest.raises(ValueError):
        BlackScholes(100, 100, 1.0, 0.05, 0.0)