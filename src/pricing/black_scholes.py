import numpy as np
from src.pricing import greeks
from src.pricing.stats import norm_cdf


class BlackScholes:
    """Analytical Black-Scholes-Merton model for European options and Greeks."""

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0):
        self.S = float(S)
        self.K = float(K)
        self.T = float(T)
        self.r = float(r)
        self.sigma = float(sigma)
        self.q = float(q)
        greeks.validate_inputs(self.S, self.K, self.T, self.sigma)
        self.d1, self.d2 = greeks.calculate_d1_d2(self.S, self.K, self.T, self.r, self.sigma, self.q)

    @staticmethod
    def _intrinsic_value(S: float, K: float, option_type: str) -> float:
        opt = option_type.lower()
        if opt == "call":
            return max(S - K, 0.0)
        if opt == "put":
            return max(K - S, 0.0)
        raise ValueError("option_type must be 'call' or 'put'")

    def price(self, option_type: str = "call", sigma: float | None = None) -> float:
        """Calculate analytical option price (optionally at a custom volatility)."""
        opt = option_type.lower()
        if opt not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")
        if self.T == 0.0:
            return self._intrinsic_value(self.S, self.K, opt)

        vol = self.sigma if sigma is None else float(sigma)
        greeks.validate_inputs(self.S, self.K, self.T, vol)
        d1, d2 = greeks.calculate_d1_d2(self.S, self.K, self.T, self.r, vol, self.q)
        disc_s = self.S * np.exp(-self.q * self.T)
        disc_k = self.K * np.exp(-self.r * self.T)

        if opt == "call":
            return float(disc_s * norm_cdf(d1) - disc_k * norm_cdf(d2))
        return float(disc_k * norm_cdf(-d2) - disc_s * norm_cdf(-d1))

    def delta(self, option_type: str = "call") -> float:
        return greeks.delta(self.S, self.K, self.T, self.r, self.sigma, self.q, option_type)

    def gamma(self) -> float:
        return greeks.gamma(self.S, self.K, self.T, self.r, self.sigma, self.q)

    def vega(self) -> float:
        return greeks.vega(self.S, self.K, self.T, self.r, self.sigma, self.q)

    def theta(self, option_type: str = "call", days_per_year: float = 365.0) -> float:
        return greeks.theta(self.S, self.K, self.T, self.r, self.sigma, self.q, option_type, days_per_year)

    def rho(self, option_type: str = "call") -> float:
        return greeks.rho(self.S, self.K, self.T, self.r, self.sigma, self.q, option_type)

    def implied_vol(
        self,
        market_price: float,
        option_type: str = "call",
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> float:
        """Solve for Black-Scholes implied volatility given a market price."""
        opt = option_type.lower()
        if opt not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'")
        if market_price < 0:
            raise ValueError("market_price cannot be negative")
        if self.T == 0.0:
            raise ValueError("Implied volatility is undefined at expiry (T == 0)")

        disc_s = self.S * np.exp(-self.q * self.T)
        disc_k = self.K * np.exp(-self.r * self.T)
        lower_bound = max(disc_s - disc_k, 0.0) if opt == "call" else max(disc_k - disc_s, 0.0)
        upper_bound = disc_s if opt == "call" else disc_k

        if market_price < lower_bound - 1e-12 or market_price > upper_bound + 1e-12:
            raise ValueError("market_price violates no-arbitrage bounds")

        vol = self.sigma
        for _ in range(max_iter):
            diff = self.price(opt, sigma=vol) - market_price
            if abs(diff) < tol:
                return float(vol)
            vega_raw = greeks.vega(self.S, self.K, self.T, self.r, vol, self.q) * 100.0
            if vega_raw < 1e-12:
                break
            next_vol = vol - diff / vega_raw
            if next_vol <= 1e-6 or next_vol >= 5.0:
                break
            vol = next_vol

        lo, hi = 1e-6, 5.0
        for _ in range(max_iter * 2):
            mid = 0.5 * (lo + hi)
            diff = self.price(opt, sigma=mid) - market_price
            if abs(diff) < tol or (hi - lo) < tol:
                return float(mid)
            if diff > 0:
                hi = mid
            else:
                lo = mid

        raise RuntimeError("Implied volatility solver failed to converge")