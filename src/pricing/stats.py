import math
import numpy as np

_erf = np.vectorize(math.erf)

def norm_cdf(x):
    """Standard normal CDF."""
    return 0.5 * (1.0 + _erf(np.asarray(x) / math.sqrt(2.0)))

def norm_pdf(x):
    """Standard normal PDF."""
    x = np.asarray(x)
    return np.exp(-0.5 * x**2) / math.sqrt(2.0 * math.pi)