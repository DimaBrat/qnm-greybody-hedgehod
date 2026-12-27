"""Background metric and wave potentials (Secs. 2 and 3.1 of the paper).

Units G = c = hbar = k_B = 1 and M = 1.

    f(r) = 1 - 2 m(r)/r,   m(r) = (2/pi) [arctan x + x (x^2-1)/(1+x^2)^2],   x = r/L.

The core size is given through q = L/L_ext, with 0 <= q < 1 (q = 0 is Schwarzschild).
Fields: "scalar", "dirac", "em". For the Dirac field the number l means kappa = 1, 2, ...
"""
import numpy as np
from scipy.optimize import brentq

FIELDS = ("scalar", "dirac", "em")
FIELD_ID = {"scalar": 0, "em": 1, "dirac": 2}
LOWEST_L = {"scalar": 0, "dirac": 1, "em": 1}


def F(x):
    """Bracket of Eq. (2)."""
    return np.arctan(x) + x * (x * x - 1) / (1 + x * x) ** 2


def dF(x):
    return 8 * x * x / (1 + x * x) ** 3


# Degenerate horizon: x F'(x) = F(x)
X_EXT = brentq(lambda x: x * dF(x) - F(x), 0.5, 5, xtol=1e-15)
M_EXT_OVER_L = np.pi * X_EXT / (4 * F(X_EXT))   # extremal mass in units of L
L_EXT = 1 / M_EXT_OVER_L                        # L_ext in units of M
R_EXT = X_EXT * L_EXT                           # extremal horizon radius in units of M
C_THROAT = 3 * X_EXT**2 / (1 + X_EXT**2) - 1    # throat constant C
T_SCHWARZSCHILD = 1 / (8 * np.pi)


class BlackHole:
    """Black hole of unit mass with L = q L_ext."""

    def __init__(self, q):
        self.q = q
        self.L = q * L_EXT
        self.rh = 2.0 if q == 0 else brentq(self.f, X_EXT * self.L, 3, xtol=1e-15)
        self.kappa = self.fp(self.rh) / 2       # surface gravity
        self.T = self.kappa / (2 * np.pi)

    def f(self, r):
        if self.L == 0:
            return 1 - 2 / r
        return 1 - 4 / (np.pi * r) * F(r / self.L)

    def fp(self, r):
        if self.L == 0:
            return 2 / r**2
        x = r / self.L
        return 4 / (np.pi * r * r) * F(x) - 4 / (np.pi * r * self.L) * dF(x)

    def fpp(self, r, h=1e-4):
        return (self.fp(r + h) - self.fp(r - h)) / (2 * h)

    def V(self, r, l, field):
        return potential(r, self.f(r), self.fp(r), l, field)

    def photon_sphere(self):
        """Radius and critical impact parameter of the photon sphere."""
        r = brentq(lambda r: r * self.fp(r) - 2 * self.f(r), 1.6, 3.3)
        return r, r / np.sqrt(self.f(r))


def potential(r, f, fp, l, field, sqrt_f=None):
    """Potentials V_0, V_1 and V_1/2 for given values of f and f'."""
    if field == "scalar":
        return f * (l * (l + 1) / r**2 + fp / r)
    if field == "em":
        return f * l * (l + 1) / r**2
    s = np.sqrt(f) if sqrt_f is None else sqrt_f
    return f * l * l / r**2 + l * s * fp / (2 * r) - l * f * s / r**2
