"""Volterra (Neumann) series about Schwarzschild for the greybody factor (Sec. 3.4, Table 2)."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from .greybody import greybody
from .model import BlackHole, potential

X_RIGHT, X_LEFT, ORDER = 250.0, -190.0, 8
FREQUENCY = {"em": .25, "scalar": .30}


def potential_on_tortoise_grid(bh, l, field):
    """V(r_*), with r_* = r + 2 ln(r/2 - 1) + o(1) at infinity for every L."""
    r0 = X_RIGHT
    for _ in range(50):
        r0 -= (r0 + 2 * np.log(r0 / 2 - 1) - X_RIGHT) * bh.f(r0)

    def rhs(x, y):                               # y = ln(r - rh)
        d = np.exp(y[0])
        return [(bh.f(bh.rh + d) if d > 1e-5 else 2 * bh.kappa * d) / d]

    x = np.linspace(X_RIGHT, X_LEFT, 22001)
    sol = solve_ivp(rhs, [X_RIGHT, X_LEFT], [np.log(r0 - bh.rh)], t_eval=x,
                    rtol=1e-11, atol=1e-11, method="DOP853")
    x, d = x[::-1], np.exp(sol.y[0][::-1])
    r = bh.rh + d
    f = np.where(d > 1e-5, bh.f(r), 2 * bh.kappa * d)
    return x, potential(r, f, bh.fp(r), l, field)


def series_task(task):
    """Returns Gamma (direct) and the partial sums of order N = 0..ORDER.

    psi_N'' + (w^2 - V_S) psi_N = dV psi_{N-1} is the differential form of the iteration.
    """
    q, field = task
    l, w = 1, FREQUENCY[field]
    x, v0 = potential_on_tortoise_grid(BlackHole(0), l, field)
    _, v1 = potential_on_tortoise_grid(BlackHole(q), l, field)
    V_S, dV = CubicSpline(x, v0), CubicSpline(x, v1 - v0)
    n = ORDER + 1

    def rhs(t, y):
        out = np.empty_like(y)
        out[:n] = y[n:]
        out[n:] = (V_S(t) - w * w) * y[:n]
        out[n + 1:] += dV(t) * y[:n - 1]
        return out

    y0 = np.zeros(2 * n, complex)
    y0[0], y0[n] = 1, -1j * w
    y = solve_ivp(rhs, [X_LEFT, X_RIGHT], y0, rtol=1e-9, atol=1e-11, method="DOP853", max_step=2.0).y[:, -1]
    k = np.sqrt(w * w - v0[-1])
    A_in = (y[:n] - y[n:] / (1j * k)) / 2 * np.sqrt(k / w)
    return dict(direct=greybody(BlackHole(q), l, field, w),
                partial=[float(v) for v in 1 / abs(np.cumsum(A_in)) ** 2])
