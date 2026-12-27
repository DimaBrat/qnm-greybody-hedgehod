"""Quasinormal modes by two independent methods (Sec. 3.2)."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig

from .model import BlackHole, potential

Q_GRID = (0, .1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .95, .98)
Q_TABLE = (0, .5, .8, .95)
# Fundamental Schwarzschild modes, used only as starting guesses
GUESS = {("scalar", 0): .1105 - .1049j, ("scalar", 1): .2929 - .0977j, ("scalar", 2): .4836 - .0968j,
         ("dirac", 1): .1830 - .0970j, ("dirac", 2): .3800 - .0964j,
         ("em", 1): .2483 - .0925j, ("em", 2): .4576 - .0950j}


def spectrum(bh, l, field, N):
    """All eigenvalues of the Chebyshev discretization with N+1 points.

    psi = e^{i w r} r^{2 i w} (1 - rh/r)^{-i w/(2 kappa)} u(y),  r = rh/(1 - y^2).
    """
    j = np.arange(N + 1)
    Y = (1 - np.cos(np.pi * j / N)) / 2
    c = np.ones(N + 1)
    c[0] = c[-1] = 2
    c *= (-1.0) ** j
    X = np.tile(Y, (N + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(N + 1))
    D -= np.diag(D.sum(1))
    D2 = D @ D

    y = Y[1:-1]                                  # the equation is imposed at interior points
    x = y * y
    n = N - 1
    r = bh.rh / (1 - x)
    xr, xrr = bh.rh / r**2, -2 * bh.rh / r**3
    yr = xr / (2 * y)
    yrr = xrr / (2 * y) - xr**2 / (4 * y**3)
    f, fp, V = bh.f(r), bh.fp(r), bh.V(r, l, field)
    g = 1 + 2 / r - xr / (2 * bh.kappa * x)      # d ln(prefactor)/dr = i w g
    gp = -2 / r**2 - (xrr / x - xr**2 / x**2) / (2 * bh.kappa)

    weight = 1 / (x * (1 - x) ** 2)
    diag = lambda v: np.diag(v * weight)
    I = np.eye(N + 1)[1:-1]
    U0 = diag(f * f * yr**2) @ D2[1:-1] + diag(f * f * yrr + f * fp * yr) @ D[1:-1] - diag(V) @ I
    U1 = 1j * (diag(2 * f * f * g * yr) @ D[1:-1] + diag(f * f * gp + f * fp * g) @ I)
    U2 = diag(1 - f * f * g**2) @ I

    # End-point values follow from the interior ones by barycentric extrapolation
    w = np.array([1 / np.prod((y[i] - np.delete(y, i)) * 4) for i in range(n)])
    E = np.zeros((N + 1, n))
    E[1:-1] = np.eye(n)
    for row, end in ((0, 0.0), (N, 1.0)):
        t = w / (end - y)
        E[row] = t / t.sum()

    # Linearization of U0 + w U1 + w^2 U2 = 0
    zero, one = np.zeros((n, n)), np.eye(n)
    A = np.block([[zero, one], [-U0 @ E, -U1 @ E]])
    B = np.block([[one, zero], [zero, U2 @ E]])
    ev = eig(A, B, right=False)
    return ev[np.isfinite(ev)]


def nearest(values, target):
    return values[np.argmin(abs(values - target))]


def spectral_task(task):
    """Follow one fundamental mode through Q_GRID. Rows: q, Re w, Im w, |w(N=60) - w(N=44)|."""
    field, l = task
    guess = GUESS[task]
    rows = []
    for q in Q_GRID:
        bh = BlackHole(q)
        coarse = nearest(spectrum(bh, l, field, 44), guess)
        guess = nearest(spectrum(bh, l, field, 60), guess)
        rows.append([q, guess.real, guess.imag, abs(guess - coarse)])
    return rows


def shooting(bh, l, field, guess, r_match=3.5, angle=np.pi / 3):
    """Second, independent method: integration along complex rays and matching at r_match."""
    eps = 1e-3
    f2 = (bh.fp(bh.rh + eps) - bh.fp(bh.rh - eps)) / (2 * eps)
    t1 = np.log(0.3)
    ray = np.exp(1j * np.deg2rad(50))
    opts = dict(rtol=1e-11, atol=1e-14, method="DOP853")

    def mismatch(w):
        c = 1j * w / (2 * bh.kappa)

        def horizon(s, y, u):                    # variable t = ln(r - rh) = t1 + s u
            t = t1 + s * u
            e = np.exp(t)
            r = bh.rh + e
            ratio = bh.f(r) / e if abs(e) > 1e-4 else 2 * bh.kappa + f2 * e / 2
            sqrt_f = np.exp(t / 2) * np.sqrt(ratio + 0j)
            V = potential(r, e * ratio, bh.fp(r), l, field, sqrt_f)
            return [u * (y[1] / ratio + c * y[0]), u * ((V - w * w) / ratio * y[0] + c * y[1])]

        y = solve_ivp(horizon, [-60, 0], [1 + 0j, -1j * w], args=(ray,), **opts).y[:, -1]
        inner = solve_ivp(horizon, [0, np.log(r_match - bh.rh) - t1], y, args=(1.0 + 0j,), **opts).y[:, -1]

        u = np.exp(1j * angle)
        S = 400

        def infinity(s, y):                      # r = r_match + s u
            r = r_match + s * u
            f = bh.f(r)
            return [u * y[1] / f - 1j * w * u * y[0],
                    u * (bh.V(r, l, field) - w * w) / f * y[0] - 1j * w * u * y[1]]

        k = np.sqrt(w * w - bh.V(r_match + S * u, l, field) + 0j)
        if (k / w).real < 0:
            k = -k
        outer = solve_ivp(infinity, [S, 0], [1 + 0j, 1j * k], **opts).y[:, -1]
        return inner[1] / inner[0] - outer[1] / outer[0]

    z0, z1 = guess * (1 + 1e-4), guess * (1 - 1e-4)
    f0, f1 = mismatch(z0), mismatch(z1)
    z2 = z1
    for _ in range(12):                          # secant method
        z2 = z1 - f1 * (z1 - z0) / (f1 - f0)
        if abs(z2 - z1) < 1e-10:
            break
        z0, f0, z1 = z1, f1, z2
        f1 = mismatch(z1)
    return z2


def shooting_task(task):
    """Shooting result, started 0.2% away from the spectral value."""
    field, l, q, re, im = task
    z = shooting(BlackHole(q), l, field, complex(re, im) * (1 + 2e-3))
    return [z.real, z.imag]
