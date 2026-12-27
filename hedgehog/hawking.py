"""Hawking emission, near-extremal scaling and evaporation (Sec. 6)."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar

from .greybody import greybody
from .model import C_THROAT, L_EXT, LOWEST_L, M_EXT_OVER_L, BlackHole

Q_GRID = (0, .1, .2, .3, .4, .5, .6, .7, .75, .8, .85, .9, .93, .95, .97, .98)
Q_NEAR_EXTREMAL = (.99, .997, .999, .9997, .9999, .99997)
N_MULTIPOLES = 4
SPECTRUM_OMEGA = np.linspace(.004, .7, 140)
_X, _W = np.polynomial.legendre.leggauss(64)


def multiplicity(field, l):
    return {"scalar": 2 * l + 1, "dirac": 4 * l, "em": 2 * (2 * l + 1)}[field]


def thermal_grid(T, x_max=26.0):
    """Gauss-Legendre nodes and weights on 0 < w < x_max T, denser at small w."""
    u = (_X + 1) / 2
    return x_max * T * u**1.5, _W / 2 * x_max * T * 1.5 * u**.5


def power_task(task):
    """Power of one multipole: integral of N_l w Gamma / (e^{w/T} -+ 1) / 2 pi."""
    q, field, l, tol = task
    bh = BlackHole(q)
    w, weight = thermal_grid(bh.T)
    G = np.array([greybody(bh, l, field, v, tol) for v in w])
    sign = 1 if field == "dirac" else -1
    return float((weight * w * G / (np.exp(w / bh.T) + sign)).sum() * multiplicity(field, l) / (2 * np.pi))


def photon_spectrum_task(task):
    """d^2E/dt dw of one photon multipole."""
    q, l = task
    bh = BlackHole(q)
    w = SPECTRUM_OMEGA
    G = np.array([greybody(bh, l, "em", v) for v in w])
    return (multiplicity("em", l) * G * w / np.expm1(w / bh.T) / (2 * np.pi)).tolist()


def predicted_exponent(field):
    """Eq. (19): exponent p of P ~ T^p for the lowest multipole."""
    l = LOWEST_L[field]
    if field == "dirac":
        return 2 + 2 * l * (1 + C_THROAT**-.5)
    return 2 * l + 3 + 2 * np.sqrt(.25 + l * (l + 1) / C_THROAT)


def local_slopes(powers):
    """d ln P / d ln T between the pairs (1,2), (3,4), (5,6) of Q_NEAR_EXTREMAL."""
    T = np.log([BlackHole(q).T for q in Q_NEAR_EXTREMAL])
    P = np.log(powers)
    return [float((P[i + 1] - P[i]) / (T[i + 1] - T[i])) for i in (0, 2, 4)]


def temperature_maximum():
    """Maximum of T at fixed L: returns M/L and T L."""
    s = minimize_scalar(lambda q: -BlackHole(q).T * q * L_EXT, bounds=(.2, .95),
                        method="bounded", options=dict(xatol=1e-10))
    return M_EXT_OVER_L / s.x, -s.fun


def photon_luminosity_maximum(photon_power):
    """Maximum of the photon power at fixed L: returns M/L and P L^2."""
    logP = PchipInterpolator(Q_GRID, np.log(photon_power))
    s = minimize_scalar(lambda q: -np.exp(logP(q)) * (q * L_EXT) ** 2, bounds=(.2, .9), method="bounded")
    return M_EXT_OVER_L / s.x, -s.fun
