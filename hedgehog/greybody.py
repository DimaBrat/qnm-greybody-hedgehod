"""Greybody factors by direct integration (Sec. 3.3), compiled with numba."""
import numpy as np
from numba import njit

from .model import FIELD_ID, BlackHole

OMEGA = np.linspace(.02, .9, 89)
Q_VALUES = (0, .5, .8, .95)


@njit(cache=True)
def _metric(r, L):
    if L == 0:
        return 1 - 2 / r, 2 / r**2
    x = r / L
    F = np.arctan(x) + x * (x * x - 1) / (1 + x * x) ** 2
    return (1 - 4 / (np.pi * r) * F,
            4 / (np.pi * r * r) * F - 4 / (np.pi * r * L) * 8 * x * x / (1 + x * x) ** 3)


@njit(cache=True)
def _potential(r, f, fp, l, field):
    if field == 0:
        return f * (l * (l + 1) / r**2 + fp / r)
    if field == 1:
        return f * l * (l + 1) / r**2
    s = np.sqrt(f)
    return f * l * l / r**2 + l * s * fp / (2 * r) - l * f * s / r**2


@njit(cache=True)
def _rhs(t, a, p, w, rh, kappa, L, l, field):
    """d/dt of (psi, dpsi/dr_*), t = ln(r - rh)."""
    d = np.exp(t)
    r = rh + d
    f, fp = _metric(r, L)
    if d < 1e-4:                                 # series of f at the horizon avoids cancellation
        f2 = (_metric(rh + 1e-3, L)[1] - 2 * kappa) / 1e-3
        f = 2 * kappa * d + f2 * d * d / 2
    h = d / f
    return h * p, h * (_potential(r, f, fp, l, field) - w * w) * a


@njit(cache=True)
def _greybody(w, rh, kappa, L, l, field, R, tol):
    """Adaptive Dormand-Prince 5(4) integration from r - rh = 1e-8 to r - rh = R."""
    P = (w, rh, kappa, L, l, field)
    t, t_end, h = np.log(1e-8), np.log(R), 0.1
    a, p = 1 + 0j, -1j * w                       # purely ingoing wave
    while t < t_end:
        if t + h > t_end:
            h = t_end - t
        a1, p1 = _rhs(t, a, p, *P)
        a2, p2 = _rhs(t + h / 5, a + h * a1 / 5, p + h * p1 / 5, *P)
        a3, p3 = _rhs(t + .3 * h, a + h * (3 * a1 + 9 * a2) / 40, p + h * (3 * p1 + 9 * p2) / 40, *P)
        a4, p4 = _rhs(t + .8 * h, a + h * (44 / 45 * a1 - 56 / 15 * a2 + 32 / 9 * a3),
                      p + h * (44 / 45 * p1 - 56 / 15 * p2 + 32 / 9 * p3), *P)
        a5, p5 = _rhs(t + 8 / 9 * h,
                      a + h * (19372 / 6561 * a1 - 25360 / 2187 * a2 + 64448 / 6561 * a3 - 212 / 729 * a4),
                      p + h * (19372 / 6561 * p1 - 25360 / 2187 * p2 + 64448 / 6561 * p3 - 212 / 729 * p4), *P)
        a6, p6 = _rhs(t + h,
                      a + h * (9017 / 3168 * a1 - 355 / 33 * a2 + 46732 / 5247 * a3 + 49 / 176 * a4 - 5103 / 18656 * a5),
                      p + h * (9017 / 3168 * p1 - 355 / 33 * p2 + 46732 / 5247 * p3 + 49 / 176 * p4 - 5103 / 18656 * p5), *P)
        an = a + h * (35 / 384 * a1 + 500 / 1113 * a3 + 125 / 192 * a4 - 2187 / 6784 * a5 + 11 / 84 * a6)
        pn = p + h * (35 / 384 * p1 + 500 / 1113 * p3 + 125 / 192 * p4 - 2187 / 6784 * p5 + 11 / 84 * p6)
        a7, p7 = _rhs(t + h, an, pn, *P)
        ea = h * (71 / 57600 * a1 - 71 / 16695 * a3 + 71 / 1920 * a4 - 17253 / 339200 * a5 + 22 / 525 * a6 - a7 / 40)
        ep = h * (71 / 57600 * p1 - 71 / 16695 * p3 + 71 / 1920 * p4 - 17253 / 339200 * p5 + 22 / 525 * p6 - p7 / 40)
        scale = w * max(abs(a), abs(an)) + max(abs(p), abs(pn))
        err = (w * abs(ea) + abs(ep)) / scale / tol
        if err <= 1:
            t += h
            a, p = an, pn
        h *= min(4.0, max(.2, .9 * (err + 1e-12) ** -.2))
        if h > .5:
            h = .5
    r = rh + R
    f, fp = _metric(r, L)
    k = np.sqrt(w * w - _potential(r, f, fp, l, field))
    return w / (k * abs(a - p / (1j * k)) ** 2 / 4)


def greybody(bh, l, field, w, tol=1e-10):
    """Greybody factor Gamma(w) for one multipole."""
    R = max(400.0, 40 * np.sqrt(l * (l + 1) + 1) / w)
    return _greybody(float(w), bh.rh, bh.kappa, float(bh.L), float(l), FIELD_ID[field], R, tol)


def warm_up():
    """Compile once in the parent process, so that the workers only read the numba cache."""
    greybody(BlackHole(.5), 1, "em", .3)


def curve_task(task):
    q, field, l = task
    bh = BlackHole(q)
    return [greybody(bh, l, field, w) for w in OMEGA]


def eikonal(omega, qnm):
    """Leading-order relation between the greybody factor and the fundamental QNM."""
    a, b = qnm.real, qnm.imag
    return 1 / (1 + np.exp(2 * np.pi * (omega**2 - a * a) / (4 * a * b)))
