"""Tables 1-4 and the other numbers quoted in the article, as plain text."""
import numpy as np

from .greybody import eikonal
from .model import FIELDS, L_EXT, LOWEST_L, BlackHole
from .qnm import Q_TABLE

NAME = {"scalar": "Scalar", "dirac": "Dirac", "em": "Electromagnetic"}
Q3 = (.5, .8, .95)


def _grid(title, header, rows):
    rows = [[str(c) for c in r] for r in [header, *rows]]
    width = [max(len(r[i]) for r in rows) for i in range(len(header))]
    lines = ["  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))) for r in rows]
    return "\n".join([title, "-" * len(lines[0]), lines[0], "-" * len(lines[0]), *lines[1:]]) + "\n"


def _modes(res):
    return {k: {r[0]: complex(r[1], r[2]) for r in rows} for k, rows in res["qnm"].items()}


def _total(res, q, field):
    return sum(res["power"][f"{q:g}|{field}"])


def table1(res):
    mode = _modes(res)
    rows = [[f"{NAME[f]} ({l},0)"] + [f"{mode[f'{f}|{l}'][q].real:.5f}{mode[f'{f}|{l}'][q].imag:+.5f}i" for q in Q_TABLE]
            for f in FIELDS for l in (1, 2)]
    return _grid("Table 1. Quasinormal frequencies M w", ["Field"] + [f"L={q:g} L_ext" for q in Q_TABLE], rows)


def table2(res):
    rows = []
    for k, d in res["volterra"].items():
        q, field = k.split("|")
        rows.append([f"{q}, {NAME[field]}", f"{d['direct']:.5f}"] + [f"{abs(d['partial'][n] - d['direct']):.0e}" for n in (0, 2, 4, 8)])
    return _grid("Table 2. Error of the Volterra series truncated at order N", ["L/L_ext", "Gamma", "N=0", "N=2", "N=4", "N=8"], rows)


def table3(res):
    rows = [["T/T_S"] + [f"{BlackHole(q).T / BlackHole(0).T:.3f}" for q in Q3]]
    rows += [[NAME[f]] + [f"{_total(res, q, f) / _total(res, 0, f):.3g}" for q in Q3] for f in FIELDS]
    return _grid("Table 3. Temperature and power relative to Schwarzschild", [""] + [f"L={q:g} L_ext" for q in Q3], rows)


def table4(res):
    rows = [[f"{NAME[f]} l={LOWEST_L[f]}", f"{d['predicted']:.2f}"] + [f"{s:.2f}" for s in d["slopes"]]
            for f, d in ((f, res["near_extremal"][f]) for f in FIELDS)]
    return _grid("Table 4. Near-extremal exponents p in P ~ T^p", ["Field", "Eq. (19)", "0.99-0.997", "0.999-0.9997", "0.9999-0.99997"], rows)


def other_numbers(res):
    bg, mode = res["background"], _modes(res)
    gamma = {k: np.array(v) for k, v in res["greybody"]["gamma"].items()}
    omega = np.array(res["greybody"]["omega"])
    ps = bg["photon_sphere"]
    rows = [["x_e", f"{bg['x_ext']:.5f}"], ["L_ext / M", f"{bg['L_ext']:.5f}"], ["r_e / M", f"{bg['r_ext']:.5f}"],
            ["M_e / L", f"{bg['M_ext_over_L']:.5f}"], ["throat constant C", f"{bg['C']:.4f}"],
            ["maximum of T L", f"{bg['T_max_times_L']:.4f}"], ["  at M / L", f"{bg['M_over_L_at_T_max']:.3f}"],
            ["photon sphere r / M, Schwarzschild", f"{ps['0'][0]:.3f}"], ["photon sphere r / M, extremal", f"{ps['0.999999'][0]:.3f}"],
            ["critical impact parameter / M, Schwarzschild", f"{ps['0'][1]:.3f}"],
            ["critical impact parameter / M, extremal", f"{ps['0.999999'][1]:.3f}"]]
    for f in FIELDS:
        z = mode[f"{f}|1"]
        rows.append([f"shift of Re w, |Im w| at 0.95 L_ext, {f} l=1 (%)",
                     f"{100 * (z[.95].real / z[0].real - 1):+.1f}, {100 * (z[.95].imag / z[0].imag - 1):+.1f}"])
        x = (.1 * L_EXT) ** 3
        rows.append([f"cubic coefficients a, b of Eq. (14), {f} l=1",
                     f"{(z[.1].real / z[0].real - 1) / x:.3f}, {(1 - z[.1].imag / z[0].imag) / x:.3f}"])
    for f, l in (("scalar", 0), ("scalar", 1), ("dirac", 1), ("em", 1)):
        rows.append([f"largest change of Gamma at 0.95 L_ext, {f} l={l}", f"{abs(gamma[f'0.95|{f}|{l}'] - gamma[f'0|{f}|{l}']).max():.2f}"])
    for q in (0, .95):
        e = [abs(eikonal(omega, mode[f"{f}|2"][q]) - gamma[f"{q:g}|{f}|2"]).max() for f in FIELDS]
        rows.append([f"error of the eikonal relation, l=2, L={q:g} L_ext", f"{min(e):.3f} to {max(e):.3f}"])
    rows += [["M^2 P, neutrino, Schwarzschild", f"{_total(res, 0, 'dirac'):.3e}"], ["M^2 P, photon, Schwarzschild", f"{_total(res, 0, 'em'):.3e}"],
             ["maximum of the photon luminosity P L^2", f"{res['luminosity_maximum']['P_times_L2']:.1e}"],
             ["  at M / L", f"{res['luminosity_maximum']['M_over_L']:.2f}"]]
    return _grid("Other numbers", ["Quantity", "Value"], rows)


TABLES = (table1, table2, table3, table4, other_numbers)
