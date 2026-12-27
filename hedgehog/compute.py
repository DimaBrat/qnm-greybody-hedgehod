"""All computations of the paper, stage by stage. Returns plain Python data that can be saved as JSON."""
import numpy as np

from . import greybody as gb
from . import hawking as hk
from . import qnm, volterra
from .model import (C_THROAT, FIELDS, L_EXT, LOWEST_L, M_EXT_OVER_L, R_EXT, T_SCHWARZSCHILD, X_EXT,
                    BlackHole)

VOLTERRA_CASES = [(q, field) for q in (.5, .8, .95) for field in ("em", "scalar")]


def key(*parts):
    return "|".join(f"{p:g}" if isinstance(p, (int, float)) else str(p) for p in parts)


def background():
    m_max, tl_max = hk.temperature_maximum()
    out = dict(x_ext=X_EXT, L_ext=L_EXT, r_ext=R_EXT, M_ext_over_L=M_EXT_OVER_L, C=C_THROAT,
               M_over_L_at_T_max=m_max, T_max_times_L=tl_max,
               photon_sphere={key(q): BlackHole(q).photon_sphere() for q in (0, .5, .8, .95, .999999)},
               T_ratio={key(q): BlackHole(q).T / T_SCHWARZSCHILD for q in hk.Q_GRID})
    return out


def all_results(run):
    """`run` is parallel.Runner.run."""
    res = dict(background=background())

    # Quasinormal modes: Table 1, Fig. 2, Eq. (14)
    modes = run("1/7 QNM, spectral method", qnm.spectral_task, qnm.GUESS)
    res["qnm"] = {key(*m): rows for m, rows in modes.items()}
    tasks = [(f, l, q, *next(r[1:3] for r in modes[f, l] if r[0] == q)) for f, l in modes for q in qnm.Q_TABLE]
    shots = run("2/7 QNM, shooting method", qnm.shooting_task, tasks)
    res["qnm_shooting"] = {key(*t[:3]): z for t, z in shots.items()}

    # Greybody factors: Fig. 3 and the eikonal relation
    tasks = [(q, f, LOWEST_L[f] + i) for q in gb.Q_VALUES for f in FIELDS for i in range(3)]
    curves = run("3/7 Greybody factors", gb.curve_task, tasks)
    res["greybody"] = dict(omega=gb.OMEGA.tolist(), gamma={key(*t): g for t, g in curves.items()})

    # Volterra series: Table 2
    series = run("4/7 Volterra series", volterra.series_task, VOLTERRA_CASES)
    res["volterra"] = {key(*t): s for t, s in series.items()}

    # Hawking emission: Table 3, Fig. 4
    tasks = [(q, f, LOWEST_L[f] + i, 1e-10) for q in hk.Q_GRID for f in FIELDS for i in range(hk.N_MULTIPOLES)]
    power = run("5/7 Hawking power", hk.power_task, tasks)
    res["power"] = {key(q, f): [power[q, f, LOWEST_L[f] + i, 1e-10] for i in range(hk.N_MULTIPOLES)]
                    for q in hk.Q_GRID for f in FIELDS}
    spectrum = run("6/7 Photon spectrum", hk.photon_spectrum_task, [(q, l) for q in gb.Q_VALUES for l in (1, 2, 3)])
    res["photon_spectrum"] = dict(omega=hk.SPECTRUM_OMEGA.tolist(),
                                  flux={key(q): np.sum([spectrum[q, l] for l in (1, 2, 3)], axis=0).tolist()
                                        for q in gb.Q_VALUES})

    # Near-extremal exponents: Table 4
    tasks = [(q, f, LOWEST_L[f], 1e-9) for f in FIELDS for q in hk.Q_NEAR_EXTREMAL]
    low = run("7/7 Near-extremal scaling", hk.power_task, tasks)
    res["near_extremal"] = {f: dict(predicted=float(hk.predicted_exponent(f)),
                                    slopes=hk.local_slopes([low[q, f, LOWEST_L[f], 1e-9] for q in hk.Q_NEAR_EXTREMAL]))
                            for f in FIELDS}
    total = {f: [sum(res["power"][key(q, f)]) for q in hk.Q_GRID] for f in FIELDS}
    m, p = hk.photon_luminosity_maximum(total["em"])
    res["luminosity_maximum"] = dict(M_over_L=float(m), P_times_L2=float(p))
    return res
