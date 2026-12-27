"""Figures 1-4: PDF/PNG with matplotlib, and the pgfplots .tex files used in the manuscript."""
import os

import matplotlib.pyplot as plt
import numpy as np

from .hawking import Q_GRID
from .model import FIELDS, M_EXT_OVER_L, BlackHole

CURVES = {0: ("#9DC3F2", "sa"), .5: ("#5A9FE8", "sb"), .8: ("#1F66B8", "sc"), .95: ("#0C3566", "sd")}
MARKS = {"scalar": ("#257DE0", "o", "ma"), "dirac": ("#F47230", "s", "mb"), "em": ("#00B894", "^", "mc")}
NAME = {"scalar": "scalar", "dirac": "Dirac", "em": "electromagnetic"}
PANELS = (("scalar", 0), ("scalar", 1), ("dirac", 1), ("em", 1))
STYLE = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#808080",
         "xtick.color": "#666666", "ytick.color": "#666666", "lines.linewidth": 1.4, "lines.markersize": 4,
         "legend.frameon": False, "legend.fontsize": 8, "axes.grid": True, "grid.color": "#ececec",
         "axes.axisbelow": True, "axes.titlesize": 9.5}


def mode_label(field, l):
    return NAME[field] + (r", $\kappa=1$" if field == "dirac" else f", $l={l}$")


def curve_label(q, tex=False):
    return "Schwarzschild" if q == 0 else (r"$L/\Lext=%g$" if tex else r"$L/L_{\rm ext}=%g$") % q


def figure_data(res):
    """Curves of all panels, shared by the two output formats."""
    d = {}
    d["f"] = {}
    for q in CURVES:
        r = np.linspace(.15 if q else 1.2, 8, 1500)
        d["f"][q] = r, BlackHole(q).f(r)
    m = np.linspace(M_EXT_OVER_L * 1.00002, 6, 1200)
    d["T"] = m, np.array([BlackHole(M_EXT_OVER_L / x).T / x for x in m])
    m = np.linspace(.9, 6, 600)
    d["T_S"] = m, 1 / (8 * np.pi * m)
    d["shift"] = {}
    for field in FIELDS:
        rows = np.array(res["qnm"][f"{field}|1"])
        d["shift"][field] = rows[:, 0], 100 * (rows[:, 1] / rows[0, 1] - 1), 100 * (rows[:, 2] / rows[0, 2] - 1)
    w = np.array(res["greybody"]["omega"])
    d["gamma"] = {(q, *p): (w, np.array(res["greybody"]["gamma"][f"{q:g}|{p[0]}|{p[1]}"])) for q in CURVES for p in PANELS}
    w = np.array(res["photon_spectrum"]["omega"])
    d["photon"] = {q: (w, 1e4 * np.array(res["photon_spectrum"]["flux"][f"{q:g}"])) for q in CURVES}
    d["power"] = {}
    for field in FIELDS:
        P = np.array([sum(res["power"][f"{q:g}|{field}"]) for q in Q_GRID])
        d["power"][field] = np.array(Q_GRID), P / P[0]
    return d


# ---------------------------------------------------------------- matplotlib
RATIO = r"$L/L_{\rm ext}$"


def figure1(d):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3))
    for q, (color, _) in CURVES.items():
        a.plot(*d["f"][q], color=color, label=curve_label(q))
    a.axhline(0, color="#808080", lw=.6)
    a.set(xlim=(0, 8), ylim=(-.7, 1), xlabel="$r/M$", ylabel="$f(r)$", title="(a) Metric function")
    a.legend(loc="lower right")
    b.plot(*d["T"], color=CURVES[.8][0], label="this model")
    b.plot(*d["T_S"], color=CURVES[0][0], ls="--", label="Schwarzschild")
    b.set(xlim=(.8, 6), ylim=(0, .045), xlabel="$M/L$", ylabel="$TL$", title="(b) Temperature at fixed $L$")
    b.legend()
    return fig


def figure2(d):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3))
    for field, (color, marker, _) in MARKS.items():
        q, re, im = d["shift"][field]
        a.plot(q, re, color=color, marker=marker, label=mode_label(field, 1))
        b.plot(q, im, color=color, marker=marker)
    a.set(xlim=(0, 1.02), xlabel=RATIO, ylabel=r"shift of Re$\,\omega$ (%)", title="(a) Oscillation frequency")
    b.set(xlim=(0, 1.02), xlabel=RATIO, ylabel=r"shift of $|$Im$\,\omega|$ (%)", title="(b) Damping rate")
    a.legend()
    return fig


def figure3(d):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    for ax, panel, tag in zip(axes.flat, PANELS, "abcd"):
        for q, (color, _) in CURVES.items():
            ax.plot(*d["gamma"][(q, *panel)], color=color, label=curve_label(q))
        ax.set(xlim=(0, .9), ylim=(-.03, 1.05), xlabel=r"$M\omega$", ylabel=r"$\Gamma(\omega)$",
               title=f"({tag}) {mode_label(*panel)}")
    axes[0, 0].legend(loc="lower right")
    return fig


def figure4(d):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for q, (color, _) in CURVES.items():
        a.plot(*d["photon"][q], color=color, label=curve_label(q))
    a.set(xlim=(0, .7), ylim=(0, None), xlabel=r"$M\omega$", ylabel=r"$10^4\,M\,d^2E/dt\,d\omega$",
          title="(a) Photon emission spectrum")
    a.legend()
    for field, (color, marker, _) in MARKS.items():
        b.semilogy(*d["power"][field], color=color, marker=marker, label=NAME[field])
    b.set(xlim=(0, 1.02), xlabel=RATIO, ylabel="power / Schwarzschild power", title="(b) Total Hawking power")
    b.legend(loc="lower left")
    return fig


FIGURES = {"fig1_background": figure1, "fig2_qnm": figure2, "fig3_greybody": figure3, "fig4_hawking": figure4}


def save(fig, folder, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=200)


def draw(res, folder):
    d = figure_data(res)
    with plt.rc_context(STYLE):
        for name, function in FIGURES.items():
            fig = function(d)
            save(fig, folder, name)
            plt.close(fig)


# ---------------------------------------------------------------- pgfplots
def _thin(x, y, x_range, y_range, tol=.0012):
    """Douglas-Peucker thinning, so that the .tex files stay small."""
    x, y = np.asarray(x), np.asarray(y)
    X, Y = x / x_range, y / y_range
    keep, stack = {0, len(X) - 1}, [(0, len(X) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        dx, dy = X[j] - X[i], Y[j] - Y[i]
        dist = abs(dx * (Y[i + 1:j] - Y[i]) - dy * (X[i + 1:j] - X[i])) / np.hypot(dx, dy)
        k = int(dist.argmax())
        if dist[k] > tol:
            k += i + 1
            keep.add(k)
            stack += [(i, k), (k, j)]
    k = sorted(keep)
    return x[k], y[k]


def _number(v, digits):
    s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    if s in ("", "-0", "0"):
        return "0"
    return s.replace("0.", ".", 1) if abs(v) < 1 else s


def _plot(style, x, y, dx=3, dy=3, sci=False):
    points = "".join("(%s,%s)" % (_number(a, dx), f"{b:.2e}".replace("e-0", "e-") if sci else _number(b, dy))
                     for a, b in zip(x, y))
    return r"\addplot[%s] coordinates {%s};" % (style, points) + "\n"


def _legend(text):
    return r"\addlegendentry{%s}" % text + "\n"


def write_tex(res, folder):
    d = figure_data(res)

    def save(name, cols, rows, panels, options=""):
        body = "".join(f"\\nextgroupplot[{opt}]\n{content}" for opt, content in panels)
        with open(os.path.join(folder, name + ".tex"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\\begin{tikzpicture}\n\\begin{groupplot}[qnmfig,group style={group size=%d by %d,"
                     "horizontal sep=1.9cm,vertical sep=1.95cm}%s]\n" % (cols, rows, options)
                     + body + "\\end{groupplot}\n\\end{tikzpicture}\n")

    a = ""
    for q, (_, style) in CURVES.items():
        r, f = d["f"][q]
        visible = f > -.75
        a += _plot(style, *_thin(r[visible], f[visible], 8, 1.7)) + _legend(curve_label(q, True))
    a += r"\draw[gray] (axis cs:0,0)--(axis cs:8,0);" + "\n"
    b = _plot("sc", *_thin(*d["T"], 5, .045), dy=4) + _legend("this model")
    b += _plot("sa,dashed", *_thin(*d["T_S"], 5, .045), dy=4) + _legend("Schwarzschild")
    save("fig1_background", 2, 1, [
        (r"title={(a) Metric function},xlabel=$r/M$,ylabel=$f(r)$,xmin=0,xmax=8,ymin=-.7,ymax=1,legend pos=south east", a),
        (r"title={(b) Temperature at fixed $L$},xlabel=$M/L$,ylabel=$TL$,xmin=.8,xmax=6,ymin=0,ymax=.045,"
         r"yticklabel style={/pgf/number format/fixed},scaled y ticks=false", b)])

    a = b = ""
    for field, (_, _, style) in MARKS.items():
        q, re, im = d["shift"][field]
        a += _plot(style, q, re, 2, 2) + _legend(mode_label(field, 1))
        b += _plot(style, q, im, 2, 2)
    x = r"xmin=0,xmax=1.02,xlabel=$L/\Lext$,"
    save("fig2_qnm", 2, 1, [
        (x + r"title={(a) Oscillation frequency},ylabel={shift of $\mathrm{Re}\,\omega$ (\%)},legend pos=north west", a),
        (x + r"title={(b) Damping rate},ylabel={shift of $|\mathrm{Im}\,\omega|$ (\%)}", b)])

    panels = []
    for panel, tag in zip(PANELS, "abcd"):
        body = ""
        for q, (_, style) in CURVES.items():
            body += _plot(style, *_thin(*d["gamma"][(q, *panel)], .9, 1))
            if tag == "a":
                body += _legend(curve_label(q, True))
        panels.append((f"title={{({tag}) {mode_label(*panel)}}},xlabel=$M\\omega$,ylabel=$\\Gamma(\\omega)$"
                       + (",legend pos=south east" if tag == "a" else ""), body))
    save("fig3_greybody", 2, 2, panels, ",xmin=0,xmax=.9,ymin=-.03,ymax=1.05")

    a = b = ""
    for q, (_, style) in CURVES.items():
        a += _plot(style, *_thin(*d["photon"][q], .7, 2.2)) + _legend(curve_label(q, True))
    for field, (_, _, style) in MARKS.items():
        b += _plot(style, *d["power"][field], sci=True) + _legend(NAME[field])
    save("fig4_hawking", 2, 1, [
        (r"title={(a) Photon emission spectrum},xlabel=$M\omega$,ylabel={$10^4\,M\,\dd^2E/\dd t\,\dd\omega$},"
         r"xmin=0,xmax=.7,ymin=0", a),
        (x + r"title={(b) Total Hawking power},ylabel={power / Schwarzschild power},ymode=log,legend pos=south west", b)])
