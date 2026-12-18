"""Bare light mass for a target pion mass, from published pion masses at one beta.

Leading-order chiral behaviour with Wilson's additive mass shift:
    (a m_pi)^2 = s * (a m0 - a m_c)
fitted to pion masses in lattice units at fixed beta and fixed sea strange mass.
Three models bracket the extrapolation: a weighted line through all points, a line
through the two lightest points, and a parabola through three points.

Usage:
    python pion_mass_fit.py [--png FIG.png]
Prints the fits and a prediction table; with --png also writes a two-panel figure.
"""
import argparse

import numpy as np

HBARC = 197.327  # MeV fm

# Pion masses in lattice units, arXiv:2601.10857v1 Table 4 (errors added in
# quadrature), beta 6.3, sea strange -0.2050, large-volume ensembles.
FIT_POINTS = [
    # id, a*m0 (light), a*m_pi, error
    ("a087m290L", -0.2390, 0.12809, np.hypot(8e-5, 1e-5)),
    ("a087m230X", -0.2406, 0.10010, np.hypot(15e-5, 3e-5)),
    ("a086m180L", -0.2416, 0.07812, np.hypot(11e-5, 1e-5)),
]
# Same beta, heavier sea strange (-0.1974): shown, not fitted.
OTHER_STRANGE = ("a087m230", -0.2415, 0.10327, 14e-5)

A_FM = 0.086       # lattice spacing used for MeV conversion (Table 1 label)
A_ERR_FM = 0.0016  # Table 14 error on a for a086m180L
A_FPIK_CORR_FM = 0.0879  # Table 14, f_piK-corrected a for a086m180L
TARGET_MEV = 135.0
CURRENT_M0 = -0.2420

# beta 6.5 pair used to show why a 0.0004 step reaches 135 MeV there.
B65_FROM = ("a068m175", -0.2091, 0.05938, 0.067)
B65_TO = ("a067m135", -0.2095, 0.04567, 0.067)


def y_target(mev, a_fm):
    return (mev * a_fm / HBARC) ** 2


def fit_line(x, y, w=None):
    """Weighted least squares y = s*x + c; returns (s, c, cov)."""
    w = np.ones_like(x) if w is None else w
    A = np.vstack([x, np.ones_like(x)]).T
    W = np.diag(w)
    cov = np.linalg.inv(A.T @ W @ A)
    s, c = cov @ A.T @ W @ y
    return s, c, cov


class Line:
    def __init__(self, name, s, c, cov=None):
        self.name, self.s, self.c, self.cov = name, s, c, cov

    def y(self, x):
        return self.s * x + self.c

    def mc(self):
        return -self.c / self.s

    def m0_at(self, yt):
        return (yt - self.c) / self.s

    def m0_err(self, yt):
        if self.cov is None:
            return float("nan")
        m0 = self.m0_at(yt)
        jac = np.array([-m0 / self.s, -1.0 / self.s])  # d m0/d(s, c)
        return float(np.sqrt(jac @ self.cov @ jac))


class Parabola:
    def __init__(self, name, x, y):
        self.name = name
        self.p = np.polyfit(x, y, 2)

    def y(self, x):
        return np.polyval(self.p, x)

    def _root(self, yt):
        r = np.roots(self.p - np.array([0.0, 0.0, yt]))
        r = r[np.isreal(r)].real
        return r[np.argmin(np.abs(r + 0.2425))]

    def mc(self):
        return self._root(0.0)

    def m0_at(self, yt):
        return self._root(yt)

    def m0_err(self, yt):
        return float("nan")


def neg(v, digits):
    """Format a number with a typographic minus sign."""
    return ("%.*f" % (digits, v)).replace("-", "\u2212")


def mpi_mev(model, m0, a_fm=A_FM):
    yv = model.y(m0)
    return np.sqrt(np.clip(yv, 0, None)) * HBARC / a_fm


def build_models():
    x = np.array([p[1] for p in FIT_POINTS])
    am = np.array([p[2] for p in FIT_POINTS])
    dam = np.array([p[3] for p in FIT_POINTS])
    y = am ** 2
    dy = 2 * am * dam
    s, c, cov = fit_line(x, y, 1 / dy ** 2)
    chi2 = float(np.sum(((s * x + c - y) / dy) ** 2))
    lin3 = Line("line, 3 points (weighted)", s, c, cov)
    s2, c2, _ = fit_line(x[1:], y[1:])
    lin2 = Line("line, 2 lightest points", s2, c2)
    par = Parabola("parabola, 3 points", x, y)
    return x, y, dy, chi2, [lin3, lin2, par]


def report(x, y, dy, chi2, models):
    yt = y_target(TARGET_MEV, A_FM)
    print("target (a m_pi)^2 at %.0f MeV, a %.4f fm: %.6f" % (TARGET_MEV, A_FM, yt))
    print("weighted line chi2 %.2f for 1 dof" % chi2)
    print("data: id, m0, (a m_pi)^2, err, fit residual (line 3) in %")
    for (pid, m0, am, dam), yy, e in zip(FIT_POINTS, y, dy):
        r = (models[0].y(m0) - yy) / yy * 100
        print("  %s %.4f %.6f %.6f %+.2f%%" % (pid, m0, yy, e, r))
    print("model | s | m_c | m0(135) | m0 err (stat) | m_pi(-0.2420)")
    for m in models:
        s = getattr(m, "s", float("nan"))
        print("  %s | %.3f | %.6f | %.6f | %.6f | %.1f" % (
            m.name, s, m.mc(), m.m0_at(yt), m.m0_err(yt),
            mpi_mev(m, CURRENT_M0)))
    scales = (A_FM - A_ERR_FM, A_FM, A_FM + A_ERR_FM, A_FPIK_CORR_FM)
    print("scale: m0(135) for a = %s fm (line 3; last = f_piK-corrected):"
          % " / ".join("%.4f" % a for a in scales))
    print("  " + " ".join("%.6f" % models[0].m0_at(y_target(TARGET_MEV, a))
                          for a in scales))
    print("  m_pi(-0.2420): " + " ".join(
        "%.1f" % mpi_mev(models[0], CURRENT_M0, a) for a in scales))
    print("prediction table, m_pi in MeV at a %.3f fm: m0 | line 3 | min-max" % A_FM)
    for m0 in (-0.2416, -0.2418, -0.2420, -0.2421, -0.2422, -0.2423,
               -0.2424, -0.2425):
        v = [mpi_mev(m, m0) for m in models]
        print("  %.4f | %.1f | %.1f-%.1f" % (m0, v[0], min(v), max(v)))
    slope_near = models[0].s / (2 * TARGET_MEV * A_FM / HBARC) * (HBARC / A_FM)
    print("d m_pi / d m0 near 135 MeV: %.2f MeV per 0.0001" % (slope_near * 1e-4))

    # beta 6.5 vs 6.3 step comparison
    _, m_from, am_from, a65 = B65_FROM
    _, m_to, am_to, _ = B65_TO
    s65 = (am_from ** 2 - am_to ** 2) / (m_from - m_to)
    drop65 = am_from ** 2 - y_target(TARGET_MEV, a65)
    y63 = y[-1]
    drop63 = y63 - yt
    print("beta 6.5: from (a m_pi)^2 %.5f, target %.5f, drop %.5f, slope %.2f,"
          " step %.5f" % (am_from ** 2, y_target(TARGET_MEV, a65), drop65, s65,
                          drop65 / s65))
    print("beta 6.3: from (a m_pi)^2 %.5f, target %.5f, drop %.5f, slope %.2f,"
          " step %.5f" % (y63, yt, drop63, models[0].s, drop63 / models[0].s))
    print("beta 6.3, a 0.0004 step from -0.2416: m_pi %.1f MeV" % mpi_mev(
        models[0], -0.2420))


def plot(x, y, dy, models, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2 = "#191919", "#666666"
    grid, axis = "#e7e7e7", "#c2c2c2"
    colors = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
    styles = ["-", "--", ":"]
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": axis, "axes.labelcolor": ink2,
        "xtick.color": ink2, "ytick.color": ink2, "axes.grid": True,
        "grid.color": grid, "grid.linewidth": 0.8,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    yt = y_target(TARGET_MEV, A_FM)
    yt_lo = y_target(TARGET_MEV, A_FM - A_ERR_FM)
    yt_hi = y_target(TARGET_MEV, A_FM + A_ERR_FM)
    lin3 = models[0]

    # Left: (a m_pi)^2 against a m0, full range
    xs_fit = np.linspace(x.min(), x.max(), 50)
    xs_ext = np.linspace(lin3.mc(), x.max(), 50)
    ax1.axhspan(yt_lo, yt_hi, color="#efefef", zorder=0)
    ax1.axhline(yt, color=ink2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax1.text(-0.2387, yt + 0.0003, "135 MeV, a 0.0860(16) fm",
             color=ink2, ha="right", va="bottom", fontsize=9)
    ax1.plot(xs_ext, lin3.y(xs_ext), color=colors[0], lw=2, ls="--", zorder=2)
    ax1.plot(xs_fit, lin3.y(xs_fit), color=colors[0], lw=2, zorder=2,
             label="fit: line through the 3 points")
    ax1.errorbar(x, y, yerr=dy, fmt="o", ms=8, color=ink, mec="white",
                 mew=1.5, zorder=4, label="published, m_s −0.2050")
    pid, xo, amo, damo = OTHER_STRANGE
    ax1.errorbar([xo], [amo ** 2], yerr=[2 * amo * damo], fmt="o", ms=8,
                 mfc="white", mec=ink2, color=ink2, zorder=3,
                 label="published, m_s −0.1974 (not fitted)")
    # (label, offset in points, horizontal and vertical alignment)
    labels = [("a087m290L\n289 MeV", (-10, 6), "right", "bottom"),
              ("a087m230X\n228 MeV", (10, -4), "left", "top"),
              ("a086m180(L), our 48³ and 64³\n179 MeV", (-10, 6), "right",
               "bottom")]
    for xi, yi, (lab, off, ha, va) in zip(x, y, labels):
        ax1.annotate(lab, (xi, yi), xytext=off, textcoords="offset points",
                     ha=ha, va=va, fontsize=8.5, color=ink)
    ax1.annotate("a087m230, 233 MeV", (xo, amo ** 2), xytext=(-10, 0),
                 textcoords="offset points", ha="right", va="center",
                 fontsize=8.5, color=ink2)
    mc = lin3.mc()
    ax1.plot([mc], [0], marker="x", ms=9, mew=2, color=ink, zorder=5,
             clip_on=False)
    ax1.text(mc + 0.0003, 0.0003, "m_c ≈ %s (massless pion)" % neg(mc, 4),
             fontsize=8.5, color=ink, va="bottom")
    m0_phys = lin3.m0_at(yt)
    ax1.plot([CURRENT_M0], [lin3.y(CURRENT_M0)], marker="s", ms=7, color=ink,
             mec="white", zorder=5)
    ax1.annotate("−0.2420 → %.0f MeV" % mpi_mev(lin3, CURRENT_M0),
                 (CURRENT_M0, lin3.y(CURRENT_M0)), xytext=(-10, 4),
                 textcoords="offset points", ha="right", va="bottom",
                 fontsize=9, color=ink)
    ax1.plot([m0_phys], [yt], marker="D", ms=7, color=ink, mec="white",
             zorder=5)
    ax1.annotate("%s → 135 MeV" % neg(m0_phys, 5), (m0_phys, yt),
                 xytext=(10, -6), textcoords="offset points", ha="left",
                 va="top", fontsize=9, color=ink)
    ax1.set_xlim(-0.2437, -0.2385)
    ax1.set_ylim(0, 0.0178)
    ax1.set_xlabel("bare light mass a m₀ (sea and valence)")
    ax1.set_ylabel("(a m_π)²")
    ax1.set_title("β 6.3: pion mass² is linear in the bare mass", color=ink,
                  fontsize=11, loc="left")
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Right: zoom, m_pi in MeV
    xs = np.linspace(-0.24275, -0.24125, 300)
    ax2.axhline(TARGET_MEV, color=ink2, lw=1, ls=(0, (4, 3)))
    ax2.text(-0.24128, TARGET_MEV - 1.5, "135 MeV", color=ink2, ha="right",
             va="top", fontsize=9)
    for m, col, st in zip(models, colors, styles):
        ax2.plot(xs, mpi_mev(m, xs), color=col, lw=2, ls=st, label=m.name)
    ax2.errorbar([-0.2416], [179], yerr=[3], fmt="o", ms=8, color=ink,
                 mec="white", mew=1.5, zorder=4)
    ax2.annotate("a086m180L: 179(3) MeV", (-0.2416, 179), xytext=(-10, 4),
                 textcoords="offset points", ha="right", fontsize=8.5,
                 color=ink)
    m_cur = mpi_mev(lin3, CURRENT_M0)
    m0_phys = lin3.m0_at(yt)
    ax2.plot([CURRENT_M0], [m_cur], marker="s", ms=7, color=ink, mec="white",
             zorder=5)
    ax2.annotate("−0.2420 (current) → %.0f MeV" % m_cur, (CURRENT_M0, m_cur),
                 xytext=(10, -2), textcoords="offset points", fontsize=9,
                 color=ink, va="top")
    ax2.plot([m0_phys], [TARGET_MEV], marker="D", ms=7, color=ink,
             mec="white", zorder=5)
    ax2.annotate("%s → 135 MeV" % neg(m0_phys, 5), (m0_phys, TARGET_MEV),
                 xytext=(10, -14), textcoords="offset points", fontsize=9,
                 color=ink)
    ax2.set_xlim(-0.24275, -0.24125)
    ax2.set_ylim(100, 190)
    ax2.set_xlabel("bare light mass a m₀")
    ax2.set_ylabel("m_π (MeV), a = 0.086 fm")
    ax2.set_title("Zoom: three ways to extrapolate past 179 MeV", color=ink,
                  fontsize=11, loc="left")
    ax2.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(png, dpi=150, facecolor="white")
    print("wrote", png)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--png", help="write the two-panel figure here")
    args = ap.parse_args()
    x, y, dy, chi2, models = build_models()
    report(x, y, dy, chi2, models)
    if args.png:
        plot(x, y, dy, models, args.png)


if __name__ == "__main__":
    main()
