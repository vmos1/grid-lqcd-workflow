#!/usr/bin/env python3
"""Multistart figure: for every start (one row each) and arm, the dH of each trajectory (left) and
the largest force of one piece in each trajectory (right, log scale), so a large dH can be read
against the force spike beside it.

Inputs: the per-trajectory CSV of chroma_runs_csv.py (dH, accepted; labels <arm>_<start>) and the
CSV of chroma_force_peaks.py --csv for the same runs (same labels). Left panel: filled marker =
accepted, open = rejected; dashed lines at +-DH_REF. Right panel: dashed line at --force-ref.
Arms keep a fixed colour and marker (--style), so identity never rests on colour alone; the arms of
a start sit on short sub-rows in the order given.

Usage: plot_multistart_spikes.py <dh.csv> <force.csv> <out.png> --arms A,B,... --starts s1,s2,...
       [--style 'A=#hex:marker;B=...'] [--display 'A=text;...'] [--piece 'rung 1']
       [--dh-ref 0.30] [--force-ref 'VALUE,LABEL'] [--title TEXT]
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_accept_runs as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (P sets the Agg backend first)
from matplotlib.lines import Line2D  # noqa: E402

DEFAULT = [("#009E73", "^"), ("#CC79A7", "D"), ("#E69F00", "s"), ("#0072B2", "o")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dh_csv")
    ap.add_argument("force_csv")
    ap.add_argument("out_png")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--style", default="")
    ap.add_argument("--display", default="")
    ap.add_argument("--piece", default="rung 1")
    ap.add_argument("--dh-ref", type=float, default=0.30)
    ap.add_argument("--force-ref")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    arms = a.arms.split(",")
    starts = a.starts.split(",")
    style = {arm: DEFAULT[i % len(DEFAULT)] for i, arm in enumerate(arms)}
    for item in filter(None, a.style.split(";")):
        k, v = item.split("=", 1)
        c, m = v.split(":")
        style[k] = (c, m)
    display = dict(item.split("=", 1) for item in filter(None, a.display.split(";")))

    dh = {}
    for r in csv.DictReader(open(a.dh_csv)):
        dh.setdefault(r["run"], []).append((int(r["traj_abs"]), float(r["dH"]), r["accepted"] == "1"))
    peak = {}
    for r in csv.DictReader(open(a.force_csv)):
        if r["piece"] == a.piece:
            peak[(r["run"], int(r["traj_abs"]))] = float(r["fmax_max"])

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.5, 0.62 * len(starts) + 2.0), sharey=True,
                                   gridspec_kw=dict(wspace=0.06))
    na = len(arms)
    yt, yl = [], []
    for i, s in enumerate(starts):
        y0 = len(starts) - 1 - i
        yt.append(y0)
        yl.append(s.replace("_", " ").replace("djm", "djm-"))
        if i % 2 == 0:
            for ax in (axl, axr):
                ax.axhspan(y0 - 0.5, y0 + 0.5, color="#f3f3f3", lw=0, zorder=0)
        for j, arm in enumerate(arms):
            rows = dh.get("%s_%s" % (arm, s))
            if not rows:
                continue
            y = y0 + (na - 1) / 2 * 0.22 - j * 0.22
            c, mk = style[arm]
            for traj, d, acc in rows:
                kw = dict(marker=mk, ms=7, ls="none", zorder=3)
                if acc:
                    axl.plot(d, y, color=c, mec="white", mew=0.8, **kw)
                else:
                    axl.plot(d, y, mfc="white", mec=c, mew=1.6, **kw)
                f = peak.get(("%s_%s" % (arm, s), traj))
                if f is not None:
                    axr.plot(f, y, color=c, mec="white", mew=0.8, **kw)
    for v in (-a.dh_ref, a.dh_ref):
        axl.axvline(v, color=P.MUTED, ls="--", lw=0.9, zorder=1)
    axl.axvline(0, color=P.GRID, lw=0.9, zorder=1)
    if a.force_ref:
        val, lab = a.force_ref.split(",", 1)
        axr.axvline(float(val), color=P.MUTED, ls="--", lw=0.9, zorder=1)
        axr.text(float(val) * 1.08, -0.55, lab, fontsize=8, color=P.MUTED, va="bottom")
    axr.set_xscale("log")
    axl.set_yticks(yt)
    axl.set_yticklabels(yl)
    axl.set_ylim(-0.6, len(starts) - 0.4)
    for ax, title, xlabel in ((axl, "(A) ΔH per trajectory", "ΔH (dashed: ±%.2f)" % a.dh_ref),
                              (axr, "(B) largest %s force per trajectory" % a.piece,
                               "F_max, Chroma units (log scale)")):
        ax.set_title(title, fontsize=11, color=P.INK, pad=8, loc="left")
        ax.set_xlabel(xlabel, fontsize=9, color=P.MUTED)
        ax.grid(True, axis="x", color=P.GRID, lw=0.6, alpha=0.7, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(P.GRID)
        ax.tick_params(colors=P.MUTED, labelsize=8)
    axl.set_ylabel("start configuration", fontsize=9, color=P.MUTED)
    handles = [Line2D([], [], color=style[arm][0], marker=style[arm][1], ls="none", ms=7, mec="white",
                      label=display.get(arm, arm)) for arm in arms]
    handles.append(Line2D([], [], color=P.MUTED, marker="o", ls="none", ms=7, mfc="white", mew=1.4,
                          label="open marker in (A): rejected"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.995))
    if a.title:
        fig.suptitle(a.title, fontsize=12, color=P.INK, y=1.04)
    fig.savefig(a.out_png, dpi=150, bbox_inches="tight", facecolor="white")
    print("wrote %s" % a.out_png)


if __name__ == "__main__":
    main()
