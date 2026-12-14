#!/usr/bin/env python3
"""One-figure summary of HMC candidates against a reference: one row per setup, two panels.

  (A) time per accepted trajectory relative to the reference, from the 20-trajectory chains of
      one code (chroma_runs_csv.py or compare_runs_multiwindow.py --csv): time per trajectory over
      expected acceptance (mean of min(1, e^-dH)), cold and resume trajectories left out of the time
  (B) dH spread (RMS about zero): open marker = the 20-trajectory chain, filled marker = the
      multistart test (5 trajectories from each production start), coloured by the code that ran
      that test, so arms tested in different codes are told apart

Rows are named on the axis, so identity never rests on colour; colour encodes the multistart code
only (two validated hues, plus the legend).

Usage:
  plot_candidates_summary.py <chains.csv> <out.png> --ref 'LABEL=run[+run...]'
      --arms 'A,B,...' [--display 'A=text;...']
      --ms 'CODE=ms.csv' [--ms ...] --ms-arm 'A=CODE[:ARM]' [...] [--title TEXT]
The reference may be one of the arms (its row reads 0%). A multistart arm's runs are the rows of
that code's CSV whose label starts with '<ARM>_djm' (ARM defaults to the arm's own name).
"""
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_accept_runs as P  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (P sets the Agg backend first)
from matplotlib.lines import Line2D  # noqa: E402

CODE_COLOUR = {"Chroma": "#0072B2", "Grid": "#E69F00"}


def rows_of(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["run"], []).append(r)
    return out


def per_accepted(rows):
    t = [float(r["cycle_s"]) for r in rows if r["cycle_s"] and r["cold"] != "1" and r["resume"] != "1"]
    acc = [min(1.0, math.exp(-float(r["dH"]))) for r in rows]
    return (sum(t) / len(t)) / (sum(acc) / len(acc))


def rms(rows):
    d = [float(r["dH"]) for r in rows]
    return math.sqrt(sum(x * x for x in d) / len(d))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("chains")
    ap.add_argument("out")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--display", default="")
    ap.add_argument("--ms", action="append", default=[])
    ap.add_argument("--ms-arm", action="append", default=[])
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    chains = rows_of(a.chains)
    ref_label, ref_runs = a.ref.split("=", 1)
    chains[ref_label] = [r for run in ref_runs.split("+") for r in chains[run]]
    ref_pa = per_accepted(chains[ref_label])
    arms = a.arms.split(",")
    display = dict(x.split("=", 1) for x in a.display.split(";") if x)
    ms = {code: rows_of(path) for code, path in (x.split("=", 1) for x in a.ms)}
    ms_code, ms_name = {}, {}
    for x in a.ms_arm:
        arm, spec = x.split("=", 1)
        code, _, name = spec.partition(":")
        ms_code[arm], ms_name[arm] = code, name or arm

    def ms_rows(code, arm):
        return [r for lab, rs in ms[code].items() if lab.startswith(ms_name[arm] + "_djm") for r in rs]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11.5, 0.55 * len(arms) + 2.2), sharey=True,
                                   gridspec_kw=dict(wspace=0.08, width_ratios=[1.1, 1]))
    ys = list(range(len(arms)))[::-1]
    for y, arm in zip(ys, arms):
        pa = per_accepted(chains[arm])
        rel = 100 * (pa / ref_pa - 1)
        axa.plot([0, rel], [y, y], color=P.GRID, lw=2, zorder=1)
        axa.plot(rel, y, "o", ms=9, color=P.INK, mec="white", mew=0.8, zorder=3)
        axa.text(rel - 1.5, y, "%+.0f%%  (%s s)" % (round(rel) + 0.0, format(round(pa), ",")),
                 ha="right", va="center", fontsize=9, color=P.INK)
        axb.plot(rms(chains[arm]), y, "o", ms=9, mfc="white", mec=P.INK, mew=1.4, zorder=3)
        code = ms_code.get(arm)
        if code:
            r = ms_rows(code, arm)
            axb.plot(rms(r), y, "o", ms=9, color=CODE_COLOUR[code], mec="white", mew=0.8, zorder=4)
    axa.axvline(0, color=P.MUTED, lw=1, zorder=0)
    axa.set_xlim(-60, 4)
    axb.set_xlim(left=0)
    axa.set_yticks(ys)
    axa.set_yticklabels([display.get(arm, arm) for arm in arms])
    axa.set_ylim(-0.6, len(arms) - 0.4)
    for ax, title, xlabel in (
            (axa, "(A) time per accepted trajectory vs %s" % ref_label, "change (%), 20-trajectory chains"),
            (axb, "(B) ΔH spread", "ΔH RMS")):
        ax.set_title(title, fontsize=11, color=P.INK, pad=8, loc="left")
        ax.set_xlabel(xlabel, fontsize=9, color=P.MUTED)
        ax.grid(True, axis="x", color=P.GRID, lw=0.6, alpha=0.7, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(P.GRID)
        ax.tick_params(colors=P.MUTED, labelsize=9)
    handles = [Line2D([], [], marker="o", ls="none", ms=8, mfc="white", mec=P.INK, mew=1.4,
                      label="20-trajectory chain")]
    for code in sorted({c for c in ms_code.values()}):
        handles.append(Line2D([], [], marker="o", ls="none", ms=8, color=CODE_COLOUR[code], mec="white",
                              label="9 starts × 5, run in %s" % code))
    axb.legend(handles=handles, loc="lower right", frameon=False, fontsize=8)
    if a.title:
        fig.suptitle(a.title, fontsize=12, color=P.INK, x=0.02, ha="left", y=1.0)
    fig.savefig(a.out, dpi=150, bbox_inches="tight", facecolor="white")
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
