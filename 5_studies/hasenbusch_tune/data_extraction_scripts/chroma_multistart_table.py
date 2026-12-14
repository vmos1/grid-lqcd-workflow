#!/usr/bin/env python3
"""Tables of a Chroma multistart test: each arm run 5 trajectories from each of the production
starts (chroma_multistart_submit.sh), optionally beside a Grid multistart test on the same starts
(regen_multistart.sh's ms.csv) as a yardstick. The two are not paired: other code, other seeds.

Chroma labels in the CSV are <arm>_<stream><traj> (e.g. W170L12_djm3_1000), Grid labels
<arm>_<stream>_<traj>; a start is written <stream>_<traj> (e.g. djm3_1000).

Prints: per start, each Chroma arm's dH per trajectory (r = rejected) and RMS, each Grid arm's RMS
and largest abs dH; then the arms pooled over all starts and over each --subset. Expected acceptance
= mean of min(1, e^-dH): it does not depend on the Metropolis random numbers, which the arms share
on a start.

Usage: chroma_multistart_table.py <chroma csv> --arms A,B,... --starts s1,s2,...
       [--grid-csv ms.csv --grid-arms G1,G2,...] [--subset 'TITLE=s1,s2,...' ...] [--no-time]
--no-time leaves the time columns out, for a table whose arms ran in different codes.
"""
import argparse
import csv
import math
from collections import OrderedDict


def load(path):
    runs = OrderedDict()
    with open(path) as f:
        for r in csv.DictReader(f):
            runs.setdefault(r["run"], []).append(r)
    return runs


def stats(rows):
    dh = [float(r["dH"]) for r in rows]
    n = len(dh)
    e = [math.exp(-x) for x in dh]
    em = sum(e) / n
    t = [float(r["wall_s"]) for r in rows if r["wall_s"] and r["cold"] != "1" and r["resume"] != "1"]
    return dict(n=n, dh=dh, acc=sum(int(r["accepted"]) for r in rows),
                rms=math.sqrt(sum(x * x for x in dh) / n), big=max(abs(x) for x in dh), em=em,
                ee=math.sqrt(sum((v - em) ** 2 for v in e) / (n - 1) / n) if n > 1 else float("nan"),
                pacc=sum(min(1.0, v) for v in e) / n, t=sum(t) / len(t) if t else float("nan"))


def chroma_rows(ch, arm, start):
    return ch.get("%s_%s" % (arm, start))


def grid_rows(gr, arm, start):
    stream, traj = start.split("_")
    return gr.get("%s_%s_%s" % (arm, stream, traj))


def pooled(title, starts, arms, ch, gr, grid_arms, no_time=False):
    print("### Pooled over the starts: %s\n" % title)
    if no_time:
        print("| arm | code | starts | trajectories | accepted | ΔH RMS | largest abs ΔH | ⟨e^−ΔH⟩ | "
              "expected acceptance |")
        print("|---|---|---|---|---|---|---|---|---|")
    else:
        print("| arm | code | starts | trajectories | accepted | ΔH RMS | largest abs ΔH | ⟨e^−ΔH⟩ | "
              "expected acceptance | time per trajectory | per accepted |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
    sets = [(a, "Chroma", chroma_rows) for a in arms] + [(a, "Grid", grid_rows) for a in grid_arms]
    for arm, code, get in sets:
        src = ch if code == "Chroma" else gr
        rows, ns = [], 0
        for s in starts:
            r = get(src, arm, s)
            if r:
                rows += r
                ns += 1
        if not rows:
            continue
        st = stats(rows)
        line = "| %s | %s | %d | %d | %d/%d | %.3f | %.2f | %.2f ± %.2f | %.1f%% |" % (
            arm, code, ns, st["n"], st["acc"], st["n"], st["rms"], st["big"], st["em"], st["ee"],
            100 * st["pacc"])
        if not no_time:
            line += " %s s | %s s |" % (format(round(st["t"]), ","), format(round(st["t"] / st["pacc"]), ","))
        print(line)
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("chroma_csv")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--grid-csv")
    ap.add_argument("--grid-arms", default="")
    ap.add_argument("--subset", action="append", default=[])
    ap.add_argument("--no-time", action="store_true",
                    help="leave out the time columns (when arms of different codes share the table)")
    a = ap.parse_args()
    ch = load(a.chroma_csv)
    gr = load(a.grid_csv) if a.grid_csv else {}
    arms = a.arms.split(",")
    grid_arms = [x for x in a.grid_arms.split(",") if x]
    starts = a.starts.split(",")

    print("### Per start: ΔH of each trajectory (r = rejected), RMS\n")
    print("| start | " + " | ".join(arms + ["Grid " + g for g in grid_arms]) + " |")
    print("|---|" + "---|" * (len(arms) + len(grid_arms)))
    for s in starts:
        cells = []
        for arm in arms:
            rows = chroma_rows(ch, arm, s)
            if not rows:
                cells.append("—")
                continue
            st = stats(rows)
            cells.append("%s (RMS %.3f)" % (" ".join("%+.3f%s" % (x, "" if int(r["accepted"]) else "r")
                                                      for x, r in zip(st["dh"], rows)), st["rms"]))
        for g in grid_arms:
            rows = grid_rows(gr, g, s)
            cells.append("RMS %.3f, max %.2f" % (stats(rows)["rms"], stats(rows)["big"]) if rows else "—")
        print("| %s | %s |" % (s.replace("_", " ").replace("djm", "djm-"), " | ".join(cells)))
    print()
    pooled("all starts", starts, arms, ch, gr, grid_arms, a.no_time)
    for sub in a.subset:
        title, sel = sub.split("=", 1)
        pooled(title, sel.split(","), arms, ch, gr, grid_arms, a.no_time)


if __name__ == "__main__":
    main()
