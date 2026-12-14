#!/usr/bin/env python3
"""Time per accepted trajectory of the runs in a per-trajectory CSV (chroma_runs_csv.py or
compare_runs_multiwindow.py --csv): time per trajectory / expected acceptance.

Same definitions as candidate_tables.py: the cold and resume trajectories are left out of the time;
expected acceptance = mean of min(1, e^-dH) over every trajectory (it does not depend on the
Metropolis random numbers, which runs sharing a seed share).

Usage: per_accepted_table.py <csv> --ref <label> [--combine 'NEW=a+b' ...] --order 'l1,l2,...'
"""
import argparse
import csv
import math

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--ref", required=True)
ap.add_argument("--combine", action="append", default=[])
ap.add_argument("--order", required=True)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.csv)))
groups = {r["run"]: [r["run"]] for r in rows}
for c in a.combine:
    new, parts = c.split("=", 1)
    groups[new] = parts.split("+")


def stats(label):
    sel = [r for r in rows if r["run"] in groups[label]]
    t = [float(r["cycle_s"]) for r in sel if r["cycle_s"] and r["cold"] != "1" and r["resume"] != "1"]
    acc = [min(1.0, math.exp(-float(r["dH"]))) for r in sel if r["dH"]]
    tm = sum(t) / len(t)
    ea = sum(acc) / len(acc)
    return len(acc), tm, ea, tm / ea


ref_t, ref_pa = stats(a.ref)[1], stats(a.ref)[3]
print("| run | trajectories | time per trajectory | vs reference | expected acceptance | per accepted | vs reference |")
print("|---|---|---|---|---|---|---|")
for k in a.order.split(","):
    n, tm, ea, pa = stats(k)
    print("| %s | %d | %s s | %+.0f%% | %.1f%% | %s s | %+.0f%% |" % (
        k, n, format(round(tm), ","), 100 * (tm / ref_t - 1), 100 * ea, format(round(pa), ","),
        100 * (pa / ref_pa - 1)))
