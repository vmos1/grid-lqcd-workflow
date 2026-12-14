#!/usr/bin/env python3
"""Wilson-flow scales per chain, with errors over blocks of consecutive configurations.

From wflow_measure's output (`WFLOW <cfg> flow <step> <t> <t2E_clover> <t2E_plaq>` lines): t0/a^2
where t^2 E = 0.3 and w0/a where t d/dt t^2 E = 0.3, clover E, linear interpolation, central
differences (as plot_wflow_scales.py). Per chain: mean, naive standard error, and the standard error
over blocks of --block consecutive configurations (a chain's configurations are correlated, so the
naive error is too small); the distance from a reference ensemble in units of one configuration's
spread, and the difference from a reference chain. A configuration's trajectory number is read from
its file name (Chroma cfg_<n>.lime, Grid ckpoint_lat.<n>); a chain is the configurations whose path
contains its fragment.
--recorded CSV (chroma_runs_csv.py, run label = the chain's label) checks each configuration's
starting plaquette (the flow program's plaq0) against the one the HMC recorded.

Usage: chain_flow_table.py --chain 'FRAGMENT=LABEL' [...] [--block 5]
       [--prod 'T0,SD_T0,W0,SD_W0'] [--ref 'LABEL,T0,ERR,W0,ERR'] [--recorded CSV] <flow log> [...]
"""
import argparse
import csv
import math
import re
from collections import OrderedDict, defaultdict

pat = re.compile(r"WFLOW (\S+) flow (\d+) (\S+) (\S+) (\S+)")
pat_p0 = re.compile(r"WFLOW (\S+) plaq0 (\S+)")


def crossing(ts, ys, target):
    for i in range(1, len(ys)):
        if (ys[i - 1] - target) * (ys[i] - target) <= 0 and ys[i] != ys[i - 1]:
            f = (target - ys[i - 1]) / (ys[i] - ys[i - 1])
            return ts[i - 1] + f * (ts[i] - ts[i - 1])
    return None


def scales(rows):
    rows = sorted(set(rows))
    t = [r[0] for r in rows]
    e = [r[1] for r in rows]
    w = [t[i] * (e[i + 1] - e[i - 1]) / (t[i + 1] - t[i - 1]) for i in range(1, len(t) - 1)]
    return crossing(t, e, 0.3), math.sqrt(crossing(t[1:-1], w, 0.3))


def mean_err(x, block):
    n = len(x)
    m = sum(x) / n
    naive = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1) / n)
    nb = n // block
    y = [sum(x[i * block:(i + 1) * block]) / block for i in range(nb)]
    blocked = math.sqrt(sum((v - m) ** 2 for v in y) / (nb - 1) / nb) if nb > 2 else None
    return m, naive, blocked


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chain", action="append", required=True)
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--prod")
    ap.add_argument("--ref")
    ap.add_argument("--recorded")
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()
    chains = [c.split("=", 1) for c in a.chain]
    flow = defaultdict(list)
    plaq0 = {}
    for log in a.logs:
        for line in open(log, errors="replace"):
            m = pat.search(line)
            if m:
                flow[m.group(1)].append((float(m.group(3)), float(m.group(4))))
            m = pat_p0.search(line)
            if m:
                plaq0[m.group(1)] = float(m.group(2))
    per = OrderedDict((label, {}) for _, label in chains)
    for cfg, rows in flow.items():
        for frag, label in chains:
            if frag in cfg:
                m = re.search(r"(?:cfg_(\d+)\.lime|ckpoint_lat\.(\d+))$", cfg)
                if not m:
                    raise SystemExit("no trajectory number in %s" % cfg)
                per[label][int(m.group(1) or m.group(2))] = (scales(rows), cfg)
                break
    if a.recorded:
        rec = {}
        with open(a.recorded) as f:
            for r in csv.DictReader(f):
                rec[(r["run"], int(r["traj_abs"]))] = float(r["plaquette"])
        diffs = [abs(rec[(label, k)] - plaq0[cfg]) for label, d in per.items() for k, (_, cfg) in d.items()
                 if (label, k) in rec and cfg in plaq0]
        print("plaq0 against the recorded plaquette: %d configurations, largest difference %.1e\n"
              % (len(diffs), max(diffs) if diffs else float("nan")))
    prod = [float(x) for x in a.prod.split(",")] if a.prod else None
    ref = a.ref.split(",") if a.ref else None
    hdr = "| chain | configurations | t0/a² | w0/a |"
    sep = "|---|---|---|---|"
    if prod:
        hdr += " vs production, one-config sd (t0, w0) |"
        sep += "---|"
    if ref:
        hdr += " minus %s (t0, w0) |" % ref[0]
        sep += "---|"
    print("Errors: standard error over blocks of %d consecutive configurations where a chain has 3 or "
          "more blocks, else the naive one (marked n).\n" % a.block)
    print(hdr)
    print(sep)
    for label, d in per.items():
        if not d:
            continue
        ks = sorted(d)
        mt, nt, bt = mean_err([d[k][0][0] for k in ks], a.block)
        mw, nw, bw = mean_err([d[k][0][1] for k in ks], a.block)
        et = "%.4f" % bt if bt is not None else "%.4f n" % nt
        ew = "%.4f" % bw if bw is not None else "%.4f n" % nw
        line = "| %s | %d (%d–%d) | %.4f ± %s | %.4f ± %s |" % (label, len(ks), ks[0], ks[-1], mt, et, mw, ew)
        if prod:
            line += " %+.1f, %+.1f |" % ((mt - prod[0]) / prod[1], (mw - prod[2]) / prod[3])
        if ref and label == ref[0]:
            line += " — |"
        elif ref:
            rt, re_t, rw, re_w = (float(x) for x in ref[1:])
            st = math.hypot(bt if bt is not None else nt, re_t)
            sw = math.hypot(bw if bw is not None else nw, re_w)
            line += " %+.4f (%.1fσ), %+.4f (%.1fσ) |" % (mt - rt, abs(mt - rt) / st, mw - rw, abs(mw - rw) / sw)
        print(line)


if __name__ == "__main__":
    main()
