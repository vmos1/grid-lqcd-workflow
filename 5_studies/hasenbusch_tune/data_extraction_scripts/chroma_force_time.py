#!/usr/bin/env python3
"""Seconds per trajectory by force piece in Chroma HMC runs, from the logs' FORCE TIME lines.

Every force call prints `FORCE TIME: <monomial id> : <seconds>`; the log is split into trajectories
at `Before HMC trajectory call`, and each trajectory's total is its <seconds_for_trajectory> in the
run's *.xmldat. Pieces:
  log-dets   HMC::logdet_2flav + HMC::logdet_1flav
  rung k     the light Hasenbusch rungs, lightest first (MD::has3, has2, has1, has0, then the extra
             rungs hasx1, hasx2, ... that longer ladders append at the heavy end)
  strange    HMC::rat_strange
  tail       MD::has_cancel_2flav
  gauge      HMC::lw_tree_gauge
  outside    the trajectory's total minus its force time (heatbath and action solves, momenta,
             gauge update, measurements, I/O)
The first trajectory of each directory is left out (start-up and kernel tuning), as in
candidate_tables.py. A run of several directories is read in the order given.

Usage: chroma_force_time.py --run 'LABEL=dir[,dir...]' [--run ...]
Prints one markdown table, a column per run: seconds per trajectory and calls per trajectory.
"""
import argparse
import re
from pathlib import Path

FT = re.compile(r"FORCE TIME: (\S+) : ([0-9.eE+-]+)")
SECS = re.compile(r"<seconds_for_trajectory>([^<]+)</seconds_for_trajectory>")
MARK = "Before HMC trajectory call"
RUNGS = ["MD::has3", "MD::has2", "MD::has1", "MD::has0"]


def piece(mid):
    if mid.startswith("HMC::logdet"):
        return "log-dets"
    if mid in RUNGS:
        return "rung %d" % (RUNGS.index(mid) + 1)
    m = re.match(r"MD::hasx(\d+)$", mid)
    if m:
        return "rung %d" % (len(RUNGS) + int(m.group(1)))
    return {"HMC::rat_strange": "strange", "MD::has_cancel_2flav": "tail",
            "HMC::lw_tree_gauge": "gauge"}.get(mid, mid)


def read_run(dirs):
    """Per piece: (seconds, calls) summed over the kept trajectories; their count and total time."""
    tot = {}
    ntraj, secs = 0, 0.0
    for d in dirs:
        d = Path(d)
        log = next(d.glob("*.log")).read_text(errors="replace")
        traj_secs = [float(s) for s in SECS.findall(next(d.glob("*.xmldat")).read_text(errors="replace"))]
        segs = log.split(MARK)[1:]
        for k, seg in enumerate(segs[:len(traj_secs)]):
            if k == 0:
                continue
            ntraj += 1
            secs += traj_secs[k]
            for mid, t in FT.findall(seg):
                p = tot.setdefault(piece(mid), [0.0, 0])
                p[0] += float(t)
                p[1] += 1
    return tot, ntraj, secs


def order_key(name):
    fixed = ["log-dets"]
    if name in fixed:
        return (0, 0)
    if name.startswith("rung "):
        return (1, int(name.split()[1]))
    return (2, ["strange", "tail", "gauge"].index(name) if name in ("strange", "tail", "gauge") else 9)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True)
    a = ap.parse_args()
    runs = []
    for r in a.run:
        label, dirs = r.split("=", 1)
        runs.append((label, read_run(dirs.split(","))))
    pieces = sorted({p for _, (tot, _, _) in runs for p in tot}, key=order_key)
    print("| piece | " + " | ".join(label for label, _ in runs) + " |")
    print("|---|" + "---|" * len(runs))
    for p in pieces:
        cells = []
        for _, (tot, n, _) in runs:
            if p in tot:
                s, c = tot[p]
                cells.append("%.0f s (%.0f calls)" % (s / n, c / n))
            else:
                cells.append("—")
        print("| %s | %s |" % (p, " | ".join(cells)))
    cells_f, cells_o, cells_t = [], [], []
    for _, (tot, n, secs) in runs:
        f = sum(v[0] for v in tot.values()) / n
        cells_f.append("%.0f s" % f)
        cells_o.append("%.0f s" % (secs / n - f))
        cells_t.append("**%.0f s** (%d traj)" % (secs / n, n))
    print("| force total | %s |" % " | ".join(cells_f))
    print("| outside the force | %s |" % " | ".join(cells_o))
    print("| trajectory | %s |" % " | ".join(cells_t))


if __name__ == "__main__":
    main()
