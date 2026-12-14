#!/usr/bin/env python3
"""Force per piece in Chroma HMC runs, from the force monitor in the runs' *.xmldat.

With MonitorForces on, every force call writes a <leapP> block with each monomial of its integrator
level: <F_avg> (mean over the lattice) and <F_max> (largest site). Pieces are named by monomial type
and position: the two log-dets, the light rungs lightest first (the Ratio monomials in order), the
strange, the tail and the gauge. Chroma's force normalisation is its own: compare Chroma with Chroma.

Two outputs:
  stdout       per run (several directories are joined; each keeps its own trajectories): per piece,
               F_max mean over the calls of finished trajectories and the largest single call; then
               any trajectory a run stopped inside, with its largest force
  --csv FILE   one row per run, directory, trajectory and piece: run, segment (1-based directory
               index), traj_abs (the trajectory's <update_no>, as chroma_runs_csv.py), finished
               (0 = the run stopped inside it), piece, fmax_mean, fmax_max

Usage: chroma_force_peaks.py --run 'LABEL=dir[,dir...]' [--run ...] [--csv FILE]
"""
import argparse
import csv
import re
from pathlib import Path

LEAP = re.compile(r"<leapP>(.*?)</leapP>", re.S)
MONO = re.compile(r"<(\w+Monomial)>\s*(?:<n_count>(\d+)</n_count>\s*)?<Forces>(?:(?!</Forces>).)*?"
                  r"<F_sq>[^<]*</F_sq>\s*<F_avg>([^<]+)</F_avg>\s*<F_max>([^<]+)</F_max>", re.S)
UPD = re.compile(r"^\s*(\d+)")


def kind(typ):
    if "LogDet" in typ:
        return "log-det"
    if "Ratio" in typ:
        return "rung"
    if "RatExact" in typ or "OneFlavorRat" in typ:
        return "strange"
    if "TwoFlavorExact" in typ:
        return "tail"
    if "Gauge" in typ:
        return "gauge"
    return typ


def names(block):
    """Piece names of one <leapP> block, in its monomial order."""
    out, rung, ld = [], 0, 0
    for typ, _, _, _ in block:
        k = kind(typ)
        if k == "rung":
            rung += 1
            out.append("rung %d" % rung)
        elif k == "log-det":
            ld += 1
            out.append("log-det %d" % ld)
        else:
            out.append(k)
    return out


def read_run(dirs):
    """{(directory index, traj_abs): (finished, {piece: [F_max of every call]})}. Directories are
    kept apart, so two chains over the same trajectory numbers do not merge; a trajectory with no
    <deltaH> did not finish (the run stopped inside it)."""
    per = {}
    for k, d in enumerate(dirs):
        p = Path(d)
        if p.is_dir():
            p = next(p.glob("*.xmldat"))
        text = p.read_text(errors="replace")
        for part in re.split(r"<update_no>", text)[1:]:
            traj = int(UPD.match(part).group(1))
            slot = {}
            for blk in LEAP.findall(part):
                ms = MONO.findall(blk)
                for name, (_, _, _, fmax) in zip(names(ms), ms):
                    slot.setdefault(name, []).append(float(fmax))
            per[(k, traj)] = ("<deltaH>" in part, slot)
    return per


def order_key(name):
    for i, pre in enumerate(("log-det", "rung", "strange", "tail", "gauge")):
        if name.startswith(pre):
            tail = name[len(pre):].strip()
            return (i, int(tail) if tail.isdigit() else 0)
    return (9, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--csv")
    a = ap.parse_args()
    runs = []
    for r in a.run:
        label, dirs = r.split("=", 1)
        runs.append((label, read_run(dirs.split(","))))
    pieces = sorted({n for _, per in runs for _, t in per.values() for n in t}, key=order_key)
    print("F_max mean over the force calls of finished trajectories (largest single call), Chroma "
          "units. A trajectory a run stopped inside is left out of both and listed below.\n")
    head = []
    for label, per in runs:
        done = sum(1 for fin, _ in per.values() if fin)
        head.append("%s (%d traj)" % (label, done))
    print("| piece | " + " | ".join(head) + " |")
    print("|---|" + "---|" * len(runs))
    for n in pieces:
        cells = []
        for _, per in runs:
            v = [x for fin, t in per.values() if fin for x in t.get(n, [])]
            cells.append("%.3f (%.2f)" % (sum(v) / len(v), max(v)) if v else "—")
        print("| %s | %s |" % (n, " | ".join(cells)))
    for label, per in runs:
        for (k, traj), (fin, t) in sorted(per.items()):
            if not fin and t:
                big = max(t, key=lambda n: max(t[n]))
                print("\nunfinished: %s, directory %d, trajectory %d: largest force %s %.4g" % (
                    label, k + 1, traj, big, max(t[big])))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["run", "segment", "traj_abs", "finished", "piece", "fmax_mean", "fmax_max"])
            for label, per in runs:
                for (k, traj) in sorted(per):
                    fin, t = per[(k, traj)]
                    for n in sorted(t, key=order_key):
                        v = t[n]
                        w.writerow([label, k + 1, traj, int(fin), n, "%.5g" % (sum(v) / len(v)),
                                    "%.5g" % max(v)])


if __name__ == "__main__":
    main()
