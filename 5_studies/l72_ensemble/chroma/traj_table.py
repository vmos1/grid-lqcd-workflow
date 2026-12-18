"""One row per HMC trajectory of one or more Chroma runs.

Each run directory holds chroma.log, chroma.xmldat and chroma.out.xml (the names
chroma_l72.sh writes). Columns:
  traj        update number
  Metro       "off" during warm-up (no accept/reject), "on" afterwards
  dH          H_new - H_old
  P_acc       min(1, exp(-dH)), recorded in warm-up too
  acc         accepted
  plaq        plaquette of the field after the update (the old field if rejected)
  min         wall minutes for the trajectory
  CG n/kit/max      QUDA CG solves: count, total iterations (thousands), largest
  MG n/max          QUDA multigrid solves: count, largest (outer iterations, both solves)
  MS n/max          multishift (rational) solves: count, largest
  F_max       largest force of one monomial over the trajectory's MD steps; the
              monomial is term --force-term of the integrator level with
              --force-level-terms monomials (default: first term of a 2-term level)

Usage: python traj_table.py RUNDIR [RUNDIR ...] [--markdown]
"""
import argparse
import os
import re

CG = re.compile(r"QUDA_CG_CLOVER_SOLVER: (\d+) iterations")
MS = re.compile(r"MULTI_CG_QUDA_CLOVER_SOLVER: (\d+) iterations")
MG = re.compile(r"QUDA_MULTIGRID_CLOVER\w*\(.*\):\s+seq: \d+ iterations: [0-9+ ]*= (\d+)")


def log_solves(path):
    out, t = {}, None
    for line in open(path, errors="replace"):
        m = re.match(r"Doing Update: (\d+)", line)
        if m:
            t = int(m.group(1))
            out[t] = {k: [0, 0, 0] for k in ("cg", "mg", "ms")}
            continue
        if t is None:
            continue
        for key, pat in (("ms", MS), ("cg", CG), ("mg", MG)):
            m = pat.search(line)
            if m:
                v = int(m.group(1))
                s = out[t][key]
                s[0] += 1
                s[1] += v
                s[2] = max(s[2], v)
                break
    return out


def plaquettes(path):
    out, t = {}, None
    if not os.path.exists(path):
        return out
    for line in open(path, errors="replace"):
        m = re.search(r"<update_no>(\d+)</update_no>", line)
        if m:
            t = int(m.group(1))
        m = re.search(r"<w_plaq>([^<]+)</w_plaq>", line)
        if m and t is not None and t not in out:
            out[t] = float(m.group(1))
    return out


def trajectories(path, level_terms, term):
    txt = open(path, errors="replace").read()
    parts = re.split(r"<update_no>(\d+)</update_no>", txt)
    rows = []
    for i in range(1, len(parts), 2):
        t, body = int(parts[i]), parts[i + 1]
        dh = re.search(r"<deltaH>([^<]+)</deltaH>", body)
        if not dh:
            continue
        fmax = None
        for leap in re.findall(r"<leapP>(.*?)</leapP>", body, re.S):
            nt = re.search(r"<num_terms>(\d+)</num_terms>", leap)
            if nt and int(nt.group(1)) == level_terms:
                fm = re.findall(r"<F_max>([^<]+)</F_max>", leap)
                if len(fm) > term:
                    fmax = max(fmax or 0.0, float(fm[term]))

        def tag(name):
            m = re.search(r"<%s>([^<]+)</%s>" % (name, name), body)
            return m.group(1) if m else None

        rows.append(dict(t=t, warm=tag("WarmUpP") == "true", dh=float(dh.group(1)),
                         p=float(tag("AccProb")), acc=tag("AcceptP") == "true",
                         sec=float(tag("seconds_for_trajectory") or "nan"), fmax=fmax))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundirs", nargs="+")
    ap.add_argument("--markdown", action="store_true", help="print a markdown table")
    ap.add_argument("--force-level-terms", type=int, default=2)
    ap.add_argument("--force-term", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for d in args.rundirs:
        solves = log_solves(os.path.join(d, "chroma.log"))
        plaq = plaquettes(os.path.join(d, "chroma.out.xml"))
        for r in trajectories(os.path.join(d, "chroma.xmldat"),
                              args.force_level_terms, args.force_term):
            s = solves.get(r["t"], {k: [0, 0, 0] for k in ("cg", "mg", "ms")})
            rows.append([
                r["t"], "off" if r["warm"] else "on", "%.2f" % r["dh"], "%.2g" % r["p"],
                "yes" if r["acc"] else "no",
                "%.6f" % plaq[r["t"]] if r["t"] in plaq else "-",
                "%.1f" % (r["sec"] / 60), s["cg"][0], "%.0f" % (s["cg"][1] / 1000.0),
                s["cg"][2], s["mg"][0], s["mg"][2], s["ms"][0], s["ms"][2],
                "%.2f" % r["fmax"] if r["fmax"] is not None else "-"])

    hdr = ["traj", "Metro", "dH", "P_acc", "acc", "plaq", "min", "CG n", "CG kit",
           "CG max", "MG n", "MG max", "MS n", "MS max", "F_max"]
    if not any(row[10] for row in rows):  # no multigrid solves: drop the MG columns
        hdr = hdr[:10] + hdr[12:]
        rows = [row[:10] + row[12:] for row in rows]
    if args.markdown:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for row in rows:
            print("| " + " | ".join(str(x) for x in row) + " |")
        return
    w = [max(len(str(x)) for x in [h] + [row[i] for row in rows]) for i, h in enumerate(hdr)]
    print("  ".join(h.rjust(w[i]) for i, h in enumerate(hdr)))
    for row in rows:
        print("  ".join(str(x).rjust(w[i]) for i, x in enumerate(row)))


if __name__ == "__main__":
    main()
