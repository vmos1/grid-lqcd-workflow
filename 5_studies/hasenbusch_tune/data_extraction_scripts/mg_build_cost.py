#!/usr/bin/env python3
"""Grid multigrid setup cost of a pure-Grid HMC run, from its hmc.log.

Reads the `[GridMG <name> hierarchy] build #N (<reason>, gen G): ... total T s` lines that
`src/grid_mg/grid_mg_hierarchy.h` Build() prints, and counts trajectories by `Total H after`.
Prints, per hierarchy and build reason, the number of builds and their summed and mean setup
time; the total setup per trajectory; the builds that fell inside each trajectory; and the
gauge imports (generations) per trajectory, i.e. how often a re-coarsen-on-every-import
cadence would fire.

With --aging, also reads the `[GridMG <rung>] solve k/2 iters I ... seconds S gen G build B`
lines of `grid_mg_schur_solver.h` and prints, per rung, outer iterations (mean, median, max)
and seconds per solve against the hierarchy's age: gauge imports since the build the solve
used (ages >= 10 pooled). Ages past the soft-tier trigger are reached only by hierarchies that
escaped it, so the tail of the curve is a biased sample.

Usage:
  mg_build_cost.py [--aging] <hmc.log> [<hmc.log> ...]
"""
import collections
import re
import sys

BUILD = re.compile(r"\[GridMG (\S+) hierarchy\] build #(\d+) \(([^,]*), gen (\d+)\).*total ([0-9.]+) s")
SOLVE = re.compile(r"\[GridMG (\S+)\] solve \d/2 iters (\d+) true_rel_residual \S+ tol (\S+)"
                   r" seconds ([0-9.]+) gen (\d+) build (\d+)")
TRAJ_END = re.compile(r"Total H after")
AGE_POOL = 10


def summarise(path, aging):
    n = collections.Counter()
    secs = collections.Counter()
    per_traj = collections.Counter()
    last_gen = {}
    build_gen = {}
    by_age = collections.defaultdict(lambda: collections.defaultdict(list))
    ntraj = 0
    with open(path, errors="replace") as f:
        for line in f:
            if TRAJ_END.search(line):
                ntraj += 1
                continue
            m = BUILD.search(line)
            if m:
                name, reason, gen, total = m.group(1), m.group(3), int(m.group(4)), float(m.group(5))
                n[(name, reason)] += 1
                secs[(name, reason)] += total
                per_traj[(ntraj, name)] += 1
                last_gen[name] = gen
                # Build numbers are per hierarchy; one hierarchy (PF0) in every run so far.
                build_gen[int(m.group(2))] = gen
                continue
            if aging:
                m = SOLVE.search(line)
                if m:
                    rung, iters, tol, s = m.group(1), int(m.group(2)), m.group(3), float(m.group(4))
                    gen, build = int(m.group(5)), int(m.group(6))
                    age = min(gen - build_gen.get(build, gen), AGE_POOL)
                    by_age[f"{rung} tol {tol}"][age].append((iters, s))

    print(f"== {path}")
    print(f"trajectories (Total H after): {ntraj}")
    for key in sorted(n):
        print(f"  {key[0]:8s} {key[1]:22s} builds {n[key]:4d}  setup {secs[key]:8.0f} s"
              f"  mean {secs[key] / n[key]:6.1f} s")
    total = sum(secs.values())
    if ntraj:
        print(f"  total setup {total:.0f} s = {total / ntraj:.0f} s per trajectory")
    for name in sorted(last_gen):
        # Index t = builds before trajectory t+1 ended; the last entry is after the final one.
        counts = [per_traj[(t, name)] for t in range(ntraj + 1)]
        print(f"  {name} builds per trajectory: {counts}")
        if ntraj:
            print(f"  {name} gauge imports (generations) up to the last build: {last_gen[name]}"
                  f" (~{last_gen[name] / ntraj:.0f} per trajectory)")

    for key in sorted(by_age):
        rows = by_age[key]
        nsolve = sum(len(v) for v in rows.values())
        tsolve = sum(s for v in rows.values() for _, s in v)
        print(f"  -- aging {key}: {nsolve} solves, {tsolve:.0f} s")
        for age in sorted(rows):
            its = sorted(i for i, _ in rows[age])
            sec = sum(s for _, s in rows[age]) / len(rows[age])
            label = f"{age}+" if age == AGE_POOL else f"{age} "
            print(f"     age {label:>3} n {len(its):5d}  iters mean {sum(its) / len(its):5.1f}"
                  f"  median {its[len(its) // 2]:3d}  max {its[-1]:3d}  s/solve {sec:5.2f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    aging = "--aging" in args
    paths = [a for a in args if a != "--aging"]
    if not paths:
        sys.exit(__doc__)
    for p in paths:
        summarise(p, aging)
