#!/usr/bin/env python3
"""Chroma HMC input for one candidate run from a production start configuration.

The same input as at2_chroma_inputs.py `new` builds (any ladder and nested layout, the template
from cfg_2000's metadata, the solver routing), with three fields changed for another start:

  Cfg/cfg_file      the start configuration
  StartUpdateNum    its trajectory number
  SavePrefix        <save dir>/chroma_<tag>, SaveInterval left at 1000000: hmc writes the
                    configuration and restart XML only when the run ends, so a run that
                    finishes can be continued

The written file is decoded and checked against the request (ladder, levels, solvers, seed,
trajectories, start); a mismatch exits 3 and the file must not be run.

Usage:
  chroma_multistart_inputs.py --out F --tag T --ladder m0,m1,... --layout L/S/T/G
      --routing grid|mgall --ntraj N --seed S --start-cfg CFG --start-traj N --save-dir D
  routing grid: multigrid below -0.226, CG at and above; mgall: the template's multigrid at
  every mass (the production setup). Seed S = the QDP++ seed words S S+1000 S+2000 S+3000.
"""
import argparse
import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "autotune2", "perlmutter"))
import at2_chroma_inputs as aci  # noqa: E402
mi = aci.mi


def die(msg, code=2):
    sys.stderr.write("chroma_multistart_inputs: %s\n" % msg)
    sys.exit(code)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--routing", choices=["grid", "mgall"], required=True)
    ap.add_argument("--ntraj", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--start-cfg", required=True)
    ap.add_argument("--start-traj", type=int, required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--reuse", action="store_true",
                    help="if --out exists, check it against the request instead of refusing")
    a = ap.parse_args()

    try:
        ladder = [float(x) for x in a.ladder.split(",")]
    except ValueError:
        die("ladder must be comma-separated masses: %s" % a.ladder)
    if not 2 <= len(ladder) <= aci.MAX_MASSES or any(b <= x for x, b in zip(ladder, ladder[1:])):
        die("ladder must have 2 to %d increasing masses: %s" % (aci.MAX_MASSES, a.ladder))
    if not os.path.isfile(a.start_cfg):
        die("start configuration not found: %s" % a.start_cfg)
    mds, spec, steps = aci.layout_spec(a.layout)
    seed_words = [a.seed + 1000 * k for k in range(4)]
    if os.path.exists(a.out):
        if not a.reuse:
            die("%s exists: never overwrite an input" % a.out)
        print("reusing %s (not rewritten)" % a.out)
        verify(a, ladder, steps, seed_words)
        return

    tree = ET.parse(mi.TEMPLATE)
    root = tree.getroot()
    rung_ids = aci.set_ladder_any(root, ladder)
    name = "ms_" + a.layout.replace("/", "_")
    mi.LEVEL_SPECS[name] = spec
    mi.set_levels(root, name, mds, rung_ids)
    mi.set_seed(root, seed_words)
    mi.set_mccontrol(root, a.tag, a.ntraj)
    mc = root.find(".//MCControl")
    mc.find("Cfg/cfg_file").text = a.start_cfg
    mc.find("StartUpdateNum").text = str(a.start_traj)
    mc.find("SavePrefix").text = os.path.join(a.save_dir, "chroma_%s" % a.tag)
    mi.trim_measurements(root, keep_mg_erase=True)
    if a.routing == "grid" and any(m >= aci.MG_BELOW for m in ladder):
        mi.set_cg_heavy(root, ladder, crossover=aci.MG_BELOW)
    tree.write(a.out, encoding="UTF-8", xml_declaration=True)
    print("wrote %s" % a.out)
    verify(a, ladder, steps, seed_words)


def verify(a, ladder, steps, seed_words):
    """Decode the input at a.out and check it against the request; exit 3 on any mismatch."""
    d = aci.decode(a.out)
    aci.print_decode(d, a.out)
    aci.check(d, ladder, steps, a.routing, seed_words, a.ntraj, None)
    bad = []
    if d["cfg"] != a.start_cfg:
        bad.append("start configuration %s" % d["cfg"])
    if d["start"] != str(a.start_traj):
        bad.append("start trajectory %s" % d["start"])
    if d["save_prefix"] != os.path.join(a.save_dir, "chroma_%s" % a.tag):
        bad.append("save prefix %s" % d["save_prefix"])
    if bad:
        die("the written input does not match the request: " + "; ".join(bad), 3)
    print("  start  : %s, trajectory %d, end-of-run save under %s" % (a.start_cfg, a.start_traj, a.save_dir))


if __name__ == "__main__":
    main()
