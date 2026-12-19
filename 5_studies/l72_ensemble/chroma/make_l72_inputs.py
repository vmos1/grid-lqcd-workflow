#!/usr/bin/env python3
"""Chroma HMC inputs for a 72^3x144 ensemble: beta 6.3 tree-level Luescher-Weisz gauge action,
2+1 flavours of stout-smeared clover, light mass -0.2420, strange -0.2050.

Built from the 48^3x96 production recipe (../../chroma_inputs/_baseline_template.xml, the
<Params> block stored in a production configuration's header), reusing make_inputs.py's
template surgery. Two kinds of input:

  dynamical  the production action and integrator with the lattice set to 72^3x144 and the
             light mass moved from -0.2416 to -0.2420 everywhere it occurs: the light log-det,
             the lightest Hasenbusch rung (force and heatbath copies) and their solvers. The
             rest of the ladder (-0.2400, -0.2320, -0.2180, tail -0.1870), the strange
             rational monomial and the multigrid parameters stay as in production. The
             multigrid blocking (3 3 3 4, then 2 2 2 2) needs local extents divisible by
             6, 6, 6, 8: check the -geom before running. Starts from a saved field or from
             Chroma's weak field (--weak-field, with --warmup trajectories skipping the
             Metropolis test while the field roughens).
  gauge      the gauge monomial alone, same action (beta, u0), one force-gradient level:
             from random links, a weak field or a saved field.

Solver routing (dynamical): multigrid at masses below the crossover, plain QUDA CG at and
above it (default -0.226: CG at -0.2180 and -0.1870). --mg-all keeps the recipe's
multigrid at every mass.

Measurements: the thin plaquette every trajectory; every --flow-every trajectories the
Wilson flow to flow time 10 (200 steps; the action densities give t0 and w0) and the
topological charge of the flowed field (QTOP_NAIVE_SPLIT, improved definition k5 = 1/20).
QTOP_NAIVE_SPLIT is QTOP_NAIVE with its nested shifts done one at a time, which QDP-JIT needs:
it lives in the hmc built by qtop/perlmutter/build_qtop.sh, not in the installed Chroma.

Each input is re-read after writing and summarised; the summary is the check.

  uv run python 5_studies/l72_ensemble/chroma/make_l72_inputs.py dynamical \
      --cfg PADDED.lime --start-update 0 --warmup 15 --ntraj 5 \
      --save-prefix DIR/l72_P --seed 1 2 3 4 --out RUN/hmc_l72_P.ini.xml
  uv run python 5_studies/l72_ensemble/chroma/make_l72_inputs.py dynamical \
      --weak-field --start-update 0 --warmup 3 --ntraj 20 \
      --save-prefix DIR/l72_weak --seed 9 10 11 12 --out RUN/hmc_l72_weak.ini.xml
  uv run python 5_studies/l72_ensemble/chroma/make_l72_inputs.py gauge \
      --random --warmup 50 --ntraj 100 --save-prefix DIR/l72_F0 --seed 5 6 7 8 \
      --out RUN/hmc_l72_F0.ini.xml

Not set here: the QUDA tune cache. Point QUDA_RESOURCE_PATH at a directory used only for
this lattice and layout; tunings from another volume do not carry over.
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "chroma_inputs")))
import make_inputs as mi  # noqa: E402  (template surgery shared with the 48^3 inputs)

NROW = "72 72 72 144"
TEMPLATE_NROW = "48 48 48 96"
TEMPLATE_LIGHT = -0.2416
LIGHT = -0.2420
STRANGE = -0.2050
# Hasenbusch ladder, lightest first; the last mass is the tail determinant.
LADDER = [LIGHT, -0.2400, -0.2320, -0.2180, -0.1870]
CROSSOVER = -0.226
LOGDET_MONOMIAL = "N_FLAVOR_LOGDET_EVEN_EVEN_FERM_MONOMIAL"
GAUGE_ID = "HMC::lw_tree_gauge"
FLOW_OBJECT = "wflow"
FLOW_NSTEP = 200
FLOW_TIME = 10
QTOP_K5 = 0.05
QTOP_NAME = "QTOP_NAIVE_SPLIT"


def set_nrow(root):
    node = root.find(".//nrow")
    if node is None or node.text.split() != TEMPLATE_NROW.split():
        sys.exit("ERROR: template <nrow> is %r, expected %r"
                 % (None if node is None else node.text, TEMPLATE_NROW))
    node.text = NROW


def set_light_logdet(root):
    """Move the light even-even log-det monomial (one <Mass>) to the new light mass."""
    hits = []
    for _, elem in mi._monomials(root, LOGDET_MONOMIAL):
        hits += [m for m in elem.iter("Mass") if abs(float(m.text) - TEMPLATE_LIGHT) < 1e-9]
    if len(hits) != 1:
        sys.exit("ERROR: %d light log-det masses at %.4f, expected 1" % (len(hits), TEMPLATE_LIGHT))
    hits[0].text = "%.4f" % LIGHT


def set_cfg(root, cfg_type, cfg_file):
    cfg = root.find(".//MCControl/Cfg")
    if cfg is None:
        sys.exit("ERROR: no <MCControl><Cfg> block in the template")
    cfg.find("cfg_type").text = cfg_type
    cfg.find("cfg_file").text = cfg_file
    cfg.find("parallel_io").text = "true"
    cfg.find("reunit").text = "false"


def set_control(root, args):
    def put(name, value):
        node = root.find(".//MCControl/%s" % name)
        if node is None:
            sys.exit("ERROR: no <MCControl><%s> in the template" % name)
        node.text = str(value)

    put("StartUpdateNum", args.start_update)
    put("NWarmUpUpdates", args.warmup)
    put("NProductionUpdates", args.production)
    put("NUpdatesThisRun", args.ntraj)
    put("SaveInterval", args.save_interval)
    put("SavePrefix", args.save_prefix)
    put("SaveVolfmt", "SINGLEFILE")
    put("ParallelIO", "true")
    put("ReproCheckP", "false")
    put("ReverseCheckP", "false")
    put("MonitorForces", "true")


def _elem(parent, tag, text=None):
    node = ET.SubElement(parent, tag)
    if text is not None:
        node.text = str(text)
    return node


def add_flow(root, every, qtop=True):
    """Wilson flow, the topological charge of the flowed field (unless qtop is False), then
    free the flowed field. All run on the same trajectories (update number % Frequency == 0)."""
    inline = root.find(".//InlineMeasurements")
    measurements = []

    flow = ET.Element("elem")
    _elem(flow, "Name", "WILSON_FLOW")
    _elem(flow, "Frequency", every)
    p = _elem(flow, "Param")
    _elem(p, "version", 1)
    _elem(p, "nstep", FLOW_NSTEP)
    _elem(p, "wtime", FLOW_TIME)
    _elem(p, "t_dir", 3)
    n = _elem(flow, "NamedObject")
    _elem(n, "gauge_in", "default_gauge_field")
    _elem(n, "gauge_out", FLOW_OBJECT)
    measurements.append(flow)

    if qtop:
        q = ET.Element("elem")
        _elem(q, "Name", QTOP_NAME)
        _elem(q, "Frequency", every)
        p = _elem(q, "Param")
        _elem(p, "version", 1)
        _elem(p, "k5", QTOP_K5)
        n = _elem(q, "NamedObject")
        _elem(n, "gauge_id", FLOW_OBJECT)
        measurements.append(q)

    erase = ET.Element("elem")
    _elem(erase, "Name", "ERASE_NAMED_OBJECT")
    _elem(erase, "Frequency", every)
    n = _elem(erase, "NamedObject")
    _elem(n, "object_id", FLOW_OBJECT)
    measurements.append(erase)

    # after the plaquette, before anything else the template keeps
    pos = 1 if len(inline) else 0
    for i, m in enumerate(measurements):
        inline.insert(pos + i, m)


def results_in_main_output(root):
    """Drop <xml_file> from every measurement: the recipe writes some into subdirectories
    (./plaquette/...) that Chroma does not create; without it they go to the output XML."""
    for elem in root.find(".//InlineMeasurements"):
        node = elem.find("xml_file")
        if node is not None:
            elem.remove(node)


def drop_measurement(root, name):
    inline = root.find(".//InlineMeasurements")
    for elem in list(inline):
        if (elem.findtext("Name") or "").strip() == name:
            inline.remove(elem)


def gauge_only(root, nsteps):
    """Keep the gauge monomial alone: monomial list, Hamiltonian, one integrator level."""
    mons = root.find(".//Monomials")
    kept = []
    for elem in list(mons):
        if (elem.findtext(".//monomial_id") or "").strip() == GAUGE_ID:
            kept.append(elem)
        else:
            mons.remove(elem)
    if len(kept) != 1 or kept[0].findtext("Name").strip() != "GAUGE_MONOMIAL":
        sys.exit("ERROR: expected exactly one GAUGE_MONOMIAL %s in the template" % GAUGE_ID)

    ham = root.find(".//Hamiltonian/monomial_ids")
    for elem in list(ham):
        ham.remove(elem)
    _elem(ham, "elem", GAUGE_ID)

    md = root.find(".//MDIntegrator")
    for tag in ("copyList", "Integrator"):
        node = md.find(tag)
        if node is not None:
            md.remove(node)
    integ = _elem(md, "Integrator")
    _elem(integ, "Name", mi.INTEGRATOR_NAME)
    _elem(integ, "n_steps", nsteps)
    ids = _elem(integ, "monomial_ids")
    _elem(ids, "elem", GAUGE_ID)


# ---------------------------------------------------------------------------
# Summary: re-read the written file and print what Chroma will run.


def _levels(integ, depth=0, parent_steps=None):
    out = []
    n = int(integ.findtext("n_steps"))
    steps = n if parent_steps is None else 2 * n * parent_steps
    ids = [e.text.strip() for e in integ.find("monomial_ids")]
    out.append((depth, integ.findtext("Name").strip(), n, steps, ids))
    sub = integ.find("SubIntegrator")
    if sub is not None:
        out += _levels(sub, depth + 1, steps)
    return out


def summarise(path, kind):
    root = ET.parse(path).getroot()
    nrow = root.findtext(".//nrow").split()
    if nrow != NROW.split():
        sys.exit("ERROR: %s: nrow %s" % (path, nrow))

    masses = [float(m.text) for m in root.iter("Mass")]
    if any(abs(m - TEMPLATE_LIGHT) < 1e-9 for m in masses):
        sys.exit("ERROR: %s still holds the mass %.4f" % (path, TEMPLATE_LIGHT))
    if kind == "dynamical":
        n_light = sum(1 for m in masses if abs(m - LIGHT) < 1e-9)
        if n_light != 5:
            sys.exit("ERROR: %s holds %d masses at %.4f, expected 5 (log-det, rung x4)"
                     % (path, n_light, LIGHT))
    elif masses:
        sys.exit("ERROR: %s: gauge-only input holds fermion masses %s" % (path, sorted(set(masses))))

    mc = root.find(".//MCControl")
    print("  %s" % path)
    print("    lattice   : %s" % " ".join(nrow))
    print("    start     : %s %s, update %s, warm-up through update %s, %s this run, save every %s to %s*"
          % (mc.findtext("Cfg/cfg_type"), mc.findtext("Cfg/cfg_file"),
             mc.findtext("StartUpdateNum"), mc.findtext("NWarmUpUpdates"),
             mc.findtext("NUpdatesThisRun"), mc.findtext("SaveInterval"),
             mc.findtext("SavePrefix")))
    print("    seed      : %s" % " ".join(e.text for e in mc.find("RNG/Seed")))
    print("    Hamiltonian: %s" % ", ".join(e.text.strip() for e in root.find(".//Hamiltonian/monomial_ids")))
    if kind == "dynamical":
        print("    masses    : %s" % ", ".join("%.4f" % m for m in sorted(set(masses))))
    print("    trajectory: tau %s" % root.findtext(".//MDIntegrator/tau0"))
    for depth, name, n, steps, ids in _levels(root.find(".//MDIntegrator/Integrator")):
        print("    %sL%d %s n_steps %d -> %d steps: %s" % ("  " * depth, depth, name, n, steps, ", ".join(ids)))
    if kind == "dynamical":
        mg = sorted({float(ip.findtext("CloverParams/Mass")) for ip in root.iter("InvertParam")
                     if (ip.findtext("invType") or "").strip() == "QUDA_MULTIGRID_CLOVER_INVERTER"})
        cg = sorted({float(ip.findtext("CloverParams/Mass")) for ip in root.iter("InvertParam")
                     if (ip.findtext("invType") or "").strip() == "QUDA_CLOVER_INVERTER"})
        print("    multigrid : %s" % ", ".join("%.4f" % m for m in mg))
        print("    CG        : %s" % (", ".join("%.4f" % m for m in cg) or "-"))
    meas = ["%s/%s" % (e.findtext("Name").strip(), e.findtext("Frequency").strip())
            for e in root.find(".//InlineMeasurements")]
    print("    measure   : %s" % ", ".join(meas))


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)

    def common(p):
        start = p.add_mutually_exclusive_group(required=True)
        start.add_argument("--cfg", help="start field (SciDAC/ILDG LIME, read as SZINQIO)")
        start.add_argument("--weak-field", action="store_true",
                           help="start from Chroma's weak field (WEAK_FIELD: each link a product "
                                "of three SU(2)-subgroup matrices with random angles up to "
                                "0.02*2pi, fixed in the code; plaquette near 1)")
        if p.prog.endswith("gauge"):
            start.add_argument("--random", action="store_true", help="start from random links")
        p.add_argument("--start-update", type=int, default=0,
                       help="trajectory number of the start field (Chroma numbers the next one +1)")
        p.add_argument("--warmup", type=int, default=0,
                       help="trajectories numbered up to this one skip the Metropolis test "
                            "(absolute number, so it carries over restarts)")
        p.add_argument("--ntraj", type=int, required=True, help="trajectories in this run")
        p.add_argument("--production", type=int, default=100000, help="NProductionUpdates")
        p.add_argument("--save-interval", type=int, default=1)
        p.add_argument("--save-prefix", required=True,
                       help="saved fields are <prefix>_cfg_<n>.lime; its directory must exist")
        p.add_argument("--seed", type=int, nargs=4, metavar="W", required=True,
                       help="QDP++ RNG seed, 4 words; different for every stream and restart")
        p.add_argument("--flow-every", type=int, default=5,
                       help="Wilson flow and topological charge every N trajectories (0: off)")
        p.add_argument("--no-qtop", action="store_true",
                       help="flow without the topological charge (%s)" % QTOP_NAME)
        p.add_argument("--out", required=True, help="input file to write")

    dyn = sub.add_parser("dynamical", help="2+1 flavours, production action and ladder")
    common(dyn)
    dyn.add_argument("--outer-steps", type=int, default=12,
                     help="outer force-gradient n_steps (light rungs, log-dets, strange); the "
                          "inner level (tail, gauge) runs 4x as many. 12 as at 48^3, 15 as at 64^3")
    dyn.add_argument("--mg-all", action="store_true",
                     help="multigrid at every mass (the recipe's routing) instead of CG at and "
                          "above the crossover")
    dyn.add_argument("--crossover", type=float, default=CROSSOVER,
                     help="masses at or above this go to CG (default %(default)s)")

    gau = sub.add_parser("gauge", help="gauge field only, same gauge action")
    common(gau)
    gau.add_argument("--nsteps", type=int, default=16,
                     help="force-gradient steps per trajectory (tune on the first run's dH)")
    args = ap.parse_args()

    if not os.path.isdir(os.path.dirname(os.path.abspath(args.save_prefix))):
        sys.exit("ERROR: directory of --save-prefix does not exist (Chroma will not create it)")
    if args.cfg and not os.path.exists(args.cfg):
        sys.exit("ERROR: --cfg %s does not exist" % args.cfg)

    tree = ET.parse(mi.TEMPLATE)
    root = tree.getroot()
    set_nrow(root)
    mi.set_seed(root, args.seed)

    if args.kind == "dynamical":
        mi.set_ladder(root, LADDER)
        set_light_logdet(root)
        inner = mi.set_outer_nsteps(root, args.outer_steps)
        print("  levels: outer n_steps %d, inner n_steps %s" % (args.outer_steps, inner))
        mi.trim_measurements(root, keep_mg_erase=True)
        if not args.mg_all:
            mi.set_cg_heavy(root, LADDER, crossover=args.crossover)
    else:
        gauge_only(root, args.nsteps)
        mi.trim_measurements(root, keep_mg_erase=False)
        drop_measurement(root, "ERASE_QUDA_MULTIGRID_SUBSPACE")

    if args.cfg:
        set_cfg(root, "SZINQIO", os.path.abspath(args.cfg))
    elif args.weak_field:
        set_cfg(root, "WEAK_FIELD", "weak_field")
    else:
        set_cfg(root, "DISORDERED", "random")
    set_control(root, args)
    results_in_main_output(root)
    if args.flow_every > 0:
        add_flow(root, args.flow_every, qtop=not args.no_qtop)

    tree.write(args.out, encoding="UTF-8", xml_declaration=True)
    if args.kind == "dynamical":
        mi.check_monomials(args.out, mi.EXPECTED_MONOMIALS)
    summarise(args.out, args.kind)


if __name__ == "__main__":
    main()
