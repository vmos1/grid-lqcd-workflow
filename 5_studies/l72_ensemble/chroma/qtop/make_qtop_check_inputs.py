#!/usr/bin/env python3
"""Inputs for checking QTOP_NAIVE_SPLIT against QTOP_NAIVE with Chroma's measurement driver.

  small_orig.ini.xml   16^3x32 random field (fixed seed): plaquette, Wilson flow to t = 2,
                       QTOP_NAIVE on the unflowed and on the flowed field
  small_split.ini.xml  the same with QTOP_NAIVE_SPLIT
  big_split.ini.xml    a saved field (--cfg, --nrow): plaquette, QTOP_NAIVE_SPLIT unflowed,
                       Wilson flow to t = 10 (200 steps), QTOP_NAIVE_SPLIT on the flowed field

The random field is drawn from QDP's site-seeded generator, so it is the same on any rank
layout: the plaquette checks that. QTOP_NAIVE on one rank is the reference; QTOP_NAIVE_SPLIT
must agree with it on every layout to rounding (the global sum's order changes with the layout).

  uv run python 5_studies/l72_ensemble/chroma/qtop/make_qtop_check_inputs.py \
      --out-dir RUN --cfg CFG.lime --nrow 72 72 72 144
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET


def sub(parent, tag, text=None):
    node = ET.SubElement(parent, tag)
    if text is not None:
        node.text = str(text)
    return node


def plaquette(inline):
    e = sub(inline, "elem")
    sub(e, "Name", "PLAQUETTE")
    sub(e, "Frequency", 1)
    p = sub(e, "Param")
    sub(p, "version", 2)
    gs = sub(p, "GaugeState")
    sub(gs, "Name", "SIMPLE_GAUGE_STATE")
    sub(sub(gs, "GaugeBC"), "Name", "PERIODIC_GAUGEBC")
    sub(sub(e, "NamedObject"), "gauge_id", "default_gauge_field")


def flow(inline, nstep, wtime):
    e = sub(inline, "elem")
    sub(e, "Name", "WILSON_FLOW")
    sub(e, "Frequency", 1)
    p = sub(e, "Param")
    sub(p, "version", 1)
    sub(p, "nstep", nstep)
    sub(p, "wtime", wtime)
    sub(p, "t_dir", 3)
    n = sub(e, "NamedObject")
    sub(n, "gauge_in", "default_gauge_field")
    sub(n, "gauge_out", "wflow")


def qtop(inline, name, gauge_id):
    e = sub(inline, "elem")
    sub(e, "Name", name)
    sub(e, "Frequency", 1)
    p = sub(e, "Param")
    sub(p, "version", 1)
    sub(p, "k5", 0.05)
    sub(sub(e, "NamedObject"), "gauge_id", gauge_id)


def write(path, nrow, cfg_type, cfg_file, build):
    chroma = ET.Element("chroma")
    param = sub(chroma, "Param")
    build(sub(param, "InlineMeasurements"))
    sub(param, "nrow", " ".join(map(str, nrow)))
    seed = sub(sub(chroma, "RNG"), "Seed")
    for w in (11, 13, 17, 0):
        sub(seed, "elem", w)
    cfg = sub(chroma, "Cfg")
    sub(cfg, "cfg_type", cfg_type)
    sub(cfg, "cfg_file", cfg_file)
    sub(cfg, "parallel_io", "true")
    ET.ElementTree(chroma).write(path, encoding="UTF-8", xml_declaration=True)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cfg", required=True, help="saved field for big_split (SciDAC/ILDG LIME)")
    ap.add_argument("--nrow", type=int, nargs=4, required=True, metavar="L")
    args = ap.parse_args()
    if not os.path.exists(args.cfg):
        sys.exit("ERROR: %s does not exist" % args.cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    small = [16, 16, 16, 32]

    for tag, name in (("orig", "QTOP_NAIVE"), ("split", "QTOP_NAIVE_SPLIT")):
        def build(inline, name=name):
            plaquette(inline)
            qtop(inline, name, "default_gauge_field")
            flow(inline, 40, 2.0)
            qtop(inline, name, "wflow")
        write(os.path.join(args.out_dir, "small_%s.ini.xml" % tag), small, "DISORDERED", "random", build)

    def build_big(inline):
        plaquette(inline)
        qtop(inline, "QTOP_NAIVE_SPLIT", "default_gauge_field")
        flow(inline, 200, 10.0)
        qtop(inline, "QTOP_NAIVE_SPLIT", "wflow")
    write(os.path.join(args.out_dir, "big_split.ini.xml"), args.nrow, "SZINQIO",
          os.path.abspath(args.cfg), build_big)


if __name__ == "__main__":
    main()
