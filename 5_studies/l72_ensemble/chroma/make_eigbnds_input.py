#!/usr/bin/env python3
"""Chroma measurement input: lowest and highest eigenvalue of the strange quark's
even-odd preconditioned M^dag M on one saved configuration.

The rational approximation of the strange-quark monomial holds on [lowerMin, upperMax]
(0.0007 to 32 in the production recipe); the lowest eigenvalue falls with the volume. The
EIGBNDSMDAGM block (Ritz parameters, clover action at -0.2050, one stout step) is copied
unchanged from the production recipe (../../chroma_inputs/_baseline_template.xml), where it
ran every 5 trajectories, so values compare with it directly. Also measured: the thin
plaquette, which identifies the configuration that was read.

  uv run python 5_studies/l72_ensemble/chroma/make_eigbnds_input.py \
      --cfg CFG.lime --nrow 72 72 72 144 --out RUN/eigbnds.ini.xml

Run with Chroma's measurement driver (chroma -i ... -o ... -geom ...). The results are in the
output XML under EigBndsMdagM: LowestEv and HighestEv, each an EigSpecRitzCG block whose
<lambda> is the eigenvalue (HighestEv runs on -M^dag M, so its lambda is negative).
"""

import argparse
import copy
import os
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.realpath(__file__))
TEMPLATE = os.path.normpath(os.path.join(HERE, "..", "..", "chroma_inputs", "_baseline_template.xml"))


def template_block(name):
    root = ET.parse(TEMPLATE).getroot()
    hits = [e for e in root.find(".//InlineMeasurements")
            if (e.findtext("Name") or "").strip() == name]
    if len(hits) != 1:
        sys.exit("ERROR: %d %s blocks in %s, expected 1" % (len(hits), name, TEMPLATE))
    return copy.deepcopy(hits[0])


def sub(parent, tag, text=None):
    node = ET.SubElement(parent, tag)
    if text is not None:
        node.text = str(text)
    return node


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cfg", required=True, help="configuration (SciDAC/ILDG LIME)")
    ap.add_argument("--nrow", type=int, nargs=4, required=True, metavar="L")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not os.path.exists(args.cfg):
        sys.exit("ERROR: %s does not exist" % args.cfg)

    eig = template_block("EIGBNDSMDAGM")
    eig.find("Frequency").text = "1"
    xml_file = eig.find("xml_file")
    if xml_file is not None:
        eig.remove(xml_file)  # results go into the main output XML

    chroma = ET.Element("chroma")
    param = sub(chroma, "Param")
    inline = sub(param, "InlineMeasurements")
    plaq = sub(inline, "elem")
    sub(plaq, "Name", "PLAQUETTE")
    sub(plaq, "Frequency", 1)
    p = sub(plaq, "Param")
    sub(p, "version", 2)
    gs = sub(p, "GaugeState")
    sub(gs, "Name", "SIMPLE_GAUGE_STATE")
    sub(sub(gs, "GaugeBC"), "Name", "PERIODIC_GAUGEBC")
    sub(sub(plaq, "NamedObject"), "gauge_id", "default_gauge_field")
    inline.append(eig)
    sub(param, "nrow", " ".join(str(n) for n in args.nrow))
    cfg = sub(chroma, "Cfg")
    sub(cfg, "cfg_type", "SZINQIO")
    sub(cfg, "cfg_file", os.path.abspath(args.cfg))
    sub(cfg, "parallel_io", "true")

    ET.ElementTree(chroma).write(args.out, encoding="UTF-8", xml_declaration=True)
    fa = eig.find("FermionAction")
    print("wrote %s: nrow %s, %s mass %s, csw %s, %s rho %s x %s, Ritz Neig %s RsdR %s RsdRHi %s"
          % (args.out, " ".join(map(str, args.nrow)), fa.findtext("FermAct"), fa.findtext("Mass"),
             fa.findtext("clovCoeff"), fa.findtext("FermState/Name"), fa.findtext("FermState/rho"),
             fa.findtext("FermState/n_smear"), eig.findtext("Ritz/Neig"), eig.findtext("Ritz/RsdR"),
             eig.findtext("Ritz/RsdRHi")))


if __name__ == "__main__":
    main()
