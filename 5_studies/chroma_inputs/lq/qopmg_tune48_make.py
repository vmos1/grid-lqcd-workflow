#!/usr/bin/env python3
"""qopmg_tune48_make.py BASE_XML VARIANTS GEOM OUTDIR

Writes OUTDIR/<name>.ini.xml for each parameter set of VARIANTS: BASE_XML with the given fields of its
QOP-MG <InvertParam> replaced. VARIANTS has one set per line, "name<TAB>Tag=value|Tag=value"; '#' starts a
comment; a name alone is the base. Blocking takes each level's block separated by '/'.

Each set's blocking is checked against the lattice (<nrow>) and GEOM (QMP geometry, 4 integers): on every
multigrid level the global extent must divide by the block and the coarse extent by the ranks in that
direction, so every rank holds whole blocks. Prints one line per set: "<name> ok <file>" or
"<name> skip <reason>". Exit 1 if the base has no QOP-MG solver or no set is usable.
"""
import os
import sys
import xml.etree.ElementTree as ET


def check_blocking(nrow, geom, blocks):
    g = list(nrow)
    for d in range(4):
        if g[d] % geom[d]:
            return "lattice extent %d in dim %d does not split over %d ranks" % (g[d], d, geom[d])
    for lvl, b in enumerate(blocks, 1):
        for d in range(4):
            if g[d] % b[d]:
                return "level %d: extent %d in dim %d not divisible by block %d" % (lvl, g[d], d, b[d])
            g[d] //= b[d]
            if g[d] % geom[d]:
                return "level %d: coarse extent %d in dim %d does not split over %d ranks" % (lvl, g[d], d, geom[d])
    return None


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    base, vfile, geom_s, outdir = sys.argv[1:5]
    geom = [int(x) for x in geom_s.split()]
    if len(geom) != 4:
        sys.exit("GEOM must be 4 integers, got %r" % geom_s)
    nrow = [int(x) for x in ET.parse(base).getroot().findtext("Param/nrow").split()]
    usable = 0
    for raw in open(vfile):
        line = raw.split('#', 1)[0].rstrip('\n')
        if not line.strip():
            continue
        name, _, spec = line.partition('\t')
        name = name.strip()
        tree = ET.parse(base)
        ip = tree.getroot().find(".//InvertParam")
        if ip is None or (ip.findtext("invType") or "").strip() != "QOP_CLOVER_MULTIGRID_INVERTER":
            sys.exit("base %s: no QOP_CLOVER_MULTIGRID_INVERTER <InvertParam>" % base)
        reason = None
        for item in [s.strip() for s in spec.split('|') if s.strip()]:
            tag, eq, val = item.partition('=')
            el = ip.find(tag.strip())
            if not eq or el is None:
                reason = "bad item %r (unknown tag or no '=')" % item
                break
            if tag.strip() == "Blocking":
                for child in list(el):
                    el.remove(child)
                for blk in val.split('/'):
                    ET.SubElement(el, "elem").text = blk.strip()
            else:
                el.text = val.strip()
        if reason is None:
            levels = int(ip.findtext("Levels"))
            blocks = [[int(x) for x in e.text.split()] for e in ip.find("Blocking").findall("elem")]
            if len(blocks) != levels or any(len(b) != 4 for b in blocks):
                reason = "Levels=%d but %d blocks of 4" % (levels, len(blocks))
            else:
                reason = check_blocking(nrow, geom, blocks)
        if reason:
            print("%s skip %s" % (name, reason))
            continue
        out = os.path.join(outdir, name + ".ini.xml")
        tree.write(out)
        usable += 1
        print("%s ok %s" % (name, out))
    if usable == 0:
        sys.exit("no usable parameter set in %s" % vfile)


if __name__ == "__main__":
    main()
