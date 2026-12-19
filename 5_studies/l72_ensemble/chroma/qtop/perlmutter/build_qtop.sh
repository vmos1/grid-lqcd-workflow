#!/bin/bash
# =============================================================================
# build_qtop.sh -- Chroma's hmc and chroma drivers with the QTOP_NAIVE_SPLIT measurement
# linked in, against the installed Chroma library. Nothing in the Chroma install is changed.
#
#   bash 5_studies/l72_ensemble/chroma/qtop/perlmutter/build_qtop.sh
#
# Compiles four files with the flags Chroma's own build used for hmc (read from its CMake
# build tree): the unmodified drivers mainprogs/main/{hmc,chroma}.cc from the Chroma source
# tree, plus inline_qnaive_split.cc and qnaive_split.cc from this directory. Links each driver
# with hmc's link line, the library paths pointed at the install. The measurement registers
# itself at load time, so the drivers need no edit.
#
# Env overrides: QTOP_BUILD (objects, default $WS/builds/chroma_qtop), QTOP_INSTALL_BIN
# (default $CHROMA_INSTALL/chroma-qtop-split/bin). Writes PROVENANCE next to the binaries.
# =============================================================================
set -euo pipefail
WS=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$WS/chroma/env_chroma_pm.sh" > /dev/null

TAG=chroma-quda-qdp-jit-double-nd4-cmake
CBUILD=$CHROMA_BUILD/$TAG
CINST=$CHROMA_INSTALL/$TAG
CMAIN=$CHROMA_SRC/chroma/mainprogs/main
FLAGS=$CBUILD/mainprogs/main/CMakeFiles/hmc.dir/flags.make
LINK=$CBUILD/mainprogs/main/CMakeFiles/hmc.dir/link.txt
OUT=${QTOP_BUILD:-$WS/builds/chroma_qtop}
BIN=${QTOP_INSTALL_BIN:-$CHROMA_INSTALL/chroma-qtop-split/bin}

for f in "$FLAGS" "$LINK" "$CMAIN/hmc.cc" "$CMAIN/chroma.cc" "$CINST/lib/libchromalib.a" \
         "$CINST/lib/libqdp_lapack.a" "$HERE/qnaive_split.cc" "$HERE/inline_qnaive_split.cc"; do
  [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done
grep -q "CMakeFiles/hmc.dir/hmc.cc.o -o hmc " "$LINK" || { echo "ERROR: unexpected link line in $LINK" >&2; exit 1; }
mkdir -p "$OUT" "$BIN"

flag() { sed -n "s/^$1 = //p" "$FLAGS"; }
read -ra CXXARGS <<< "$(flag CXX_DEFINES) $(flag CXX_INCLUDES) $(flag CXX_FLAGS)"
echo "CXX=$(command -v CC)"

compile() {  # source object
  echo "compile $(basename "$1")"
  local t0=$SECONDS
  CC "${CXXARGS[@]}" -c "$1" -o "$2"
  echo "  $(( SECONDS - t0 )) s"
}
compile "$HERE/qnaive_split.cc" "$OUT/qnaive_split.o"
compile "$HERE/inline_qnaive_split.cc" "$OUT/inline_qnaive_split.o"
compile "$CMAIN/hmc.cc" "$OUT/hmc.o"
compile "$CMAIN/chroma.cc" "$OUT/chroma.o"

# hmc's link line: compiler -> CC, its object -> ours, build-tree libraries -> installed ones
LINKLINE=$(sed -e 's#^[^ ]*/CC #CC #' \
               -e "s#CMakeFiles/hmc.dir/hmc.cc.o -o hmc #@OBJS@ -o @EXE@ #" \
               -e "s#\.\./\.\./lib/libchromalib\.a#$CINST/lib/libchromalib.a#" \
               -e "s#\.\./\.\./other_libs/qdp-lapack/lib/libqdp_lapack\.a#$CINST/lib/libqdp_lapack.a#" "$LINK")
for drv in hmc chroma; do
  echo "link $drv"
  read -ra L <<< "${LINKLINE/@OBJS@/$OUT/$drv.o $OUT/inline_qnaive_split.o $OUT/qnaive_split.o}"
  L=("${L[@]/@EXE@/$OUT/$drv}")
  "${L[@]}"
  if ldd "$OUT/$drv" | grep -q pscratch; then
    echo "ERROR: $drv links a library on scratch" >&2
    exit 1
  fi
  install -m 755 "$OUT/$drv" "$BIN/$drv"
done

{
  echo "built $(date '+%F %T %Z') on $(hostname)"
  echo "chroma install $CINST"
  echo "libchromalib.a sha256 $(sha256sum "$CINST/lib/libchromalib.a" | cut -c1-16)"
  echo "workflow $(git -C "$HERE" rev-parse --short HEAD)$([ -z "$(git -C "$HERE" status --porcelain -- .)" ] || echo '+uncommitted')"
  for f in "$HERE/qnaive_split.cc" "$HERE/inline_qnaive_split.cc" "$CMAIN/hmc.cc" "$CMAIN/chroma.cc"; do
    echo "$(sha256sum "$f" | cut -c1-16) $f"
  done
  for drv in hmc chroma; do echo "$(sha256sum "$BIN/$drv" | cut -c1-16) $BIN/$drv"; done
} | tee "$BIN/PROVENANCE"
