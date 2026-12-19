#!/bin/bash
# Build pad_config.cc (periodic padding of a gauge configuration) against a Grid build:
# Grid's headers from its source tree (GRID_SRC), Config.h, libGrid.a and grid-config from its
# build tree (GRID_BUILD), both only read. Binary in PAD_BUILD, then copied to INSTALL_BIN
# (what jobs run). One translation unit, serial compile: fine on a login node.
#
#   bash grid-lqcd-workflow/5_studies/l72_ensemble/pad/perlmutter/build_pad.sh
#
# Env overrides: GRID_SRC, GRID_BUILD, PAD_BUILD, INSTALL_BIN. The headers in GRID_SRC must
# match the library in GRID_BUILD; after a rebuild, rerun pad_gate16.sh before trusting the
# binary.

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
PAD=$(cd "$HERE/.." && pwd)
REPO=$(cd "$PAD/../../.." && pwd)
WS=$(cd "$REPO/.." && pwd)
GRID_SRC=${GRID_SRC:-$WS/Grid-optim-clover}
GRID_BUILD=${GRID_BUILD:-$WS/builds/grid/build-gpu}
PAD_BUILD=${PAD_BUILD:-$WS/builds/pad}
INSTALL_BIN=${INSTALL_BIN:-$WS/installs/grid-aux-fields-gpu/bin}
source "$REPO/machines/perlmutter.sh"
set -e

GRID_CONFIG=$GRID_BUILD/grid-config
[ -d "$GRID_SRC/Grid" ] || { echo "ERROR: $GRID_SRC/Grid missing: set GRID_SRC to Grid's source tree." >&2; exit 1; }
[ -x "$GRID_CONFIG" ] || { echo "ERROR: $GRID_CONFIG missing: configure Grid first." >&2; exit 1; }
[ -f "$GRID_BUILD/Grid/libGrid.a" ] || { echo "ERROR: $GRID_BUILD/Grid/libGrid.a missing: build the library first." >&2; exit 1; }

SRC=$PAD/pad_config.cc
BIN=$PAD_BUILD/pad_config
mkdir -p "$PAD_BUILD"

CXX=$("$GRID_CONFIG" --cxx)
CXXFLAGS="-I$GRID_SRC -I$GRID_BUILD/Grid $("$GRID_CONFIG" --cxxflags)"
LDFLAGS="$("$GRID_CONFIG" --ldflags) -L$GRID_BUILD/Grid"
# No HDF5: libquadmath's printf hooks clash with it, and the tool uses no HDF5 symbol.
LIBS=$(printf '%s\n' $("$GRID_CONFIG" --libs) | grep -v -x -e '-lhdf5_cpp' -e '-lhdf5' | tr '\n' ' ')

GRID_SHA=$(git -C "$GRID_SRC" rev-parse --short HEAD)
GRID_DIRTY=$(git -C "$GRID_SRC" status --porcelain --untracked-files=no | wc -l)
PAD_SHA=$(git -C "$REPO" rev-parse --short HEAD)
PAD_DIRTY=$(git -C "$REPO" status --porcelain -- "$PAD" | wc -l)
echo "Compiler: $CXX"
echo "Grid:     $GRID_SRC (HEAD $GRID_SHA, $GRID_DIRTY modified tracked files), build $GRID_BUILD"
echo "Source:   $SRC ($REPO HEAD $PAD_SHA, $PAD_DIRTY changed files under pad/)"
echo "Binary:   $BIN"

$CXX $CXXFLAGS -o "$BIN" "$SRC" $LDFLAGS $LIBS
printf 'built %s from %s (%s HEAD %s, %s changed files under pad/) against Grid %s HEAD %s (%s modified tracked files), build %s, by %s on %s\n' \
  "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$SRC" "$REPO" "$PAD_SHA" "$PAD_DIRTY" "$GRID_SRC" "$GRID_SHA" \
  "$GRID_DIRTY" "$GRID_BUILD" "$USER" "$(hostname)" > "$BIN.provenance"

LDD_OUT=$(ldd "$BIN" 2>&1) || { echo "ERROR: ldd failed:" >&2; echo "$LDD_OUT" >&2; exit 1; }
NOTFOUND=$(echo "$LDD_OUT" | grep -c 'not found' || true)
if [ "$NOTFOUND" -ne 0 ]; then
  echo "ERROR: $NOTFOUND unresolved shared libraries:" >&2
  echo "$LDD_OUT" | grep 'not found' >&2
  exit 1
fi
echo "OK: ldd reports 0 'not found'."

mkdir -p "$INSTALL_BIN"
cp -p "$BIN" "$BIN.provenance" "$INSTALL_BIN/"
echo "Installed: $INSTALL_BIN/pad_config"
