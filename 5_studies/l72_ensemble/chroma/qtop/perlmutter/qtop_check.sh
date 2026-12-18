#!/bin/bash
#SBATCH --account=m4599_g
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm40g
#SBATCH --nodes=4
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH -J qtop_check
#SBATCH --output=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/runs/slurm_%x_%j.out
# =============================================================================
# qtop_check.sh -- QTOP_NAIVE_SPLIT against QTOP_NAIVE, with Chroma's measurement driver.
#
#   sbatch qtop_check.sh INPUT_DIR BIG_GEOM(a.b.c.d)
#
# INPUT_DIR from make_qtop_check_inputs.py. One srun step each, in this order:
#   orig_1     installed chroma, QTOP_NAIVE, 1 rank            the reference
#   split_1    QTOP_NAIVE_SPLIT, 1 rank                        must equal orig_1
#   split_4    QTOP_NAIVE_SPLIT, 4 ranks (1 1 2 2)             must equal orig_1 to rounding
#   split_16   QTOP_NAIVE_SPLIT, 16 ranks (1 2 2 4)            same
#   big        QTOP_NAIVE_SPLIT on the saved field, BIG_GEOM, flow to t = 10
#   orig_4     installed chroma, QTOP_NAIVE, 4 ranks           expected to fail
# Binaries: $CHROMA_BIN (installed) and $QTOP_BIN_DIR/chroma (default the split build).
# Output: runs/<YYYY_M_D>_qtop_check_<jobid>/, a summary at the end of the job log.
# =============================================================================
set -uo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR: submit with sbatch" >&2; exit 1; }
[ $# -eq 2 ] || { echo "usage: sbatch qtop_check.sh INPUT_DIR BIG_GEOM" >&2; exit 1; }
IN=$(cd "$1" && pwd) BIG_GEOM=${2//./ }

WS=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
source "$WS/chroma/env_chroma_pm.sh" > /dev/null
ORIG=$CHROMA_BIN
SPLIT=${QTOP_BIN_DIR:-$CHROMA_INSTALL/chroma-qtop-split/bin}/chroma
for b in "$ORIG" "$SPLIT"; do [ -x "$b" ] || { echo "ERROR: no binary $b" >&2; exit 1; }; done
RUN_DIR=$WS/runs/$(date +%Y_%-m_%-d)_qtop_check_$SLURM_JOB_ID
mkdir -p "$RUN_DIR"
cp -p "$IN"/*.ini.xml "$RUN_DIR/"
echo "qtop_check: job $SLURM_JOB_ID, ORIG=$ORIG SPLIT=$SPLIT"
cat "$(dirname "$SPLIT")/PROVENANCE" 2>/dev/null

step() {  # name nodes ranks geom binary input minutes
  local name=$1 nodes=$2 ranks=$3 geom=$4 bin=$5 input=$6 min=$7
  local tpn=$(( ranks < 4 ? ranks : 4 ))
  echo "== $name: $ranks rank(s) on $nodes node(s), geom $geom, $(basename "$input")  $(date +%T)"
  timeout -k 30s "${min}m" srun -N "$nodes" -n "$ranks" --ntasks-per-node="$tpn" --gpus-per-node=4 \
    --cpus-per-task=32 --cpu-bind=cores --chdir="$RUN_DIR" "$bin" -i "$RUN_DIR/$input" \
    -o "$RUN_DIR/$name.out.xml" -geom $geom > "$RUN_DIR/$name.log" 2>&1
  echo "   exit=$?  $(date +%T)"
}

step orig_1   1  1 "1 1 1 1" "$ORIG"  small_orig.ini.xml  4
step split_1  1  1 "1 1 1 1" "$SPLIT" small_split.ini.xml 4
step split_4  1  4 "1 1 2 2" "$SPLIT" small_split.ini.xml 4
step split_16 4 16 "1 2 2 4" "$SPLIT" small_split.ini.xml 4
step big      4 16 "$BIG_GEOM" "$SPLIT" big_split.ini.xml 12
step orig_4   1  4 "1 1 2 2" "$ORIG"  small_orig.ini.xml  3

echo "==== summary: plaquette, qtop (unflowed, flowed) ===="
for name in orig_1 split_1 split_4 split_16 big orig_4; do
  OUT=$RUN_DIR/$name.out.xml
  printf "%-9s plaq %s  qtop %s\n" "$name" \
    "$(grep -a -o -E '<w_plaq>[^<]+' "$OUT" 2>/dev/null | head -1 | sed 's/<w_plaq>//')" \
    "$(grep -a -o -E '<qtop>[^<]+' "$OUT" 2>/dev/null | sed 's/<qtop>//' | tr '\n' ' ')"
  grep -a -i -E "not supported|segmentation|error|abort" "$RUN_DIR/$name.log" | head -2
done
grep -a -E "WILSON_FLOW: total time" "$RUN_DIR/big.log"
date
