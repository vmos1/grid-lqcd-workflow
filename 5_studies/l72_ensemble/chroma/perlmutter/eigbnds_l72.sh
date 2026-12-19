#!/bin/bash
#SBATCH --account=m4599_g
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm40g
#SBATCH --nodes=4
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH -J eigbnds_l72
#SBATCH --output=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/runs/slurm_%x_%j.out
# =============================================================================
# eigbnds_l72.sh -- strange-quark eigenvalue bounds (lowest and highest eigenvalue of the
# even-odd preconditioned M^dag M at -0.2050) on saved configurations, with Chroma's
# measurement driver, one srun step per input, in the order given.
#
#   sbatch eigbnds_l72.sh TAG GEOM INPUT.ini.xml [INPUT.ini.xml ...]
#
# Inputs from make_eigbnds_input.py. GEOM as a.b.c.d (product = 4 x nodes). Each step gets
# STEP_MIN minutes (default 13). Output: runs/<YYYY_M_D>_l72_<TAG>_<jobid>/.
# =============================================================================
set -uo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR: submit with sbatch" >&2; exit 1; }
[ $# -ge 3 ] || { echo "usage: sbatch eigbnds_l72.sh TAG GEOM INPUT.ini.xml [...]" >&2; exit 1; }
TAG=$1 GEOM=${2//./ }
shift 2

WS=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
source "$WS/chroma/env_chroma_pm.sh" > /dev/null
[ -n "${CHROMA_BIN:-}" ] && [ -x "$CHROMA_BIN" ] || { echo "ERROR: no Chroma measurement binary" >&2; exit 1; }
NODES=$SLURM_JOB_NUM_NODES
NTASKS=$(( 4 * NODES ))
RUN_DIR=$WS/runs/$(date +%Y_%-m_%-d)_l72_${TAG}_$SLURM_JOB_ID
mkdir -p "$RUN_DIR"
echo "eigbnds_l72: job $SLURM_JOB_ID on $(squeue -h -j "$SLURM_JOB_ID" -o %N), geom $GEOM, BIN=$CHROMA_BIN"
date

for INPUT in "$@"; do
  NAME=$(basename "$INPUT" .ini.xml)
  cp -p "$INPUT" "$RUN_DIR/"
  timeout -k 30s "${STEP_MIN:-13}m" \
    srun -N "$NODES" -n "$NTASKS" --ntasks-per-node=4 --gpus-per-node=4 --cpus-per-task=32 \
      --cpu-bind=cores --chdir="$RUN_DIR" "$CHROMA_BIN" -i "$INPUT" \
      -o "$RUN_DIR/$NAME.out.xml" -geom $GEOM > "$RUN_DIR/$NAME.log" 2>&1
  RC=$?
  OUT=$RUN_DIR/$NAME.out.xml
  echo "== $NAME exit=$RC"
  echo "   w_plaq $(grep -a -o -E '<w_plaq>[^<]+' "$OUT" 2>/dev/null | head -1 | sed 's/<w_plaq>//')"
  # LowestEv comes first, then HighestEv (on -M^dag M, so its lambda is negative)
  echo "   lambda (lowest, -highest): $(grep -a -o -E '<lambda>[^<]+' "$OUT" 2>/dev/null | sed 's/<lambda>//' | tr '\n' ' ')"
  echo "   n_cg_tot (lowest, highest): $(grep -a -o -E '<n_cg_tot>[^<]+' "$OUT" 2>/dev/null | sed 's/<n_cg_tot>//' | tr '\n' ' ')"
  grep -a -i -E "error|abort|out of memory" "$RUN_DIR/$NAME.log" | head -3
  date
done
