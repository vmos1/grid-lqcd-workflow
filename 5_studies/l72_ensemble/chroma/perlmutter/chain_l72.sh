#!/bin/bash
#SBATCH --account=m4599_g
#SBATCH --qos=regular
#SBATCH --constraint=gpu&hbm40g
#SBATCH --nodes=24
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH -J chain_l72
#SBATCH --output=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/runs/slurm_%x_%j.out
# =============================================================================
# chain_l72.sh -- continue a 72^3x144 dynamical stream from its last complete save.
#
#   sbatch [--dependency=afterany:JOBID ...] chain_l72.sh PREFIX TAG GEOM [OPTIONS...]
#
#   PREFIX   the stream's save prefix: <PREFIX>_cfg_<n>.lime, <PREFIX>_restart_<n>.xml
#   TAG      run name; input runs/l72_inputs/hmc_l72_<TAG>_<jobid>.ini.xml, run directory
#            as chroma_l72.sh makes it
#   GEOM     rank grid a.b.c.d, as for chroma_l72.sh
#   OPTIONS  passed to make_l72_inputs.py dynamical (e.g. --ntraj 100 --warmup 3
#            --crossover -0.25 --flow-every 5); this script sets --cfg, --start-update,
#            --seed, --save-prefix and --out
#
# The start is the highest n whose restart file exists and whose configuration holds the
# whole field (a write cut by the time limit leaves a short file). The QDP++ seed is
# derived from n, so every restart draws new random numbers.
#
# Env: CHAIN_SEED (seed base, default 7300: words base+n, base+1000+n, base+2000+n,
# base+3000+n), CHAIN_DRY=1 (outside Slurm: pick the start, write the input, stop), and
# chroma_l72.sh's own variables.
# =============================================================================
set -uo pipefail
[ $# -ge 3 ] || { echo "usage: sbatch chain_l72.sh PREFIX TAG GEOM [OPTIONS...]" >&2; exit 1; }
PREFIX=$1 TAG=$2 GEOM_DOTS=$3
shift 3
DRY=${CHAIN_DRY:-0}
[ -n "${SLURM_JOB_ID:-}" ] || [ "$DRY" = 1 ] || { echo "ERROR: submit with sbatch (or CHAIN_DRY=1)" >&2; exit 1; }
JOBID=${SLURM_JOB_ID:-dry}

WS=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
WORKFLOW=$WS/grid-lqcd-workflow
HERE=$WORKFLOW/5_studies/l72_ensemble/chroma/perlmutter
# Bytes of field data in one saved configuration: sites x 4 links x 18 reals x 8 bytes.
FIELD_BYTES=$(( 72 * 72 * 72 * 144 * 4 * 18 * 8 ))

START=-1
for r in "${PREFIX}"_restart_*.xml; do
  [ -f "$r" ] || continue
  n=${r##*_restart_}
  n=${n%.xml}
  [[ "$n" =~ ^[0-9]+$ ]] || continue
  cfg=${PREFIX}_cfg_${n}.lime
  [ -f "$cfg" ] || continue
  [ "$(stat -c %s "$cfg")" -ge "$FIELD_BYTES" ] || { echo "skip $cfg: short file"; continue; }
  [ "$n" -gt "$START" ] && START=$n
done
[ "$START" -ge 0 ] || { echo "ERROR: no complete save under ${PREFIX}" >&2; exit 1; }
CFG=${PREFIX}_cfg_${START}.lime

S=${CHAIN_SEED:-7300}
SEED="$(( S + START )) $(( S + 1000 + START )) $(( S + 2000 + START )) $(( S + 3000 + START ))"
INPUT=$WS/runs/l72_inputs/hmc_l72_${TAG}_${JOBID}.ini.xml
echo "chain_l72: job $JOBID, start $CFG (update $START), seed $SEED"
echo "  options: $*"

# The generator runs in the uv environment; Chroma's environment is set up by
# chroma_l72.sh afterwards, in its own shell.
(
  source "$WORKFLOW/machines/perlmutter.sh" > /dev/null 2>&1
  cd "$WORKFLOW" || exit 1
  UV_OFFLINE=1 uv run python 5_studies/l72_ensemble/chroma/make_l72_inputs.py dynamical \
    --cfg "$CFG" --start-update "$START" --seed $SEED \
    --save-prefix "$PREFIX" --out "$INPUT" "$@"
) || { echo "ERROR: input generation failed" >&2; exit 1; }

[ "$DRY" = 1 ] && { echo "dry run: input written, Chroma not started"; exit 0; }
bash "$HERE/chroma_l72.sh" "$INPUT" "$TAG" "$GEOM_DOTS"
