#!/bin/bash
#SBATCH --job-name=mgscan-cpu
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=6
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/mgscan_cpu_%j.log
#
# Grid multigrid settings scan on lq3 (2026-12-05): one force-only pass of release m10_cpu per
# variant, one after another in this job, each through forces48_lq.sh with lq3's production
# layout and routes (6 nodes x 8 ranks x 8 cores, --mpi 3.2.2.4, --dslash-asm, multigrid on rungs
# 0-3, multigrid heatbath 0,1, mixed-precision CG heatbath 2,3). Only the light rungs are timed:
# strange and tail skipped (FO_SKIP), so sample 0 of every rung is identical to a full run.
# The multigrid prints its build split and one line per solve (iterations, seconds).
#
# Usage: VARIANTS=<file> [TAG=<run prefix>] [FORCES_SAMPLES=2] [VARIANT_TIMEOUT_MIN=20] sbatch mg_scan_cpu_job.sh
#   VARIANTS  one variant per line: <name> [GRID_MG_<KEY>=<value> ...]; '#' starts a comment.
#             Only GRID_MG_* settings are accepted (the driver refuses unknown names).
#   TAG       run directories are runs/<YYYY_M_D>_<TAG>_<name> (default mgscan)
# A variant starts only if at least VARIANT_TIMEOUT_MIN + 2 minutes are left in the job, and is
# cut off by forces48_lq.sh's timeout after VARIANT_TIMEOUT_MIN.
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
HB=$ROOT/grid-lqcd-workflow/5_studies/hasenbusch_tune
VARIANTS=${VARIANTS:?VARIANTS=<file> is required}
TAG=${TAG:-mgscan}
VT=${VARIANT_TIMEOUT_MIN:-20}
[ -r "$VARIANTS" ] || { echo "cannot read $VARIANTS"; exit 2; }
VARIANTS=$(readlink -f "$VARIANTS")
SCAN_DIR=$(dirname "$VARIANTS")   # each variant's launcher output goes here, launcher_<name>.txt
[[ "$TAG" =~ ^[A-Za-z0-9_]+$ ]] || { echo "TAG must be letters, digits or _"; exit 2; }

export BIN=${BIN:-$ROOT/installs/prod/m10_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_stock}
export LQ_TARGET=cpu LQ_MPI_STACK=lq3-ompi418 MPI_GEOM=3.2.2.4 GRID_EXTRA_ARGS=--dslash-asm
export HASEN_GRID_MG_RUNGS=0,1,2,3 HASEN_GRID_MG_HEATBATH_RUNGS=0,1
export HASEN_GRID_MIXED_CG_RUNGS= HASEN_GRID_MIXED_CG_HEATBATH_RUNGS=2,3
export FORCES_SAMPLES=${FORCES_SAMPLES:-2} FO_SKIP=strange,tail TIMEOUT_MIN=$VT

mapfile -t LINES < <(sed -e 's/#.*//' -e 's/[[:space:]]*$//' "$VARIANTS" | grep -v '^$')
echo "=== job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, $(date), ${#LINES[@]} variants from $VARIANTS, tag $TAG, samples $FORCES_SAMPLES"
for line in "${LINES[@]}"; do
  read -r -a F <<< "$line"
  name=${F[0]}
  [[ "$name" =~ ^[A-Za-z0-9_]+$ ]] || { echo "skip: bad variant name '$name'"; continue; }
  ok=1
  for kv in "${F[@]:1}"; do
    [[ "$kv" =~ ^GRID_MG_[A-Z0-9_]+=[0-9.e+-]+$ ]] || { echo "skip $name: '$kv' is not GRID_MG_<KEY>=<number or a.b.c.d>"; ok=0; }
  done
  [ "$ok" = 1 ] || continue
  left=$(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{ if (NF == 4) print $1 * 1440 + $2 * 60 + $3; else if (NF == 3) print $1 * 60 + $2; else print $1 }')
  if [ "${left:-0}" -lt $(( VT + 2 )) ]; then
    echo "=== stop before $name: ${left} min left, a variant needs $(( VT + 2 ))"
    break
  fi
  echo "=== variant $name: ${F[*]:1} (start $(date '+%T'), ${left} min left)"
  ( for kv in "${F[@]:1}"; do export "${kv?}"; done
    export RUN=${TAG}_${name}
    bash "$HB/lq/forces48_lq.sh" > "$SCAN_DIR/launcher_${name}.txt" 2>&1 < /dev/null )
  echo "=== variant $name: exit $? (end $(date '+%T'))"
done
echo "=== done $(date)"
