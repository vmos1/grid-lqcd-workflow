#!/bin/bash
#SBATCH --account=m4599_g
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm40g
#SBATCH --nodes=4
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH -J chroma_l72
#SBATCH --output=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/runs/slurm_%x_%j.out
# =============================================================================
# chroma_l72.sh -- run Chroma's hmc on a 72^3x144 input written by make_l72_inputs.py.
#
#   sbatch [--nodes N --time T --qos Q -J NAME] chroma_l72.sh INPUT.ini.xml TAG GEOM
#
#   INPUT  the hmc input (absolute path); copied into the run directory for the record
#   TAG    run name: runs/<YYYY_M_D>_l72_<TAG>_<jobid>/
#   GEOM   rank grid as a.b.c.d, product = 4 x nodes, each dividing 72 72 72 144. For an
#          input with multigrid solvers the local extents must also divide by 6 6 6 8
#          (blocking 3 3 3 4, then 2 2 2 2).
#
# Env: POOLSIZE (QDP-JIT pool per GPU, default 20g: by default the pool takes 92% of the
# card and QUDA's own allocations then page), QUDA_RESOURCE_PATH_L72 (QUDA tune cache; the
# Chroma environment sets QUDA_RESOURCE_PATH itself, so it is overridden here; default one
# directory per rank grid under runs/l72_quda_resource/, since tunings depend on the local
# volume), CHROMA_TIMEOUT_MIN (default: the job's time left minus 3 minutes), HMC_BIN (the hmc
# binary; default the QTOP_NAIVE_SPLIT build when the input uses it, else the installed hmc).
# =============================================================================
set -uo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR: submit with sbatch" >&2; exit 1; }
[ $# -eq 3 ] || { echo "usage: sbatch chroma_l72.sh INPUT.ini.xml TAG GEOM(a.b.c.d)" >&2; exit 1; }
INPUT=$1 TAG=$2 GEOM_DOTS=$3

WS=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
source "$WS/chroma/env_chroma_pm.sh" > /dev/null
[ -f "$INPUT" ] || { echo "ERROR: missing input $INPUT" >&2; exit 1; }
# QTOP_NAIVE_SPLIT exists only in the hmc built by qtop/perlmutter/build_qtop.sh (same Chroma
# library, one measurement added); other inputs run the installed hmc. HMC_BIN overrides both.
if grep -q QTOP_NAIVE_SPLIT "$INPUT"; then
  HMC=${HMC_BIN:-$CHROMA_INSTALL/chroma-qtop-split/bin/hmc}
else
  HMC=${HMC_BIN:-${CHROMA_HMC:-}}
fi
[ -n "$HMC" ] && [ -x "$HMC" ] || { echo "ERROR: no Chroma hmc binary ($HMC)" >&2; exit 1; }

NODES=$SLURM_JOB_NUM_NODES
NTASKS=$(( 4 * NODES ))
GEOM=${GEOM_DOTS//./ }
MG=0
grep -q QUDA_MULTIGRID_CLOVER_INVERTER "$INPUT" && MG=1
GEOM_CHECK=$(awk -v g="$GEOM" -v n="$NTASKS" -v mg="$MG" 'BEGIN {
  split("72 72 72 144", L, " "); split("6 6 6 8", B, " ")
  if (split(g, G, " ") != 4) { print "GEOM needs 4 numbers, got \"" g "\""; exit }
  p = 1; for (i = 1; i <= 4; i++) p *= G[i]
  if (p != n) { print "GEOM \"" g "\" makes " p " ranks, the job has " n; exit }
  for (i = 1; i <= 4; i++) {
    loc = L[i] / G[i]
    if (loc != int(loc)) { print "GEOM \"" g "\": " L[i] " does not divide by " G[i]; exit }
    if (mg == 1 && loc % B[i] != 0) {
      print "GEOM \"" g "\": local extent " loc " in direction " i " does not take the multigrid blocking (needs a multiple of " B[i] ")"; exit }
  }
  print "ok" }')
[ "$GEOM_CHECK" = ok ] || { echo "ERROR: $GEOM_CHECK" >&2; exit 1; }

RUN_DIR=$WS/runs/$(date +%Y_%-m_%-d)_l72_${TAG}_$SLURM_JOB_ID
mkdir -p "$RUN_DIR"
cp -p "$INPUT" "$RUN_DIR/"
export QUDA_RESOURCE_PATH=${QUDA_RESOURCE_PATH_L72:-$WS/runs/l72_quda_resource/geom_${GEOM_DOTS//./_}}
mkdir -p "$QUDA_RESOURCE_PATH"
POOLSIZE=${POOLSIZE:-20g}
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
LEFT_MIN=$(( ( $(date -d "$END" +%s) - $(date +%s) ) / 60 ))
TIMEOUT_MIN=${CHROMA_TIMEOUT_MIN:-$(( LEFT_MIN - 3 ))}

LOG=$RUN_DIR/chroma.log
{
  echo "chroma_l72: job $SLURM_JOB_ID on $(squeue -h -j "$SLURM_JOB_ID" -o %N), $NODES nodes, geom $GEOM, multigrid $MG"
  echo "INPUT=$INPUT"
  echo "BIN=$HMC sha256 $(sha256sum "$HMC" | cut -c1-16)"
  echo "POOLSIZE=$POOLSIZE QUDA_RESOURCE_PATH=$QUDA_RESOURCE_PATH TIMEOUT_MIN=$TIMEOUT_MIN"
  date
} | tee "$LOG"

timeout -k 60s "${TIMEOUT_MIN}m" \
  srun -N "$NODES" -n "$NTASKS" --ntasks-per-node=4 --gpus-per-node=4 --cpus-per-task=32 \
    --cpu-bind=cores --chdir="$RUN_DIR" "$HMC" -i "$INPUT" \
    -o "$RUN_DIR/chroma.out.xml" -l "$RUN_DIR/chroma.xmldat" -geom $GEOM -poolsize "$POOLSIZE" \
  >> "$LOG" 2>&1
echo "chroma exit=$?" | tee -a "$LOG"

# Per trajectory: number, warm-up, deltaH, accepted, seconds (trajectory, measurements),
# plaquette. The output XML holds the plaquette more than once per update (hmc's own and the
# inline measurement, and the final field's record): keep the first per update_no.
echo "==== trajectories ===="
paste \
  <(grep -a -o -E "<update_no>[0-9]+" "$RUN_DIR/chroma.xmldat" | sed 's/<update_no>//' | uniq) \
  <(grep -a -o -E "<WarmUpP>[a-z]+" "$RUN_DIR/chroma.xmldat" | sed 's/<WarmUpP>//' | awk 'NR % 2 == 1') \
  <(grep -a -o -E "<deltaH>[^<]+" "$RUN_DIR/chroma.xmldat" | sed 's/<deltaH>//') \
  <(grep -a -o -E "<AcceptP>[a-z]+" "$RUN_DIR/chroma.xmldat" | sed 's/<AcceptP>//') \
  <(grep -a -o -E "<seconds_for_trajectory>[^<]+" "$RUN_DIR/chroma.xmldat" | sed 's/<seconds_for_trajectory>//') \
  <(grep -a -o -E "<seconds_for_measurements>[^<]+" "$RUN_DIR/chroma.xmldat" | sed 's/<seconds_for_measurements>//') \
  <(grep -a -o -E "<(update_no|w_plaq)>[^<]+" "$RUN_DIR/chroma.out.xml" \
      | awk -F'>' '$1 == "<update_no" { u = $2 } $1 == "<w_plaq" && !(u in seen) { seen[u] = 1
                                                                                   print $2 }') \
  2>/dev/null | awk 'BEGIN { print "traj warmup deltaH accept s_traj s_meas w_plaq" } { print }'
echo "==== topological charge ===="
grep -a -o -E "<qtop>[^<]+" "$RUN_DIR/chroma.out.xml" | sed 's/<qtop>//' | tr '\n' ' '
echo
grep -a -i -E "error|abort|out of memory|cannot" "$LOG" | head -5
ls -l "$(dirname "$(grep -o -E '<SavePrefix>[^<]+' "$INPUT" | sed 's/<SavePrefix>//')")" 2>/dev/null | tail -3
date
