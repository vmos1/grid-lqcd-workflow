#!/bin/bash
# chroma_multistart_submit.sh -- submit one arm of a Chroma multistart test: one 4-node regular-QOS
# job (chroma_multistart_batch.sh) that runs the arm from each given production start in turn,
# 5 trajectories per start, TRAJL 1.0, with the hmc of chroma/install_chrono24 and -poolsize 20g.
# Pairing: every start has a fixed seed, 500 + its place in STARTS below (QDP++ seed words S,
# S+1000, S+2000, S+3000), so every arm meets the same seed on the same start, and different
# starts get different Metropolis draws. A start keeps its seed whichever subset is submitted.
#
# Usage (DRY=1 writes the inputs to a temporary folder, checks them and submits nothing):
#   [DRY=1] [REUSE=1] bash chroma_multistart_submit.sh <arm> <starts>
# <arm>     one row of the table below
# <starts>  comma list of stream:traj from STARTS (e.g. djm-3:1000,djm-1:1800), or "all"
# REUSE=1   an input that already exists (a job cancelled before it ran) is checked against the
#           request and used as it is; without it an existing input is refused
# One start per call gives one short job per start, which the scheduler backfills more easily.
#
# What it does: writes and checks every input (chroma_multistart_inputs.py; refuses one that
# exists or a run dir that exists), writes the plan file, then submits one job with
# --time = 1.25 x the sum of the estimates + 20 min. Each run's timeout cap is 1.5 x its estimate.
# Runs: runs/<date>_chroma_baseg_mds<steps>_ms<seed>_<arm>_<stream><traj>; end-of-run saves under
# $PSCRATCH/ms_chroma_saves/<arm>/; plan files, Slurm output and the job list (jobs.txt) in OUTDIR
# (default runs/chroma_multistart). Starts on $PSCRATCH/cfgs48/ (purgeable).
set -u
ROOT=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
HERE=$ROOT/grid-lqcd-workflow/5_studies/hasenbusch_tune/perlmutter
GEN=$HERE/chroma_multistart_inputs.py
BATCH=$HERE/chroma_multistart_batch.sh
CFGS=/pscratch/sd/v/vpa/cfgs48
ENS=cl21_48_96_b6p3_m0p2416_m0p2050
SAVES=${PSCRATCH:-/pscratch/sd/v/vpa}/ms_chroma_saves
OUTDIR=${OUTDIR:-$ROOT/runs/chroma_multistart}
N_TRAJ=5
# Fixed order: the seed of a start is 500 + its index here. Noisy near-critical starts first.
STARTS=(djm-3:1000 djm-1:1800 djm-2:1400 djm-1:1000 djm-1:2600 djm-2:700 djm-2:2100 djm-3:2700 djm-3:3300)

die() { echo "chroma_multistart_submit: $*" >&2; exit 1; }
[ $# -eq 2 ] || die "usage: [DRY=1] bash chroma_multistart_submit.sh <arm> <starts|all>"
ARM=$1 LIST=$2

# Arms: ladder (lightest first, the last mass is the tail), layout L/S/T/G, routing, and the
# expected seconds per trajectory on these starts (sets the job time; measured on cfg_2000 + ~10%).
#   routing grid  = multigrid below -0.226, CG at and above; mgall = multigrid at every mass
case "$ARM" in
  baseline) LADDER=-0.2416,-0.2400,-0.2320,-0.2180,-0.1870 LAYOUT=12/12/48/48 ROUTING=mgall TRAJ_S=1850 ;;
  B1D10)    LADDER=-0.2416,-0.2400,-0.2320,-0.2180,-0.0300 LAYOUT=10/10/40/80 ROUTING=grid TRAJ_S=1170 ;;
  W170)     LADDER=-0.2416,-0.2400,-0.2320,-0.1700,0.1000  LAYOUT=10/10/40/80 ROUTING=grid TRAJ_S=1100 ;;
  W170L12)  LADDER=-0.2416,-0.2400,-0.2320,-0.1700,0.1000  LAYOUT=12/12/24/48 ROUTING=grid TRAJ_S=1150 ;;
  N2340)    LADDER=-0.2416,-0.2400,-0.2340,-0.1700,0.1000  LAYOUT=10/10/40/80 ROUTING=grid TRAJ_S=1100 ;;
  *)        die "unknown arm '$ARM' (baseline, B1D10, W170, W170L12, N2340)" ;;
esac
MDS=$(echo "$LAYOUT" | tr / '\n' | sort -n | head -1)

if [ "$LIST" = all ]; then
  PICK=("${STARTS[@]}")
else
  IFS=, read -r -a PICK <<< "$LIST"
fi
[ "${#PICK[@]}" -ge 1 ] || die "no starts given"

if [ -n "${DRY:-}" ]; then
  INPUTS=$(mktemp -d) || die "mktemp failed"
  echo "DRY: inputs go to $INPUTS, nothing is submitted"
else
  INPUTS=$ROOT/chroma/inputs
  mkdir -p "$OUTDIR" || die "cannot make $OUTDIR"
fi
RUNDATE=$(date +%Y_%-m_%-d)
STAMP=$(date +%Y%m%d_%H%M%S)
PLAN_TEXT="# arm $ARM ladder $LADDER layout $LAYOUT routing $ROUTING n_traj $N_TRAJ, written $STAMP"$'\n'
TOTAL_MIN=0
for s in "${PICK[@]}"; do
  idx=-1
  for i in "${!STARTS[@]}"; do [ "${STARTS[$i]}" = "$s" ] && idx=$i; done
  [ "$idx" -ge 0 ] || die "start '$s' is not in the list: ${STARTS[*]}"
  stream=${s%:*} traj=${s#*:}
  seed=$(( 500 + idx ))
  cfg=$CFGS/${ENS}-${stream}_cfg_${traj}.lime
  [ -f "$cfg" ] || die "missing start configuration $cfg"
  suffix=_ms${seed}_${ARM}_${stream/-/}_${traj}
  tag=baseg_mds${MDS}${suffix}
  input=$INPUTS/hmc_${tag}.ini.xml
  rundir=$ROOT/runs/${RUNDATE}_chroma_${tag}
  [ -e "$rundir" ] && die "run dir $rundir exists"
  est=$(( (N_TRAJ * TRAJ_S + 300 + 59) / 60 ))
  cap=$(( est * 3 / 2 ))
  TOTAL_MIN=$(( TOTAL_MIN + est ))
  echo "== $s seed $seed -> $tag (est $est min)"
  python3 -I "$GEN" --out "$input" --tag "$tag" --ladder="$LADDER" --layout "$LAYOUT" \
    --routing "$ROUTING" --ntraj "$N_TRAJ" --seed "$seed" --start-cfg "$cfg" --start-traj "$traj" \
    --save-dir "$SAVES/$ARM" ${REUSE:+--reuse} || die "input for $s not made or not matching: nothing submitted"
  PLAN_TEXT+="$RUNDATE $MDS $suffix $SAVES/$ARM $est $cap"$'\n'
done

TIME_MIN=$(( TOTAL_MIN * 5 / 4 + 20 ))
TIME=$(printf '%02d:%02d:00' $(( TIME_MIN / 60 )) $(( TIME_MIN % 60 )))
JOBNAME=ms_${ARM}
# The plan file names the starts, so calls made in the same second never share one.
FIRST=${PICK[0]/:/_}
PLAN=$OUTDIR/plan_${ARM}_${FIRST/-/}_n${#PICK[@]}_$STAMP.txt
if [ -n "${DRY:-}" ]; then
  echo "DRY plan:"
  printf '%s' "$PLAN_TEXT"
  echo "DRY would run: sbatch --time=$TIME -J $JOBNAME --output=$OUTDIR/slurm_%j_%x.out $BATCH $PLAN"
  exit 0
fi
[ -e "$PLAN" ] && die "plan file $PLAN exists: nothing submitted"
printf '%s' "$PLAN_TEXT" > "$PLAN"
out=$(sbatch --time="$TIME" -J "$JOBNAME" --output="$OUTDIR/slurm_%j_%x.out" "$BATCH" "$PLAN") || die "sbatch failed: $out"
echo "$out (time $TIME, plan $PLAN)"
echo "$(date '+%Y-%m-%d %H:%M') ${out##* } $ARM time=$TIME starts=${PICK[*]} plan=$PLAN" >> "$OUTDIR/jobs.txt"
