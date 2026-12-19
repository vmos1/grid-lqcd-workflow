#!/bin/bash
#SBATCH --account=m4599_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=regular
#SBATCH --nodes=4
#SBATCH --gpus-per-node=4
# chroma_multistart_batch.sh -- one 4-node job that runs a list of Chroma HMC runs one after the
# other, each from its own start configuration. Submitted by chroma_multistart_submit.sh, which
# writes and checks every input and the plan file before submitting; not meant to be run by hand.
#
# Usage (inside sbatch): chroma_multistart_batch.sh <plan file>
# Plan lines: RUNDATE MDS SUFFIX SAVE_DIR EST_MIN CAP_MIN   (# comments allowed)
#   the input is chroma/inputs/hmc_baseg_mds<MDS><SUFFIX>.ini.xml (chroma_baseg_mds.sh's naming),
#   the run dir runs/<RUNDATE>_chroma_baseg_mds<MDS><SUFFIX>.
# Each run gets CHROMA_TIMEOUT_MIN = min(CAP_MIN, minutes left - 5); a run that cannot finish in
# the time left (EST_MIN + 5) is skipped and listed, so a later job can take it. A failed or
# timed-out run does not stop the list. The run log's last line exit=0 marks a clean run (the
# launcher's own exit code can read 141 on a clean run).
set -u
# sbatch passes the submitting shell's environment: clear the launcher settings this job must not inherit.
unset JOBID LAUNCH_PREFIX CHROMA_NODES CHROMA_GEOM CHROMA_NODELIST SRC_TUNE MDS SUFFIX RUNDATE
ROOT=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
LAUNCHER=$ROOT/grid-lqcd-workflow/5_studies/chroma_inputs/perlmutter/chroma_baseg_mds.sh
CHROMA_HMC_BIN=$ROOT/chroma/install_chrono24/bin/hmc
PLAN=${1:?usage: chroma_multistart_batch.sh <plan file>}
[ -r "$PLAN" ] || { echo "plan file not readable: $PLAN"; exit 2; }
[ -n "${SLURM_JOB_ID:-}" ] || { echo "SLURM_JOB_ID is not set: submit this with sbatch"; exit 2; }

to_min() { awk -v t="$1" 'BEGIN { d = 0
  if (t !~ /^[0-9]/) { print -1; exit }
  if (index(t, "-")) { split(t, a, "-"); d = a[1]; t = a[2] }
  n = split(t, p, ":")
  if (n == 3) m = p[1] * 60 + p[2]; else if (n == 2) m = p[1]; else m = 0
  printf "%d\n", d * 1440 + m }'; }

echo "==== $(date '+%F %T') job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST plan $PLAN"
skipped=()
# The plan is read on fd 3: srun inside the launcher reads stdin and would swallow the list.
while read -r -u 3 rundate mds suffix savedir est cap; do
  case "$rundate" in ''|'#'*) continue ;; esac
  input=$ROOT/chroma/inputs/hmc_baseg_mds${mds}${suffix}.ini.xml
  out=$ROOT/runs/${rundate}_chroma_baseg_mds${mds}${suffix}
  left=$(to_min "$(squeue -h -j "$SLURM_JOB_ID" -o %L 2> /dev/null | head -1)")
  echo "==== $(date '+%F %T') $suffix (est ${est} min, cap ${cap} min, ${left} min left)"
  if [ ! -f "$input" ]; then echo "SKIP $suffix: input $input missing"; skipped+=("$suffix"); continue; fi
  if [ -e "$out" ]; then echo "SKIP $suffix: run dir $out exists (never overwrite)"; skipped+=("$suffix"); continue; fi
  if [ "$left" -lt $(( est + 5 )) ]; then echo "SKIP $suffix: needs ~$est min + 5, $left left"; skipped+=("$suffix"); continue; fi
  mkdir -p "$savedir" || { echo "SKIP $suffix: cannot make $savedir"; skipped+=("$suffix"); continue; }
  tmo=$(( left - 5 ))
  [ "$cap" -lt "$tmo" ] && tmo=$cap
  MDS=$mds SUFFIX=$suffix RUNDATE=$rundate CHROMA_EXTRA_ARGS="-poolsize 20g" CHROMA_TIMEOUT_MIN=$tmo \
    CHROMA_HMC_BIN=$CHROMA_HMC_BIN bash "$LAUNCHER"
  echo "==== $(date '+%F %T') $suffix launcher exit $?; run log: $(tail -1 "$out/chroma_baseg_mds${mds}${suffix}.log" 2> /dev/null)"
done 3< "$PLAN"
echo "==== $(date '+%F %T') done; skipped: ${skipped[*]:-none}"
