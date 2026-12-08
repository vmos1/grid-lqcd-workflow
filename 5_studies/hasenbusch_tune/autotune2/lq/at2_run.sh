#!/bin/bash
# =============================================================================
# at2_run.sh (lq3) -- autotune 2: one Grid run on the 6 lq3 nodes of the batch job this session
# lives in. It never allocates or submits: it attaches an srun step to its own job (SLURM_JOB_ID)
# through lq's launchers, forces48_lq.sh (force-only) and traj48_lq.sh (trajectories).
# From Perlmutter's at2_run.sh (../perlmutter/), 2026-11-25. On lq3:
#   - one run at a time on all 6 nodes: 8 ranks x 8 cores per node, --mpi 3.2.2.4 (lq3's
#     production layout, user 11-23); no lanes;
#   - Grid only: no CPU Chroma build has reproduced the baseline trajectory 2001 yet, so ctraj
#     and cresume are refused (handoff 2026_11_25_handoff_autotune2_lq.md section 2);
#   - the baseline ladder and layout only: both lq launchers fix them (LADDER_PROFILE=baseG).
#     Other ladders and layouts need those launchers to take a custom ladder and levels, as
#     Perlmutter's do; until then this wrapper refuses them;
#   - FO_PROFILE=screen does not exist in forces48_lq.sh: force-only is always production.
#
# Usage, one line each; start it with the Bash tool and run_in_background: true.
#   bash at2_run.sh fo      <name> <ladder> [KEY=VALUE ...]                          Grid force-only
#   bash at2_run.sh traj    <name> <ladder> <layout> <n_traj> <seed> [KEY=VALUE ...] Grid trajectories
#   bash at2_run.sh resume  <name> <run dir to continue> <ladder> <layout> <n_traj> [KEY=VALUE ...]
#
#   name    letters, digits, _ ; the run directory is runs/<YYYY_M_D>_at2<chain>_<name>
#   ladder  masses lightest first, comma-separated, the last one is the tail. lq3 today: only the
#           baseline -0.2416,-0.2400,-0.2320,-0.2180,-0.1870
#   layout  L/S/T/G = steps per trajectory of the light rungs, strange, tail, gauge. lq3 today:
#           only the baseline 12/12/48/48
#   seed    HMC_SEED_OFFSET of a fresh start from cfg_2000 (300: the benchmark chains; 302-305:
#           screens). A resume restores the RNG and takes no seed.
#   KEY=VALUE, only these:
#     FORCES_SAMPLES=<n>   fo: default 9 (sample 0 carries set-up; read samples 1..n-1)
#     EST_MIN=<minutes>    your own estimate of the whole run (defaults: fo 40 for 9 samples;
#                          traj 100 per trajectory + 15). A Grid trajectory of the baseline on 6
#                          lq3 nodes takes ~1.6 h with the default settings below.
#     DSLASH_ASM=1|0       Grid's AVX-512 assembly kernel (--dslash-asm), default 1 (lq3's
#                          production setting since 11-24; forces identical, job 1364668)
#     HASEN_GRID_MG_RUNGS HASEN_GRID_MG_HEATBATH_RUNGS HASEN_GRID_MIXED_CG_RUNGS
#     HASEN_GRID_MIXED_CG_HEATBATH_RUNGS   solver routes, comma lists of rungs 0-3 or empty. Default
#                          = lq3's production routes since 11-24 (traj48_m10_cpu_job.sh): multigrid
#                          on rungs 0,1,2,3, multigrid heatbath 0,1, mixed-precision CG heatbath 2,3,
#                          no mixed-CG rung. On CPUs PF3 is faster on multigrid (forces -13%), so
#                          Perlmutter's crossover -0.226 does not hold here. Give all four to set
#                          other routes (e.g. Perlmutter's fo8_base: 0,1,2 / 0,1 / 3 / 2,3).
#   Multigrid settings: lq3's CPU settings since 2026-12-08, always (not a KEY): GRID_MG_BLOCK=4.6.6.4
#     GRID_MG_BLOCK2=2.2.2.3 GRID_MG_SUBSPACE_MAXITER=20 (trajectories 10.8% faster than the GPU-tuned
#     GMG3, same physics; __docs/2026_12_07_lq3_grid_mg_scan.md). Runs before 12-08 used GMG3.
#
# Refuses (exit 2, nothing run): not inside a 6-node job; another run active in this job; less
# time left than the run needs plus 3 min; a bad or not-yet-supported ladder, layout, name or KEY.
# Every run gets TIMEOUT_MIN = minutes left - 3, so the launcher, not Slurm, ends an overrun:
# completed trajectories are checkpointed and `resume` continues them in a later job.
# Line 1 of the run's hmc.log (the ENV line) is the truth of what ran.
# =============================================================================
set -u
die() { echo "at2_run: $*" >&2; exit 2; }

ROOT=/lustre2/nplqcd/vayyar/grid_qcd
HB=$ROOT/grid-lqcd-workflow/5_studies/hasenbusch_tune
BIN=$ROOT/installs/prod/m10_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_stock
NODES_PER_RUN=6 RANKS=48 CPT=8 GEOM=3.2.2.4
BASE_LADDER=-0.2416,-0.2400,-0.2320,-0.2180,-0.1870
BASE_LAYOUT=12/12/48/48

[ -n "${SLURM_JOB_ID:-}" ] || die "SLURM_JOB_ID is not set: run this inside the batch job"
CHAIN=${AT2_CHAIN:-}
[[ "$CHAIN" =~ ^[A-Z]$ ]] || die "AT2_CHAIN is not set to one capital letter (start_agent.sh exports it)"

mode=${1:-}
case "$mode" in
  fo)      [ $# -ge 3 ] || die "usage: at2_run.sh fo <name> <ladder> [KEY=VALUE ...]"
           name=$2 ladder=$3 layout=$BASE_LAYOUT n_traj=0 seed=0 prev=""; shift 3 ;;
  traj)    [ $# -ge 6 ] || die "usage: at2_run.sh traj <name> <ladder> <layout> <n_traj> <seed> [KEY=VALUE ...]"
           name=$2 ladder=$3 layout=$4 n_traj=$5 seed=$6 prev=""; shift 6 ;;
  resume)  [ $# -ge 6 ] || die "usage: at2_run.sh resume <name> <run dir> <ladder> <layout> <n_traj> [KEY=VALUE ...]"
           name=$2 prev=$3 ladder=$4 layout=$5 n_traj=$6 seed=0; shift 6
           [ -f "$prev/hmc.log" ] || die "no hmc.log in the run to continue: $prev" ;;
  ctraj|cresume) die "$mode: no CPU Chroma on lq3 yet (no build has reproduced trajectory 2001); trajectories run in Grid (traj, resume)" ;;
  *)       die "first argument must be fo, traj or resume" ;;
esac

[[ "$name" =~ ^[A-Za-z0-9_]{1,60}$ ]] || die "name must be 1-60 letters, digits or _, got '$name'"
[[ "$n_traj" =~ ^[0-9]+$ ]] || die "n_traj must be a whole number, got '$n_traj'"
[ "$mode" = fo ] || [ "$n_traj" -ge 1 ] || die "n_traj must be at least 1"
[[ "$seed" =~ ^[0-9]+$ ]] || die "seed must be a whole number, got '$seed'"
[ "$ladder" = "$BASE_LADDER" ] || die "lq3 runs only the baseline ladder $BASE_LADDER today (the lq launchers fix it); got $ladder"
[ "$layout" = "$BASE_LAYOUT" ] || die "lq3 runs only the baseline layout $BASE_LAYOUT today (the lq launchers fix it); got $layout"

# ---- KEY=VALUE (whitelist) ----------------------------------------------------------------
unset FORCES_SAMPLES EST_MIN DSLASH_ASM \
      HASEN_GRID_MG_RUNGS HASEN_GRID_MG_HEATBATH_RUNGS HASEN_GRID_MIXED_CG_RUNGS HASEN_GRID_MIXED_CG_HEATBATH_RUNGS
n_routes=0
for kv in "$@"; do
  key=${kv%%=*} val=${kv#*=}
  [ "$key" != "$kv" ] || die "extra argument '$kv' is not KEY=VALUE"
  case "$key" in
    FORCES_SAMPLES)   [ "$mode" = fo ] || die "FORCES_SAMPLES is for fo runs"
                      [[ "$val" =~ ^[1-9][0-9]?$ ]] || die "FORCES_SAMPLES must be 1-99"
                      FORCES_SAMPLES=$val ;;
    EST_MIN)          [[ "$val" =~ ^[1-9][0-9]*$ ]] || die "EST_MIN must be a positive whole number of minutes"
                      EST_MIN=$val ;;
    DSLASH_ASM)       [[ "$val" =~ ^[01]$ ]] || die "DSLASH_ASM must be 1 or 0"
                      DSLASH_ASM=$val ;;
    HASEN_GRID_MG_RUNGS|HASEN_GRID_MG_HEATBATH_RUNGS|HASEN_GRID_MIXED_CG_RUNGS|HASEN_GRID_MIXED_CG_HEATBATH_RUNGS)
                      [[ "$val" =~ ^([0-3](,[0-3])*)?$ ]] || die "$key must be a comma list of rungs 0-3, or empty"
                      printf -v "$key" '%s' "$val"; n_routes=$(( n_routes + 1 )) ;;
    *)                die "KEY '$key' is not allowed (see the header of this script)" ;;
  esac
done
case "$n_routes" in
  0) HASEN_GRID_MG_RUNGS=0,1,2,3 HASEN_GRID_MG_HEATBATH_RUNGS=0,1
     HASEN_GRID_MIXED_CG_RUNGS= HASEN_GRID_MIXED_CG_HEATBATH_RUNGS=2,3 ;;
  4) ;;
  *) die "give all four HASEN_GRID_* route lists or none (got $n_routes): a partial set mixes two rules" ;;
esac
DSLASH_ASM=${DSLASH_ASM:-1}
[ "$DSLASH_ASM" = 1 ] && GRID_EXTRA_ARGS=--dslash-asm || GRID_EXTRA_ARGS=
GRID_MG_BLOCK=4.6.6.4 GRID_MG_BLOCK2=2.2.2.3 GRID_MG_SUBSPACE_MAXITER=20   # lq3 CPU settings (header)

# ---- the job: 6 nodes x 8 ranks x 8 cores ----------------------------------------------------
[ "${SLURM_JOB_NUM_NODES:-0}" = "$NODES_PER_RUN" ] || die "this job has ${SLURM_JOB_NUM_NODES:-?} nodes; lq3 runs need $NODES_PER_RUN (a 1-2 node job is a harness test: no Grid run fits)"
[ "${SLURM_NTASKS:-0}" = "$RANKS" ] || die "this job has ${SLURM_NTASKS:-?} tasks, a run needs $RANKS (8 per node)"
[ "${SLURM_CPUS_PER_TASK:-0}" = "$CPT" ] || die "this job has ${SLURM_CPUS_PER_TASK:-?} cpus per task, a run needs $CPT"

if [ "${AT2_DRY:-0}" = 1 ]; then
  echo "DRY $mode RUN=at2${CHAIN}_${name} ladder=$ladder layout=$layout n_traj=$n_traj seed=$seed prev=${prev:-none}"
  echo "DRY routes mg=${HASEN_GRID_MG_RUNGS:-none} mg_hb=${HASEN_GRID_MG_HEATBATH_RUNGS:-none} mixed=${HASEN_GRID_MIXED_CG_RUNGS:-none} mixed_hb=${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-none} grid_extra='${GRID_EXTRA_ARGS}'"
  echo "DRY layout $NODES_PER_RUN nodes x $(( RANKS / NODES_PER_RUN )) ranks x $CPT cores, --mpi $GEOM, binary $BIN"
  echo "DRY multigrid block $GRID_MG_BLOCK / $GRID_MG_BLOCK2, subspace maxiter $GRID_MG_SUBSPACE_MAXITER"
  exit 0
fi

# ---- one run at a time, enough time left -------------------------------------------------------
if pgrep -u "$(id -u)" -f "forces48_lq.sh|traj48_lq.sh" > /dev/null; then
  die "another run is active in this job (a launcher is running); wait for it to finish"
fi
to_min() { awk -v t="$1" 'BEGIN { d = 0
  if (t !~ /^[0-9]/) { print -1; exit }
  if (index(t, "-")) { split(t, a, "-"); d = a[1]; t = a[2] }
  n = split(t, p, ":")
  if (n == 3) m = p[1] * 60 + p[2]; else if (n == 2) m = p[1]; else m = 0
  printf "%d\n", d * 1440 + m }'; }
LEFT=$(to_min "$(squeue -h -j "$SLURM_JOB_ID" -o %L 2> /dev/null | head -1)")
[ "$LEFT" -ge 0 ] 2> /dev/null || die "cannot read the time left of job $SLURM_JOB_ID"
if [ -z "${EST_MIN:-}" ]; then
  if [ "$mode" = fo ]; then
    EST_MIN=$(( 10 + 4 * ${FORCES_SAMPLES:-9} - 6 ))
    [ "$EST_MIN" -ge 15 ] || EST_MIN=15
  else
    EST_MIN=$(( n_traj * 100 + 15 ))
  fi
fi
[ $(( EST_MIN + 3 )) -le "$LEFT" ] || die "not enough time: the run needs ~${EST_MIN} min + 3, the job has ${LEFT} min left"
[ -n "${AT2_JOBDIR:-}" ] && echo "$(date '+%F %T') pid=$$ $mode $name est=${EST_MIN}min left=${LEFT}min" >> "$AT2_JOBDIR/runs.log"

# ---- launch ------------------------------------------------------------------------------------
export BIN RUN="at2${CHAIN}_${name}" LQ_TARGET=cpu LQ_MPI_STACK=lq3-ompi418 MPI_GEOM=$GEOM
export GRID_EXTRA_ARGS TIMEOUT_MIN=$(( LEFT - 3 ))
export GRID_MG_BLOCK GRID_MG_BLOCK2 GRID_MG_SUBSPACE_MAXITER
export HASEN_GRID_MG_RUNGS HASEN_GRID_MG_HEATBATH_RUNGS HASEN_GRID_MIXED_CG_RUNGS HASEN_GRID_MIXED_CG_HEATBATH_RUNGS
echo "at2_run: $mode RUN=$RUN ladder=$ladder layout=$layout n_traj=$n_traj seed=$seed est=${EST_MIN}min left=${LEFT}min TIMEOUT_MIN=$TIMEOUT_MIN"
echo "at2_run: routes mg=${HASEN_GRID_MG_RUNGS:-none} mg_hb=${HASEN_GRID_MG_HEATBATH_RUNGS:-none} mixed=${HASEN_GRID_MIXED_CG_RUNGS:-none} mixed_hb=${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-none} grid_extra='${GRID_EXTRA_ARGS}'"

if [ "$mode" = fo ]; then
  export FORCES_SAMPLES=${FORCES_SAMPLES:-9} HMC_SEED_OFFSET=0
  exec bash "$HB/lq/forces48_lq.sh"
fi
export N_TRAJ=$n_traj
if [ "$mode" = resume ]; then
  export RESUME_FROM=$prev
  unset HMC_SEED_OFFSET
else
  export HMC_SEED_OFFSET=$seed
  unset RESUME_FROM
fi
exec bash "$HB/lq/traj48_lq.sh"
