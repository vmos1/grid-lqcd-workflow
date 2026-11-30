#!/bin/bash
# =============================================================================================
# qopmg_tune48.sh (lq3) -- QOP-MG tuning probe at 48^3 x 96, run INSIDE a Slurm job (never submits;
# job file qopmg_tune48_job.sh). For each parameter set of VARIANTS (qopmg_tune48_variants.txt) it
# writes an input from BASE (qopmg_tune48_prop.ini.xml: one point-source propagator, upper spin
# components = 6 solves, on cfg_2000 at the light mass -0.2416 and the HMC's MD tolerance 1e-11) and
# runs chroma once. Why: the first 48^3 CPU Chroma trajectory (job 1366165) took 11,473 s, of which
# ~8,200 s were 330 QOP-MG MdagM solves (25 s, ~60 iterations each) and 1,175 s four MG setups; Grid
# takes ~6,000 s on the same 6 nodes. The probe ranks parameter sets by setup time and per-solve
# iterations and time; each set changes one thing from the base.
#
# Settings (environment):
#   VARIANTS       default qopmg_tune48_variants.txt beside this file
#   BASE           default qopmg_tune48_prop.ini.xml beside this file
#   GEOM           default '2 4 4 12' (6 nodes x 64 ranks, as job 1366165); product = ranks
#   CHROMA_PREFIX  default <workspace>/installs/external/chroma-cpu-lq3-qopmg
#   LIMIT_MIN      guard per parameter set, minutes (default 20)
# Output: runs/<Y_M_D>_qopmg_tune48_<jobid>/: <set>.ini.xml, <set>.log, .out.xml, .xmldat, RESULTS.txt,
# TUNE.tsv (one row per set), sets.txt (which sets were written or skipped, and why).
# Per set: exit code, MG setup time (QDP's "multigrid structure setup time", summed over levels and
# rebuilds), the first solve (setup included) and the mean of the later solves, outer iterations, the
# largest relative residual computed with chroma's operator, the propagator's total, and prop_corr's
# largest relative difference from the first set that ran.
# =============================================================================================
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
WF=$ROOT/grid-lqcd-workflow
HERE=$WF/5_studies/chroma_inputs/lq
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[ -n "${SLURM_JOB_ID:-}" ] || die "runs only inside a Slurm job (sbatch $HERE/qopmg_tune48_job.sh)"

VARIANTS=${VARIANTS:-$HERE/qopmg_tune48_variants.txt}
BASE=${BASE:-$HERE/qopmg_tune48_prop.ini.xml}
GEOM=${GEOM:-2 4 4 12}
CHROMA_PREFIX=${CHROMA_PREFIX:-$ROOT/installs/external/chroma-cpu-lq3-qopmg}
LIMIT_MIN=${LIMIT_MIN:-20}
[ -f "$VARIANTS" ] || die "missing $VARIANTS"
[ -f "$BASE" ] || die "missing $BASE"
read -r -a GEOM_A <<< "$GEOM"
[ "${#GEOM_A[@]}" -eq 4 ] || die "GEOM must be four integers, got '$GEOM'"
NODES=${SLURM_JOB_NUM_NODES:?}
NTASKS=${SLURM_NTASKS:?give the job --ntasks-per-node}
CPT=${SLURM_CPUS_PER_TASK:?give the job --cpus-per-task}
PER_NODE=$(( NTASKS / NODES ))
[ $(( GEOM_A[0] * GEOM_A[1] * GEOM_A[2] * GEOM_A[3] )) -eq "$NTASKS" ] || die "GEOM '$GEOM' does not match $NTASKS ranks"
CFG=$(sed -n 's#.*<cfg_file>\([^<]*\)</cfg_file>.*#\1#p' "$BASE" | head -1)
[ -f "$CFG" ] || die "configuration $CFG not found"

LQ_TARGET=cpu source "$WF/machines/lq.sh" || die "sourcing machines/lq.sh (LQ_TARGET=cpu) failed"
set -u
CHROMA=$CHROMA_PREFIX/bin/chroma
[ -x "$CHROMA" ] || die "no chroma at $CHROMA"
LDD_OUT=$(ldd "$CHROMA" 2>&1) || die "ldd failed on $CHROMA"
grep -q 'not found' <<< "$LDD_OUT" && die "ldd reports unresolved libraries for $CHROMA"

RUN_DIR=$ROOT/runs/$(date +%Y_%-m_%-d)_qopmg_tune48_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR" || die "cannot create $RUN_DIR"
cd "$RUN_DIR" || die "cannot cd to $RUN_DIR"
python3 -I "$HERE/qopmg_tune48_make.py" "$BASE" "$VARIANTS" "$GEOM" "$RUN_DIR" > sets.txt || { cat sets.txt; die "writing the inputs failed"; }

export OMP_NUM_THREADS=$CPT OMP_PLACES=cores OMP_PROC_BIND=close
QPHIX_ARGS=(-by 4 -bz 4 -pxy 1 -pxyz 0 -minct 1 -c "$CPT" -sy 1 -sz 1)
SRUN=(srun --mpi=pmix --nodes="$NODES" --ntasks="$NTASKS" --ntasks-per-node="$PER_NODE" --cpus-per-task="$CPT"
      --cpu-bind=cores --kill-on-bad-exit=1 --chdir="$RUN_DIR")
{
  echo "# qopmg_tune48: job $SLURM_JOB_ID on ${SLURM_JOB_NODELIST:-?}, $(date), $NODES nodes x $PER_NODE ranks x $CPT threads, -geom $GEOM"
  echo "# chroma $CHROMA sha256=$(sha256sum "$CHROMA" | cut -d' ' -f1)"
  echo "# base $BASE sha256=$(sha256sum "$BASE" | cut -d' ' -f1); sets $VARIANTS"
  sed 's/^/# set /' sets.txt
} > RESULTS.txt
cat RESULTS.txt
printf 'set\trc\tsetup_s\tfirst_solve_s\tmean_later_solve_s\titers\tmax_rel_rsd\tprop_total_s\twall_s\tprop_corr_rel_diff\n' > TUNE.tsv

ref=""
while read -r name state file; do
  [ "$state" = ok ] || continue
  log=$RUN_DIR/$name.log
  t0=$SECONDS
  timeout -k 60s "${LIMIT_MIN}m" "${SRUN[@]}" "$CHROMA" -i "$file" -o "$name.out.xml" -l "$name.xmldat" \
    -geom "${GEOM_A[@]}" "${QPHIX_ARGS[@]}" < /dev/null > "$log" 2>&1   # srun forwards stdin: without
  # < /dev/null it swallowed the rest of sets.txt and only the first set ran (job 1366992)
  rc=$?
  wall=$(( SECONDS - t0 ))
  setup=$(grep -a 'multigrid structure setup time' "$log" | awk '{ s += $(NF-1) } END { printf "%.1f", s }') || true
  first=$(grep -a 'QOPMG_LINOP_SOLVER:' "$log" | head -n 1 | sed -n 's/.* time: *\([0-9.]*\).*/\1/p') || true
  later=$(grep -a 'QOPMG_LINOP_SOLVER:' "$log" | tail -n +2 | sed -n 's/.* time: *\([0-9.]*\).*/\1/p' |
    awk '{ s += $1; n++ } END { if (n) printf "%.2f", s / n }') || true
  iters=$(grep -a 'QOPMG_LINOP_SOLVER:' "$log" | sed -n 's/.*iterations: *\([0-9]*\).*/\1/p' | tr '\n' ',' | sed 's/,$//') || true
  rsd=$(grep -a 'QOPMG_LINOP_SOLVER:' "$log" | sed -n 's/.*Relative Rsd: *\([^ ]*\).*/\1/p' |
    awk '{ n++; if ($1 + 0 > m) m = $1 + 0 } END { if (n) printf "%.2e", m }') || true
  total=$(grep -a -m1 'PROPAGATOR: total time' "$log" | sed -n 's/.*= *\([0-9.]*\).*/\1/p') || true
  corr=$(tr '\n' ' ' < "$name.out.xml" 2>/dev/null | grep -o '<prop_corr>[^<]*</prop_corr>' | head -n 1 | sed 's/<[^>]*>//g') || true
  if [ "$rc" -eq 0 ] && grep -q 'CHROMA: ran successfully' "$log" && [ -n "$corr" ]; then
    if [ -z "$ref" ]; then
      ref=$corr; diff="reference"
    else
      diff=$(awk -v a="$ref" -v b="$corr" 'BEGIN { n = split(a, x, " "); m = split(b, y, " ")
        if (n != m || n == 0) { print "BAD"; exit }
        for (i = 1; i <= n; i++) { d = x[i] - y[i]; if (d < 0) d = -d; s = x[i]; if (s < 0) s = -s; r = (s > 0) ? d / s : d; if (r > w) w = r }
        printf "%.2e", w }')
    fi
    line="$name ok: setup ${setup} s, solves first ${first} s / later mean ${later} s, iterations ${iters}, max rel rsd ${rsd}, propagator ${total} s, wall ${wall} s, prop_corr vs reference ${diff}"
  else
    diff=n/a
    line="$name FAIL rc=$rc after ${wall} s; see $log: $(grep -a -v -E 'UCX  WARN|^\[lq3' "$log" | grep -a -i -m3 -E 'error|exception|abort|assert|fault' | tr '\n' ' ')"
  fi
  echo "$line" | tee -a RESULTS.txt
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$rc" "${setup:-}" "${first:-}" "${later:-}" "${iters:-}" \
    "${rsd:-}" "${total:-}" "$wall" "$diff" >> TUNE.tsv
done < sets.txt

echo "---- QOP-MG tuning probe ($RUN_DIR)"
column -t -s $'\t' TUNE.tsv || cat TUNE.tsv
[ -n "$ref" ] || die "no parameter set ran"
exit 0
