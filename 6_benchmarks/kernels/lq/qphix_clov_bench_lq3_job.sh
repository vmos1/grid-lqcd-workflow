#!/bin/bash
#SBATCH --job-name=qphix-clov-bench-lq3
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=test
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=500G
#SBATCH --time=00:30:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/qphix_clov_bench_lq3_%j.log
# =============================================================================================
# qphix_clov_bench_lq3_job.sh -- QPhiX clover Dslash and even-odd clover operator timings on ONE
# lq3 node (2 x 32-core EPYC 9355, SMT off: 64 CPUs), double and single precision, with
# tests/time_clov_noqdp built by qphix_build_lq3_job.sh (the QPhiX our lq3 Chroma links).
# It never submits, cancels or deletes anything.
#
# What is timed (tests/timeClovNoQDP.cc; random gauge field, diagonal clover, no compression):
#   dslash  chi = A^-1 D psi on one checkerboard, 1824 flop per checkerboard site,
#           2 isign x 2 cb x 3 repeats of ITERS calls
#   mmat    M = A - D A^-1 D, the even-odd preconditioned clover operator of Chroma's QPhiX solvers,
#           3696 flop per checkerboard site, 2 isign x 3 repeats of ITERS calls
#   (CASES="dslash mmat cg bicgstab" adds QPhiX's CG and BiCGStab, 5 solves each.)
# Volumes are PER NODE (the whole lattice of the one-node run):
#   G16 G24 G32  16x32x32x32, 24x48x48x48, 32x64x64x64: the node's volume in Grid's Benchmark_usqcd on
#                lq3 (usqcd_clover_lq3_job.sh beside this file: 8 ranks x 8 cores, --mpi 1.2.2.2,
#                L^4 per rank, L = 16, 24, 32). Layout 8x8=1.2.2.2 gives QPhiX the same L^4 per rank.
#   PROD         48x48x48x16: the per-node box of Chroma's 48^3x96 production run (6 nodes x 64 ranks,
#                -geom 2 4 4 12, local 24x12x12x8; QMP numbers ranks x-fastest, so a node's 64
#                consecutive ranks hold 2x4x4x2 rank boxes). Here its T neighbours wrap inside the node;
#                in production two of its eight faces go over InfiniBand.
#   L16 L24 L32  16^4, 24^4, 32^4 per node (not in the default plans); X.Y.Z.T any other box.
# Layouts (ranks x threads per rank; QPhiX -c = threads, -sy 1 -sz 1 since SMT is off):
#   8x8=1.2.2.2   Grid's lq3 benchmark layout and srun line (Slurm's default distribution,
#               --cpu-bind=cores); 8x8@bb the same with block:block
#   64x1=2.4.4.2  Chroma's production layout and srun line (default distribution, which alternates
#               sockets rank by rank), local 24x12x12x8 at PROD; 64x1@bb with block:block (ranks 0-31,
#               the t=0 half, on socket 0)
#   1x64        one process over both sockets, MinCt 2 (QPhiX's dual-socket setting: half the T range
#               per socket), no MPI traffic
#   16x4@bb     one rank per 4-core CCD, block:block (ranks 0-7 on socket 0), geom 1.2.2.4 on G*,
#               1.4.4.1 at PROD
#   2x32        one rank per socket (Slurm places 32-CPU tasks one per socket), geom 1.1.1.2 on G*,
#               1.1.2.1 at PROD
#   Geometries not given are chosen by halving T, Z, Y (largest local extent first, ties to T) before
#   X; DRY_RUN=1 prints every run's geometry, local volume, soalen and ITERS.
#   soalen (QPhiX's x-vector length): SOALENS=max takes the largest that divides local X/2
#   (double 8|4, single 16|8|4); Chroma's double soalen 4 is what PROD 64x1 gets (local X/2 = 12).
#   QPhiX blocking BY=BZ=4, PXY=1, PXYZ=0 = Chroma's (chroma_baseg_cpu.sh).
#
# PLAN_SET picks the default PLAN:
#   main   (default) 8x8=1.2.2.2:G16,G24,G32,PROD  64x1=2.4.4.2:PROD  1x64:G16,G24,PROD
#          16x4@bb:G16,G24,G32,PROD; then the correctness checks. 24 runs, ~15 min.
#   extra  2x32:G16,G24,G32,PROD  8x8@bb=1.2.2.2:G16,G24,G32,PROD  64x1@bb=2.4.4.2:PROD  1x64:G32;
#          no checks. 20 runs, ~15-20 min (1x64 at G32 has minutes of set-up, see below).
# PLAN (priority order: what runs first survives a short job): space-separated items
#   LAYOUT:VOL[,VOL...]   LAYOUT = RxT[@bb|@bc|@bf][=gx.gy.gz.gt], VOL = G16|G24|G32|PROD|L16|L24|L32|X.Y.Z.T
# Every item runs for each precision in PRECS and each soalen of SOALENS. ITERS per run: TARGET_GFLOP
# (d 100, f 200) of Dslash flops per repeat, at least MIN_ITERS: ~0.25 s per repeat at 400/800 GF.
# A time guard skips what no longer fits (RESERVE_SEC kept for the summary); every run has its own
# timeout (RUN_TIMEOUT s). Then, with CHECK=1 and time left, tests/t_clov_dslash (QPhiX vs QDP++ for
# Dslash, A chi - b D psi, M, CG, BiCGStab) for the CHECKS list (prec:soalen:layout:X.Y.Z.T).
#
# Output: runs/2026_12_02_kernels_lq3_qphix/job_<jobid>/
#   NN_<vol>_<prec>_s<S>_<R>x<T>[_<dist>]_g<geom>.log  one per run: ENV, LAUNCH, CMD lines, QPhiX output
#   chk_*.log, manifest.tsv, node_info.txt (lscpu, numactl -H, governor, THP), probe_<layout>.txt
#   (per-rank CPU binding), summary.txt, summary.csv (qphix_clov_summary.sh), copies of both scripts.
# Parse: summary.txt; re-make it anywhere with  bash qphix_clov_summary.sh <run dir>.
#   GF/node = QPhiX "GFLOPS total" (one node). QPhiX's "GFLOPS / node" line divides by MPI ranks.
#
# Submit (after the build job):
#   sbatch --dependency=afterok:<build job id> grid-lqcd-workflow/6_benchmarks/kernels/lq/qphix_clov_bench_lq3_job.sh
#   optional second job: the same with --export=ALL,PLAN_SET=extra
# Plan only, no Slurm needed:  DRY_RUN=1 [PLAN_SET=extra] bash qphix_clov_bench_lq3_job.sh
# Knobs (sbatch --export=ALL,NAME=value,...): PLAN_SET PLAN PRECS SOALENS(max|all|list) CASES BY BZ
#   PXY PXYZ MINCT(auto|n) TARGET_GFLOP_D TARGET_GFLOP_F MIN_ITERS RUN_TIMEOUT RESERVE_SEC CHECK CHECKS
#   QPHIX_BUILD_DIR OUT_ROOT.
# Set-up cost: QPhiX fills the fields with drand48() inside OpenMP loops (336 calls per checkerboard
# site), and all threads of a rank share its one state, so a rank with many threads spends long outside
# the timed loops: 1x64 ~1 min at G24/PROD and several at G32 (estimate); 8x8, 16x4, 64x1 seconds.
# =============================================================================================
set -uo pipefail

ROOT=/lustre2/nplqcd/vayyar/grid_qcd
WF=$ROOT/grid-lqcd-workflow
HERE=$WF/6_benchmarks/kernels/lq
SELF=$HERE/qphix_clov_bench_lq3_job.sh
SUMMARY=$HERE/qphix_clov_summary.sh

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
# PROGRAM (2026-12-04): clover (default, everything above) or wilson: tests/time_dslash_noqdp,
# QPhiX's Wilson Dslash D on one checkerboard (1320 flop per checkerboard site) and the even-odd
# Wilson operator (mmat), same command line and output format; built by qphix_build_lq3_job.sh in
# its own stage (header there). No correctness checks for wilson (t_dslash is not built).
PROGRAM=${PROGRAM:-clover}
case $PROGRAM in
  clover) P_STAGE=qphix-tests-lq3 P_BIN=time_clov_noqdp P_CHECK=t_clov_dslash FLOP_D=1824
          P_OUT=2026_12_02_kernels_lq3_qphix ;;
  wilson) P_STAGE=qphix-tests-lq3-wilson P_BIN=time_dslash_noqdp P_CHECK=t_dslash FLOP_D=1320
          P_OUT=2026_12_04_kernels_lq3_qphix_wilson ;;
  *) die "PROGRAM=$PROGRAM: clover or wilson" ;;
esac
QPHIX_BUILD_DIR=${QPHIX_BUILD_DIR:-$ROOT/builds/$P_STAGE/build-import}
BIN=$QPHIX_BUILD_DIR/tests/$P_BIN
CHECK_BIN=$QPHIX_BUILD_DIR/tests/$P_CHECK
OUT_ROOT=${OUT_ROOT:-$ROOT/runs/$P_OUT}
PLAN_SET=${PLAN_SET:-main}
case $PLAN_SET in
  main)  DEFAULT_PLAN="8x8=1.2.2.2:G16,G24,G32,PROD 64x1=2.4.4.2:PROD 1x64:G16,G24,PROD 16x4@bb:G16,G24,G32,PROD"
         DEFAULT_CHECK=1 ;;
  extra) DEFAULT_PLAN="2x32:G16,G24,G32,PROD 8x8@bb=1.2.2.2:G16,G24,G32,PROD 64x1@bb=2.4.4.2:PROD 1x64:G32"
         DEFAULT_CHECK=0 ;;
  *) die "PLAN_SET=$PLAN_SET: main or extra (or give PLAN)" ;;
esac
PLAN=${PLAN:-$DEFAULT_PLAN}
PRECS=${PRECS:-d f}
SOALENS=${SOALENS:-max}
CASES=${CASES:-dslash mmat}
BY=${BY:-4} BZ=${BZ:-4} PXY=${PXY:-1} PXYZ=${PXYZ:-0} MINCT=${MINCT:-auto}
TARGET_GFLOP_D=${TARGET_GFLOP_D:-100} TARGET_GFLOP_F=${TARGET_GFLOP_F:-200} MIN_ITERS=${MIN_ITERS:-10}
RUN_TIMEOUT=${RUN_TIMEOUT:-420} RESERVE_SEC=${RESERVE_SEC:-90} MIN_RUN_SEC=${MIN_RUN_SEC:-45}
[ "$PROGRAM" = clover ] || DEFAULT_CHECK=0
CHECK=${CHECK:-$DEFAULT_CHECK} CHECK_TIMEOUT=${CHECK_TIMEOUT:-180}
CHECKS=${CHECKS:-d:8:8x8=1.2.2.2:16.16.16.16 d:4:16x4@bb=2.2.2.2:16.16.16.16 f:4:16x4@bb=2.2.2.2:16.16.16.16 f:16:1x64:32.16.16.16}
DRY_RUN=${DRY_RUN:-0}
NODE_CORES=64          # 2 sockets x 32 cores, SMT off (sinfo: 64 CPUs, 1 thread per core)
# The whole node is the job's (--exclusive), so every srun step below picks its own ranks x threads
# shape, as chroma_cpu_debug_job.sh does. Plan rows are joined with the unit separator, not a tab:
# read with a whitespace IFS would merge the empty fields (dist).
SEP=$'\x1f'

for v in BY BZ PXY PXYZ MIN_ITERS RUN_TIMEOUT RESERVE_SEC MIN_RUN_SEC CHECK_TIMEOUT; do
  [[ "${!v}" =~ ^[0-9]+$ ]] || die "$v must be a non-negative integer, got '${!v}'"
done
(( BY > 0 && BZ > 0 )) || die "BY and BZ must be positive"
[[ "$MINCT" =~ ^(auto|[1-9][0-9]*)$ ]] || die "MINCT must be auto or a positive integer, got '$MINCT'"
for c in $CASES; do case $c in dslash|mmat|cg|bicgstab) ;; *) die "CASES: unknown case '$c'" ;; esac; done
for p in $PRECS; do case $p in d|f) ;; *) die "PRECS: d or f, got '$p'" ;; esac; done

# ---- Plan helpers ---------------------------------------------------------------------------------
# Volume token -> D=(X Y Z T)
vol_dims() {
  case $1 in
    G16) D=(16 32 32 32) ;; G24) D=(24 48 48 48) ;; G32) D=(32 64 64 64) ;; PROD) D=(48 48 48 16) ;;
    L16) D=(16 16 16 16) ;; L24) D=(24 24 24 24) ;; L32) D=(32 32 32 32) ;;
    *) [[ $1 =~ ^([1-9][0-9]*)\.([1-9][0-9]*)\.([1-9][0-9]*)\.([1-9][0-9]*)$ ]] || return 1
       D=("${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}" "${BASH_REMATCH[4]}") ;;
  esac
}
# Layout token RxT[@dist][=gx.gy.gz.gt] -> L_R L_T L_DIST L_DISTOPT L_GEOM
parse_layout() {
  local s=$1
  L_GEOM="" L_DIST=""
  if [[ $s == *=* ]]; then L_GEOM=${s#*=}; s=${s%%=*}; fi
  if [[ $s == *@* ]]; then L_DIST=${s#*@}; s=${s%%@*}; fi
  [[ $s =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]] || return 1
  L_R=${BASH_REMATCH[1]} L_T=${BASH_REMATCH[2]}
  case $L_DIST in
    "") L_DISTOPT="" ;; bb) L_DISTOPT=block:block ;; bc) L_DISTOPT=block:cyclic ;; bf) L_DISTOPT=block:fcyclic ;;
    *) return 1 ;;
  esac
  if [ -n "$L_GEOM" ]; then
    [[ $L_GEOM =~ ^[1-9][0-9]*\.[1-9][0-9]*\.[1-9][0-9]*\.[1-9][0-9]*$ ]] || return 1
    L_GEOM=${L_GEOM//./ }
  fi
  return 0
}
# Rank grid for L_R ranks on D: halve T, Z or Y (largest local extent first, ties T > Z > Y) while
# the half stays even and a multiple of the block; X only when nothing else splits. -> G, or REASON.
choose_geom() {
  local -a L=("${D[@]}")
  local n=1 d h best bestlen
  G=(1 1 1 1)
  while (( n < L_R )); do
    (( L_R % (2 * n) == 0 )) || { REASON="$L_R ranks: not a power of 2, give the geom (=gx.gy.gz.gt)"; return 1; }
    best=-1 bestlen=0
    for d in 3 2 1; do
      h=$(( L[d] / 2 ))
      (( L[d] % 4 == 0 )) || continue
      if (( d == 1 && h % BY != 0 )) || (( d == 2 && h % BZ != 0 )); then continue; fi
      if (( L[d] > bestlen )); then best=$d bestlen=${L[d]}; fi
    done
    if (( best < 0 )); then
      (( L[0] % 16 == 0 )) || { REASON="cannot split ${D[*]} into $L_R ranks"; return 1; }
      best=0
    fi
    L[best]=$(( L[best] / 2 )) G[best]=$(( G[best] * 2 )) n=$(( n * 2 ))
  done
}
# Shape checks for layout L_* on D -> G LOC MC, or REASON
check_shape() {
  local d
  (( L_R * L_T <= NODE_CORES )) || { REASON="$L_R x $L_T = $(( L_R * L_T )) > $NODE_CORES cores"; return 1; }
  if [ -n "$L_GEOM" ]; then read -r -a G <<< "$L_GEOM"; else choose_geom || return 1; fi
  (( G[0] * G[1] * G[2] * G[3] == L_R )) || { REASON="geom ${G[*]} is $(( G[0] * G[1] * G[2] * G[3] )) ranks, layout $L_R"; return 1; }
  LOC=()
  for d in 0 1 2 3; do
    (( D[d] % G[d] == 0 )) || { REASON="lattice ${D[*]} does not split by geom ${G[*]}"; return 1; }
    LOC[d]=$(( D[d] / G[d] ))
    (( LOC[d] % 2 == 0 )) || { REASON="odd local extent in ${LOC[*]}"; return 1; }
  done
  (( LOC[1] % BY == 0 )) || { REASON="local Y ${LOC[1]} not a multiple of BY=$BY"; return 1; }
  (( LOC[2] % BZ == 0 )) || { REASON="local Z ${LOC[2]} not a multiple of BZ=$BZ"; return 1; }
  (( (LOC[0] / 2) % 4 == 0 )) || { REASON="local X/2 = $(( LOC[0] / 2 )) holds no whole soalen-4 vector"; return 1; }
  if [ "$MINCT" = auto ]; then
    if (( L_R == 1 && L_T > NODE_CORES / 2 )); then MC=2; else MC=1; fi
  else
    MC=$MINCT
  fi
}
# soalens for precision $1 on LOC under SOALENS -> SL (maybe empty), VALID
pick_soalens() {
  local V cands s nxh=$(( LOC[0] / 2 ))
  case $1 in d) V=8 cands="8 4" ;; f) V=16 cands="16 8 4" ;; esac
  VALID=()
  for s in $cands; do
    (( nxh % s == 0 && BY % (V / s) == 0 )) && VALID+=("$s")
  done
  case $SOALENS in
    max) SL=("${VALID[@]:0:1}") ;;
    all) SL=("${VALID[@]}") ;;
    *) SL=(); for s in $SOALENS; do [[ " ${VALID[*]} " == *" $s "* ]] && SL+=("$s"); done ;;
  esac
}
iters_for() {  # prec -> ITERS
  local tg=$TARGET_GFLOP_D
  [ "$1" = f ] && tg=$TARGET_GFLOP_F
  ITERS=$(awk -v x="${D[0]}" -v y="${D[1]}" -v z="${D[2]}" -v t="${D[3]}" -v tg="$tg" -v mn="$MIN_ITERS" -v fd="$FLOP_D" \
    'BEGIN { f = fd * x * y * z * t / 2; n = int(tg * 1e9 / f + 0.5); if (n < mn) n = mn; print n }')
}

# ---- Expand the plan: one row per run (or SKIP), in priority order ---------------------------------
ROWS=()   # idx type name vol dims prec S R T dist distopt geom local minct iters status note (17 fields)
add_row() { ROWS+=("$(IFS=$SEP; echo "$*")"); }
idx=0
for item in $PLAN; do
  lay=${item%%:*} vols=${item#*:}
  if [ "$lay" = "$item" ] || ! parse_layout "$lay"; then
    idx=$(( idx + 1 )); add_row "$idx" time "bad_item" "-" "-" "-" "-" "-" "-" "" "" "-" "-" "-" "-" SKIP "plan item '$item' unparsable"
    continue
  fi
  for vol in ${vols//,/ }; do
    for prec in $PRECS; do
      if ! vol_dims "$vol"; then
        idx=$(( idx + 1 )); add_row "$idx" time "${vol}_$prec" "$vol" "-" "$prec" "-" "$L_R" "$L_T" "$L_DIST" "$L_DISTOPT" "-" "-" "-" "-" SKIP "unknown volume '$vol'"
        continue
      fi
      dims=$(IFS=x; echo "${D[*]}")
      REASON=""
      if ! check_shape; then
        idx=$(( idx + 1 )); add_row "$idx" time "${vol}_${prec}_${L_R}x${L_T}" "$vol" "$dims" "$prec" "-" "$L_R" "$L_T" "$L_DIST" "$L_DISTOPT" "-" "-" "-" "-" SKIP "$REASON"
        continue
      fi
      geom=$(IFS=.; echo "${G[*]}") loc=$(IFS=x; echo "${LOC[*]}")
      pick_soalens "$prec"
      if (( ${#SL[@]} == 0 )); then
        idx=$(( idx + 1 )); add_row "$idx" time "${vol}_${prec}_${L_R}x${L_T}" "$vol" "$dims" "$prec" "-" "$L_R" "$L_T" "$L_DIST" "$L_DISTOPT" "$geom" "$loc" "$MC" "-" SKIP "no soalen of '$SOALENS' fits local X/2 = $(( LOC[0] / 2 )) (valid: ${VALID[*]:-none})"
        continue
      fi
      iters_for "$prec"
      for S in "${SL[@]}"; do
        idx=$(( idx + 1 ))
        name=$(printf '%02d_%s_%s_s%s_%sx%s%s_g%s' "$idx" "$vol" "$prec" "$S" "$L_R" "$L_T" "${L_DIST:+_$L_DIST}" "$geom")
        add_row "$idx" time "$name" "$vol" "$dims" "$prec" "$S" "$L_R" "$L_T" "$L_DIST" "$L_DISTOPT" "$geom" "$loc" "$MC" "$ITERS" PLANNED ""
      done
    done
  done
done
CHK_ROWS=()
add_chk() { CHK_ROWS+=("$(IFS=$SEP; echo "$*")"); }
if [ "$CHECK" = 1 ]; then
  for spec in $CHECKS; do
    IFS=: read -r cprec cS clay cvol <<< "$spec"
    REASON=""
    case $cprec in d|f) ;; *) add_chk chk check chk_bad "${cvol:--}" - "$cprec" "$cS" - - "" "" - - - - SKIP "check '$spec': precision d or f"; continue ;; esac
    if [ -z "$cvol" ] || ! parse_layout "$clay" || ! vol_dims "$cvol" || ! check_shape; then
      add_chk chk check chk_bad "${cvol:--}" - "$cprec" "$cS" - - "" "" - - - - SKIP "check '$spec': ${REASON:-unparsable}"
      continue
    fi
    pick_soalens "$cprec"
    if [[ " ${VALID[*]} " != *" $cS "* ]]; then
      add_chk chk check chk_bad "$cvol" - "$cprec" "$cS" - - "" "" - - - - SKIP "check '$spec': soalen $cS not valid here (valid: ${VALID[*]:-none})"
      continue
    fi
    geom=$(IFS=.; echo "${G[*]}") loc=$(IFS=x; echo "${LOC[*]}") dims=$(IFS=x; echo "${D[*]}")
    add_chk chk check "chk_${cprec}_s${cS}_${L_R}x${L_T}${L_DIST:+_$L_DIST}_g$geom" "$cvol" "$dims" "$cprec" "$cS" \
      "$L_R" "$L_T" "$L_DIST" "$L_DISTOPT" "$geom" "$loc" "$MC" - PLANNED ""
  done
fi

print_plan() {
  printf '%-4s %-34s %-12s %-4s %-3s %-7s %-6s %-8s %-11s %-5s %-6s %s\n' idx name dims prec S layout dist geom local minct iters status
  local r f
  for r in "${ROWS[@]}" "${CHK_ROWS[@]}"; do
    IFS=$SEP read -r -a f <<< "$r"
    printf '%-4s %-34s %-12s %-4s %-3s %-7s %-6s %-8s %-11s %-5s %-6s %s %s\n' "${f[0]}" "${f[2]}" "${f[4]}" "${f[5]}" "${f[6]}" \
      "${f[7]}x${f[8]}" "${f[9]:--}" "${f[11]}" "${f[12]}" "${f[13]}" "${f[14]}" "${f[15]}" "${f[16]:-}"
  done
}
ENV_LINE="ENV PROGRAM=$PROGRAM BIN=$BIN QPHIX_BUILD_DIR=$QPHIX_BUILD_DIR PLAN_SET=$PLAN_SET PLAN='$PLAN' PRECS='$PRECS' SOALENS='$SOALENS' CASES='$CASES' BY=$BY BZ=$BZ PXY=$PXY PXYZ=$PXYZ MINCT=$MINCT TARGET_GFLOP_D=$TARGET_GFLOP_D TARGET_GFLOP_F=$TARGET_GFLOP_F MIN_ITERS=$MIN_ITERS RUN_TIMEOUT=$RUN_TIMEOUT RESERVE_SEC=$RESERVE_SEC CHECK=$CHECK CHECKS='$CHECKS'"
if [ "$DRY_RUN" = 1 ]; then
  echo "$ENV_LINE"
  print_plan
  n_run=0; for r in "${ROWS[@]}"; do [[ $r == *${SEP}PLANNED${SEP}* ]] && n_run=$(( n_run + 1 )); done
  echo "planned timing runs: $n_run, checks: ${#CHK_ROWS[@]} (dry run: nothing executed)"
  exit 0
fi

# ---- Environment, binary, run dir ---------------------------------------------------------------------
[ -n "${SLURM_JOB_ID:-}" ] || die "runs only inside a Slurm job (sbatch $SELF), or DRY_RUN=1 for the plan"
LQ_TARGET=cpu source "$WF/machines/lq.sh" || die "sourcing machines/lq.sh (LQ_TARGET=cpu) failed"
set -u
[ -x "$BIN" ] || die "no $BIN: run qphix_build_lq3_job.sh first"
LDD_OUT=$(ldd "$BIN" 2>&1) || die "ldd failed on $BIN: $LDD_OUT"
if grep -q 'not found' <<< "$LDD_OUT"; then grep 'not found' <<< "$LDD_OUT" >&2; die "unresolved libraries for $BIN on $(hostname)"; fi
LIBMPI=$(grep -o -m1 '/[^ ]*libmpi\.so[^ ]*' <<< "$LDD_OUT" || true)
case $LIBMPI in "$LQ_CPU_MPI_ROOT"/lib/*) ;; *) die "$BIN loads libmpi from '$LIBMPI', expected $LQ_CPU_MPI_ROOT/lib" ;; esac
BIN_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
OMPI_VERSION=$(mpirun --version 2>&1 | sed -n 1p)

RUN_DIR=$OUT_ROOT/job_$SLURM_JOB_ID
[ -e "$RUN_DIR" ] && die "$RUN_DIR exists"
mkdir -p "$RUN_DIR" || die "cannot create $RUN_DIR"
cp "$SELF" "$SUMMARY" "$RUN_DIR/"
MANIFEST=$RUN_DIR/manifest.tsv
printf '#idx\ttype\tname\tvol\tdims\tprec\tsoalen\tranks\tthreads\tdist\tgeom\tlocal\tby\tbz\tpxy\tminct\titers\tstatus\trc\tsecs\tlog\tnote\n' > "$MANIFEST"
record() {  # row fields (17, as in ROWS) + status rc secs log note -> manifest line (tab-separated)
  local -a f
  IFS=$SEP read -r -a f <<< "$1"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${f[0]}" "${f[1]}" "${f[2]}" "${f[3]}" "${f[4]}" "${f[5]}" "${f[6]}" "${f[7]}" "${f[8]}" "${f[9]:-}" \
    "${f[11]}" "${f[12]}" "$BY" "$BZ" "$PXY" "${f[13]}" "${f[14]}" "$2" "$3" "$4" "$5" "$6" >> "$MANIFEST"
}

# Time left in this job, from squeue's %L ([D-]HH:MM:SS or MM:SS), in seconds.
job_left_sec() {
  local l p s=0
  l=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null) || return 1
  case $l in *-*) s=$(( ${l%%-*} * 86400 )); l=${l#*-} ;; esac
  IFS=: read -r -a p <<< "$l"
  case ${#p[@]} in
    3) s=$(( s + 10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]} )) ;;
    2) s=$(( s + 10#${p[0]} * 60 + 10#${p[1]} )) ;;
    *) return 1 ;;
  esac
  echo "$s"
}
LEFT=$(job_left_sec) || LEFT=$(( 29 * 60 ))
DEADLINE=$(( $(date +%s) + LEFT ))

{
  echo "host $(hostname)  kernel $(uname -r)  $(date)  job $SLURM_JOB_ID"
  lscpu
  echo; numactl -H 2>&1 || echo "(no numactl)"
  echo
  for f in /sys/devices/system/cpu/cpufreq/boost /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor \
           /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq \
           /sys/kernel/mm/transparent_hugepage/enabled; do
    [ -r "$f" ] && echo "$f: $(cat "$f")"
  done
  grep -E '^(MemTotal|MemFree|HugePages_Total)' /proc/meminfo
} > "$RUN_DIR/node_info.txt" 2>&1
echo "$ENV_LINE" | tee "$RUN_DIR/env.txt"
echo "=== QPhiX $PROGRAM benchmark ($P_BIN): job $SLURM_JOB_ID on $(hostname), $(date), ${LEFT}s left, run dir $RUN_DIR"
echo "    bin $BIN sha256=$BIN_SHA libmpi=$LIBMPI ($OMPI_VERSION)"
echo "    node: $(lscpu | sed -n 's/^Model name: *//p' | head -1); $(lscpu | grep -E '^(Socket\(s\)|NUMA node\(s\))' | tr -s ' ' | tr '\n' ' ')"
print_plan

declare -A PROBED=()
probe_layout() {  # SRUN array set; key $1
  local key=$1 f=$RUN_DIR/probe_$1.txt
  [ -n "${PROBED[$key]:-}" ] && return 0
  PROBED[$key]=1
  local P='printf "rank=%s host=%s cpus=%s %s\n" "$SLURM_PROCID" "$(hostname -s)" "$(taskset -cp $$ | cut -d: -f2 | tr -d " ")" "$(numactl --show 2>/dev/null | grep -E "^(nodebind|membind)" | tr "\n" " ")"'
  timeout -k 10s 120s "${SRUN[@]}" bash -c "$P" 2>&1 | sort -t= -k2,2n > "$f"
  echo "    probe $key: $(grep -c '^rank=' "$f") ranks; $(head -1 "$f"); ...; $(tail -1 "$f")"
}

run_row() {  # $1 = row; runs it, records it
  local row=$1 f
  IFS=$SEP read -r -a f <<< "$row"
  local idx=${f[0]} name=${f[2]} vol=${f[3]} dims=${f[4]} prec=${f[5]} S=${f[6]} R=${f[7]} T=${f[8]}
  local dist=${f[9]:-} distopt=${f[10]:-} geom=${f[11]} loc=${f[12]} mc=${f[13]} iters=${f[14]}
  local log=$RUN_DIR/$name.log now left tmo rc t0 secs status note
  now=$(date +%s); left=$(( DEADLINE - now ))
  tmo=$(( left - RESERVE_SEC )); (( tmo > RUN_TIMEOUT )) && tmo=$RUN_TIMEOUT
  if (( tmo < MIN_RUN_SEC )); then
    record "$row" SKIP - 0 - "out of job time (${left}s left)"; echo "[$idx] $name: SKIP, ${left}s left"; return
  fi
  SRUN=(srun --mpi=pmix --nodes=1 --ntasks="$R" --ntasks-per-node="$R" --cpus-per-task="$T" --cpu-bind=cores --kill-on-bad-exit=1)
  [ -n "$distopt" ] && SRUN+=(--distribution="$distopt")
  export OMP_NUM_THREADS=$T OMP_PLACES=cores OMP_PROC_BIND=close
  probe_layout "${R}x${T}${dist:+_$dist}"
  local -a d g args
  IFS=x read -r -a d <<< "$dims"
  IFS=. read -r -a g <<< "$geom"
  if [ "${f[1]}" = check ]; then
    args=(-x "${d[0]}" -y "${d[1]}" -z "${d[2]}" -t "${d[3]}" -by "$BY" -bz "$BZ" -pxy "$PXY" -pxyz "$PXYZ"
          -minct "$mc" -c "$T" -sy 1 -sz 1 -prec "$prec" -soalen "$S" -geom "${g[@]}")
    local exe=$CHECK_BIN
    (( tmo > CHECK_TIMEOUT )) && tmo=$CHECK_TIMEOUT
  else
    args=(-x "${d[0]}" -y "${d[1]}" -z "${d[2]}" -t "${d[3]}" -by "$BY" -bz "$BZ" -pxy "$PXY" -pxyz "$PXYZ"
          -minct "$mc" -c "$T" -sy 1 -sz 1 -prec "$prec" -soalen "$S" -geom "${g[@]}" -i "$iters")
    local c; for c in $CASES; do args+=("-$c"); done
    local exe=$BIN
  fi
  {
    echo "ENV name=$name vol=$vol dims=$dims prec=$prec soalen=$S layout=${R}x${T} dist=${distopt:-slurm-default} geom=$geom local=$loc by=$BY bz=$BZ pxy=$PXY pxyz=$PXYZ minct=$mc iters=$iters cases='$CASES' OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PLACES=$OMP_PLACES OMP_PROC_BIND=$OMP_PROC_BIND"
    echo "LAUNCH host=$(hostname) jobid=$SLURM_JOB_ID launcher=srun ranks=$R threads=$T bin=$exe bin_sha256=$(sha256sum "$exe" | cut -d' ' -f1) libmpi=$LIBMPI ompi=\"$OMPI_VERSION\" pml=${OMPI_MCA_pml:-unset} osc=${OMPI_MCA_osc:-unset} ucx_net=${UCX_NET_DEVICES:-unset} timeout=${tmo}s"
    printf 'CMD '; printf '%q ' timeout -k 30s "${tmo}s" "${SRUN[@]}" "$exe" "${args[@]}"; echo
  } > "$log"
  t0=$(date +%s)
  timeout -k 30s "${tmo}s" "${SRUN[@]}" "$exe" "${args[@]}" >> "$log" 2>&1
  rc=$?
  secs=$(( $(date +%s) - t0 ))
  echo "exit=$rc seconds=$secs" >> "$log"
  note=""
  if [ "${f[1]}" = check ]; then
    if [ "$rc" -eq 0 ] && grep -q -E '^ *0 Tests Failed' "$log"; then status=PASS; else status=FAIL; fi
    note=$(grep -E 'Tests Succeeded|Tests Failed on' "$log" | tr -s ' ' | tr '\n' ' ')
    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then note="timeout after ${tmo}s; $note"; fi
    [ "$status" = FAIL ] && [ -z "$note" ] && note="exit $rc"
  else
    local want=0 got c
    for c in $CASES; do case $c in dslash) want=$(( want + 12 )) ;; mmat) want=$(( want + 6 )) ;; esac; done
    got=$(grep -c 'GFLOPS total' "$log")
    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then status=TIMEOUT note="timeout after ${tmo}s, $got of $want timings"
    elif [ "$rc" -ne 0 ]; then status=FAIL note="exit $rc, $got of $want timings"
    elif [ "$got" -ne "$want" ]; then status=INCOMPLETE note="$got of $want timings"
    else status=ok
    fi
  fi
  record "$row" "$status" "$rc" "$secs" "$name.log" "$note"
  printf '[%s] %s: %s in %ss %s\n' "$idx" "$name" "$status" "$secs" "$(awk '
      /Timing on cb=/ { s = "dslash" } /Timing M:/ { s = "mmat" }
      /GFLOPS total/ { for (i = 1; i <= NF; i++) if ($i == "Performance:") v = $(i + 1) + 0; if (v > b[s]) b[s] = v }
      END { for (k in b) printf "%s best %.1f GF  ", k, b[k] }' "$log")$note"
}

# ---- Timing runs, then checks, then the summary ------------------------------------------------------
n_ok=0
for row in "${ROWS[@]}"; do
  if [[ $row == *${SEP}SKIP${SEP}* ]]; then
    IFS=$SEP read -r -a f <<< "$row"
    record "$row" SKIP - 0 - "${f[16]:-}"
    echo "[${f[0]}] ${f[2]}: SKIP, ${f[16]:-}"
    continue
  fi
  run_row "$row"
  [ "$(tail -1 "$MANIFEST" | cut -f18)" = ok ] && n_ok=$(( n_ok + 1 ))
done
if [ "$CHECK" = 1 ]; then
  if [ -x "$CHECK_BIN" ]; then
    echo "==== correctness checks ($(date +%T))"
    for row in "${CHK_ROWS[@]}"; do
      if [[ $row == *${SEP}SKIP${SEP}* ]]; then IFS=$SEP read -r -a f <<< "$row"; record "$row" SKIP - 0 - "${f[16]:-}"; continue; fi
      run_row "$row"
    done
  else
    echo "==== no $CHECK_BIN (optional target not built): checks skipped"
  fi
fi
echo
echo "==== summary ($(date +%T))"
bash "$SUMMARY" "$RUN_DIR"
echo
echo "=== done $(date): $n_ok timing runs ok; run dir $RUN_DIR"
[ "$n_ok" -gt 0 ] || exit 1
