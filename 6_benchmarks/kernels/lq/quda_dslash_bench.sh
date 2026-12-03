#!/usr/bin/env bash
# quda_dslash_bench.sh -- QUDA dslash_test Wilson / Wilson-clover kernel benchmark on lq2 (4 x A100-SXM4-80GB
# per node). Run inside an allocation by the job wrappers beside it:
#   quda_dslash_lq2_node_job.sh  SUITE=node  1 node:  1 GPU and 4 GPUs (1.1.2.2) at L^4 per GPU, L = 16 24 32
#   quda_dslash_lq2_48_job.sh    SUITE=48    4 nodes: 16 GPUs, 48^3x96 as 1.2.2.4 (48x24x24x24 per GPU)
# DRY_RUN=1 prints the case list and the srun lines, anywhere (login node included), and runs nothing.
#
# Binary: builds/quda-tests-lq2/build/tests/dslash_test (build_quda_tests_lq2_job.sh): QUDA b6998853, the
# lq2 production Chroma's QUDA source and toolchain, native MPI comms.
#
# What one case is: one srun step of dslash_test, one rank per GPU, whole nodes, the launch of the lq2
# Chroma runs (chroma_baseg_mds.sh): srun --mpi=pmix --cpu-bind=none, every GPU visible to every rank,
# CUDA_DEVICE_ORDER=PCI_BUS_ID, a numactl wrapper binding local rank L to the NUMA domain of GPU L; QUDA
# picks GPU L itself (its device = rank on the node). Ranks are placed x fastest (--rank-order row), as
# QMP (Chroma) and Grid number them. gompi Open MPI 4.1.5 + UCX, QUDA_ENABLE_GDR=1 as the lq2 Chroma
# environment (env_chroma_lq.sh, CHROMA_STACK=gpu-lq2); its QDP-JIT memory settings (managed memory on,
# device pool off) are left out here, so QUDA runs with its defaults.
# Inside dslash_test (tests/dslash_test_utils.h, run_test): a hot (random SU(3)) gauge field, a random clover
# field near the identity (QUDA's default, positive definite; dynamic clover inverse as in production), one
# warm-up call that autotunes every kernel (tune cache in RUN_DIR/quda_resource), then NITER timed calls
# between two CUDA events. It prints per rank 0: "us per kernel call", flops and bytes per site, "GFLOPS ="
# (rank 0's flops / rank 0's time = per GPU), "GBYTES =", and the halo bandwidth. Timed results are
# therefore post-tuning in a single run.
# Operators (--test; clover cases use --matpc odd-odd-asym, Chroma's and our HMC's preconditioning;
# wilson uses odd-odd, since QUDA's Wilson PC operator rejects the asymmetric types):
#   wilson:Dslash        hopping term D_eo on one parity (Grid Benchmark_usqcd's "Wilson" column, Dhop EO)
#   clover:Dslash        A^-1 D_eo, the clover-preconditioned hopping term on one parity (one fused kernel)
#   clover:MatPC         M_pc = A_oo - kappa^2 D_oe A^-1_ee D_eo (2 fused kernels): the HMC solver operator
#   clover:Mat           full unpreconditioned M (one fused kernel; Grid's "WilsonCloverM" column)
#   clover:MatPCDagMatPC M_pc^dag M_pc, what CG applies (= 2 MatPC); extra pass
# Precisions single, double, half (single first: Grid's Benchmark_usqcd is fp32); gauge reconstruct 18
# (no compression, as Grid), recon 12 for wilson:Dslash and clover:MatPC in an extra pass.
# Verification against QUDA's host reference only at the smallest volume (VERIFY_LOCALS), where it is cheap.
# Order = priority: base cases, then extras; a time guard starts no case with less than RESERVE_S left
# (job end from SLURM_JOB_END_TIME or squeue) and every srun step gets --time, so the summary is always
# written (also on SIGTERM).
# Output: RUN_DIR = OUT_ROOT/<suite>_<jobid>/: cases/<case>.log, summary.csv, summary.txt, env.txt,
# probe.out, quda_resource/ (tune cache); summary rows also appended to OUT_ROOT/summary_all.csv.
# GF/s columns: per GPU = dslash_test's GFLOPS (QUDA's own flop count, rank 0); total = per GPU x ranks;
# per node = total / nodes. us/call and flops/site are there to renormalise to another flop convention.
#
# Knobs (environment; defaults per suite in parentheses):
#   PRECS ("single double half")  RECON (18)  OPS ("wilson:Dslash clover:Dslash clover:MatPC clover:Mat")
#   EXTRA_OPS ("clover:MatPCDagMatPC", at RECON)  EXTRA_RECON (12)  EXTRA_RECON_OPS ("wilson:Dslash clover:MatPC")
#   LAYOUTS (node: "1:1.1.1.1 4:1.1.2.2"; 48: "16:1.2.2.4")  ranks:gridX.Y.Z.T
#   LOCALS  (node: "16.16.16.16 24.24.24.24 32.32.32.32"; 48: "48.24.24.24")  per-GPU X.Y.Z.T
#   VERIFY_LOCALS (node: "16.16.16.16"; 48: none)  NITER_REF (1000 calls at 32^4 per GPU; scaled by
#   32^4/V_local into [NITER_MIN 1000, NITER_MAX 10000])  MASS (-0.2416)  CSW (1.20536588031793)
#   RANK_ORDER (row)  STEP_MIN (4, minutes per srun step)  RESERVE_S (90)  QUDA_ENABLE_GDR (1)
#   OUT_ROOT (runs/2026_12_02_kernels_lq2_quda)  DTEST (the binary)  Set EXTRA_OPS / EXTRA_RECON to none to drop.
set -uo pipefail

ROOT=/lustre2/nplqcd/vayyar/grid_qcd
WORKFLOW=$ROOT/grid-lqcd-workflow
HERE=$WORKFLOW/6_benchmarks/kernels/lq
SELF=$HERE/quda_dslash_bench.sh

SUITE=${SUITE:-node}
DRY_RUN=${DRY_RUN:-0}
STAGE=${STAGE:-$ROOT/builds/quda-tests-lq2}
DTEST=${DTEST:-$STAGE/build/tests/dslash_test}
OUT_ROOT=${OUT_ROOT:-$ROOT/runs/2026_12_02_kernels_lq2_quda}
GPUS_PER_NODE=4
CPT=${SLURM_CPUS_PER_TASK:-16}
WANT_LIBMPI=/srv/software/el8/x86_64/eb/OpenMPI/4.1.5-GCC-12.3.0/lib/libmpi.so.40

die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
now()  { date '+%Y-%m-%d %H:%M:%S %Z'; }

case $SUITE in
  node)
    LAYOUTS=${LAYOUTS:-"1:1.1.1.1 4:1.1.2.2"}
    LOCALS=${LOCALS:-"16.16.16.16 24.24.24.24 32.32.32.32"}
    VERIFY_LOCALS=${VERIFY_LOCALS:-"16.16.16.16"}
    ;;
  48)
    LAYOUTS=${LAYOUTS:-"16:1.2.2.4"}
    LOCALS=${LOCALS:-"48.24.24.24"}
    VERIFY_LOCALS=${VERIFY_LOCALS:-none}
    ;;
  *) die "SUITE=$SUITE: node or 48" ;;
esac
PRECS=${PRECS:-"single double half"}
RECON=${RECON:-18}
OPS=${OPS:-"wilson:Dslash clover:Dslash clover:MatPC clover:Mat"}
EXTRA_OPS=${EXTRA_OPS:-"clover:MatPCDagMatPC"}
EXTRA_RECON=${EXTRA_RECON:-12}
EXTRA_RECON_OPS=${EXTRA_RECON_OPS:-"wilson:Dslash clover:MatPC"}
MASS=${MASS:--0.2416}
CSW=${CSW:-1.20536588031793}
RANK_ORDER=${RANK_ORDER:-row}
NITER_REF=${NITER_REF:-1000}
NITER_MIN=${NITER_MIN:-1000}
NITER_MAX=${NITER_MAX:-10000}
STEP_MIN=${STEP_MIN:-4}
RESERVE_S=${RESERVE_S:-90}

# ---- case list, in priority order -------------------------------------------------------------------
# One case: ranks|grid|local|prec|recon|dslash|test|matpc|verify
CASES=()
add_cases() {   # $1 ops, $2 recon
  local prec layout lcl op ranks grid dtype tst matpc verify
  for prec in $PRECS; do
    for layout in $LAYOUTS; do
      ranks=${layout%%:*}
      grid=${layout#*:}
      for lcl in $LOCALS; do
        verify=0
        [[ " $VERIFY_LOCALS " == *" $lcl "* ]] && verify=1
        for op in $1; do
          dtype=${op%%:*}
          tst=${op#*:}
          case $dtype in
            wilson) matpc=odd-odd ;;
            clover) matpc=odd-odd-asym ;;
            *) die "OPS entry $op: dslash type wilson or clover" ;;
          esac
          CASES+=("$ranks|$grid|$lcl|$prec|$2|$dtype|$tst|$matpc|$verify")
        done
      done
    done
  done
}
add_cases "$OPS" "$RECON"
N_BASE=${#CASES[@]}
[[ "$EXTRA_OPS" != none ]] && add_cases "$EXTRA_OPS" "$RECON"
[[ "$EXTRA_RECON" != none && "$EXTRA_RECON_OPS" != none ]] && add_cases "$EXTRA_RECON_OPS" "$EXTRA_RECON"

prod() { local p=1 x; for x in "$@"; do p=$(( p * x )); done; echo "$p"; }

# Checks of the layouts and volumes before anything runs.
MAX_NODES=0
for layout in $LAYOUTS; do
  ranks=${layout%%:*}
  IFS=. read -r gx gy gz gt <<< "${layout#*:}"
  [[ "$ranks" =~ ^[0-9]+$ && "$gx$gy$gz$gt" =~ ^[0-9]+$ ]] || die "LAYOUTS entry $layout: ranks:gx.gy.gz.gt"
  (( $(prod "$gx" "$gy" "$gz" "$gt") == ranks )) || die "LAYOUTS entry $layout: grid volume is not $ranks"
  npn=$(( ranks < GPUS_PER_NODE ? ranks : GPUS_PER_NODE ))
  (( ranks % npn == 0 )) || die "LAYOUTS entry $layout: $ranks ranks do not fill whole nodes of $GPUS_PER_NODE"
  (( ranks / npn > MAX_NODES )) && MAX_NODES=$(( ranks / npn ))
done
for lcl in $LOCALS; do
  IFS=. read -r lx ly lz lt <<< "$lcl"
  for v in "$lx" "$ly" "$lz" "$lt"; do
    [[ "$v" =~ ^[0-9]+$ ]] && (( v % 2 == 0 )) || die "LOCALS entry $lcl: four even extents X.Y.Z.T"
  done
done

niter_for() {   # NITER_REF x 32^4 / V_local, rounded to 100, clamped
  local v n
  v=$(prod ${1//./ })
  n=$(( (NITER_REF * 1048576 / v + 50) / 100 * 100 ))
  (( n < NITER_MIN )) && n=$NITER_MIN
  (( n > NITER_MAX )) && n=$NITER_MAX
  echo "$n"
}

case_id() {   # from the fields of a case
  printf '%sgpu_g%s_l%s_%s_rec%s_%s_%s' "$1" "$2" "$3" "$4" "$5" "$6" "$7"
}

# Fills ARGS (dslash_test arguments) and SRUN (the srun line) for case $1, with step limit $2 minutes.
ARGS=() SRUN=() CASE_ID="" NITER=0 NODES=0 NPN=0
build_case() {
  local ranks grid lcl prec recon dtype tst matpc verify lx ly lz lt gx gy gz gt filter
  IFS='|' read -r ranks grid lcl prec recon dtype tst matpc verify <<< "$1"
  IFS=. read -r lx ly lz lt <<< "$lcl"
  IFS=. read -r gx gy gz gt <<< "$grid"
  NPN=$(( ranks < GPUS_PER_NODE ? ranks : GPUS_PER_NODE ))
  NODES=$(( ranks / NPN ))
  NITER=$(niter_for "$lcl")
  CASE_ID=$(case_id "$ranks" "$grid" "$lcl" "$prec" "$recon" "$dtype" "$tst")
  filter=DslashTest.benchmark
  [[ "$verify" == 1 ]] && filter+=":DslashTest.verify"
  ARGS=(--dslash-type "$dtype" --test "$tst" --matpc "$matpc" --prec "$prec" --recon "$recon"
        --dim "$lx" "$ly" "$lz" "$lt" --gridsize "$gx" "$gy" "$gz" "$gt" --rank-order "$RANK_ORDER"
        --mass "$MASS" --niter "$NITER")
  [[ "$dtype" == clover ]] && ARGS+=(--clover-csw "$CSW")
  ARGS+=("--gtest_filter=$filter" --gtest_color=no)
  SRUN=(srun --mpi=pmix --nodes="$NODES" --ntasks="$ranks" --ntasks-per-node="$NPN" --cpus-per-task="$CPT"
        --gpus-per-node="$GPUS_PER_NODE" --cpu-bind=none --kill-on-bad-exit=1 --time="$2"
        --chdir="${RUN_DIR:-RUN_DIR}" "${BIND:-RUN_DIR/bind_numa}" "$DTEST" "${ARGS[@]}")
}

if [[ "$DRY_RUN" == 1 ]]; then
  printf 'DRY_RUN suite=%s: %d cases (%d base, %d extra), up to %d node(s); binary %s (%s)\n' "$SUITE" "${#CASES[@]}" \
    "$N_BASE" "$(( ${#CASES[@]} - N_BASE ))" "$MAX_NODES" "$DTEST" "$([[ -x "$DTEST" ]] && echo present || echo 'not built yet')"
  i=0
  for c in "${CASES[@]}"; do
    i=$(( i + 1 ))
    build_case "$c" "$STEP_MIN"
    printf '%3d %s niter=%s verify=%s\n    ' "$i" "$CASE_ID" "$NITER" "${c##*|}"
    printf '%q ' "${SRUN[@]}"
    printf '\n'
  done
  exit 0
fi

# ---- run --------------------------------------------------------------------------------------------
[[ -n "${SLURM_JOB_ID:-}" ]] || die "runs only inside a Slurm allocation (the job wrappers); DRY_RUN=1 lists the cases"
[[ -x "$DTEST" ]] || die "no executable $DTEST (build it with build_quda_tests_lq2_job.sh)"
(( ${SLURM_JOB_NUM_NODES:-1} >= MAX_NODES )) || die "LAYOUTS need $MAX_NODES nodes, the job has ${SLURM_JOB_NUM_NODES:-1}"

RUN_DIR=$OUT_ROOT/${SUITE}_${SLURM_JOB_ID}
[[ -e "$RUN_DIR" ]] && die "$RUN_DIR exists"
mkdir -p "$RUN_DIR/cases" "$RUN_DIR/quda_resource" || die "cannot create $RUN_DIR"
LOG_ENV=$RUN_DIR/env.txt
CSV=$RUN_DIR/summary.csv
CSV_HEADER="case,suite,nodes,ranks,grid,local,global,dslash,test,matpc,prec,recon,niter,us_per_call,gflops_per_gpu,gflops_total,gflops_per_node,gbytes_per_gpu,flops_per_site,bytes_per_site,halo_gbs_gpu,verify,verify_l2dev,rc,wall_s,log"
printf '%s\n' "$CSV_HEADER" > "$CSV"

# Environment: machines/lq.sh's gpu stack (gompi), the one the binary was built with.
LQ_TARGET=gpu LQ_MPI_STACK=gompi source "$WORKFLOW/machines/lq.sh" || die "machines/lq.sh (gpu, gompi) failed"
export OMP_NUM_THREADS=$CPT
export QUDA_RESOURCE_PATH=$RUN_DIR/quda_resource
export QUDA_ENABLE_GDR=${QUDA_ENABLE_GDR:-1}

# Job end, for the time guard.
END_TS=${SLURM_JOB_END_TIME:-}
if [[ -z "$END_TS" ]]; then
  END_TS=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)" +%s 2>/dev/null || true)
fi
secs_left() { if [[ -n "$END_TS" ]]; then echo $(( END_TS - $(date +%s) )); else echo 999999; fi; }

# Preflight on this (GPU) node: libraries, GPUs, NUMA map, the binary starts.
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: not a GPU node ($(hostname))"
command -v numactl >/dev/null 2>&1 || die "numactl not found on $(hostname)"
LDD_OUT=$(ldd "$DTEST" 2>&1)
printf '%s\n' "$LDD_OUT" > "$RUN_DIR/ldd_dslash_test.txt"
LIBMPI=$(awk '$1 == "libmpi.so.40" {print $3}' <<< "$LDD_OUT")
[[ "$LIBMPI" == "$WANT_LIBMPI" ]] || die "dslash_test loads libmpi.so.40 from '$LIBMPI', want $WANT_LIBMPI"
LIBCUDA=$(awk '$1 == "libcuda.so.1" {print $3}' <<< "$LDD_OUT")
case $LIBCUDA in
  */stubs/*|"${CUDA_HOME:-/nonexistent}"/*) die "dslash_test loads libcuda.so.1 from $LIBCUDA (a toolkit stub)" ;;
  /*) ;;
  *) die "libcuda.so.1 does not resolve on $(hostname) ('$LIBCUDA')" ;;
esac
grep -q 'not found' <<< "$LDD_OUT" && die "unresolved libraries: $(grep 'not found' <<< "$LDD_OUT" | xargs)"
"$DTEST" --help > "$RUN_DIR/dslash_test_help.txt" 2>&1 || warn "dslash_test --help exited $? ($RUN_DIR/dslash_test_help.txt)"
grep -q -- '--gridsize' "$RUN_DIR/dslash_test_help.txt" || die "dslash_test --help printed no option list ($RUN_DIR/dslash_test_help.txt)"

GPUS=() NUMAS=()
while IFS=, read -r idx bus; do
  idx=${idx// /}
  bus=$(tr 'A-F' 'a-f' <<< "${bus// /}")
  numa=$(cat "/sys/bus/pci/devices/${bus#0000}/numa_node" 2>/dev/null) || die "no NUMA node in sysfs for GPU $idx ($bus)"
  [[ "$numa" =~ ^[0-9]+$ ]] || die "GPU $idx ($bus) has NUMA node '$numa'"
  GPUS+=("$idx") NUMAS+=("$numa")
done < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader)
(( ${#GPUS[@]} == GPUS_PER_NODE )) || die "$(hostname) shows ${#GPUS[@]} GPUs, want $GPUS_PER_NODE"

BIND=$RUN_DIR/bind_numa
{
  printf '%s\n' '#!/bin/bash' \
    '# srun local rank L -> NUMA domain of GPU L; every GPU stays visible (QUDA takes device L = rank on the' \
    '# node, and needs the peers for P2P). Written by quda_dslash_bench.sh (lq2 nodes are identical).' \
    "RANK_NUMA=(${NUMAS[*]})" \
    'L=${SLURM_LOCALID:?bind_numa: not started by srun}' \
    'export CUDA_DEVICE_ORDER=PCI_BUS_ID' \
    'exec numactl -N "${RANK_NUMA[$L]}" -m "${RANK_NUMA[$L]}" "$@"'
} > "$BIND"
chmod +x "$BIND"

# Binding probe over the largest layout: every rank starts, sees all GPUs, sits on its GPU's NUMA domain.
PROBE_RANKS=$(( MAX_NODES * GPUS_PER_NODE ))
timeout -k 10s 3m srun --mpi=pmix --nodes="$MAX_NODES" --ntasks="$PROBE_RANKS" --ntasks-per-node="$GPUS_PER_NODE" \
  --cpus-per-task="$CPT" --gpus-per-node="$GPUS_PER_NODE" --cpu-bind=none --chdir="$RUN_DIR" "$BIND" \
  bash -c 'echo "PROBE rank=$SLURM_PROCID local=$SLURM_LOCALID host=$(hostname -s) cvd=${CUDA_VISIBLE_DEVICES:-unset} $(numactl --show | grep -E "^(nodebind|membind)" | tr "\n" " ")"' \
  > "$RUN_DIR/probe.out" 2>&1 || { cat "$RUN_DIR/probe.out" >&2; die "binding probe failed: srun could not start the ranks"; }
(( $(grep -c '^PROBE ' "$RUN_DIR/probe.out") == PROBE_RANKS )) || die "binding probe: not every rank reported ($RUN_DIR/probe.out)"

# Record of the run.
{
  printf 'ENV date=%s host=%s job=%s suite=%s nodes=%s nodelist=%s\n' "$(now)" "$(hostname -s)" "$SLURM_JOB_ID" \
    "$SUITE" "${SLURM_JOB_NUM_NODES:-1}" "${SLURM_JOB_NODELIST:-?}"
  printf 'BIN %s sha256=%s\n' "$DTEST" "$(sha256sum "$DTEST" | cut -d' ' -f1)"
  printf 'BUILD_PROVENANCE %s: %s\n' "$STAGE/PROVENANCE.txt" \
    "$(grep -F "binary:     $DTEST" "$STAGE/PROVENANCE.txt" 2>/dev/null | tail -1 | grep . || echo 'no binary line')"
  printf 'SCRIPT %s sha256=%s\n' "$SELF" "$(sha256sum "$SELF" | cut -d' ' -f1)"
  printf 'LAUNCH srun --mpi=pmix --cpu-bind=none --cpus-per-task=%s --gpus-per-node=%s bind=%s numa_of_gpu=(%s) rank_order=%s libmpi=%s libcuda=%s\n' \
    "$CPT" "$GPUS_PER_NODE" "$BIND" "${NUMAS[*]}" "$RANK_ORDER" "$LIBMPI" "$(readlink -f "$LIBCUDA")"
  printf 'MODULES %s\n' "$(module -t list 2>&1 | tr '\n' ' ')"
  printf 'VARS OMP_NUM_THREADS=%s %s%s%s\n' "$OMP_NUM_THREADS" \
    "$(compgen -e | grep '^QUDA_' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)" \
    "$(compgen -e | grep '^OMPI_MCA_' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)" \
    "$(compgen -e | grep '^UCX_' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)"
  printf 'SETTINGS precs="%s" recon=%s ops="%s" extra_ops="%s" extra_recon=%s extra_recon_ops="%s" layouts="%s" locals="%s" verify_locals="%s" niter_ref=%s mass=%s csw=%s step_min=%s reserve_s=%s cases=%s base=%s\n' \
    "$PRECS" "$RECON" "$OPS" "$EXTRA_OPS" "$EXTRA_RECON" "$EXTRA_RECON_OPS" "$LAYOUTS" "$LOCALS" "$VERIFY_LOCALS" \
    "$NITER_REF" "$MASS" "$CSW" "$STEP_MIN" "$RESERVE_S" "${#CASES[@]}" "$N_BASE"
  printf 'GPUS (start)\n'
  nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,memory.total,clocks.sm,clocks.max.sm,clocks.mem,power.limit,temperature.gpu,persistence_mode --format=csv
  printf 'TOPO\n'
  nvidia-smi topo -m 2>&1
  printf 'PROBE\n'
  sort -t= -k2 -n "$RUN_DIR/probe.out"
} > "$LOG_ENV" 2>&1
cat "$LOG_ENV"

# ---- parse one case log into a CSV row ----------------------------------------------------------------
# Only the DslashTest.benchmark block counts (verify's own run_test(2) prints a second, 2-call timing).
parse_case() {   # $1 log; prints: us flops_site bytes_site gflops gbytes halo verify l2dev
  awk '
    /^\[ +RUN +\] DslashTest\.benchmark/ { inb = 1; next }
    /^\[ +(OK|FAILED) +\] DslashTest\.benchmark/ { inb = 0; next }
    /^\[ +RUN +\] DslashTest\.verify/ { inv = 1; ver = "RAN"; next }
    inv && /^\[ +OK +\] DslashTest\.verify/ { ver = "PASS"; inv = 0 }
    inv && /^\[ +FAILED +\] DslashTest\.verify/ { ver = "FAIL"; inv = 0 }
    inv && /^\[ +SKIPPED +\] DslashTest\.verify/ { ver = "SKIP"; inv = 0 }
    inv && /L2 relative deviation =/ { s = $0; sub(/.*L2 relative deviation = /, "", s); sub(/,.*/, "", s); dev = s }
    inb && /us per kernel call/ { s = $1; sub(/us$/, "", s); us = s }
    inb && /flops per kernel call, .* flops per site .* bytes per site/ { fs = $6; bs = $10 }
    inb && /^GFLOPS = / { gf = $3 }
    inb && /^GBYTES = / { gb = $3 }
    inb && /Effective halo bi-directional bandwidth/ { s = $0; sub(/.*\) GPU = /, "", s); sub(/ .*/, "", s); halo = s }
    END {
      printf "%s %s %s %s %s %s %s %s\n", (us == "" ? "NA" : us), (fs == "" ? "NA" : fs), (bs == "" ? "NA" : bs),
        (gf == "" ? "NA" : gf), (gb == "" ? "NA" : gb), (halo == "" ? "NA" : halo), (ver == "" ? "-" : ver),
        (dev == "" ? "-" : dev)
    }' "$1"
}

SUMMARY_DONE=0
finalize() {
  (( SUMMARY_DONE )) && return
  SUMMARY_DONE=1
  local all=$OUT_ROOT/summary_all.csv
  {
    printf 'QUDA dslash_test on lq2, suite %s, job %s, %s. GF/s = QUDA flop count; per GPU = rank 0; total = per GPU x ranks.\n' \
      "$SUITE" "$SLURM_JOB_ID" "$(now)"
    awk -F, '
      BEGIN { fmt = "%-5s %-4s %-8s %-12s %-12s %-21s %-6s %-3s %11s %10s %11s %10s %-6s %-3s\n"
              printf fmt, "nodes", "rks", "grid", "local", "global", "op", "prec", "rec", "us/call", "GF/s/GPU",
                "GF/s total", "GF/s/node", "verify", "rc" }
      NR > 1 { printf fmt, $3, $4, $5, $6, $7, $8 ":" $9, $11, $12, $14, $15, $16, $17, $22, $24 }' "$CSV"
  } > "$RUN_DIR/summary.txt"
  [[ -f "$all" ]] || printf '%s\n' "$CSV_HEADER" > "$all"
  tail -n +2 "$CSV" >> "$all"
  {
    printf 'GPUS (end)\n'
    nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv 2>&1
  } >> "$LOG_ENV"
  echo
  echo "==== summary ($RUN_DIR/summary.txt; csv $CSV; all runs $all)"
  cat "$RUN_DIR/summary.txt"
}
trap 'echo "caught a signal: writing the summary" >&2; finalize; exit 143' TERM INT

# ---- the cases ------------------------------------------------------------------------------------------
n=0 n_run=0 n_skip=0 n_fail=0
T_START=$SECONDS
for c in "${CASES[@]}"; do
  n=$(( n + 1 ))
  left=$(secs_left)
  if (( left < RESERVE_S )); then
    n_skip=$(( ${#CASES[@]} - n + 1 ))
    warn "$left s left in the job (< RESERVE_S=$RESERVE_S): skipping the last $n_skip of ${#CASES[@]} cases"
    break
  fi
  step_min=$(( (left - 45) / 60 ))
  (( step_min > STEP_MIN )) && step_min=$STEP_MIN
  (( step_min < 1 )) && step_min=1
  build_case "$c" "$step_min"
  IFS='|' read -r ranks grid lcl prec recon dtype tst matpc verify <<< "$c"
  IFS=. read -r lx ly lz lt <<< "$lcl"
  IFS=. read -r gx gy gz gt <<< "$grid"
  global="$(( lx * gx )).$(( ly * gy )).$(( lz * gz )).$(( lt * gt ))"
  log=$RUN_DIR/cases/$CASE_ID.log
  {
    printf 'CASE %s (%d of %d) %s, step limit %s min\nCMD ' "$CASE_ID" "$n" "${#CASES[@]}" "$(now)" "$step_min"
    printf '%q ' "${SRUN[@]}"
    printf '\n'
  } > "$log"
  t0=$SECONDS
  "${SRUN[@]}" >> "$log" 2>&1
  rc=$?
  wall=$(( SECONDS - t0 ))
  n_run=$(( n_run + 1 ))
  read -r us fs bs gf gb halo ver dev <<< "$(parse_case "$log")"
  if [[ "$gf" != NA ]]; then
    gft=$(awk -v g="$gf" -v r="$ranks" 'BEGIN { printf "%.1f", g * r }')
    gfn=$(awk -v g="$gf" -v r="$ranks" -v n="$NODES" 'BEGIN { printf "%.1f", g * r / n }')
    gf=$(awk -v g="$gf" 'BEGIN { printf "%.1f", g }')
  else
    gft=NA gfn=NA
  fi
  (( rc != 0 )) && n_fail=$(( n_fail + 1 ))
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$CASE_ID" "$SUITE" "$NODES" "$ranks" "$grid" "$lcl" "$global" "$dtype" "$tst" "$matpc" "$prec" "$recon" "$NITER" \
    "$us" "$gf" "$gft" "$gfn" "$gb" "$fs" "$bs" "$halo" "$ver" "$dev" "$rc" "$wall" "$log" >> "$CSV"
  printf '[%3d/%d %4ds] %-58s rc=%-3s %10s us/call %9s GF/s/GPU %10s GF/s total verify=%s (%ss, %ss left)\n' \
    "$n" "${#CASES[@]}" "$(( SECONDS - T_START ))" "$CASE_ID" "$rc" "$us" "$gf" "$gft" "$ver" "$wall" "$(secs_left)"
  (( rc != 0 )) && grep -a -E 'ERROR|error|Error|FAILED|srun: error|out of memory|Segmentation|Abort' "$log" | head -5 | sed 's/^/      /'
done

finalize
printf '\n%d of %d cases run, %d skipped by the time guard, %d with a non-zero exit. Run dir %s\n' \
  "$n_run" "${#CASES[@]}" "$n_skip" "$n_fail" "$RUN_DIR"
