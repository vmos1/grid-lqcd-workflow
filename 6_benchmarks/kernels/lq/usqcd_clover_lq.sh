#!/bin/bash
# Grid kernel benchmark on lq: stock Grid's Benchmark_usqcd (Wilson Dhop, DWF, staggered GF/s per node
# over local volumes L^4 per rank, L = 8..32, plus memory, comms and BLAS) with one addition, the real
# Wilson-clover M column (../src/Benchmark_usqcd_clover.cc). Compiled in the job against the production
# Grid tree of LQ_TARGET (stock 3d3eff86 + patches 01-08, the m10 builds), then run on one node in the
# production per-node layout:
#   gpu (lq2): 4 ranks, 1 A100 each, --mpi 1.1.2.2, --device-mem 32000 (lq2 default)
#   cpu (lq3): 8 ranks x 8 cores, --mpi 1.2.2.2, as the 48^3 Grid production (6 nodes x 8 x 8);
#              --skip-dwf-staggered --skip-blas (those sweeps alone take most of an hour on a CPU node)
# Called by usqcd_clover_lq2_job.sh / usqcd_clover_lq3_job.sh. Output in runs/$RUN/: bench.log,
# Benchmark_usqcd.csv, SUMMARY.txt, PROVENANCE.txt, bin/.
set -eo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
WF=$ROOT/grid-lqcd-workflow
SRC=$WF/6_benchmarks/kernels/src/Benchmark_usqcd_clover.cc
die() { echo "ERROR: $*" >&2; exit 1; }
[ -n "${LQ_TARGET:-}" ] || die "LQ_TARGET (gpu|cpu) unset"
[ -n "${RUN:-}" ] || die "RUN unset"
[ -n "${SLURM_JOB_ID:-}" ] || die "run inside a Slurm job"
RUN_DIR=$ROOT/runs/$RUN
STAGE=$ROOT/builds/grid-stock-3d3eff86-p08_${LQ_TARGET}
GRID_SOURCE=$STAGE/Grid
GRID_BUILD=$STAGE/Grid/build
GRID_CONFIG=$GRID_BUILD/grid-config
BIN=$RUN_DIR/bin/Benchmark_usqcd_clover
TIMEOUT_MIN=${TIMEOUT_MIN:-45}
[ -x "$GRID_CONFIG" ] || die "no grid-config at $GRID_CONFIG"
[ -e "$RUN_DIR" ] && die "$RUN_DIR exists; give a new RUN"
mkdir -p "$RUN_DIR/bin"

# shellcheck source=/dev/null
source "$WF/machines/lq.sh" || die "sourcing machines/lq.sh failed"
set -u
echo "=== usqcd_clover_lq.sh: job $SLURM_JOB_ID on $(hostname), LQ_TARGET=$LQ_TARGET, $(date)"

# ---- compile (one source file; ~3 min with nvcc) ----
CXX=$("$GRID_CONFIG" --cxx)
CXXFLAGS="-I$GRID_SOURCE/benchmarks -I$GRID_SOURCE -I$GRID_BUILD/Grid $("$GRID_CONFIG" --cxxflags)"
LDFLAGS="$("$GRID_CONFIG" --ldflags) -L$GRID_BUILD/Grid"
LIBS=$("$GRID_CONFIG" --libs)
t0=$(date +%s)
# shellcheck disable=SC2086
$CXX $CXXFLAGS -o "$BIN" "$SRC" $LDFLAGS $LIBS
echo "compiled in $(( $(date +%s) - t0 )) s: $BIN"
LDD_OUT=$(ldd "$BIN" 2>&1) || die "ldd failed: $LDD_OUT"
if printf '%s\n' "$LDD_OUT" | grep -q 'not found'; then
  printf '%s\n' "$LDD_OUT" | grep 'not found' >&2
  die "unresolved libraries"
fi
{
  echo "# Grid kernel benchmark (Benchmark_usqcd + Wilson-clover M), job $SLURM_JOB_ID"
  echo "built:      $(date '+%Y-%m-%d %H:%M:%S %Z') on $(hostname)"
  echo "workflow:   $(git -C "$WF" rev-parse HEAD) ($(git -C "$WF" rev-parse --abbrev-ref HEAD))$([ -n "$(git -C "$WF" status --porcelain --untracked-files=no)" ] && echo ', dirty')"
  echo "source:     $SRC  sha256=$(sha256sum "$SRC" | cut -d' ' -f1)"
  echo "stock:      $GRID_SOURCE/benchmarks/Benchmark_usqcd.cc  sha256=$(sha256sum "$GRID_SOURCE/benchmarks/Benchmark_usqcd.cc" | cut -d' ' -f1)"
  echo "grid:       $GRID_CONFIG ($(head -3 "$STAGE/PROVENANCE.txt" | tail -1))"
  echo "compile:    $CXX $CXXFLAGS -o $BIN $SRC $LDFLAGS $LIBS"
  echo "exe:        sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
  echo "libmpi:     $(printf '%s\n' "$LDD_OUT" | grep -o -m1 '/[^ ]*libmpi\.so[^ ]*' || echo none)"
} > "$RUN_DIR/PROVENANCE.txt"

# ---- run: one node, production per-node layout ----
if [ "$LQ_TARGET" = gpu ]; then
  NTASKS=4 CPT=${SLURM_CPUS_PER_TASK:-8}
  export OMP_NUM_THREADS=8
  IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
  [ "${#GPUS[@]}" -eq 4 ] || die "need 4 GPUs, have '${CUDA_VISIBLE_DEVICES:-}'"
  NUMAS=()
  for g in "${GPUS[@]}"; do
    bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$g" | tr 'A-F' 'a-f')
    NUMAS+=("$(cat "/sys/bus/pci/devices/${bus#0000}/numa_node")")
  done
  SELECT_GPU=$RUN_DIR/select_gpu
  printf '%s\n' '#!/bin/bash' "RANK_GPU=(${GPUS[*]})" "RANK_NUMA=(${NUMAS[*]})" \
    'L=${SLURM_LOCALID:?not started by srun}' 'export CUDA_DEVICE_ORDER=PCI_BUS_ID' \
    'export CUDA_VISIBLE_DEVICES=${RANK_GPU[$L]}' \
    'exec numactl -m "${RANK_NUMA[$L]}" -N "${RANK_NUMA[$L]}" "$@"' > "$SELECT_GPU"
  chmod +x "$SELECT_GPU"
  SRUN=(srun --mpi=pmix --nodes=1 --ntasks=$NTASKS --ntasks-per-node=$NTASKS --cpus-per-task="$CPT" --cpu-bind=none --chdir="$RUN_DIR" "$SELECT_GPU")
  ARGS=(--mpi 1.1.2.2 --accelerator-threads 8 --shm 2048 --shm-mpi 0 --device-mem 32000)
else
  NTASKS=8 CPT=8
  export OMP_NUM_THREADS=$CPT OMP_PLACES=cores OMP_PROC_BIND=close
  SRUN=(srun --mpi=pmix --nodes=1 --ntasks=$NTASKS --ntasks-per-node=$NTASKS --cpus-per-task=$CPT --cpu-bind=cores --chdir="$RUN_DIR")
  ARGS=(--mpi 1.2.2.2 --threads $CPT --shm 2048 --skip-dwf-staggered --skip-blas)
fi
echo "run: ${SRUN[*]} $BIN ${ARGS[*]}" | tee -a "$RUN_DIR/PROVENANCE.txt"
rc=0
timeout -k 30s "${TIMEOUT_MIN}m" "${SRUN[@]}" "$BIN" "${ARGS[@]}" > "$RUN_DIR/bench.log" 2>&1 < /dev/null || rc=$?
echo "benchmark rc=$rc"

# ---- summary: the per-node table and the CSV ----
{
  echo "Benchmark_usqcd + Wilson-clover M, $LQ_TARGET, one node ($(hostname -s)), job $SLURM_JOB_ID, rc=$rc"
  echo "GF/s per node; 'Clover' is stock's label for Wilson Dhop; WilsonClover-M is the real clover operator (single precision)"
  sed -n '/Per Node Summary table/,/Comparison point is/p' "$RUN_DIR/bench.log" | sed 's/^Grid : Message : [0-9.]* s : //'
  echo "--- per-call times (us) and kernel variants for the Wilson-clover M ---"
  sed -n '/Wilson-clover M 4D vectorised/,/Domain wall dslash 4D vectorised/p' "$RUN_DIR/bench.log" \
    | grep -a -E "Benchmark Clover on|Using (GENERIC|ASM|UNROLLED)|Dclov us per call|Dclov mflop/s per node" \
    | sed 's/^Grid : Message : [0-9.]* s : //' || true
  echo "--- memory bandwidth (a*x+y) ---"
  sed -n '/Benchmarking a\*x + y bandwidth/,+9p' "$RUN_DIR/bench.log" | sed 's/^Grid : Message : [0-9.]* s : //' || true
  echo "--- failures ---"
  grep -a -i -E 'assert|abort|out of memory|segmentation fault|FATAL|Grid : Error|srun: error' "$RUN_DIR/bench.log" | head -20 || true
} > "$RUN_DIR/SUMMARY.txt"
cat "$RUN_DIR/SUMMARY.txt"
[ -f "$RUN_DIR/Benchmark_usqcd.csv" ] && cat "$RUN_DIR/Benchmark_usqcd.csv"
echo "=== done $(date)"
exit "$rc"
