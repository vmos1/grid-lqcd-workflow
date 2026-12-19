#!/bin/bash
#SBATCH --account=m4599_g
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm40g
#SBATCH --nodes=4
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH -J qtop_crosscheck
#SBATCH --output=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/runs/slurm_%x_%j.out
# =============================================================================
# qtop_crosscheck.sh -- topological charge of saved fields after Wilson flow, from Chroma's
# QTOP_NAIVE_SPLIT and, independently, from Grid (WilsonFlow + clover TopologicalCharge).
#
#   sbatch qtop_crosscheck.sh STEP [STEP ...]
#     STEP = chroma,<input.ini.xml>,<geom a.b.c.d>
#          | grid,<config.lime>,<lattice a.b.c.d>,<geom a.b.c.d>
#
# Steps run in order, 16 ranks on the job's 4 nodes, each under a timeout (CHROMA_MIN, default 6;
# GRID_MIN, default 21 minutes) so a slow step cannot take the later ones down with it.
# chroma: the split build ($QTOP_BIN_DIR/chroma), input from make_qtop_check_inputs.py
#         (big_split.ini.xml: flow to t = 10 in 200 steps, Q before and after).
# grid:   the Hasenbusch study's wflow_measure (GRID_BIN), the same flow: WF_EPS 0.05, WF_TMAX 10,
#         E measured once at the end; reads Chroma's SZINQIO/ILDG files directly.
# The two Q definitions differ (5Li improved vs clover); after this much flow they agree to a few
# percent and both sit near an integer.
# Output: runs/<YYYY_M_D>_qtop_crosscheck_<jobid>/, a summary at the end of the job log.
# =============================================================================
set -uo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR: submit with sbatch" >&2; exit 1; }
[ $# -ge 1 ] || { echo "usage: sbatch qtop_crosscheck.sh STEP [STEP ...]" >&2; exit 1; }

WS=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
WORKFLOW=$WS/grid-lqcd-workflow
GRID_BIN=${GRID_BIN:-$WORKFLOW/5_studies/hasenbusch_tune/bin/wflow_measure}
CHROMA_MIN=${CHROMA_MIN:-6} GRID_MIN=${GRID_MIN:-21}
RUN_DIR=$WS/runs/$(date +%Y_%-m_%-d)_qtop_crosscheck_$SLURM_JOB_ID
mkdir -p "$RUN_DIR"
echo "qtop_crosscheck: job $SLURM_JOB_ID, $RUN_DIR"

# Check every step before running any.
for s in "$@"; do
  IFS=, read -r tool a b c <<< "$s"
  case "$tool" in
    chroma) [ -f "$a" ] && [ -n "$b" ] || { echo "ERROR: bad step $s" >&2; exit 1; } ;;
    grid)   [ -f "$a" ] && [ -n "$b" ] && [ -n "$c" ] || { echo "ERROR: bad step $s" >&2; exit 1; }
            [ -x "$GRID_BIN" ] || { echo "ERROR: no binary $GRID_BIN" >&2; exit 1; } ;;
    *)      echo "ERROR: unknown tool in $s" >&2; exit 1 ;;
  esac
done

run_chroma() {  # name input geom
  (
    source "$WS/chroma/env_chroma_pm.sh" > /dev/null
    local bin=${QTOP_BIN_DIR:-$CHROMA_INSTALL/chroma-qtop-split/bin}/chroma
    cat "$(dirname "$bin")/PROVENANCE" 2>/dev/null
    cp -p "$2" "$RUN_DIR/$1.ini.xml"
    timeout -k 30s "${CHROMA_MIN}m" srun -N 4 -n 16 --ntasks-per-node=4 --gpus-per-node=4 \
      --cpus-per-task=32 --cpu-bind=cores --chdir="$RUN_DIR" "$bin" -i "$RUN_DIR/$1.ini.xml" \
      -o "$RUN_DIR/$1.out.xml" -geom ${3//./ } > "$RUN_DIR/$1.log" 2>&1
    echo "   exit=$?  $(date +%T)"
  )
}

run_grid() {  # name config lattice geom
  (
    source "$WORKFLOW/machines/perlmutter.sh" > /dev/null 2>&1
    unset SLURM_GPUS_PER_NODE
    export MPICH_GPU_IPC_ENABLED=0 MPICH_RDMA_ENABLED_CUDA=0 MPICH_OFI_NIC_POLICY=GPU
    export WF_EPS=0.05 WF_TMAX=10 WF_MEAS=200 WF_CONFIGS=$RUN_DIR/$1.list
    echo "$2" > "$WF_CONFIGS"
    local sel=$RUN_DIR/select_gpu
    printf '%s\n' '#!/bin/bash' 'export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID' \
      'exec numactl -m $SLURM_LOCALID -N $SLURM_LOCALID "$@"' > "$sel"
    chmod +x "$sel"
    local SRUN=(srun -N 4 -n 16 --ntasks-per-node=4 --gpus-per-task=1 --cpus-per-task=32
                --cpu-bind=cores --gpu-bind=none --chdir="$RUN_DIR")
    "${SRUN[@]}" "$sel" true || { echo "   NUMA gate failed"; exit 1; }
    echo "   $(basename "$GRID_BIN") sha256 $(sha256sum "$GRID_BIN" | cut -c1-16)"
    timeout -k 30s "${GRID_MIN}m" "${SRUN[@]}" "$sel" "$GRID_BIN" --grid "$3" --mpi "$4" \
      --accelerator-threads 8 --shm 2048 --shm-mpi 0 --comms-overlap > "$RUN_DIR/$1.log" 2>&1
    echo "   exit=$?  $(date +%T)"
  )
}

i=0
NAMES=()
for s in "$@"; do
  IFS=, read -r tool a b c <<< "$s"
  name=${i}_$tool
  NAMES+=("$name")
  echo "== $name: $(basename "$a")  $b $c  $(date +%T)"
  case "$tool" in
    chroma) run_chroma "$name" "$a" "$b" ;;
    grid)   run_grid "$name" "$a" "$b" "$c" ;;
  esac
  i=$((i + 1))
done

echo "==== summary ===="
for name in "${NAMES[@]}"; do
  case "$name" in
    *_chroma)
      printf "%-10s plaq %s  qtop(t=0, t=10) %s\n" "$name" \
        "$(grep -a -o -E '<w_plaq>[^<]+' "$RUN_DIR/$name.out.xml" 2>/dev/null | head -1 | sed 's/<w_plaq>//')" \
        "$(grep -a -o -E '<qtop>[^<]+' "$RUN_DIR/$name.out.xml" 2>/dev/null | sed 's/<qtop>//' | tr '\n' ' ')"
      grep -a -E "WILSON_FLOW: total time" "$RUN_DIR/$name.log" ;;
    *_grid)
      echo "$name"
      grep -a -E "WFLOW .* (plaq0 |topq|seconds)" "$RUN_DIR/$name.log" ;;
  esac
  grep -a -i -E "segmentation|error|abort|assert" "$RUN_DIR/$name.log" | head -2
done
date
