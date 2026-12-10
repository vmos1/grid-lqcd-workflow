#!/bin/bash
#SBATCH --account=m4599_g
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm40g
#SBATCH --nodes=4
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH -J pad72
#SBATCH --output=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/runs/slurm_%x_%j.out
# =============================================================================
# pad72.sh -- Landau-gauge-fix a 64^3x128 configuration (NPLQCD cl21_64_128 main, trajectory
# 4000) and pad it periodically to 72^3x144, then let Chroma read the source and the padded
# file. Same tool and checks as pad_gate16.sh.
#
#   sbatch /global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/grid-lqcd-workflow/5_studies/l72_ensemble/pad/perlmutter/pad72.sh
#
# PASS: CHECK gauge_invariance, CHECK box and CHECK readback PASS; Chroma's w_plaq equals
# Grid's SOURCE and TARGET plaquettes to 1e-9. Reported: gauge-fix convergence, seam profile.
# Gauge fix: alpha 0.05, stop at 1500 iterations or Omega and Phi below 1e-7 (the result is
# an exact gauge transform either way).
# Layout: 16 ranks, --mpi 1.1.4.4 (local 64.64.16.32 -> 72.72.18.36); Chroma -geom 1 1 4 4.
# Device memory: --device-mem caps only Grid's lattice cache; FFT buffers, comms (2 GB) and
# the freed-block pools come on top. Each distributed FFT sends freshly allocated 300 MB
# device buffers through MPI. The Slingshot provider registers device memory through dmabuf
# and caches registrations with no byte limit, and a freed buffer stays allocated while its
# registration is cached: left on, memory grows ~300 MB per gauge-fix iteration until a
# 40 GB card is full. Hence the registration cache is capped below, MPI's intra-node IPC
# handle cache (the same effect) is small, and a watchdog stops the step before a card fills
# (an out-of-memory abort in this step can leave a node hung) or once the gauge fix goes NaN.
# Time: gauge fix ~0.45 s per iteration (1500 -> ~11 min), Chroma reads ~1.5 and ~2.5 min;
# ~19 min in all, hence debug QOS.
# Output: $PSCRATCH/l72/seed/l72_padded_from_cl21_64_128_cfg_4000.lime (31.0 GB);
# intermediates (19.3 + 31.0 GB) in $PSCRATCH/l72/pad_work, kept; logs, seam profile and
# Chroma XML in runs/<YYYY_M_D>_l72_pad72_<jobid>/.
# =============================================================================
set -uo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR: submit with sbatch" >&2; exit 1; }

WS=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
MACHINE_ENV=${MACHINE_ENV:-$WS/grid-lqcd-workflow/machines/perlmutter.sh}
BIN=${BIN:-$WS/installs/grid-aux-fields-gpu/bin/pad_config}
SRC=${SRC:-$PSCRATCH/l72/seed/cl21_64_128_b6p3_m0p2416_m0p2050_cfg_4000.lime}
OUT=${OUT:-$PSCRATCH/l72/seed/l72_padded_from_cl21_64_128_cfg_4000.lime}
WORK=${WORK:-$PSCRATCH/l72/pad_work}
RUN_DIR=$WS/runs/$(date +%Y_%-m_%-d)_l72_pad72_$SLURM_JOB_ID
mkdir -p "$WORK" "$RUN_DIR"
echo "pad72: job $SLURM_JOB_ID on $(squeue -h -j "$SLURM_JOB_ID" -o '%N'), BIN=$BIN SRC=$SRC OUT=$OUT WORK=$WORK RUN_DIR=$RUN_DIR"
cat "$BIN.provenance" 2>/dev/null
date

printf '%s\n' '#!/bin/bash' 'export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID' \
  'exec numactl -m $SLURM_LOCALID -N $SLURM_LOCALID "$@"' > "$RUN_DIR/select_gpu"
chmod +x "$RUN_DIR/select_gpu"

# ---- Grid: gauge fix and pad ------------------------------------------------------------
(
  source "$MACHINE_ENV"
  export SLURM_CPU_BIND=cores MPICH_GPU_SUPPORT_ENABLED=1 MPICH_OFI_NIC_POLICY=GPU OMP_NUM_THREADS=8
  # The FFT sends freshly allocated device buffers (one field each) through MPI every call, and
  # every cached registration of one keeps it allocated after it is freed: inter-node, the
  # Slingshot provider's registration cache, capped here at 4 GiB per process (switching it off
  # with FI_MR_CACHE_MAX_COUNT=0 stopped the growth but the transfers delivered garbage);
  # intra-node, MPI's IPC handle cache.
  export FI_MR_CACHE_MAX_SIZE=${FI_MR_CACHE_MAX_SIZE:-4294967296}
  export MPICH_GPU_IPC_CACHE_MAX_SIZE=${MPICH_GPU_IPC_CACHE_MAX_SIZE:-5}
  export MPICH_ENV_DISPLAY=1
  unset SLURM_GPUS_PER_NODE
  echo "FI_MR_CACHE_MAX_SIZE=$FI_MR_CACHE_MAX_SIZE MPICH_GPU_IPC_CACHE_MAX_SIZE=$MPICH_GPU_IPC_CACHE_MAX_SIZE"
  timeout -k 30s 20m srun -N 4 -n 16 --ntasks-per-node=4 --gpus-per-task=1 --cpus-per-task=32 \
    --cpu-bind=cores --gpu-bind=none --export=ALL --chdir="$RUN_DIR" \
    "$RUN_DIR/select_gpu" "$BIN" --mpi 1.1.4.4 --accelerator-threads 8 --shm 2048 --shm-mpi 0 \
    --device-mem 12000 --src "$SRC" --src-dims 64.64.64.128 --dst-dims 72.72.72.144 \
    --out "$OUT" --work "$WORK" --profile "$RUN_DIR/profile.txt" \
    --gfix-alpha 0.05 --gfix-maxiter 1500 --gfix-tol 1e-7 --seq 0 \
    --desc "l72-ensemble stream P start; seed NPLQCD cl21_64_128_b6p3_m0p2416_m0p2050 main cfg_4000" \
    > "$RUN_DIR/pad.log" 2>&1 &
  STEP_PID=$!
  # Device memory of the batch node's 4 GPUs every 15 s, for the record, and a watchdog that
  # stops the step once any of them passes 36000 MiB (40 GB cards), before an out-of-memory
  # abort, or once the gauge fix reports NaN. Batch node only: from a login node into a
  # no-shell allocation there is no GPU here.
  SMI_PID= WD_PID=
  case "$(hostname)" in
    nid*) nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader -l 15 > "$RUN_DIR/gpumem.csv" 2>&1 &
          SMI_PID=$!
          ( while sleep 10; do
              M=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
              if [ "${M:-0}" -gt 36000 ]; then
                echo "watchdog: GPU memory ${M} MiB > 36000, stopping the step"
                kill "$STEP_PID"
                break
              fi
              if grep -a -q -i -E "(Phi|plaq)= *-?nan" "$RUN_DIR/pad.log"; then
                echo "watchdog: gauge fix reports NaN, stopping the step"
                kill "$STEP_PID"
                break
              fi
            done ) &
          WD_PID=$! ;;
  esac
  wait "$STEP_PID"
  echo "grid pad exit=$?"
  if [ -n "$WD_PID" ]; then
    kill "$WD_PID" 2>/dev/null
    wait "$WD_PID" 2>/dev/null
  fi
  if [ -n "$SMI_PID" ]; then
    kill "$SMI_PID" 2>/dev/null
    echo "gpumem (MiB, batch node) first and last samples:"
    head -4 "$RUN_DIR/gpumem.csv"
    tail -4 "$RUN_DIR/gpumem.csv"
  fi
)

# ---- Chroma: read the seed and the padded file, measure the plaquette ---------------------
mkxml() {  # cfg_file nrow out_xml
  cat > "$3" <<EOF
<?xml version="1.0"?>
<chroma>
  <Param>
    <InlineMeasurements>
      <elem>
        <Name>PLAQUETTE</Name>
        <Frequency>1</Frequency>
        <Param>
          <version>2</version>
          <GaugeState>
            <Name>SIMPLE_GAUGE_STATE</Name>
            <GaugeBC><Name>PERIODIC_GAUGEBC</Name></GaugeBC>
          </GaugeState>
        </Param>
        <NamedObject><gauge_id>default_gauge_field</gauge_id></NamedObject>
      </elem>
    </InlineMeasurements>
    <nrow>$2</nrow>
  </Param>
  <Cfg>
    <cfg_type>SZINQIO</cfg_type>
    <cfg_file>$1</cfg_file>
    <parallel_io>true</parallel_io>
  </Cfg>
</chroma>
EOF
}
(
  source "$WS/chroma/env_chroma_pm.sh" > /dev/null
  for CASE in seed64 padded72; do
    if [ "$CASE" = seed64 ]; then F=$SRC; NROW="64 64 64 128"; else F=$OUT; NROW="72 72 72 144"; fi
    [ -f "$F" ] || { echo "chroma $CASE: missing $F"; continue; }
    mkxml "$F" "$NROW" "$RUN_DIR/chroma_$CASE.ini.xml"
    timeout -k 30s 4m srun -N 4 -n 16 --ntasks-per-node=4 --gpus-per-node=4 --cpus-per-task=32 \
      --cpu-bind=cores --chdir="$RUN_DIR" "$CHROMA_BIN" -i "$RUN_DIR/chroma_$CASE.ini.xml" \
      -o "$RUN_DIR/chroma_$CASE.out.xml" -geom 1 1 4 4 > "$RUN_DIR/chroma_$CASE.log" 2>&1
    echo "chroma $CASE exit=$? w_plaq $(grep -o '<w_plaq>[^<]*' "$RUN_DIR/chroma_$CASE.out.xml" 2>/dev/null | head -1 | sed 's/<w_plaq>//')"
  done
)

echo "==== summary ===="
grep -a -E "SOURCE plaquette|TARGET plaquette|CHECK|SEAM target|GFIX|Converged|did not converge|STEP|Iteration [0-9]*0 Phi" "$RUN_DIR/pad.log" | sed 's/^.*: //' | awk '!/Iteration/ || /Iteration (20|100|200|500|1000|1480) /'
grep -a -i -E "assert|abort|error|out of memory" "$RUN_DIR/pad.log" | head -5
ls -l "$OUT" 2>/dev/null
date
