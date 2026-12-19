#!/bin/bash
#SBATCH --account=m4599_g
#SBATCH --qos=debug
#SBATCH --constraint=gpu&hbm40g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH -J pad_gate16
#SBATCH --output=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/runs/slurm_%x_%j.out
# =============================================================================
# pad_gate16.sh -- gate of the padding tool: pad the
# 16^3x48 config on disk to 24^3x72 (the factor 1.5 of 48 -> 72) once per mode in MODES
# (default: Landau gauge fixing at step 0.05 and 0.03, and none), then let Chroma read the
# source and every padded file.
#
#   sbatch /global/cfs/cdirs/m4599/Users/vayyar/grid_qcd/grid-lqcd-workflow/5_studies/l72_ensemble/pad/perlmutter/pad_gate16.sh
#
# PASS: in every Grid run CHECK box and CHECK readback PASS, in the gauge-fixed runs CHECK
# gauge_invariance PASS; Chroma's w_plaq equals Grid's SOURCE and TARGET plaquettes to 1e-9.
# Reported, not judged: gauge-fixing convergence and the seam plaquette (last slice)
# against the bulk per mode.
# Gauge-fix step 0.1 diverges here; reunitarising the fixer's own links instead of applying
# its projected transformation moves the plaquette by 2e-9, hence the tool's design.
# Output: runs/<YYYY_M_D>_l72_pad_gate16_<jobid>/ (logs, profiles, Chroma XML);
# padded files and the intermediate raw files in $PSCRATCH/l72/gate16/ (kept).
# =============================================================================
set -uo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR: submit with sbatch" >&2; exit 1; }

WS=/global/cfs/cdirs/m4599/Users/vayyar/grid_qcd
MACHINE_ENV=${MACHINE_ENV:-$WS/grid-lqcd-workflow/machines/perlmutter.sh}
BIN=${BIN:-$WS/installs/grid-aux-fields-gpu/bin/pad_config}
SRC=${SRC:-$WS/data/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime}
DATA=${DATA:-$PSCRATCH/l72/gate16}
RUN_DIR=$WS/runs/$(date +%Y_%-m_%-d)_l72_pad_gate16_$SLURM_JOB_ID
mkdir -p "$DATA" "$RUN_DIR"
echo "pad_gate16: job $SLURM_JOB_ID on $(hostname), BIN=$BIN SRC=$SRC DATA=$DATA RUN_DIR=$RUN_DIR"
cat "$BIN.provenance" 2>/dev/null
date

# 1:1 local rank -> GPU + NUMA domain, as traj48_puregrid.sh
printf '%s\n' '#!/bin/bash' 'export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID' \
  'exec numactl -m $SLURM_LOCALID -N $SLURM_LOCALID "$@"' > "$RUN_DIR/select_gpu"
chmod +x "$RUN_DIR/select_gpu"

# ---- Grid: pad with and without gauge fixing -------------------------------------------
(
  source "$MACHINE_ENV"
  export SLURM_CPU_BIND=cores MPICH_GPU_SUPPORT_ENABLED=1 OMP_NUM_THREADS=8
  unset SLURM_GPUS_PER_NODE
  # MODES: gfix_a<alpha> (Landau gauge fix with that step) or nogfix
  for MODE in ${MODES:-gfix_a0.05 gfix_a0.03 nogfix}; do
    EXTRA=()
    case "$MODE" in
      nogfix)   EXTRA=(--no-gfix) ;;
      gfix_a*)  EXTRA=(--gfix-alpha "${MODE#gfix_a}") ;;
    esac
    mkdir -p "$DATA/work_$MODE"
    timeout -k 30s 8m srun -N 1 -n 4 --ntasks-per-node=4 --gpus-per-task=1 --cpus-per-task=32 \
      --cpu-bind=cores --gpu-bind=none --export=ALL --chdir="$RUN_DIR" \
      "$RUN_DIR/select_gpu" "$BIN" --mpi 1.1.1.4 --accelerator-threads 8 --shm 2048 --shm-mpi 0 \
      --device-mem 8000 --src "$SRC" --src-dims 16.16.16.48 --dst-dims 24.24.24.72 \
      --out "$DATA/pad24_$MODE.lime" --work "$DATA/work_$MODE" --profile "$RUN_DIR/profile_$MODE.txt" \
      --seq 11100 "${EXTRA[@]}" > "$RUN_DIR/pad_$MODE.log" 2>&1
    echo "grid pad $MODE exit=$?"
  done
)

# ---- Chroma: read the source and both padded files, measure the plaquette ---------------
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
  for CASE in src $(for M in ${MODES:-gfix_a0.05 gfix_a0.03 nogfix}; do echo "pad24_$M"; done); do
    if [ "$CASE" = src ]; then F=$SRC; NROW="16 16 16 48"; else F=$DATA/$CASE.lime; NROW="24 24 24 72"; fi
    [ -f "$F" ] || { echo "chroma $CASE: missing $F"; continue; }
    mkxml "$F" "$NROW" "$RUN_DIR/chroma_$CASE.ini.xml"
    timeout -k 30s 5m srun -N 1 -n 4 --ntasks-per-node=4 --gpus-per-node=4 --cpus-per-task=32 \
      --cpu-bind=cores --chdir="$RUN_DIR" "$CHROMA_BIN" -i "$RUN_DIR/chroma_$CASE.ini.xml" \
      -o "$RUN_DIR/chroma_$CASE.out.xml" -geom 1 1 1 4 > "$RUN_DIR/chroma_$CASE.log" 2>&1
    echo "chroma $CASE exit=$? w_plaq $(grep -o '<w_plaq>[^<]*' "$RUN_DIR/chroma_$CASE.out.xml" 2>/dev/null | head -1 | sed 's/<w_plaq>//')"
  done
)

echo "==== summary ===="
for MODE in ${MODES:-gfix_a0.05 gfix_a0.03 nogfix}; do
  echo "-- grid $MODE"
  grep -a -E "SOURCE plaquette|TARGET plaquette|CHECK|SEAM target|GFIX|Converged|did not converge|STEP|Iteration [0-9]*0 Phi" "$RUN_DIR/pad_$MODE.log" | sed 's/^.*: //' | awk '!/Iteration/ || /Iteration (20|100|200|500|1000|2000|2980) /'
  grep -a -i -E "assert|abort|error|out of memory" "$RUN_DIR/pad_$MODE.log" | head -5
done
date
