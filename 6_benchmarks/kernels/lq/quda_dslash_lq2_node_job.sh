#!/bin/bash
#SBATCH --job-name=quda-dslash-lq2-node
#SBATCH --partition=lq2_gpu
#SBATCH --account=nplqcd.lq2_gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/quda_dslash_lq2_node_%j.log
#
# QUDA dslash_test kernel benchmark on one whole lq2 node (quda_dslash_bench.sh beside this file, SUITE=node):
#   (a) 1 GPU, L^4 per GPU, L = 16 24 32 (comparable with Grid's Benchmark_usqcd at L^4 per rank);
#   (b) 4 GPUs (--gridsize 1 1 2 2), the same L^4 per GPU, intra-node halo exchange (NVLink P2P) included.
# Base cases (72): single, double, half x (a), (b) x L x wilson:Dslash, clover:Dslash, clover:MatPC,
# clover:Mat at recon 18; then extras as time allows (clover:MatPCDagMatPC; recon 12 for wilson:Dslash and
# clover:MatPC). Expected ~10-15 s per case: base ~15 min, all ~25 min; the time guard skips what does not fit
# and the summary is always printed at the end of this log.
# QOS normal: a whole 4-GPU node exceeds QOS test's 2-GPU cap (it would pend forever).
# Output: runs/2026_12_02_kernels_lq2_quda/node_<jobid>/ (summary.txt, summary.csv, cases/*.log).
# Knobs pass through the environment (see quda_dslash_bench.sh), e.g. PRECS="single double".
# Submit after the build: sbatch --dependency=afterok:<buildjob> <this file>
set -uo pipefail
export SUITE=node
echo "=== job ${SLURM_JOB_ID:-none} on $(hostname), $(date), suite ${SUITE}"
bash /lustre2/nplqcd/vayyar/grid_qcd/grid-lqcd-workflow/6_benchmarks/kernels/lq/quda_dslash_bench.sh
rc=$?
echo "=== done $(date), exit ${rc}"
exit "${rc}"
