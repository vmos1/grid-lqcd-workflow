#!/bin/bash
#SBATCH --job-name=quda-dslash-lq2-48
#SBATCH --partition=lq2_gpu
#SBATCH --account=nplqcd.lq2_gpu
#SBATCH --qos=normal
#SBATCH --nodes=4
#SBATCH --exclusive
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/quda_dslash_lq2_48_%j.log
#
# Optional. QUDA dslash_test kernel benchmark at the production lattice 48^3x96 on 4 lq2 nodes x 4 A100
# (quda_dslash_bench.sh beside this file, SUITE=48): --gridsize 1 2 2 4, 48x24x24x24 per GPU, ranks x fastest
# (as QMP/Chroma and Grid place them: y and z halos inside a node, t across nodes), QUDA_ENABLE_GDR=1 for the
# inter-node halos, as the lq2 Chroma runs. Base cases (12): single, double, half x wilson:Dslash,
# clover:Dslash, clover:MatPC, clover:Mat at recon 18; then extras (clover:MatPCDagMatPC; recon 12) as time
# allows. Expected ~20-40 s per case (policy tuning across nodes): ~6-12 min in all.
# Output: runs/2026_12_02_kernels_lq2_quda/48_<jobid>/ (summary.txt, summary.csv, cases/*.log).
# Submit after the build: sbatch --dependency=afterok:<buildjob> <this file>
set -uo pipefail
export SUITE=48
echo "=== job ${SLURM_JOB_ID:-none} on $(hostname), $(date), suite ${SUITE}"
bash /lustre2/nplqcd/vayyar/grid_qcd/grid-lqcd-workflow/6_benchmarks/kernels/lq/quda_dslash_bench.sh
rc=$?
echo "=== done $(date), exit ${rc}"
exit "${rc}"
