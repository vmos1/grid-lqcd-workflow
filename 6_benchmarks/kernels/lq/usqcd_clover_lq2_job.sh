#!/bin/bash
#SBATCH --job-name=usqcd_clover_lq2
#SBATCH --partition=lq2_gpu
#SBATCH --account=nplqcd.lq2_gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/usqcd_clover_lq2_%j.log
#
# Grid kernel benchmark on one lq2 node (4 A100 80 GB): Benchmark_usqcd + Wilson-clover M, compiled in
# the job against the m10_gpu Grid tree (usqcd_clover_lq.sh). Full stock set (Wilson, DWF, staggered,
# memory, comms, BLAS) plus clover; Frontier's stock run takes ~3 min, compile ~3 min.
export LQ_TARGET=gpu
export RUN=${RUN:-2026_12_02_kernels_lq2_grid_usqcd_${SLURM_JOB_ID}}
exec bash /lustre2/nplqcd/vayyar/grid_qcd/grid-lqcd-workflow/6_benchmarks/kernels/lq/usqcd_clover_lq.sh
