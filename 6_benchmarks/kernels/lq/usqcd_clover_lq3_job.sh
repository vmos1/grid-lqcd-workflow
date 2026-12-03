#!/bin/bash
#SBATCH --job-name=usqcd_clover_lq3
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/usqcd_clover_lq3_%j.log
#
# Grid kernel benchmark on one lq3 node (2x EPYC 9355): Benchmark_usqcd + Wilson-clover M, compiled in
# the job against the m10_cpu Grid tree (usqcd_clover_lq.sh), 8 ranks x 8 cores as Grid's 48^3
# production; Wilson, clover, memory and comms only (--skip-dwf-staggered --skip-blas).
export LQ_TARGET=cpu
export RUN=${RUN:-2026_12_02_kernels_lq3_grid_usqcd_${SLURM_JOB_ID}}
exec bash /lustre2/nplqcd/vayyar/grid_qcd/grid-lqcd-workflow/6_benchmarks/kernels/lq/usqcd_clover_lq.sh
