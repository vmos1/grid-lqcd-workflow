#!/bin/bash
#SBATCH --job-name=qopmg_tune48
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=6
#SBATCH --exclusive
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/qopmg_tune48_%j.log
#
# QOP-MG tuning probe at 48^3 on 6 lq3 nodes x 64 ranks x 1 thread (-geom 2 4 4 12, the layout of the
# 48^3 CPU Chroma trajectory, job 1366165): one propagator per parameter set of
# qopmg_tune48_variants.txt. Settings and output: qopmg_tune48.sh. Every submission is approved by
# the user:
#   sbatch --time=03:00:00 .../chroma_inputs/lq/qopmg_tune48_job.sh
exec bash /lustre2/nplqcd/vayyar/grid_qcd/grid-lqcd-workflow/5_studies/chroma_inputs/lq/qopmg_tune48.sh
