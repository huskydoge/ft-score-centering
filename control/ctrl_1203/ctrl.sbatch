#!/bin/bash
# Partition and account are those of the cluster we used; change them for yours.
#SBATCH -p <partition>
#SBATCH -A <account>
#SBATCH -N 1
#SBATCH --cpus-per-task=124
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --job-name=sc-ctrl-lr
#SBATCH --output=ctrl_1203/slurm-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"  # submit from control/: sbatch ctrl_1203/ctrl.sbatch
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname; nproc
.venv/bin/python ctrl_1203/run_ctrl.py run --max-jobs 120
