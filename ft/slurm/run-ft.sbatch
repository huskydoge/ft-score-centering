#!/bin/bash
# Partition, account, QOS and GPU constraint are those of the cluster we used; change them for yours.
# run.sbatch for a Slurm GPU cluster: one process on one GPU, submitted from the checkout root with the uv
# environment in .venv-gpu (uv sync --locked).
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --constraint=<gpu-type>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@90
#SBATCH --output=outputs/slurm/%x-%j.out
set -euo pipefail
RUNTIME=/tmp/fbtrl-$SLURM_JOB_ID
mkdir -p "$RUNTIME"
export TRITON_HOME="$RUNTIME" TRITON_CACHE_DIR="$RUNTIME/triton" TORCHINDUCTOR_CACHE_DIR="$RUNTIME/inductor"
cd "$SLURM_SUBMIT_DIR"
export FBT_RL_OUTPUTS=${FBT_RL_OUTPUTS:-$PWD/outputs/fbt_rl} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
${PYTHON:-.venv/bin/python} -u -m ft.$MODULE --config "$CONFIG" ${ARGS:-} &
child=$!
trap 'kill -TERM $child' TERM
wait $child || wait $child
