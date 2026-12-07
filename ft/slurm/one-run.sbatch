#!/bin/bash
# One run (the first line of JOBS) on one GPU; used for the long-T (T=1024) runs of group 3.
# Partition, account, QOS and GPU constraint are placeholders; set them for your cluster. Submit from the checkout root:
#   sbatch --export=ALL,JOBS=...,OUT=... ft/slurm/one-run.sbatch
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --constraint=<gpu-type>
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --job-name=fbtrl-one
#SBATCH --output=outputs/slurm/%x-%j.out
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True FBT_RL_OUTPUTS=$PWD/outputs/fbt_rl TRITON_CACHE_DIR=/tmp/fbtrl-$SLURM_JOB_ID
read -r name args < "$JOBS"
mkdir -p "$OUT/$name"
${PYTHON:-.venv/bin/python} -u -m ft.rl_nanochat --config ft/configs/rl-nanochat.yaml $args name=$name output_dir=$OUT/$name \
  >> "$OUT/$name/train.log" 2>&1 && touch "$OUT/$name/DONE"
