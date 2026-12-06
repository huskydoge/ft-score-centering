#!/bin/bash
# Partition, account, QOS and GPU constraint are those of the cluster we used; change them for yours.
# A pool of RL runs on one 8-GPU node, one run per GPU: each GPU worker walks JOBS (lines of
# "name overrides...", rl.steps from the line or STEPS) in order and takes the first run that has no DONE marker and no live flock.
# A requeued or second node job resumes unfinished runs from their last.pt. Submit from the checkout root:
#   sbatch --export=ALL,JOBS=...,OUT=... ft/slurm/node-ft.sbatch
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --constraint=<gpu-type>
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --job-name=fbtrl-pool
#SBATCH --output=outputs/slurm/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True FBT_RL_OUTPUTS=${FBT_RL_OUTPUTS:-$PWD/outputs/fbt_rl}
CONFIG=${CONFIG:-ft/configs/rl-nanochat.yaml} STEPS=${STEPS:-600}

worker() {
  local gpu=$1 name args
  export CUDA_VISIBLE_DEVICES=$gpu TRITON_CACHE_DIR=/tmp/fbtrl-$SLURM_JOB_ID-$gpu/triton
  while read -r name args; do
    [[ -e $OUT/$name/DONE ]] && continue
    mkdir -p "$OUT/$name"
    # flock -n skips runs another worker holds; the lock dies with its process.
    flock -n -E 75 "$OUT/$name/.lock" ${PYTHON:-.venv/bin/python} -u -m ft.rl_nanochat --config "$CONFIG" \
      $args name=$name output_dir=$OUT/$name >> "$OUT/$name/train.log" 2>&1
    case $? in
      75) ;;
      # A run stopped by SIGTERM also exits 0, so DONE needs the final step in its metrics.
      0) steps=$(grep -oP '(?<=rl\.steps=)\d+' <<< "$args" | tail -1)
         grep -q "\"step\": ${steps:-$STEPS}, \"time\": [0-9.]*, \"mismatch" "$OUT/$name/metrics.jsonl" &&
           { touch "$OUT/$name/DONE"; rm -f "$OUT/$name/last.pt"; } ;;  # keep metrics only
      *) echo "$(date) $name failed on gpu $gpu" ;;
    esac
    [[ -e $OUT/.stop ]] && break
  done < "$JOBS"
}

for gpu in 0 1 2 3 4 5 6 7; do worker $gpu & done
# The runs save last.pt on SIGTERM; signal the whole process group, including the Python grandchildren.
trap 'trap - TERM; kill -TERM 0' TERM
wait; wait
