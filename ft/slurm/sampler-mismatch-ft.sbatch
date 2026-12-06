#!/bin/bash
# Partition, account, QOS and GPU constraint are those of the cluster we used; change them for yours.
# sampler_mismatch.sbatch on one 8-GPU node: one run per GPU. Each GPU worker walks JOBS (lines of
# "name overrides...") and takes the first run with no DONE marker and no live flock; a requeued or
# second node job resumes unfinished runs from their last.pt. CHECKPOINT, if set, overrides the config's.
# Submit from the checkout root:
#   sbatch --export=ALL,JOBS=ft/runs/reuse/ft-reuse-fix-runs.txt,OUT=... ft/slurm/sampler-mismatch-ft.sbatch
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --constraint=<gpu-type>
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --job-name=fbt-sampler-rl
#SBATCH --output=outputs/slurm/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True
CONFIG=${CONFIG:-ft/configs/rl-sampler-mismatch.yaml}
STEPS=$(grep -oP '^\s+steps:\s*\K\d+' "$CONFIG" | head -1)

worker() {
  local gpu=$1 name args
  export CUDA_VISIBLE_DEVICES=$gpu TRITON_CACHE_DIR=/tmp/fbtrl-$SLURM_JOB_ID-$gpu/triton
  while read -r name args; do
    [[ -z $name || $name == \#* || -e $OUT/$name/DONE ]] && continue
    mkdir -p "$OUT/$name"
    flock -n -E 75 "$OUT/$name/.lock" ${PYTHON:-.venv/bin/python} -u -m ft.rl_nanochat --config "$CONFIG" \
      $args ${CHECKPOINT:+checkpoint=$CHECKPOINT} output_dir=$OUT/$name >> "$OUT/$name/train.log" 2>&1
    case $? in
      75) ;;
      # A run stopped by SIGTERM also exits 0, so DONE needs the final evaluation in its metrics.
      0) grep -q "\"step\": $STEPS, \"time\": [0-9.]*, \"eval/" "$OUT/$name/metrics.jsonl" &&
           { touch "$OUT/$name/DONE"; rm -f "$OUT/$name/last.pt"; } ;;
      *) echo "$(date) $name failed on gpu $gpu" ;;
    esac
  done < "$JOBS"
}

for gpu in 0 1 2 3 4 5 6 7; do worker $gpu & done
trap 'trap - TERM; kill -TERM 0' TERM
wait; wait
