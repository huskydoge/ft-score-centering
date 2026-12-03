#!/bin/bash
# Runs every line of a run list ("name overrides...") one after another on the local GPU, skipping finished runs.
# The Slurm pools in ft/slurm/ run the same lists one run per GPU.
#   bash ft/run_list.sh ft/runs/final/b3-weight-offset.txt outputs/fbt_rl/nanochat/mbz-final [config]
set -uo pipefail
JOBS=$1 OUT=$2 CONFIG=${3:-ft/configs/rl-nanochat.yaml}
while read -r name args; do
  [[ -z $name || $name == \#* || -e $OUT/$name/DONE ]] && continue
  mkdir -p "$OUT/$name"
  ${PYTHON:-.venv/bin/python} -u -m ft.rl_nanochat --config "$CONFIG" $args ${CHECKPOINT:+checkpoint=$CHECKPOINT} \
    name=$name output_dir=$OUT/$name >> "$OUT/$name/train.log" 2>&1 && touch "$OUT/$name/DONE"
done < "$JOBS"
