#!/bin/bash
# Partition, account, QOS and GPU constraint are those of the cluster we used; change them for yours.
# Sampler-side mismatch RL (report, Appendix "Sampler-side mismatch details"). Each worker claims the next unclaimed run
# of the runs file (a mkdir lock) and trains it, so array tasks on several partitions and an
# interactive GPU share one queue:
#   sbatch --array=0-17 ft/slurm/sampler_mismatch.sbatch
#   sbatch -p brisket --qos=brisket_qos --array=0-6 ft/slurm/sampler_mismatch.sbatch
#   bash ft/slurm/sampler_mismatch.sbatch   # repeat until it prints "no run left"
# The stronger-mismatch batch sets RUNS_FILE=ft/runs/rl-sampler-strong-runs.yaml
# and RUNS=outputs/fbt_rl/nanochat/rl-sampler-strong (sbatch --export=ALL,RUNS_FILE=...,RUNS=...).
# A requeued task finds its own unfinished claim and resumes from the run's last.pt. A run whose
# worker is not running and that has logged nothing for 30 minutes is taken over by a new worker.
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --job-name=fbt-sampler-rl
#SBATCH --output=outputs/slurm/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=${PYTHON:-.venv/bin/python}
RUNS=${RUNS:-outputs/fbt_rl/nanochat/rl-sampler}
RUNS_FILE=${RUNS_FILE:-ft/runs/rl-sampler-mismatch-runs.yaml}
WORKER=${SLURM_JOB_ID:-local-$(hostname)-$$}
mkdir -p $RUNS
# Run directory names, slowest first: name-sSEED, then that run's overrides, NUL-separated per line.
SPEC='
import sys, yaml
spec = yaml.safe_load(open(sys.argv[1]))
runs = sorted(spec["runs"].items(), key=lambda kv: not any("epochs" in a for a in kv[1]))
jobs = {f"{name}-s{seed}": [f"seed={seed}", *args] for name, args in runs for seed in spec["seeds"]}
if len(sys.argv) == 2:
    print("\n".join(jobs))
else:
    sys.stdout.write("\0".join(jobs[sys.argv[2]]))
'
mine=""
for run in $($PY -c "$SPEC" $RUNS_FILE); do
  [ -f $RUNS/$run.claim/done ] && continue
  if [ "$(cat $RUNS/$run.claim/worker 2>/dev/null)" = "$WORKER" ]; then mine=$run; break; fi
done
if [ -z "$mine" ]; then
  for run in $($PY -c "$SPEC" $RUNS_FILE); do
    if mkdir $RUNS/$run.claim 2>/dev/null; then echo "$WORKER" > $RUNS/$run.claim/worker; mine=$run; break; fi
  done
fi
if [ -z "$mine" ]; then
  # A preempted task can wait days for its requeue; its run is stranded until someone takes it.
  running=$(squeue -u $USER -h -t R -o %A || true)
  for run in $($PY -c "$SPEC" $RUNS_FILE); do
    c=$RUNS/$run.claim
    [ -f $c/done ] && continue
    grep -qs '"step": 300, "time": [0-9.]*, "eval/' $RUNS/$run/metrics.jsonl && continue
    old=$(cat $c/worker 2>/dev/null) || continue
    echo "$running" | grep -qx "$old" && continue
    [ -n "$(find $RUNS/$run/metrics.jsonl $c/worker -mmin -30 2>/dev/null)" ] && continue
    if mkdir $c/taken-from-$old 2>/dev/null; then echo "$WORKER" > $c/worker; mine=$run; break; fi
  done
fi
[ -n "$mine" ] || { echo "no run left"; exit 0; }
mapfile -d '' ARGS < <($PY -c "$SPEC" $RUNS_FILE "$mine")
echo "worker $WORKER on $(hostname): $mine ${ARGS[*]}"
$PY -u -m ft.rl_nanochat --config ${CONFIG:-ft/configs/rl-sampler-mismatch.yaml} \
  output_dir=$RUNS/$mine "${ARGS[@]}" &
child=$!
trap 'kill -TERM $child' TERM
wait $child || wait $child
grep -q '"step": 300, "time": [0-9.]*, "eval/' $RUNS/$mine/metrics.jsonl && touch $RUNS/$mine.claim/done
