#!/bin/bash
# NP Stage 2 direction diagnostic D, settings fixed in configs/next_phase/STAGE2_PLAN.md. Resumable.
cd /ssd0/foke/score_centering
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=results/next_phase/stage2/direction
W=${W:-6}
.venv/bin/python $D/../make_dir_ids.py
.venv/bin/python scripts/next_phase/direction.py run --run-ids $D/ids_lunar.txt --names diag_050,diag_090 \
  --beh-batches 32 --onp-batches 96 --groups 32 --include-is --gj-baseline critic --seed 0 --workers $W --out-dir $D/out
.venv/bin/python scripts/next_phase/direction.py run --run-ids $D/ids_hopper.txt --names diag_050,diag_090 \
  --beh-batches 32 --onp-batches 96 --groups 32 --include-is --gj-baseline fit --fit-batches 8 --seed 0 --workers $W --out-dir $D/out
.venv/bin/python scripts/next_phase/direction.py summarize --in-dir $D/out --out $D/summary.json
