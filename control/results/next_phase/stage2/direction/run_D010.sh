#!/bin/bash
# STAGE2_PLAN.md Amendment 1: D at diag_010 (post hoc, exploratory); same settings as the main D runs.
cd /ssd0/foke/score_centering
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=results/next_phase/stage2/direction
.venv/bin/python scripts/next_phase/direction.py run --run-ids $D/ids_lunar_d010.txt --names diag_010 \
  --beh-batches 32 --onp-batches 96 --groups 32 --include-is --gj-baseline critic --seed 0 --workers 2 --out-dir $D/out_d010
.venv/bin/python scripts/next_phase/direction.py run --run-ids $D/ids_hopper_d010.txt --names diag_010 \
  --beh-batches 32 --onp-batches 96 --groups 32 --include-is --gj-baseline fit --fit-batches 8 --seed 0 --workers 2 --out-dir $D/out_d010
.venv/bin/python scripts/next_phase/direction.py summarize --in-dir $D/out_d010 --out $D/summary_d010.json
.venv/bin/python scripts/next_phase/kl_direction.py --in-dir $D/out_d010 --out $D/kl_direction_d010.json --workers 2
echo D010-DONE
