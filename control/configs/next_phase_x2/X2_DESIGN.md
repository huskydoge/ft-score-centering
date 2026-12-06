# NP exploratory X2: lr grid boundary check for the lr follow-up (added 2026-11-07 07:05 PST)

The lr follow-up selection (configs/next_phase_lr/selection.json) chose lr*_off = 5e-4, the lowest lr in its grid.
The SC-off optimum may therefore lie below the grid. The frozen confirmation L1 is run unchanged.

X2 adds a descriptive check: both arms at actor_lr 2.5e-4, seeds 0–9. It uses the exact lr pilot recipe: block
`pilot_stress` (tuning eval seeds), pilot eval, tis_cap 1.0, aux_k 16, normal critic, and the same training code.

* Reading: if SC-off at 2.5e-4 has a mean pilot AUC above its 5e-4 value by more than one SE, the L1 comparison is
  reported with the caveat that SC-off may not be fully tuned. Otherwise 5e-4 is taken as SC-off's optimum within
  a factor of 2.
* X2 changes no frozen decision.
