# NP exploratory experiment X3: does SC still help at a small step size, and does it widen the stable lr range on Lunar? Design

Date: 2026-11-07, about 13:05 PST. Written before any X3 run. **Status: exploratory.** It is not part of the frozen
NP families (configs/next_phase) or the lr follow-up (configs/next_phase_lr), and is reported separately.

## What was known when this was written

* **Stage 1 F1.** Hopper L4 c = 1, critic level N, both arms at actor lr 1e-3, seeds 300–499: d = +96 [66, 126].
  The secondaries were also positive: final_return +150 [53, 247], det_final_return +269 [125, 414].
* **lr follow-up confirm.** Seeds 500–699, each arm at its pilot-selected lr: d = AUC(on, 1e-3) − AUC(off, 5e-4) =
  +125 [104, 147] (results/next_phase_lr/analysis/lr_followup.json). Its secondaries showed a trade-off:
  * final_return: +22 [−60, 105];
  * det_final_return: −216 [−342, −90];
  * unstable rate: 7.5 % on against 1 % off.
  * Relative to Stage 1 (unpaired), SC-off at 5e-4 had a lower AUC than SC-off at 1e-3 (−34 [−62, −7]) but higher
    final returns (+119 stochastic, +426 deterministic).
* **lr pilot plus X2** (Hopper, seeds 0–9, tuning eval). Mean AUC ± SE:

  | lr | SC-off | SC-on |
  |---|---|---|
  | 2.5e-4 | 590 ± 11 | 602 ± 13 |
  | 5e-4 | 895 ± 26 | 866 ± 29 |
  | 1e-3 | 805 ± 35 | 911 ± 26 |
  | 2e-3 | 397 ± 63 | 929 ± 60 |
  | 4e-3 | 308 ± 42 | 785 ± 80 |

* **Mechanism so far (Stage 2, post hoc for diag_010).** On Hopper (1,N) early in training, SC's change points
  uphill on the return gradient: cos(E c, gJ) = +0.35 (8 of 10 positive). It also opposes the first-order growth of
  KL(q‖p): cos(c, ∇KL) = −0.63 [−0.90, −0.36]. SC-off at large lr collapses. A step-size-dependent benefit would
  fit "SC removes a drift term whose harm grows with the step size".
* **Open questions.**
  1. At SC-off's own best lr (5e-4), is SC's AUC effect about 0 (the pilot suggests −29 ± 39), or still positive?
  2. With both arms at that same small lr, is SC's final performance better, worse or the same?
  3. Is the "wider stable lr range" Hopper-specific, or does Lunar show it too? On Lunar with the N critic at 1e-3,
     SC is equivalent (F1).

## X3a: Hopper, both arms at actor lr 5e-4

* Recipe: Hopper-v5, tis_gae against tis_gae_sc, L4, overrides {tis_cap: 1.0, aux_k: 16, actor_lr: 5e-4}, critic
  level N (no critic overrides).
  * Frozen training code b3cf11b98b07e996, NP child runner.
  * This is the lr follow-up's SC-off confirm recipe exactly; only the SC-on arm's lr differs from that confirm.
* Seeds 800–999 (n = 200 pairs; no earlier phase used them). Block `np_x3`, confirmatory eval (the default eval
  protocol, as in Stage 1 and the lr confirm).
* Primary: d(5e-4) = AUC(on) − AUC(off), paired by seed. Reported with:
  * a 95 % paired-t CI;
  * a percentile bootstrap CI (20 000 resamples, seed 0);
  * an MC sign-flip p (1e6 flips, seed 12345, two-sided).
  * Conventions are sc_rl.next_phase.stats.summarize.
* Readings, fixed now, at α = 0.05 with the Hopper margin δ = 56.51:
  * **benefit:** the CI excludes 0 and d > 0;
  * **harm:** the CI excludes 0 and d < 0;
  * **equivalent:** the CI lies inside ±δ. This can hold together with "benefit" or "harm", and both are then
    reported;
  * **inconclusive:** none of the above.
* Key contrast (unpaired, Welch 95 % CI): d(5e-4) − d(1e-3, Stage 1 F1). A negative value means SC's benefit
  shrinks at the smaller step size.
* Secondaries, each a paired CI only: final_return, det_final_return, return_at_10pct, return_at_50pct, disc_auc,
  and the unstable indicator (sc_rl.next_phase.stats.unstable).
* Unpaired arm checks (Welch):
  * X3 SC-off at 5e-4 against lr-confirm SC-off at 5e-4 (replication of that arm across seed sets);
  * X3 SC-on at 5e-4 against Stage 1 SC-on at 1e-3, and against lr-confirm SC-on at 1e-3 (does SC-on gain from the
    larger step?).
* Mechanism, descriptive: the mechanism script (scripts/next_phase/mechanism.py) on both arms. KL(q‖p), tail mass
  and log_std trajectories show whether the KL/tail inflation that SC removes at 1e-3 is also present at 5e-4.
* Failures: complete pairs only, with failure counts per arm. Sensitivity: worst-rank test.

## X3b: Lunar lr sweep, both arms

* Recipe: LunarLander-v3, tis_gae against tis_gae_sc, L16, tis_cap 1.0, critic level N (the Stage 1
  lunar.tis_gae.L16.c1.N cell's recipe), plus actor_lr.
* Grid: actor lr ∈ {5e-4, 1e-3, 2e-3, 4e-3, 8e-3}, both arms, seeds 0–9.
  * Block `pilot_stress`, tuning eval (pilot_eval), full nominal length.
  * 100 runs.
* Descriptive only: mean AUC ± seed SE per arm and lr, mean paired d per lr with a t CI, and final return and
  det_final_return per arm and lr.
* Reading:
  * If SC-off's AUC falls with lr faster than SC-on's, as on Hopper, then "SC widens the stable step-size range" is
    not Hopper-specific.
  * If both arms track each other over the grid, it is a Hopper/continuous-action property.
  * No test or decision rule, n = 10.

## Not changed

configs/next_phase, configs/next_phase_lr, configs/next_phase_x and configs/next_phase_x2, and their results, are
not touched. X3 has its own matrix (configs/next_phase_x3/experiment_matrix.yaml, generated from the NP matrix with
X3 budget blocks and seeds) and its own results root (results/next_phase_x3). The X3a run list and config hashes, and
the sha256 of this file, are written to configs/next_phase_x3/x3_manifest.json before the first X3a run.
