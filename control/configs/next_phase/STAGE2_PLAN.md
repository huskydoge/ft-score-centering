# NP Stage 2: exploratory diagnostics plan (written before any Stage 1 outcome was looked at)

Date: 2026-11-07, about 01:07 PST. Stage 1 was frozen at 01:03 (`preregistration.json`) and launched at 01:03.
When this file was written, no Stage 1 eval or outcome had been opened. Everything here is exploratory: it does not
change the frozen Stage 1 analysis (DESIGN.md §5) and is reported separately from it. DESIGN.md §6 lists the
diagnostics; this file fixes their parameters and adds the mechanism checks that use logged metrics only.

## Context from Stage 0 (pilots, SC-off only)

* G1: (c=1, N) passes in both tasks (Lunar median AUC 17.4 vs threshold −91.4; Hopper 795.5 vs 499.5).
  * Z at c = 1 fails in both tasks (Lunar −227.0, Hopper 41.9), so those cells are exploratory.
  * Lunar Z at c = 2 passes (−47.8).
  * D2 fails G1 in both tasks at c = 1.
* G2: W = D1 in both tasks.
  * Lunar: S(N) = 0.019, S(D1) = 0.082 (lower bound 0.032), S(D2) = 0.63.
  * Hopper: S(N) = 0.058, S(D1) = 0.49 (lower bound 0.067), S(D2) = 0.96.
* G3: K = 16 except Hopper L4 c = 2. There the reference correction is itself noise-dominated (median error ratio
  1.54 at K = 1024), so K = 1024 is used, flagged.
* Theory that the exploratory Z cells probe:
  * For truncated IS, SC-off has per-state expectation `E_q[w Q z] − b(s) m_w(s)`. SC-on has `E_q[w Q z] − V^q(s) m_w(s)`.
  * So SC makes the expected update invariant to the baseline. With a poor baseline (Z) and active truncation (c = 1), SC-off
    carries a spurious `−(b − V^q) m_w` term, with `m_w = −Σ_a (p − c q)_+ ∇log p(a)`.
  * The Z c = 1 learnability failure, against the c = 2 pass, is consistent with that term.

## D: direction diagnostic (DESIGN.md §6, bullet 3)

* Code: `src/sc_rl/next_phase/stage2/direction.py`, `scripts/next_phase/direction.py`.
* Per checkpoint, from the saved state and fresh episodes, using env seeds disjoint from training and eval:
  * Behaviour side: the update each arm would make from the same state. These are a_off and a_sc, the SC change c,
    and the Adam parameter steps step_off and step_sc.
  * On-policy side: gJ, an unbiased gradient of the undiscounted evaluation return, and gS, the lag-0 surrogate
    direction.
* Primary D quantities:
  * cos(E c, gJ);
  * the normalised first-order gain difference <E(step_sc − step_off), gJ>/‖E gJ‖, relative to <E step_off, gJ>/‖E gJ‖.
* Secondary D quantities: the same for gS; cos(E a_off, gJ) and cos(E a_sc, gJ); ‖E c‖/‖E a_off‖; batch-level variance ratio.
* Checkpoints: the SC-off arm's diag_050 and diag_090 of seeds 300–309, for Lunar (1,N), (1,W), (1,Z), (2,N), (2,Z).
  If the budget allows: Hopper (1,N), (1,W), (1,Z), seeds 300–304, diag_050.
* Sample sizes: fixed after the power pilot on Stage 0 checkpoints (the build workflow's report). The aim is SE of
  cos(E c, gJ) ≤ 0.1, within the 300M-transition `diag_transitions` budget. Recorded below before the run.
* Pooling: per cell, the mean over seeds and checkpoints, with a seed-level bootstrap CI and sign counts.
* Reading: if SC's change points uphill (gain difference > 0) in cells where Stage 1 shows a benefit, and is about 0
  where Stage 1 shows none, the drift pathway is supported. A positive gain difference with no outcome effect means
  the first-order effect is too small to matter. Harm with a negative gain difference supports "SC removes a
  helpful bias".

## Persistence (DESIGN.md §6, bullet 2)

* Code: `src/sc_rl/next_phase/stage2/persistence.py`, run on all SC-off pilot runs (dense checkpoints).
* For corr and base:
  * cross-round normalised inner products rho_ij within {0.50–0.53} and within {0.90–0.93}, across those two groups,
    and against round gap on the coarse 0.1–0.9 sequence;
  * accumulation factors over 4 consecutive checkpoints;
  * r = ‖E corr‖/‖E base‖.
* Reading:
  * Persistent corr (rho near 1, factor near 4): the drift accumulates over rounds, so a small per-round size can
    still matter.
  * Rotating corr (rho near 0, factor near 1): it averages out.

## Drift decomposition on Stage 1 (DESIGN.md §6, bullet 1)

`run_next.py drift`: both arms of every cell, the first 10 seeds, diag_050 and diag_090. It gives x for the
pre-registered dose-response and the variance ratio. The SC-on arm's values describe the states SC itself visits.

## Mechanism checks from logged metrics (no new env steps; added here)

* Per cell and arm, over training (`metrics.jsonl`), as the mean over seeds by 10 % bins of N:
  * entropy (Lunar) or log_std_mean (Hopper);
  * tail_mass; kl_q_p_mean; clip_fraction;
  * rel_center_grad_unbiased (the size of SC's change relative to the SC-off gradient, measured on every batch);
  * value_ev_vs_mc; actor_grad_norm_raw; grad_clip_scale; batch_undisc_return.
* Prediction (Z, c = 1): SC-off shows the spurious term's signature. That is either faster entropy or log_std
  collapse, or a drift of the policy toward or away from q (higher KL or tail mass), relative to SC-on.
* Within-cell, exploratory only, reported as such: the Spearman correlation across seeds between per-seed d and the
  SC-off run's mean rel_center_grad_unbiased.

## Sample sizes for D (filled in 2026-11-07 02:35 PST, before running D on any Stage 1 checkpoint)

The power pilot used Stage 0 checkpoints at diag_050, seed 0, with 64/64 batches. Its per-checkpoint SE of
cos(E c, gJ) was about 0.1–0.12, and the on-policy side dominated the gJ SEs. Hopper with the critic baseline
for gJ was noise-dominated, while a fitted gJ baseline (8 extra on-policy batches) resolved it.

* Settings for every checkpoint:
  * 32 behaviour batches, 96 on-policy batches, G = 32 groups (jackknife df 31), `--include-is`, seed 0.
  * gJ baseline: critic for Lunar, `fit` for Hopper.
  * K: the run's own aux_k, i.e. the frozen G3 value.
* Checkpoints:
  * Lunar, SC-off arm, diag_050 and diag_090 of seeds 300–309, for (1,N), (1,W), (1,Z), (2,N), (2,Z). That is 100 checkpoints.
  * Lunar, SC-on arm, same seeds and checkpoints, for (1,N) and (1,Z). That is 40 checkpoints, covering the states SC itself visits.
  * Hopper, SC-off arm, diag_050 and diag_090 of seeds 300–304, for (1,N), (1,W), (1,Z). That is 30 checkpoints.
* Budget: about 0.55–0.9M transitions per checkpoint, roughly 130M in total, against the 300M `diag_transitions` cap.
* Pooling (`direction.py summarize`), per cell and arm:
  * the stacked ratio-of-sums value, with a delete-one-seed jackknife t interval;
  * the mean of per-checkpoint values, with a seed t CI;
  * sign counts.
* Primary D quantities: `cos.c.gJ` and `gainn.diff.gJ`. Secondary: the same for gS, and `cos.a_off.gJ` against `cos.a_sc.gJ`.
* Known limitation of the frozen drift/G2 statistic: the naive within-batch U-statistic ignores the coupling from
  batch advantage normalisation. The persistence fixer's episode bootstrap puts naive/true at a median of 0.955
  (5–95 % range 0.07–1.12) for corr. The dose-response x is reported as frozen, plus a sensitivity version using the
  linearised statistic of `stage2/persistence.py`.

## Amendment 1 (2026-11-07 09:10 PST; post hoc, exploratory; written after seeing interim Stage 1 results)

The pre-registered dose-response x uses diag_050 and diag_090 only. In the Stage 0 pilot rows
(results/next_phase/pilot/gate_checkpoints.json), Hopper (1,N) has S = 0.12 at fractions 0.1–0.3, falling to 0.005
at 0.4–0.6. The interim learning curves and KL metrics of that cell diverge between arms early in training. Added,
and labelled post hoc wherever reported:

* `run_next.py drift --names diag_010 --out results/next_phase/stage2/drift_diag010.json`, plus a version over all
  three Stage 1 checkpoints (`drift_all3.json`). Both use the same statistic and seeds as the pre-registered x.
  The pre-registered file results/next_phase/diagnostics/drift_cells.json is not touched.
* D at diag_010, SC-off arm, seeds 300–309: Hopper (1,N), (1,W) and Lunar (1,N), (1,W), with the settings fixed
  above.
