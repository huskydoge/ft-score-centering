# NP exploratory training experiment X1: does a better critic make SC redundant on Hopper? Design

Date: 2026-11-07, about 03:45 PST. Written before any X1 run.

**Status: exploratory.** It is not part of the frozen NP families and is reported separately.

## Motivation

* F1 found a clear SC benefit on Hopper at c = 1 with the normal critic: d = +96, CI [66, 126], n = 200.
* The drift account (DESIGN.md §0) says SC's expected effect is `E_q[A_used | s] m_w(s)`. That is non-zero only
  through the baseline residual, and the residual includes the batch-normalisation shift of A.
* G2 measured the systematic correction for Hopper N at S = 0.058, three times Lunar N's 0.019 (where SC had no
  effect).
* Per-step diagnostics on Hopper (1,N) did not find a first-order direction or KL effect (Stage 2 D: cos(E c, gJ)
  ≈ −0.06, 5+/5−). So the per-step diagnostics cannot tell whether the benefit runs through the baseline residual.
* X1 tests that directly. If the benefit is the residual pathway, a better-fitted critic should shrink both S and
  SC's benefit.

## Arms

Hopper-v5 L4, tis_cap 1.0, aux_k 16, actor lr 1e-3, the frozen training code b3cf11b98b07e996, and otherwise the
Stage 1 np_B (1,N) recipe. Only the critic level changes:

* **N+ (better critic):** `critic_epochs: 16`, against N's 4. The critic gets four times more fitting per batch, same
  lr and same calibration.
* Each run has SC-off and SC-on arms, paired by seed.

## Stage X0: manipulation and learnability pilot

* N+ SC-off, seeds 0–2, block `pilot_stress` (tuning eval), full length, dense diag fractions as in the NP pilots.
* The pilot measures:
  * S(N+), the G2 statistic at c = 1, compared with the frozen S(N) = 0.0575;
  * value_ev_vs_mc;
  * the median AUC.
* No gate: the cell runs whatever the pilot shows, and the pilot numbers are reported. If S(N+) ≥ S(N), X1 is read as
  "the manipulation did not reduce the residual", and its outcome cannot speak to the question.

## Stage X1: comparison

* Seeds 700–799 (n = 100 pairs; no other phase used them). Confirmatory eval seeds. Block `np_x1`.
* Primary quantity: d(N+) = AUC(on) − AUC(off), with a 95 % paired-t CI, a bootstrap CI and an MC sign-flip p.
* Key comparison: d(N+) against Stage 1's d(N), which has n = 200 on seeds 300–499. The seed sets differ, so it is
  unpaired: a Welch 95 % CI of d(N+) − d(N).
* Practical contrast, also unpaired (Welch CI): N+ SC-off against N SC-on. Does a better critic do as well as SC?
* Also reported: S per arm from the drift split (first 10 seeds, diag_050 and diag_090), plus value EV and KL
  trajectories (mechanism script).

## Readings (descriptive, since this is exploratory)

* d(N+) − d(N) < 0 with S(N+) < S(N): consistent with "SC's Hopper benefit is the baseline-residual pathway; a better
  critic removes the need for SC".
* d(N+) ≈ d(N) with S(N+) < S(N): the benefit does not come from the residual size. Look for another pathway, such
  as variance or optimiser dynamics.
* The N+ SC-off against N SC-on contrast is reported with its CI either way.
