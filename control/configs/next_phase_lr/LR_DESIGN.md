# NP conditional follow-up: does SC's Hopper benefit survive per-arm lr tuning? Pre-registered design

Date: 2026-11-07, about 03:45 PST. Written before any run of this follow-up.

## Trigger

DESIGN.md §5 ("F1 benefit → … run the conditional lr follow-up (SC_NEXT_PHASE_DECISION.md §3, new seeds 500+)")
and SC_NEXT_PHASE_DECISION.md §3 ("run only when, after Holm, one task of the primary family shows an SC benefit").

The trigger is the F1 Stage 1 result `hopper.tis_gae.L4.c1.N`. It was computed at 03:33 from
`results/next_phase/analysis/interim_F1_0333.json`, when every run of both F1 cells was complete; the other families
were still running. The result: n = 200, mean d = +95.95, 95 % t-CI [66.1, 125.8], Holm p = 2e-6.

Lunar (1,N) was equivalent: d = −2.51, CI [−6.0, 1.0]. So the follow-up is run for Hopper only.

## Question

At the Hopper Stage 1 recipe (L4, c = 1, normal critic, K = 16), give each arm its own best actor lr. Does SC-on
still beat SC-off? This tests whether SC's benefit is only a substitute for a step-size choice.

## Arms and recipe

* SC-off is `tis_gae` and SC-on is `tis_gae_sc`. Both use Hopper-v5 L4, tis_cap 1.0, critic level N and aux_k 16
  (the frozen G3 value).
* Everything else is identical to Stage 1 np_B (1,N): the configs/next_phase matrix defaults and the same frozen
  training code (followup_code_hash b3cf11b98b07e996).
* The only factor varied is `actor_lr`.

## lr grid

{5e-4, 1e-3, 2e-3, 4e-3}. SC_NEXT_PHASE_DECISION.md §3 fixed {1e-3, 2e-3, 4e-3}; 5e-4 is added here. The extension can
only help an arm find a better lr, so it is conservative for the claim "SC's benefit survives tuning". It is a
documented deviation.

## Stage L0: lr selection pilot

* Seeds 0–9. The decision document's seeds 0–2 are extended to 10 seeds, because Hopper's per-run AUC SD is about
  200–250 and 3 seeds cannot separate lrs (a documented deviation; conservative for the same reason).
* Block `pilot_stress`, so tuning eval seeds are used. Full length (2M). Pilot eval (10/20/5 episodes).
* 4 lr × 2 arms × 10 seeds = 80 runs.
* Selection rule, the house rule of the follow-up phase lr pilot, applied separately for each arm:
  * lr* is the lr with the highest mean undiscounted AUC over the 10 pilot seeds.
  * Any lr whose mean is within one seed-SE (the SE of the best lr's mean) of the best counts as tied. Among tied
    lrs the smallest is chosen.
  * A failed or non-finite pilot run counts as AUC = J_random (15.53) for this rule, and the count is reported.

## Freeze

* Written to `configs/next_phase_lr/preregistration.json` plus `run_manifest.json`, each with sha256: the selection
  table, lr*_off, lr*_on, seeds, the endpoint, the analysis, and the sha256 of the analysis code.
* The freeze happens before any confirmation run starts.

## Stage L1: confirmation

* Seeds 500–699 (n = 200 pairs; no earlier phase used them). Confirmatory eval seeds. Block `np_lr`.
* For each seed, SC-off runs at lr*_off and SC-on runs at lr*_on, paired by seed.
* Endpoint: the Stage 1 endpoint. That is the undiscounted stochastic-policy eval-return AUC over 12 points, with
  d = AUC(on, lr*_on) − AUC(off, lr*_off).
* Test: two-sided Monte Carlo sign-flip (10^6 flips, seed 12345), α = 0.05. It is a single test in its own family.
  Also reported: a 95 % paired-t CI and a bootstrap CI.
* Secondary endpoints, CI only: final return (100 episodes), discounted AUC, return at 50 %, deterministic final,
  and the instability rate (Stage 1 definition).
* Failures: complete pairs only, with failure counts reported, plus a worst-rank sensitivity test (as in Stage 1).

## Allowed readings

* d > 0 with p < 0.05: "SC's Hopper benefit survives per-arm lr tuning".
* 95 % CI within ±δ = ±56.5: "the benefit is equivalent to what lr tuning gives SC-off" (SC is not needed when lr is
  tuned).
* d < 0 with p < 0.05: harm after tuning.
* Otherwise: inconclusive.
* If lr*_off = lr*_on = 1e-3, L1 is a replication of F1 on new seeds and is read as such.
* The pilot selection table is reported in full. Its per-lr curves show whether SC widens the usable lr range, and
  are descriptive only.
