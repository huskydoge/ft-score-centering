# Next phase ("NP"): when does score centering (SC) help? Pre-registered design

Date: 2026-11-06. Author: Claude Code session, following up on `SC_NEXT_PHASE_DECISION.md` (2026-11-05).
**Authorization:** on 2026-11-06 the user asked to "continue the experiments and reach a solid, clear conclusion
about SC: whether it is effective, when, and why", and said there is "no limitation on resources". This lifts the
resource sign-off that `SC_NEXT_PHASE_DECISION.md` §6 asked for. That document's Study 1 (layers A/B/C) is the core
of this design. The extensions below use the extra compute: a full critic × cap factorial, a critic-free arm, more
seeds, and a V-trace replication. They are written here **before any pilot or confirmatory run of this phase**.
Earlier phases, their gates and their results are not modified.
Machine: 40 CPU cores. All learners run on CPU (tiny MLPs), so GPU use is 0 h. The executor runs up to 32
single-thread jobs at once.

## 0. Questions and how each one is answered

SC replaces the actor term `A_used * w * z` with `A_used * (w*z - m_w(s))`, where `m_w(s) = E_q[w z | s]` and
`w = min(rho, c)`. Relative to SC-off, the per-state expected change is `E_q[A_used | s] * m_w(s)` (the drift).
It is non-zero only if both factors are non-zero:
(a) truncation is active (`m_w != 0` requires `E_q[(rho - c)_+] > 0`), and
(b) the advantage that is actually used has a state-dependent conditional mean, i.e. a baseline residual.
SC also acts as a state-level control variate (the variance pathway), which needs only (a).

| question | answered by |
|---|---|
| Q1. With a normally fitted critic and strongly active truncation (c = 1), does SC change training outcomes? | primary family: Lunar c1·N, Hopper c1·N (n = 80 / 200) |
| Q2. Does the SC effect grow when the baseline residual grows (weak critic, no critic)? | interaction family: d(W) − d(N), d(Z) − d(N) at c = 1, per task |
| Q3. Does the SC effect grow with truncation strength? | interaction d(c1) − d(c2), normal critic, per task |
| Q4. Is SC a better fix than the simple alternatives (a better critic, a milder cap)? | practical contrasts (CI only) |
| Q5. Why: does the size of the measured drift predict the SC effect across all cells? | dose-response across cells (descriptive, pre-registered) |
| Q6. Severe staleness (Hopper L16, c = 2): does SC prevent degradation? (the +35 / +47 hint) | layer C, n = 30 |
| Q7. Does actor-only SC help standard V-trace (rho_bar = 1)? (5-pair result was inconclusive) | layer V, n = 40 per task |

## 1. Fixed recipe (unchanged from the follow-up main block)

TIS+GAE (`algo: tis_gae`), actor 64×64, critic 128×128 with independent parameters, time-to-go input. lr 1e-3
(follow-up lr pilot; both tasks; SC branches inherit). Actor grad clip 0.5. One actor step per batch. Critic: 4
epochs, lr 1e-3, minibatch 256, calibrated before training (mu0/sigma0 plus a validation-selected fit on 20k
initial-policy transitions). Batch-normalized GAE(0.99, 0.95) advantages, 4096-transition complete-episode batches.
Lags: LunarLander-v3 L = 16, Hopper-v5 L = 4 (layer C: Hopper L = 16). Lengths: Lunar 1M, Hopper 2M. Same eval
schedule as before: step 0, after calibration, at each 10 % of N, and a final eval. 20 episodes per point, 100 final,
20 deterministic final; the eval env seeds are shared by every method of a task.
Training code: the follow-up trainer plus one default-off option (`baseline: constant`, §2). Every run in this phase
uses the same code hash, which is recorded at freeze.

## 2. Factors

* **SC**: off (`tis_gae`) / on (`tis_gae_sc`); V-trace: `vtrace` / `vtrace_sc`.
* **cap c**: `tis_cap` ∈ {1, 2}. Truncation strength. Lag stays fixed, so learner staleness does not change.
* **critic level**:
  * **N** (normal): defaults.
  * **W** (weak): the first of D1 and D2 (in that order) that passes the manipulation check (§4 G2).
    * D1 = `{calibration: {transitions 20000, max_epochs 0, val_frac 0.2, sigma_floor 0.01, target mc_return},
      critic_epochs 1, critic_lr 1e-4}`. The critic is underfitted and tracks slowly. mu0/sigma0 are still
      calibrated, so the global level stays right; only the state-dependent part is weak.
    * D2 = `{calibration: {... max_epochs 0 ...}, critic_epochs 0}`. The state-dependent part stays frozen at its
      random initialization.
  * **Z** (no critic, constant baseline): `{baseline: constant, gae_lambda: 1.0}`. Then `A_raw = G_t - mu0`, the MC
    discounted return-to-go minus a constant, normalized per batch. This is REINFORCE with a batch baseline: the
    critic-free regime (as in group baselines for LLM RL) where SC is usually motivated. The critic is still
    fitted and logged, but it is never used by the actor.

## 3. Cells, arms, seeds

Each cell has two arms, SC-off and SC-on, paired by seed. Seeds 300+ are new; no earlier phase used them.

| layer | task, lag | cells (c, critic) | seeds | runs |
|---|---|---|---|---|
| A | Lunar L16 | (1,N) (1,W) (1,Z) (2,N) (2,W) (2,Z) | 300–379 (n = 80) | 960 |
| B | Hopper L4 | (1,N) | 300–499 (n = 200) | 400 |
| B | Hopper L4 | (1,W) (1,Z) (2,N) | 300–399 (n = 100) | 600 |
| C | Hopper L16 | (2,N) | 300–329 (n = 30) | 60 |
| V | Lunar L16, Hopper L4 | V-trace ρ̄ = c̄ = 1, N | 300–339 (n = 40) | 160 |

Run id: `fu.np_<layer>.<task>.<method>.L<lag>.c<c>.<critic>[.K<k>].s<seed>`. The critic token is N, D1, D2 or Z.
The results root is `results/next_phase` (separate ledger) and the configs root is `configs/next_phase`.
Confirmatory runs keep diag checkpoints at 10 / 50 / 90 % of N (no effect on the trajectory).

Seed counts (Q1 to Q3 precision). Planning SDs from earlier blocks: Lunar pair SD 22, Hopper 250.
* Lunar n = 80: primary CI half-width ≈ 4.9. Interaction SD ≈ 31, half-width ≈ 6.9, power ≈ 0.8 to detect an
  interaction of 10 (≈ 0.55 δ).
* Hopper (1,N) n = 200: half-width ≈ 35. When the true effect is 0, the probability that the CI lies inside ±δ
  (56.5) is ≈ 0.8 at SD 250.
* Hopper n = 100: half-width ≈ 50, which can exclude 2δ = 113.
* Layer C, n = 30: detects 2δ at SD ≈ 200 with power ≈ 0.8.
* Layer V, n = 40: half-width ≈ 0.32 · SD.

## 4. Stage 0 pilots and rules (SC-off only, pilot seeds 0, 1, 2, tuning eval seeds)

Block `pilot_stress`; full nominal length; pilot eval (10/20/5 episodes); dense diag fractions
{0.1, 0.2, 0.3, 0.4, 0.5, 0.51, 0.52, 0.53, 0.6, 0.7, 0.8, 0.9, 0.91, 0.92, 0.93}.
Pilot configs: Lunar L16 × c ∈ {1, 2} × {N, D1, D2, Z} (24 runs); Hopper L4 × c1 × {N, D1, D2, Z} plus c2·N
(15 runs); Hopper L16 c2·N (3 runs); V-trace Hopper L4 N (3 runs). Hopper pilot `aux_k` = 16; SC is off, so the
centre is only logged.

Reference values come from the follow-up phase (`configs/followup/fresh_gate.json` and the main-block SC-off arm):
J_random Lunar −189.25, Hopper 15.53. A_ref (median SC-off AUC, c = 2) Lunar 6.4, Hopper 983.5.
δ (meaningful difference) Lunar 17.99, Hopper 56.51.

* **G1 learnability** (median pilot AUC over the 3 seeds).
  * N at c = 1: AUC ≥ J_rand + 0.5 (A_ref − J_rand) (Lunar −91.4, Hopper 499.5). If a task fails, c = 1.5 is tried
    once for that task, and it then replaces c = 1 in all of that task's c = 1 cells. If 1.5 also fails, that task's
    c = 1 cells become exploratory.
  * W and Z cells: AUC ≥ J_rand + 0.25 (A_ref − J_rand) (Lunar −140.4, Hopper 257.5).
  * c = 2 N cells and layer C are not gated.
  * A cell that fails is still run, as **exploratory**. It is labelled as such and left out of every confirmatory
    family. (Comparing two arms that both fail to learn says little. Running the cell anyway avoids the
    "not run" gap from earlier phases.)
* **G2 W manipulation check** (per task, at c = 1, on the pilot diag checkpoints with fraction ≥ 0.1 and realized
  lag = L).
  * Statistic: S = Σ corr_sys_sq / Σ base_raw², pooled over seeds and checkpoints.
    * corr_sys_sq is the unbiased episode-level U-statistic of ‖E[batch correction]‖², i.e. Σ_{e≠f} S_e·S_f with
      S_e the per-episode sum of A_t m_w(s_t)/N. It is the same as in `scripts/next_phase/design_cap_check.py`.
    * base_raw is the norm of the SC-off batch gradient.
    * For Gaussian actors the centre uses K = 1024 auxiliary draws, fixed aux seed.
  * D_k passes if all three hold:
    1. the 90 % seed-bootstrap lower bound of S(D_k) is > 0 (10,000 resamples of the 3 seeds);
    2. S(D_k) ≥ 2·max(S(N), 0);
    3. D_k passes G1.
  * W = the first passing level among D1, D2. If neither passes, W = D1, labelled exploratory.
  * S is also computed and reported for Z and for c = 2, but it does not gate them.
* **G3 Gaussian K rule** (Hopper; per (lag, c, algo), on the N SC-off pilot checkpoints diag_050 and diag_090
  that are at full age).
  * Ladder {16, 64, 256, 1024}, reference K = 4096, 4 replicates; the cap is the cell's c (V-trace: 1).
  * Pick the smallest K with median ‖g_corr(K) − g_corr(ref)‖ / ‖g_corr(ref)‖ ≤ 1/3. If none qualifies: 1024,
    flagged.
  * The same K is used for every critic level and both arms at that (lag, c, algo).
* **Freeze**: the gate outcomes, the W choice, K, the cell labels, seeds, endpoints and analysis are written to
  `configs/next_phase/preregistration.json` plus `run_manifest.json` with sha256. The freeze happens before any
  Stage 1 run starts.

## 5. Stage 1 analysis plan (fixed now)

Endpoint: undiscounted stochastic-policy eval-return AUC over env steps / N (12 points), as in the follow-up.
Per seed, d = AUC(SC-on) − AUC(SC-off). Tests: two-sided Monte Carlo sign-flip, 10^6 flips, seed 12345,
p = (1 + #{|T*| ≥ |T|}) / (1 + B). 95 % paired-t CI, plus a bootstrap CI.

* **F1 primary (Holm, 2 tests)**: mean d in Lunar (1,N) and Hopper (1,N).
  * Lunar equivalence: CI ⊂ ±18.
  * Hopper: equivalence if CI ⊂ ±56.5; large-effect exclusion if CI ⊂ ±113.
* **F2 interactions (Holm over the confirmatory ones; at most 6)**. Per seed, on the seeds two cells share:
  * Lunar: d(1,W) − d(1,N); d(1,Z) − d(1,N); d(1,N) − d(2,N).
  * Hopper (seeds 300–399): the same three contrasts.
* **F3 other simple effects (Holm over the confirmatory ones; at most 11)**: Lunar (1,W) (1,Z) (2,N) (2,W) (2,Z);
  Hopper (1,W) (1,Z) (2,N); layer C; layer V Lunar; layer V Hopper.
* **Practical contrasts (CI only, no tests)**, per task:
  * (1,W)+SC − (1,N)off and (1,Z)+SC − (1,N)off: does SC fix a poor baseline as well as a fitted critic does?
  * (1,N)+SC − (2,N)off: c = 1 with SC versus simply using c = 2.
  * (1,N)off − (2,N)off: the cost of the harsher cap.
* **Dose-response (Q5; descriptive, pre-registered)**.
  * For every cell: x = signed sqrt of pooled S (as G2) measured on the SC-off arm's diag_050 and diag_090
    checkpoints of the first 10 seeds; y = mean d / δ_task.
  * Report the Spearman correlation across all cells, a scatter plot, and the variance ratio
    Σ noise_var(SC) / Σ noise_var(off) per cell.
  * Prediction: |y| grows with x; cells with x ≈ 0 have y ≈ 0.
* **Secondary endpoints** (per cell, CI only): final return (100 eps), discounted AUC, return at 50 %,
  deterministic final, and the instability rate. A run counts as unstable if its final improvement over J_rand is
  < ½ of its best interval-eval improvement.
* **Failures**: analysis uses complete pairs only, with per-arm failure counts reported. Sensitivity check: a rank
  test where a failed run takes the worst rank.
* **Labels**: a cell that failed G1 or G2 is exploratory, gets CIs only, and is excluded from F1–F3 (Holm is
  re-sized accordingly).

Allowed readings (from `SC_NEXT_PHASE_DECISION.md` §7, extended):
* F1 equivalence plus positive F2 → "SC matters only when the baseline has a state-dependent residual; with a fitted
  critic it is redundant even when truncation is active."
* F1 equivalence and F2 ≈ 0 → "no practical SC benefit in this recipe, even with poor baselines."
* F1 benefit → SC helps even with a fitted critic; then check against c = 2 off and run the conditional lr
  follow-up (`SC_NEXT_PHASE_DECISION.md` §3, new seeds 500+).
* Harm is reported as harm. The direction diagnostic (Stage 2) tests whether removing the drift moves downhill.

## 6. Stage 2 diagnostics (exploratory; after Stage 1 is frozen and running)

* Offline drift decomposition on all arms (episode-level systematic vs noise; corrections and variance ratios).
* Persistence of the correction across rounds, from the pilot's 0.50–0.53 and 0.90–0.93 checkpoints.
* Direction diagnostic D, as in `SC_NEXT_PHASE_DECISION.md` §3, on SC-off checkpoints of Lunar (1,N) (1,W) (1,Z).
  * The expected correction E[Δ] comes from many fresh behaviour batches.
  * g* comes from large on-policy MC batches with a critic baseline.
  * Report cos(E[Δ], g*) and whether E[g_SC] is better aligned with g* than E[g_off].
