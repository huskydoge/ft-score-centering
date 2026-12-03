# NP follow-up X4: SC's effect at step sizes above the default. Pre-registered confirmation. Design

Date: 2026-11-23. Written before any X4 run. It was revised once before the freeze, after an independent pre-freeze
review; no run had started.

**Status: pre-registered follow-up [P]**, with its own Holm family of three tests. It does not change:
* the frozen NP families (configs/next_phase);
* the lr follow-up (configs/next_phase_lr);
* the exploratory X1–X3 (configs/next_phase_x*).

Their results are not touched. The user authorised this block on 2026-11-23: about 280M training transitions and
about 19 CPU-hours, CPU only. The Lunar sensitivity arm added after the review costs about 40M transitions and about
1.7 CPU-hours more.

## Why

The control write-up says that SC's benefit grows with the step size, and that SC widens the range of usable step
sizes. The evidence for both is exploratory: 10-seed lr sweeps on tuning eval seeds (SC_CONCLUSIONS.md §4.1; X2,
X3b and the lr pilot).
* The paired per-lr effects are post hoc [PH].
* The only large-n lr points are both on Hopper:
  * 1e-3, Stage 1 F1 [C];
  * 5e-4, X3a [E].
  * On confirmation seeds, SC-off's AUC is best at 1e-3 (899 against 862 at 5e-4). Under the pilot house rule, its
    best is 5e-4. So no large-n point lies clearly above SC-off's best lr.
* On Lunar, no lr other than the default has more than 10 seeds. Lunar also has no per-arm-tuned test like Hopper's [P].

X4 tests SC's effect at step sizes 2–4 times the default on fresh seeds with confirmatory eval.

## What was known when this was written (seeds 0–9, tuning eval)

| task, lr | AUC SC-off (mean ± SE) | AUC SC-on | paired d (pilot) |
|---|---|---|---|
| Lunar 1e-3 | 18.0 ± 2.3 | 16.3 ± 2.0 | −1.7 |
| Lunar 2e-3 | 19.3 ± 10.5 | 50.0 ± 4.8 | +30.7 |
| Lunar 4e-3 | 12.8 ± 4.6 | 59.3 ± 6.7 | +46.4 (SD 22.2, 9 of 10 positive) |
| Lunar 8e-3 | −62.5 ± 8.0 | 24.5 ± 10.1 | +87.0 |
| Hopper 5e-4 | 895 ± 26 | 866 ± 29 | −28 |
| Hopper 1e-3 | 805 ± 35 | 911 ± 26 | +106 |
| Hopper 2e-3 | 397 ± 63 | 929 ± 60 | +531 (SD 300, 10 of 10 positive) |

Lunar on@4e-3 − off@1e-3 on the same pilot seeds is +41.3 (SD 23.4, 9 of 10 positive). Stage 1 at 1e-3 [C] gives
Lunar c1 N −2.5 [−6.0, +1.0] (equivalent) and Hopper c1 N +96 [+66, +126].

**Disclosure.** The X3b design (configs/next_phase_x3/X3_DESIGN.md) pre-specified that sweep as descriptive only, with
no decision rule. Two choices below were made after its table was visible:
* applying the house rule to it;
* the equal-high-lr choices.

Error rates are unaffected, because every test uses fresh seeds and confirmatory eval seeds. But the lrs were picked
where the pilot effects looked large, so those pilot effects are biased upward (winner's curse). X4's estimates are
not.

## Selection of the learning rates (fixed now, from pilot data only)

* **Per-arm tuned lr, Lunar.** We apply the lr follow-up's house rule (configs/next_phase_lr/LR_DESIGN.md Stage L0;
  sc_rl.next_phase.lr_followup.choose) to the X3b sweep, separately per arm.
  * lr* is the lr with the highest mean AUC over seeds 0–9.
  * An lr counts as tied if its mean ≥ best mean − SE of the best lr's mean. The smallest tied lr is chosen.
  * A failed run counts as AUC = J_random. No X3b run failed.
  * SC-off: the best is 2e-3 (19.29, SE 10.50), so the threshold is 8.79. Tied: 1e-3, 2e-3, 4e-3. Chosen:
    **lr*_off = 1e-3**.
  * SC-on: the best is 4e-3 (59.28, SE 6.74), so the threshold is 52.54. Tied: 4e-3 only. Chosen:
    **lr*_on = 4e-3**. SC-on at 2e-3 (50.01) misses the tie by 2.5.
* **Equal high lr.**
  * Lunar: **4e-3**, which is lr*_on. Both equal-lr arms then sit at SC-on's tuned lr.
  * Hopper: **2e-3**, the next grid lr above the default 1e-3. SC-off's pilot mean there is less than half its pilot
    best (397 against 895).
  * The two tasks are not chosen by one common rule.
* Hopper's per-arm-tuned test already exists ([P], lr follow-up: +125 [+104, +147]). It is not repeated.
* **Sensitivity arm, Lunar SC-off at 2e-3.** The house rule chose 1e-3 for SC-off, but SC-off's best pilot mean was at
  2e-3 (SD 33; 1 of 10 runs unstable). If SC-off's true optimum is 2e-3, H1 is tilted toward SC. The arm L-off-2e-3
  measures that tilt. It is outside the Holm family.

## Runs

* Recipe: the Stage 1 c = 1, critic-level-N recipe of each task. That is the configs/next_phase matrix defaults with
  overrides {tis_cap: 1.0}, plus aux_k 16 on Hopper, and actor_lr as below.
  * Each planned config equals its Stage 1 run manifest except seed and actor_lr.
  * Frozen training code b3cf11b98b07e996, NP child runner.
  * The runner refuses on a training-code change, and it re-checks each run's config hash against this study's
    frozen manifest.
  * LunarLander-v3: L16, 1M steps. Hopper-v5: L4, 2M steps.
  * Confirmatory eval protocol: 20 episodes at each interval, 100 final stochastic episodes, 20 final deterministic
    episodes. Confirmatory eval env seeds.
* Seeds 1000–1039, n = 40 per arm. No earlier phase used them; the largest seed under results/ is 999. Block `np_x4`.
  Results root: results/next_phase_x4.

| arm | task | method | actor lr | run id pattern |
|---|---|---|---|---|
| L-off-1e-3 | Lunar | tis_gae | 1e-3 | fu.np_x4.lunar.tis_gae.L16.c1.N.lr1e-3.s{seed} |
| L-off-2e-3 | Lunar | tis_gae | 2e-3 | fu.np_x4.lunar.tis_gae.L16.c1.N.lr2e-3.s{seed} |
| L-off-4e-3 | Lunar | tis_gae | 4e-3 | fu.np_x4.lunar.tis_gae.L16.c1.N.lr4e-3.s{seed} |
| L-on-4e-3 | Lunar | tis_gae_sc | 4e-3 | fu.np_x4.lunar.tis_gae_sc.L16.c1.N.lr4e-3.s{seed} |
| H-off-2e-3 | Hopper | tis_gae | 2e-3 | fu.np_x4.hopper.tis_gae.L4.c1.N.K16.lr2e-3.s{seed} |
| H-on-2e-3 | Hopper | tis_gae_sc | 2e-3 | fu.np_x4.hopper.tis_gae_sc.L4.c1.N.K16.lr2e-3.s{seed} |

* That is 240 runs: 160M (Lunar) plus 160M (Hopper) nominal training transitions.
* Launch order: Lunar before Hopper, seed-major within each task. An early stop then leaves complete seed groups.
* Runs that end in "error" are retried once with `--retry-errors` before the final analysis. A run that still fails
  counts as a failure.

## Endpoints and tests

* Primary endpoint: the Stage 1 endpoint. It is the undiscounted stochastic-policy eval-return AUC over 12 points,
  computed with sc_rl.followup.analysis.auc. Effects are paired by seed.
* **Family X4 (Holm over 3 tests).** Each test is a two-sided Monte Carlo sign-flip test: 10^6 flips, seed 12345,
  α = 0.05, conventions of sc_rl.next_phase.stats.summarize. Each is reported with a 95 % paired-t CI and a
  percentile bootstrap CI (20 000 resamples, seed 0).
  * **H1** (Lunar, each arm at its house-rule lr): d = AUC(on, 4e-3) − AUC(off, 1e-3).
  * **H2** (Lunar, equal high lr): d = AUC(on, 4e-3) − AUC(off, 4e-3).
  * **H3** (Hopper, equal high lr): d = AUC(on, 2e-3) − AUC(off, 2e-3).
  * H1 and H2 share the SC-on arm. They are positively dependent, not two independent confirmations. Holm remains
    valid under any dependence.
  * A test with fewer than 3 complete pairs enters Holm with p = 1 and is read as "not evaluable".
* Readings, fixed now. Margins δ: Lunar 17.99, Hopper 56.51 (the frozen NP margins).
  * **benefit:** the Holm-adjusted p < 0.05 and d > 0.
  * **harm:** the Holm-adjusted p < 0.05 and d < 0.
  * **equivalent:** the 95 % t CI lies inside ±δ. It can hold together with "benefit" or "harm", and both are then
    reported.
  * **inconclusive:** none of the above.
* Allowed wording:
  * **H1 benefit:** "with each arm at its house-rule lr, SC-on outperforms SC-off on Lunar". H1 equivalent: "with
    each arm at its house-rule lr, SC-on and SC-off are equivalent on Lunar".
    * The sensitivity contrast on@4e-3 − off@2e-3 is reported beside H1.
    * If its CI includes 0, the H1 reading carries the caveat "depends on SC-off's tie-broken lr".
  * **H2 or H3 benefit:** "at this step size (4× / 2× the default), SC-on outperforms SC-off on fresh seeds".
  * **H2 and H3 both benefit:** "on both tasks, SC's advantage is positive at a step size above the default". Stage 1
    at 1e-3 gives d ≈ 0 on Lunar [C]. A further statement that "the advantage grows with the step size" also needs
    the descriptive Welch contrasts d(high) − d(Stage 1, 1e-3) below to be positive, and it is labelled descriptive.
  * **"Usable range".** X4 tests no claim that SC "widens the usable step-size range". That wording stays exploratory
    unless X4 shows all three of the following:
    1. SC-off at the high lr is worse than SC-off at its own tuned lr. On Lunar this is the paired within-seed
       contrast off@4e-3 − off@1e-3; on Hopper it is the Welch contrast off@2e-3 − Stage 1 off@1e-3.
    2. SC-on at the high lr is not worse than tuned SC-off: H1 on Lunar; on Hopper the Welch contrast on@2e-3 −
       Stage 1 off@1e-3.
    3. H2 or H3 shows a benefit.

    Even then it is a descriptive statement about these lrs.
  * None of these readings is a claim about the best final performance reachable.
* Secondary endpoints, CI only, for H1–H3 and the sensitivity contrast:
  * final stochastic return (100 episodes);
  * deterministic final return (20 episodes);
  * return at 10 % and at 50 %;
  * discounted AUC;
  * the unstable indicator (sc_rl.next_phase.stats.unstable with the frozen J_random).
* **Common scale.** Every undiscounted-return endpoint is also reported in % of the task's PPO–random AUC gap, 20δ:
  about 359.8 for Lunar and 1130.2 for Hopper (δ = 0.05 × (median fresh-PPO AUC − J_random)). This is a unit, used for
  all return endpoints so they share one scale. For final and deterministic returns it is not "% of the final-return
  gap", which is larger: about 1840 on Hopper.
* **Sensitivity (pre-registered, outside the family; CI plus unadjusted sign-flip p):** S1 = AUC(on, 4e-3) − AUC(off,
  2e-3), Lunar.
* **Descriptive (CI only):**
  * Paired within X4 seeds, Lunar SC-off at different lrs: off@4e-3 − off@1e-3, off@2e-3 − off@1e-3 and off@4e-3 −
    off@2e-3.
  * Unpaired Welch contrasts across seed sets:
    * X4 Lunar SC-off@1e-3 against the Stage 1 Lunar c1 N SC-off arm (same recipe, seeds 300–379), a replication
      check;
    * X4 Lunar SC-on@4e-3 against the Stage 1 Lunar c1 N SC-on arm at 1e-3;
    * d(H2) − d(Stage 1 Lunar c1 N) and d(H3) − d(Stage 1 Hopper c1 N), the lr × SC contrasts;
    * shrinkage against the pilot: d(H1) − pilot d(on4e-3 − off1e-3), d(H2) − pilot d(4e-3) and d(H3) − pilot
      d(2e-3);
    * X4 Hopper SC-off@2e-3 against Stage 1 Hopper SC-off@1e-3;
    * X4 Hopper SC-on@2e-3 against Stage 1 Hopper SC-off@1e-3 (SC-off's best AUC on confirmation seeds), against
      Stage 1 Hopper SC-on@1e-3, and against lr-confirm SC-off@5e-4 (seeds 500–699).
* **Failures:** complete pairs only, with failure counts per arm. Sensitivity: the worst-rank test
  (sc_rl.next_phase.stats.worst_rank_test(on, off)).
* **Run audit at analysis time:** every run's recorded code hash must equal b3cf11b98b07e996, and its config hash must
  equal the frozen manifest's. A mismatch is reported and the run is excluded.
* **Interim looks** are descriptive only. Stopping and n do not depend on them.
* **Mechanism, descriptive:** whole-run mean KL(q‖p) (kl_q_p_mean) and tail mass from metrics.jsonl, per arm. Not a
  test.

## Sample size

n = 40 pairs per test, fixed now.

| test | pilot paired-d SD | SE of d at n = 40 | pilot d |
|---|---|---|---|
| H1 | 23.4 | ≈ 3.7 | +41.3 |
| H2 | 22.2 | ≈ 3.5 | +46.4 |
| H3 | 300 | ≈ 47 | +531 |

* Power to detect half of each pilot effect at Holm α = 0.05/3 is about 1 for all three tests.
* H1's 95 % CI half-width is about 7–9 at these SDs, below δ = 18, so an equivalence reading is reachable.
* n is not increased after looking at the results.

## Analysis code and freeze

* scripts/next_phase/analyze_x4.py is written before any X4 run.
* configs/next_phase_x4/x4_manifest.json (+ .sha256) is also written before any X4 run. It holds:
  * the run list with config hashes;
  * the sha256 of this file, of the X4 matrix and resolutions, and of analyze_x4.py;
  * the sha256 of the library code that computes the numbers: src/sc_rl/next_phase/stats.py, src/sc_rl/analysis.py
    and src/sc_rl/followup/analysis.py;
  * the training-code hash.
* scripts/next_phase/run_x4.py checks the manifest before every launch, and refuses to write it once any run directory
  exists.
* An error found in the analysis code after the freeze is fixed and reported as a deviation, with both outputs.

## Not changed

configs/next_phase, configs/next_phase_lr and configs/next_phase_x through next_phase_x3, and their results, are not
touched. X4 has its own matrix: configs/next_phase_x4/experiment_matrix.yaml, generated from the NP matrix with the X4
budget block and seeds.
