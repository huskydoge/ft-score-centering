# Final-report runs on M2 (2026-11-19)

Code: branch `mbz/final` (origin); d1118e8 (f2b61e9 + TIS centering test), `rl.weight_noise` (0ca0b41, 4ae2d77), `bias.accumulate` (d9f943e), analysis scripts `ft/analysis/` (ea38b80).
Common setup unless stated: chain_sum terms [3,4] digits [2,2], start checkpoint `sft-k3-cont`, 32 prompts x group 8, lr 2e-6, 200 steps, bias probe every 10 steps, 3 seeds, fp32. Values are mean ± SE over seeds; paired differences match seeds (`**` = |mean| > 2 SE, 3 seeds, so treat as indicative).
Run dirs: `outputs/fbt_rl/nanochat/mbz-final/` (blocks 1–3, accumulation), reference `mbz-sc-replay/`, E1 `mbz-e1/`.

| block | runs | job(s) | run list |
|---|---|---|---|
| 1 batch-baseline TIS sweep | 42 mbz-b1-* | 3154744, 3154745 | outputs/final-runs-{a,b}.txt |
| 2 K-pass K=1 under lag | 24 mbz-b2-* | 3154744, 3154745 | outputs/final-runs-{a,b}.txt |
| 3 fixed weight offset | 24 mbz-b3-* | 3155412 (calibration 3155130) | outputs/final-runs-c.txt |
| accumulation check | 12 mbz-b5-acc-* | 3163607 | outputs/final-runs-d.txt |
| 4 reward vs compute | none (E1 runs) | – | outputs/reward_vs_compute.{md,png} |
| 5 Zhiyun reuse rerun | 20 | 3170490 (running) | branch mbz/zhiyun-reuse-fix |

## Summary: expected vs observed

**Block 1 (replay, batch baseline, c ∈ {1.2,2,5} x lag ∈ {8,32}).** Expected: drift share well above 4%, TIS+SC cos > TIS cos, most at c=5. Observed: drift share of the uncorrected gradient 26–61% (group baseline 3–6%); TIS's own drift 12–20%. TIS+SC ≥ TIS in cos but by only +0.001…+0.035, none beyond 2 SE, and not largest at c=5 (c=5 is already at 0.96–0.98). Final eval gaps are large and beyond 2 SE at c ≤ 2 for both lags (+0.08…+0.23 sampled), not at c=5. With the group baseline no eval gap exceeds 2 SE except lag32 c=1.5 (+0.030). TIS runs drift off their sampler (KL lag32 c=1.2 0.033 → 0.23 by step 200 vs 0.019 with SC; outputs/final_kl_curves.png).

**Accumulation check (lag32 c=1.2, lag8 c=2, batch).** Expected: the TIS run's drift accumulates coherently. Observed: partial support. At lag32 c=1.2 the drift is about 2.3x more coherent than random over 40 probes and its summed norm grows 0.16 → 0.35 of the summed exact gradient, with KL rising 0.05 → 0.24. At lag8 c=2 the drift direction is random (coherence 0.15 ≈ 1/√40) yet the eval gap persists (+0.062 ± 0.025, and +0.084 ± 0.014 in block 1, near-replicates on the same seeds). Accumulated cosine to exact falls for all runs and does not rank methods.

**Block 2 (K-pass K=1, group baseline, lag 8/32).** Expected (Q3): with GRPO instead of a weak critic, lag makes K=1's error mostly non-drift, so SC alone does not help and TIS is needed. Observed: drift 6–18%, reweight 42–61%, score 30–41%. SC alone: cos +0.05/+0.07 but eval −0.049 ± 0.011 at lag 8 (beyond 2 SE) and collapse with none at lag 32. TIS recovers eval to 0.475–0.486; TIS+SC − TIS within 2 SE (TIS's own drift share 0.8%). Consistent with the claim.

**Block 3 (fixed sampler weight offset, eps 0.01, KL/token ≈ 0.005, sync).** Expected: SC helps in proportion to drift share. Observed: group baseline (drift 5%): SC − none and TIS+SC − TIS within 2 SE in eval. Batch baseline (drift 46%): SC − none +0.206 cos and +0.297 eval (both beyond 2 SE); TIS+SC − TIS +0.033 eval (beyond 2 SE), +0.033 cos (1.8 SE). Cleanest support for the claim.

**Block 4 (reward vs compute, E1).** At the compute of one K=1 run (714 s nominal), exact reaches 0.516–0.518 train reward vs 0.538 (K=1 SC), 0.541 (K=2 TIS/SC), 0.544 (K=3), 0.537–0.544 (replay); exact needs about 7200 s to reach 0.555. Uncorrected K=1 with batch baseline collapses (eval 0.016). Table with SEs in outputs/reward_vs_compute.md.

**Block 5 (Zhiyun's reuse runs after the PPO+SC fix).** Running; see the section at the end when finished.

## Tables

### Block 1: replay, batch baseline, lag x TIS cap

Mean ± SE over seeds; shares are of the summed squared error norms.

| group | n | cos | drift | reweight | score | tis.drift | tis.clip | tis.score | kl | eval | greedy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lag32-c1.2-tis | 3 | 0.782 ± 0.016 | 0.612 ± 0.034 | 0.332 ± 0.033 | 0.056 ± 0.001 | 0.143 ± 0.013 | 0.774 ± 0.013 | 0.083 ± 0.002 | 0.082 ± 0.016 | 0.261 ± 0.052 | 0.370 ± 0.053 |
| lag32-c1.2-tissc | 3 | 0.783 ± 0.020 | 0.285 ± 0.025 | 0.656 ± 0.025 | 0.059 ± 0.001 | 0.095 ± 0.013 | 0.828 ± 0.016 | 0.078 ± 0.003 | 0.018 ± 0.002 | 0.487 ± 0.009 | 0.653 ± 0.007 |
| lag32-c2-tis | 3 | 0.867 ± 0.021 | 0.512 ± 0.037 | 0.430 ± 0.038 | 0.058 ± 0.000 | 0.144 ± 0.020 | 0.748 ± 0.028 | 0.108 ± 0.012 | 0.031 ± 0.002 | 0.399 ± 0.015 | 0.503 ± 0.024 |
| lag32-c2-tissc | 3 | 0.884 ± 0.001 | 0.285 ± 0.037 | 0.654 ± 0.037 | 0.061 ± 0.001 | 0.135 ± 0.019 | 0.736 ± 0.012 | 0.129 ± 0.007 | 0.011 ± 0.001 | 0.499 ± 0.004 | 0.706 ± 0.008 |
| lag32-c5-tis | 3 | 0.978 ± 0.007 | 0.394 ± 0.037 | 0.545 ± 0.038 | 0.061 ± 0.002 | 0.196 ± 0.011 | 0.436 ± 0.080 | 0.368 ± 0.091 | 0.013 ± 0.003 | 0.503 ± 0.026 | 0.688 ± 0.031 |
| lag32-c5-tissc | 3 | 0.979 ± 0.005 | 0.311 ± 0.017 | 0.624 ± 0.016 | 0.065 ± 0.002 | 0.138 ± 0.026 | 0.348 ± 0.041 | 0.514 ± 0.063 | 0.008 ± 0.001 | 0.523 ± 0.009 | 0.730 ± 0.001 |
| lag8-c1.2-tis | 3 | 0.813 ± 0.030 | 0.521 ± 0.035 | 0.422 ± 0.035 | 0.057 ± 0.001 | 0.157 ± 0.027 | 0.768 ± 0.027 | 0.075 ± 0.005 | 0.032 ± 0.005 | 0.382 ± 0.011 | 0.484 ± 0.028 |
| lag8-c1.2-tissc | 3 | 0.837 ± 0.018 | 0.383 ± 0.035 | 0.559 ± 0.035 | 0.058 ± 0.000 | 0.143 ± 0.026 | 0.774 ± 0.029 | 0.083 ± 0.003 | 0.022 ± 0.002 | 0.503 ± 0.005 | 0.681 ± 0.013 |
| lag8-c2-tis | 3 | 0.840 ± 0.023 | 0.370 ± 0.024 | 0.572 ± 0.024 | 0.058 ± 0.001 | 0.123 ± 0.014 | 0.776 ± 0.011 | 0.101 ± 0.004 | 0.023 ± 0.001 | 0.436 ± 0.015 | 0.568 ± 0.041 |
| lag8-c2-tissc | 3 | 0.875 ± 0.006 | 0.325 ± 0.011 | 0.616 ± 0.010 | 0.059 ± 0.001 | 0.130 ± 0.009 | 0.750 ± 0.022 | 0.120 ± 0.017 | 0.015 ± 0.002 | 0.520 ± 0.006 | 0.697 ± 0.029 |
| lag8-c5-tis | 3 | 0.957 ± 0.007 | 0.287 ± 0.013 | 0.654 ± 0.013 | 0.059 ± 0.000 | 0.155 ± 0.017 | 0.510 ± 0.044 | 0.335 ± 0.033 | 0.010 ± 0.001 | 0.508 ± 0.025 | 0.676 ± 0.058 |
| lag8-c5-tissc | 3 | 0.962 ± 0.007 | 0.262 ± 0.045 | 0.672 ± 0.046 | 0.066 ± 0.003 | 0.118 ± 0.019 | 0.371 ± 0.013 | 0.511 ± 0.008 | 0.006 ± 0.001 | 0.541 ± 0.006 | 0.747 ± 0.013 |
| sync-none | 3 | 0.995 ± 0.000 | 0.000 ± 0.000 | – | 1.000 ± 0.000 | – | – | – | -0.000 ± 0.000 | 0.546 ± 0.006 | 0.764 ± 0.001 |
| sync-sc | 3 | 0.994 ± 0.001 | 0.000 ± 0.000 | – | 1.000 ± 0.000 | – | – | – | 0.000 ± 0.000 | 0.544 ± 0.009 | 0.764 ± 0.009 |

Seed-paired differences, mean ± SE; ** marks |mean| > 2 SE.

| difference | seeds | cos | eval | greedy |
|---|---|---|---|---|
| lag32-c1.2-tissc − lag32-c1.2-tis | 3 | +0.001 ± 0.024 | +0.226 ± 0.044 ** | +0.283 ± 0.046 ** |
| lag32-c2-tissc − lag32-c2-tis | 3 | +0.017 ± 0.022 | +0.100 ± 0.019 ** | +0.203 ± 0.020 ** |
| lag32-c5-tissc − lag32-c5-tis | 3 | +0.001 ± 0.002 | +0.020 ± 0.018 | +0.043 ± 0.032 |
| lag8-c1.2-tissc − lag8-c1.2-tis | 3 | +0.024 ± 0.026 | +0.121 ± 0.013 ** | +0.197 ± 0.034 ** |
| lag8-c2-tissc − lag8-c2-tis | 3 | +0.035 ± 0.022 | +0.084 ± 0.014 ** | +0.129 ± 0.019 ** |
| lag8-c5-tissc − lag8-c5-tis | 3 | +0.005 ± 0.012 | +0.033 ± 0.019 | +0.070 ± 0.059 |
| sync-sc − sync-none | 3 | -0.001 ± 0.001 | -0.001 ± 0.006 | -0.001 ± 0.010 |

### Block 1 reference: replay, group baseline (mbz-sc-replay, job 3037089)

Mean ± SE over seeds; shares are of the summed squared error norms.

| group | n | cos | drift | reweight | score | tis.drift | tis.clip | tis.score | kl | eval | greedy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lag32-c1.2-tis | 3 | 0.833 ± 0.028 | 0.048 ± 0.004 | 0.889 ± 0.004 | 0.063 ± 0.001 | 0.035 ± 0.006 | 0.868 ± 0.012 | 0.096 ± 0.007 | 0.023 ± 0.003 | 0.492 ± 0.014 | 0.623 ± 0.025 |
| lag32-c1.2-tissc | 3 | 0.806 ± 0.030 | 0.043 ± 0.004 | 0.893 ± 0.006 | 0.063 ± 0.002 | 0.019 ± 0.001 | 0.896 ± 0.005 | 0.085 ± 0.006 | 0.023 ± 0.002 | 0.479 ± 0.019 | 0.656 ± 0.022 |
| lag32-c1.5-tis | 3 | 0.851 ± 0.026 | 0.035 ± 0.004 | 0.900 ± 0.005 | 0.065 ± 0.002 | 0.024 ± 0.007 | 0.868 ± 0.014 | 0.108 ± 0.008 | 0.016 ± 0.001 | 0.471 ± 0.017 | 0.648 ± 0.021 |
| lag32-c1.5-tissc | 3 | 0.827 ± 0.010 | 0.044 ± 0.004 | 0.892 ± 0.005 | 0.064 ± 0.002 | 0.015 ± 0.002 | 0.882 ± 0.011 | 0.102 ± 0.010 | 0.018 ± 0.001 | 0.501 ± 0.016 | 0.673 ± 0.023 |
| lag32-c2-tis | 3 | 0.881 ± 0.012 | 0.061 ± 0.013 | 0.870 ± 0.012 | 0.069 ± 0.002 | 0.037 ± 0.008 | 0.771 ± 0.028 | 0.192 ± 0.033 | 0.020 ± 0.008 | 0.501 ± 0.020 | 0.684 ± 0.018 |
| lag32-c2-tissc | 3 | 0.879 ± 0.020 | 0.039 ± 0.009 | 0.893 ± 0.010 | 0.067 ± 0.001 | 0.017 ± 0.003 | 0.829 ± 0.023 | 0.154 ± 0.022 | 0.013 ± 0.001 | 0.531 ± 0.020 | 0.719 ± 0.010 |
| lag32-c5-tis | 3 | 0.975 ± 0.009 | 0.047 ± 0.013 | 0.878 ± 0.014 | 0.075 ± 0.003 | 0.042 ± 0.014 | 0.306 ± 0.060 | 0.652 ± 0.048 | 0.009 ± 0.001 | 0.516 ± 0.024 | 0.690 ± 0.029 |
| lag32-c5-tissc | 3 | 0.972 ± 0.006 | 0.038 ± 0.009 | 0.890 ± 0.011 | 0.072 ± 0.002 | 0.037 ± 0.011 | 0.369 ± 0.082 | 0.595 ± 0.072 | 0.009 ± 0.001 | 0.508 ± 0.005 | 0.712 ± 0.020 |
| lag8-c1.2-tis | 3 | 0.844 ± 0.016 | 0.036 ± 0.003 | 0.901 ± 0.004 | 0.063 ± 0.000 | 0.016 ± 0.002 | 0.887 ± 0.002 | 0.097 ± 0.001 | 0.021 ± 0.001 | 0.473 ± 0.024 | 0.602 ± 0.021 |
| lag8-c1.2-tissc | 3 | 0.845 ± 0.020 | 0.035 ± 0.009 | 0.902 ± 0.010 | 0.062 ± 0.001 | 0.014 ± 0.005 | 0.902 ± 0.011 | 0.084 ± 0.007 | 0.020 ± 0.002 | 0.474 ± 0.015 | 0.642 ± 0.023 |
| lag8-c1.5-tis | 3 | 0.869 ± 0.017 | 0.041 ± 0.005 | 0.897 ± 0.005 | 0.062 ± 0.000 | 0.023 ± 0.006 | 0.861 ± 0.013 | 0.116 ± 0.010 | 0.017 ± 0.001 | 0.503 ± 0.005 | 0.664 ± 0.013 |
| lag8-c1.5-tissc | 3 | 0.848 ± 0.020 | 0.036 ± 0.005 | 0.903 ± 0.005 | 0.061 ± 0.001 | 0.025 ± 0.003 | 0.856 ± 0.013 | 0.119 ± 0.013 | 0.017 ± 0.002 | 0.503 ± 0.004 | 0.674 ± 0.018 |
| lag8-c2-tis | 3 | 0.897 ± 0.030 | 0.039 ± 0.007 | 0.898 ± 0.007 | 0.063 ± 0.001 | 0.030 ± 0.010 | 0.791 ± 0.044 | 0.179 ± 0.034 | 0.015 ± 0.002 | 0.502 ± 0.019 | 0.695 ± 0.036 |
| lag8-c2-tissc | 3 | 0.912 ± 0.005 | 0.035 ± 0.003 | 0.902 ± 0.004 | 0.063 ± 0.001 | 0.035 ± 0.006 | 0.803 ± 0.008 | 0.161 ± 0.003 | 0.015 ± 0.001 | 0.499 ± 0.015 | 0.684 ± 0.024 |
| lag8-c5-tis | 3 | 0.985 ± 0.003 | 0.030 ± 0.003 | 0.897 ± 0.003 | 0.073 ± 0.002 | 0.042 ± 0.010 | 0.199 ± 0.030 | 0.759 ± 0.033 | 0.005 ± 0.000 | 0.537 ± 0.018 | 0.732 ± 0.017 |
| lag8-c5-tissc | 3 | 0.979 ± 0.004 | 0.033 ± 0.003 | 0.895 ± 0.001 | 0.072 ± 0.004 | 0.032 ± 0.008 | 0.207 ± 0.019 | 0.762 ± 0.026 | 0.005 ± 0.001 | 0.536 ± 0.004 | 0.725 ± 0.016 |

Seed-paired differences, mean ± SE; ** marks |mean| > 2 SE.

| difference | seeds | cos | eval | greedy |
|---|---|---|---|---|
| lag32-c1.2-tissc − lag32-c1.2-tis | 3 | -0.027 ± 0.006 ** | -0.012 ± 0.016 | +0.033 ± 0.032 |
| lag32-c1.5-tissc − lag32-c1.5-tis | 3 | -0.024 ± 0.020 | +0.030 ± 0.002 ** | +0.025 ± 0.016 |
| lag32-c2-tissc − lag32-c2-tis | 3 | -0.001 ± 0.009 | +0.029 ± 0.022 | +0.035 ± 0.018 |
| lag32-c5-tissc − lag32-c5-tis | 3 | -0.003 ± 0.008 | -0.008 ± 0.022 | +0.022 ± 0.040 |
| lag8-c1.2-tissc − lag8-c1.2-tis | 3 | +0.001 ± 0.006 | +0.001 ± 0.031 | +0.040 ± 0.035 |
| lag8-c1.5-tissc − lag8-c1.5-tis | 3 | -0.021 ± 0.016 | -0.001 ± 0.001 | +0.010 ± 0.012 |
| lag8-c2-tissc − lag8-c2-tis | 3 | +0.016 ± 0.032 | -0.003 ± 0.004 | -0.012 ± 0.021 |
| lag8-c5-tissc − lag8-c5-tis | 3 | -0.006 ± 0.002 ** | -0.001 ± 0.022 | -0.007 ± 0.017 |

### Block 2: K-pass K=1, group baseline, lag

Mean ± SE over seeds; shares are of the summed squared error norms.

| group | n | cos | drift | reweight | score | tis.drift | tis.clip | tis.score | kl | eval | greedy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| kpass1-lag32-none | 3 | 0.236 ± 0.025 | 0.177 ± 0.037 | 0.415 ± 0.041 | 0.408 ± 0.063 | – | – | – | 1.514 ± 0.618 | 0.192 ± 0.100 | 0.258 ± 0.128 |
| kpass1-lag32-sc | 3 | 0.305 ± 0.030 | 0.119 ± 0.010 | 0.579 ± 0.014 | 0.302 ± 0.012 | – | – | – | 0.326 ± 0.024 | 0.165 ± 0.015 | 0.184 ± 0.031 |
| kpass1-lag32-tis | 3 | 0.667 ± 0.009 | 0.060 ± 0.010 | 0.576 ± 0.013 | 0.363 ± 0.006 | 0.008 ± 0.001 | 0.374 ± 0.028 | 0.617 ± 0.027 | 0.050 ± 0.003 | 0.475 ± 0.002 | 0.634 ± 0.020 |
| kpass1-lag32-tissc | 3 | 0.664 ± 0.003 | 0.051 ± 0.005 | 0.609 ± 0.012 | 0.340 ± 0.009 | 0.008 ± 0.001 | 0.398 ± 0.025 | 0.595 ± 0.024 | 0.046 ± 0.001 | 0.482 ± 0.016 | 0.647 ± 0.013 |
| kpass1-lag8-none | 3 | 0.442 ± 0.014 | 0.101 ± 0.010 | 0.509 ± 0.051 | 0.390 ± 0.047 | – | – | – | 0.224 ± 0.029 | 0.350 ± 0.020 | 0.428 ± 0.016 |
| kpass1-lag8-sc | 3 | 0.490 ± 0.030 | 0.069 ± 0.001 | 0.564 ± 0.026 | 0.366 ± 0.027 | – | – | – | 0.091 ± 0.001 | 0.301 ± 0.010 | 0.368 ± 0.006 |
| kpass1-lag8-tis | 3 | 0.692 ± 0.018 | 0.063 ± 0.009 | 0.592 ± 0.013 | 0.345 ± 0.011 | 0.008 ± 0.001 | 0.370 ± 0.014 | 0.622 ± 0.014 | 0.044 ± 0.001 | 0.486 ± 0.014 | 0.654 ± 0.037 |
| kpass1-lag8-tissc | 3 | 0.704 ± 0.014 | 0.059 ± 0.007 | 0.569 ± 0.012 | 0.371 ± 0.010 | 0.008 ± 0.002 | 0.333 ± 0.032 | 0.659 ± 0.031 | 0.048 ± 0.001 | 0.449 ± 0.010 | 0.623 ± 0.019 |

Seed-paired differences, mean ± SE; ** marks |mean| > 2 SE.

| difference | seeds | cos | eval | greedy |
|---|---|---|---|---|
| kpass1-lag32-sc − kpass1-lag32-none | 3 | +0.069 ± 0.033 ** | -0.027 ± 0.108 | -0.074 ± 0.151 |
| kpass1-lag32-tissc − kpass1-lag32-tis | 3 | -0.003 ± 0.006 | +0.007 ± 0.016 | +0.013 ± 0.030 |
| kpass1-lag8-sc − kpass1-lag8-none | 3 | +0.049 ± 0.042 | -0.049 ± 0.011 ** | -0.060 ± 0.012 ** |
| kpass1-lag8-tissc − kpass1-lag8-tis | 3 | +0.012 ± 0.024 | -0.037 ± 0.020 | -0.031 ± 0.039 |

### Block 3: fixed sampler weight offset eps 0.01, sync replay

Mean ± SE over seeds; shares are of the summed squared error norms.

| group | n | cos | drift | reweight | score | tis.drift | tis.clip | tis.score | kl | eval | greedy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w0.01-batch-none | 3 | 0.575 ± 0.045 | 0.458 ± 0.089 | 0.494 ± 0.092 | 0.049 ± 0.007 | – | – | – | 0.017 ± 0.008 | 0.219 ± 0.081 | 0.307 ± 0.110 |
| w0.01-batch-sc | 3 | 0.781 ± 0.020 | 0.324 ± 0.034 | 0.645 ± 0.031 | 0.031 ± 0.003 | – | – | – | 0.005 ± 0.001 | 0.516 ± 0.015 | 0.717 ± 0.010 |
| w0.01-batch-tis | 3 | 0.929 ± 0.024 | 0.321 ± 0.023 | 0.646 ± 0.030 | 0.033 ± 0.007 | 0.111 ± 0.009 | 0.650 ± 0.018 | 0.239 ± 0.022 | 0.006 ± 0.001 | 0.509 ± 0.010 | 0.723 ± 0.028 |
| w0.01-batch-tissc | 3 | 0.963 ± 0.006 | 0.398 ± 0.037 | 0.574 ± 0.036 | 0.028 ± 0.005 | 0.145 ± 0.045 | 0.548 ± 0.050 | 0.307 ± 0.031 | 0.006 ± 0.001 | 0.542 ± 0.006 | 0.749 ± 0.013 |
| w0.01-group-none | 3 | 0.761 ± 0.014 | 0.050 ± 0.008 | 0.901 ± 0.008 | 0.049 ± 0.001 | – | – | – | 0.005 ± 0.001 | 0.512 ± 0.010 | 0.722 ± 0.015 |
| w0.01-group-sc | 3 | 0.781 ± 0.024 | 0.044 ± 0.005 | 0.912 ± 0.008 | 0.044 ± 0.005 | – | – | – | 0.005 ± 0.001 | 0.509 ± 0.015 | 0.706 ± 0.027 |
| w0.01-group-tis | 3 | 0.947 ± 0.002 | 0.052 ± 0.013 | 0.895 ± 0.018 | 0.054 ± 0.005 | 0.029 ± 0.008 | 0.587 ± 0.047 | 0.385 ± 0.040 | 0.006 ± 0.001 | 0.538 ± 0.007 | 0.740 ± 0.013 |
| w0.01-group-tissc | 3 | 0.953 ± 0.009 | 0.047 ± 0.002 | 0.896 ± 0.010 | 0.057 ± 0.009 | 0.027 ± 0.005 | 0.573 ± 0.022 | 0.400 ± 0.016 | 0.006 ± 0.001 | 0.527 ± 0.016 | 0.757 ± 0.010 |

Seed-paired differences, mean ± SE; ** marks |mean| > 2 SE.

| difference | seeds | cos | eval | greedy |
|---|---|---|---|---|
| w0.01-batch-sc − w0.01-batch-none | 3 | +0.206 ± 0.025 ** | +0.297 ± 0.071 ** | +0.410 ± 0.103 ** |
| w0.01-batch-tissc − w0.01-batch-tis | 3 | +0.033 ± 0.018 | +0.033 ± 0.004 ** | +0.025 ± 0.015 |
| w0.01-group-sc − w0.01-group-none | 3 | +0.020 ± 0.013 | -0.003 ± 0.008 | -0.016 ± 0.016 |
| w0.01-group-tissc − w0.01-group-tis | 3 | +0.007 ± 0.008 | -0.011 ± 0.015 | +0.017 ± 0.008 ** |

### Accumulation check: batch baseline, probe every 5 steps

Mean ± SE over seeds; shares are of the summed squared error norms.

| group | n | cos | drift | reweight | score | tis.drift | tis.clip | tis.score | kl | eval | greedy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lag32-c1.2-tis | 3 | 0.760 ± 0.019 | 0.643 ± 0.038 | 0.325 ± 0.037 | 0.032 ± 0.001 | 0.146 ± 0.008 | 0.792 ± 0.012 | 0.063 ± 0.006 | 0.082 ± 0.016 | 0.285 ± 0.057 | 0.362 ± 0.050 |
| lag32-c1.2-tissc | 3 | 0.791 ± 0.013 | 0.311 ± 0.002 | 0.654 ± 0.003 | 0.035 ± 0.001 | 0.122 ± 0.003 | 0.821 ± 0.007 | 0.056 ± 0.003 | 0.018 ± 0.002 | 0.498 ± 0.006 | 0.645 ± 0.002 |
| lag8-c2-tis | 3 | 0.853 ± 0.012 | 0.431 ± 0.018 | 0.536 ± 0.018 | 0.033 ± 0.001 | 0.158 ± 0.006 | 0.766 ± 0.005 | 0.076 ± 0.004 | 0.023 ± 0.001 | 0.453 ± 0.024 | 0.581 ± 0.048 |
| lag8-c2-tissc | 3 | 0.884 ± 0.012 | 0.373 ± 0.013 | 0.592 ± 0.013 | 0.035 ± 0.001 | 0.149 ± 0.021 | 0.741 ± 0.028 | 0.111 ± 0.009 | 0.015 ± 0.002 | 0.516 ± 0.002 | 0.717 ± 0.009 |

Seed-paired differences, mean ± SE; ** marks |mean| > 2 SE.

| difference | seeds | cos | eval | greedy |
|---|---|---|---|---|
| lag32-c1.2-tissc − lag32-c1.2-tis | 3 | +0.031 ± 0.016 | +0.213 ± 0.052 ** | +0.283 ± 0.052 ** |
| lag8-c2-tissc − lag8-c2-tis | 3 | +0.031 ± 0.020 | +0.062 ± 0.025 ** | +0.135 ± 0.044 ** |

### Accumulation diagnostics at probe milestones (seed means)

### lag32-c1.2-tis (3 seeds)

| step | cosine | cosine_total | cosine_window | drift_norm | drift_total_norm | drift_window_norm | drift_coherence | drift_total_cosine_exact | kl (10-step) |
|---|---|---|---|---|---|---|---|---|---|
| 46 | 0.675 | 0.713 | 0.713 | 0.211 | 0.160 | 0.160 | 0.420 | 0.010 | 0.0504 |
| 96 | 0.684 | 0.602 | 0.462 | 0.194 | 0.216 | 0.240 | 0.413 | -0.151 | 0.0729 |
| 146 | 0.889 | 0.490 | 0.618 | 0.285 | 0.295 | 0.281 | 0.392 | -0.043 | 0.0786 |
| 196 | 0.590 | 0.608 | 0.606 | 0.287 | 0.350 | 0.331 | 0.366 | 0.232 | 0.2398 |

final eval sampled 0.285, greedy 0.362

### lag32-c1.2-tissc (3 seeds)

| step | cosine | cosine_total | cosine_window | drift_norm | drift_total_norm | drift_window_norm | drift_coherence | drift_total_cosine_exact | kl (10-step) |
|---|---|---|---|---|---|---|---|---|---|
| 46 | 0.633 | 0.715 | 0.715 | 0.164 | 0.122 | 0.122 | 0.348 | 0.218 | 0.0155 |
| 96 | 0.752 | 0.460 | 0.525 | 0.205 | 0.120 | 0.135 | 0.237 | 0.063 | 0.0206 |
| 146 | 0.885 | 0.360 | 0.472 | 0.177 | 0.126 | 0.114 | 0.201 | 0.182 | 0.0199 |
| 196 | 0.893 | 0.374 | 0.477 | 0.372 | 0.104 | 0.165 | 0.148 | 0.149 | 0.0200 |

final eval sampled 0.498, greedy 0.645

### lag8-c2-tis (3 seeds)

| step | cosine | cosine_total | cosine_window | drift_norm | drift_total_norm | drift_window_norm | drift_coherence | drift_total_cosine_exact | kl (10-step) |
|---|---|---|---|---|---|---|---|---|---|
| 46 | 0.933 | 0.766 | 0.766 | 0.320 | 0.126 | 0.126 | 0.275 | 0.091 | 0.0180 |
| 96 | 0.787 | 0.610 | 0.515 | 0.329 | 0.158 | 0.162 | 0.227 | -0.064 | 0.0207 |
| 146 | 0.948 | 0.567 | 0.691 | 0.187 | 0.159 | 0.181 | 0.188 | -0.002 | 0.0352 |
| 196 | 0.821 | 0.667 | 0.703 | 0.160 | 0.140 | 0.195 | 0.149 | 0.238 | 0.0245 |

final eval sampled 0.453, greedy 0.581

### lag8-c2-tissc (3 seeds)

| step | cosine | cosine_total | cosine_window | drift_norm | drift_total_norm | drift_window_norm | drift_coherence | drift_total_cosine_exact | kl (10-step) |
|---|---|---|---|---|---|---|---|---|---|
| 46 | 0.678 | 0.804 | 0.804 | 0.161 | 0.139 | 0.139 | 0.341 | 0.182 | 0.0127 |
| 96 | 0.879 | 0.754 | 0.767 | 0.205 | 0.162 | 0.154 | 0.246 | 0.198 | 0.0138 |
| 146 | 0.931 | 0.727 | 0.663 | 0.201 | 0.163 | 0.159 | 0.194 | 0.163 | 0.0191 |
| 196 | 0.931 | 0.742 | 0.887 | 0.111 | 0.167 | 0.156 | 0.167 | 0.197 | 0.0119 |

final eval sampled 0.516, greedy 0.717

## Block 5: Zhiyun's rollout-reuse runs after the PPO + SC fix (job 3170490, finished 2026-11-20 00:15 UTC)

Branch `mbz/zhiyun-reuse-fix` (her origin/zhiyun/sampler-mismatch-runs incl. d93d152 "fix PPO + SC bug", whose losses.py equals f2b61e9's, + d1118e8 + M2 script 544b1bf). Run list `ft/configs/mbz-reuse-fix-runs.txt`, output `outputs/fbt_rl/nanochat/mbz-reuse-fix-k3cont/`. Her config (K-pass K=2, ten one-digit terms, 300 steps, eval 256 problems) but starting from **sft-k3-cont** (sft-k3 is not on M2 or HF), so the start is 69.9% (seeds: 69.1, 70.7) instead of her 46.9%. 20/20 runs DONE.

Held-out sampled accuracy at step 300, % (mean of seeds 0,1 ± half-range); old = her A6000 runs from sft-k3, pre-fix.

| method | lr | old | new @300 | new mean of evals 250–300 | greedy @300 | KL/token (epoch 0) | ppo/kl epochs 1/2/3 | PPO clip % epochs 1/2/3 |
|---|---|---|---|---|---|---|---|---|
| on-policy | 2e-6 | 81.2 | 96.3 ± 1.4 | 95.4 ± 1.8 | 99.0 ± 0.2 | 0.0003 | – | – |
| none | 2e-6 | 81.2 | 95.7 ± 1.2 | 95.3 ± 1.2 | 97.7 ± 0.8 | 0.0004 | 0.001/0.001/0.002 | 0.07/0.11/0.14 |
| TIS | 2e-6 | 79.3 | 96.1 ± 0.4 | 96.1 ± 0.3 | 98.4 ± 0.4 | 0.0039 | 0.004/0.005/0.005 | 0.07/0.12/0.14 |
| SC | 2e-6 | 81.6 | 97.3 ± 0.8 | 94.3 ± 1.0 | 98.6 ± 1.0 | 0.0017 | 0.002/0.003/0.004 | 0.07/0.13/0.16 |
| SC+TIS | 2e-6 | 81.8 | 94.5 ± 0.8 | 95.1 ± 1.3 | 97.9 ± 0.2 | 0.0003 | 0.001/0.001/0.003 | 0.07/0.13/0.16 |
| on-policy | 5e-6 | 78.5 | 94.5 ± 0.4 | 95.3 ± 0.5 | 98.2 ± 0.2 | 0.0004 | – | – |
| none | 5e-6 | 76.9 | 95.3 ± 0.8 | 93.8 ± 0.1 | 97.7 ± 0.4 | 0.0108 | 0.012/0.015/0.018 | 0.19/0.26/0.29 |
| TIS | 5e-6 | 73.8 | 93.9 ± 1.0 | 92.3 ± 1.6 | 96.3 ± 1.4 | 0.0009 | 0.002/0.005/0.008 | 0.16/0.22/0.24 |
| SC | 5e-6 | 71.0 | **0.0 ± 0.0** | 0.0 | 0.0 | 0.236 | 0.237/0.241/0.247 | 0.02/0.04/0.05 |
| SC+TIS | 5e-6 | 72.8 | **0.0 ± 0.0** | 0.0 | 0.0 | 0.068 | 0.068/0.069/0.072 | 0.01/0.01/0.02 |

Expected vs observed. Question: after the fix, does "strong reuse hurts every correction, SC most" hold? At lr 2e-6 every method saturates at 94–97% from the stronger start, so nothing separates them. At lr 5e-6, none and TIS stay at 94–95% (no harm from reuse, unlike her 76.9/73.8), but **SC and SC+TIS collapse to 0% in both seeds within the first step or two**: at step 1, PPO's KL after the 4th epoch is 0.33–0.35 (SC, SC+TIS) vs 0.055 (none); by step 5 responses hit the 128-token cap, reward is 0, every group has zero signal (grad norm 0), and the runs never recover. So "SC hurts most under strong reuse" holds in an extreme form, but the cause looks like the fixed estimator itself, not drift.

Likely mechanism (not yet verified with a unit test): in the fixed loss, PPO's factor zeroes the centering weight of every vocabulary entry outside the clip range, while entries inside it keep weight q. Because sum_v p_v grad log p_v = 0, subtracting sum over in-range entries of q_v grad log p_v pushes probability toward the clipped entries, i.e. those that already moved past 1 ± eps in the advantage's direction. Each extra epoch therefore keeps moving mass beyond the trust region (positive feedback), which PPO's clip is meant to stop. Before the fix, the whole centered score was gated by the sampled token's factor, which stops at the clip; that version degraded (71.0/72.8) but did not collapse. Bias probes run only on epoch 0 on this branch, so there is no cos/drift for epochs 2–4.

### Block 5b: token-gated PPO + SC (job 3193123, done 2026-11-20 01:47 UTC)

Toy (CPU, ft/analysis/ppo_center_toy.py, outputs/ppo_center_toy.md): at lr 5, KL(p_old‖p) after epochs 1–4 is PPO 0.011/0.013/0.014/0.015, PPO+SC entry 0.011/0.021/0.035/0.050, PPO+SC token 0.011/0.012/0.013/0.014 (same with a full-vocabulary head, so the tail is not needed). `method.center_gate: token` (mbz/final 6ddc4f4, mbz/zhiyun-reuse-fix f9014f9) multiplies the IS-centered score by the sampled token's PPO factor.

Held-out sampled accuracy at step 300, % (mean of 2 seeds ± half-range), same setup as block 5 (sft-k3-cont, start 69.9%). Output `outputs/fbt_rl/nanochat/mbz-reuse-fix-k3cont-token/`.

| method | lr 2e-6 entry | lr 2e-6 token | lr 5e-6 entry | lr 5e-6 token |
|---|---|---|---|---|
| on-policy (reference) | 96.3 ± 1.4 | | 94.5 ± 0.4 | |
| none (reference) | 95.7 ± 1.2 | | 95.3 ± 0.8 | |
| TIS (reference) | 96.1 ± 0.4 | | 93.9 ± 1.0 | |
| SC | 97.3 ± 0.8 | 95.9 ± 1.8 | 0.0 ± 0.0 | 89.8 ± 2.0 |
| SC+TIS | 94.5 ± 0.8 | 95.9 ± 0.2 | 0.0 ± 0.0 | 94.7 ± 1.4 |

Mean KL/token (epoch 0) at lr 5e-6: SC 0.236 → 0.0009, SC+TIS 0.068 → 0.0008 (entry → token); mean ppo/kl after the 4th epoch 0.247 → 0.008 and 0.072 → 0.008. Token-gated runs dip early (reward about 0.05 at steps 2–4 for 3 of 4 runs; step-1 4th-epoch KL 0.12 vs 0.33 entry, 0.055 none, 0.12 TIS) and then recover.

Expected vs observed: as predicted, token gating removes the collapse. SC+TIS (94.7) matches none/TIS/on-policy; SC alone (89.8) stays about 5 points below none, still the worst method under strong reuse but no longer catastrophic. So "strong reuse hurts SC most" holds only weakly after the right gating, and the large pre-fix (71.0) and entry-gated (0.0) drops were mainly the gating, not drift. At lr 2e-6 everything is saturated (94–97%).

## Update 2026-11-29: token-gated replay PPO, 6-seed block 1 cell, 5-seed strong reuse

Jobs 3193124 and 3210148 completed (all runs DONE). Tables below are mean ± SE over seeds; paired differences match seeds; `**` = |mean| > 2 SE. CSVs: `docs/final_results/tables/` (`ft/analysis/export.py`). Note: the midway tables (`midway_summary.md`, `sc_replay_tables.md`) report mean ± std (ddof 1), not SE.

### Replay PPO, K=1, 2 epochs, learned critic: second epoch (3 seeds)

Probes from step 40 (as in the midway E5b). `drift share` = plain − centered, where `centered` uses the run's own gate (entry for the PPO run). Token-gated centering is not drift-free once PPO's clip binds, so its residual drift is counted under `score`; shares are not comparable across gates. `cos` of the run's own gradient against the exact one is comparable.

| method | epoch-2 cos | epoch-2 drift share | drift norm | score norm | eval @200 | greedy @200 |
|---|---|---|---|---|---|---|
| PPO | 0.916 ± 0.002 | 0.363 ± 0.016 | 0.192 ± 0.009 | 0.243 ± 0.003 | 0.548 ± 0.002 | 0.723 ± 0.013 |
| PPO+SC, entry gate | 0.959 ± 0.001 | 0.429 ± 0.009 | 0.256 ± 0.010 | 0.268 ± 0.003 | 0.516 ± 0.012 | 0.690 ± 0.011 |
| PPO+SC, token gate | 0.898 ± 0.010 | 0.084 ± 0.019 | 0.089 ± 0.007 | 0.395 ± 0.014 | 0.524 ± 0.010 | 0.704 ± 0.014 |

Paired: token − entry cos −0.061 ± 0.010 **, drift share −0.345 ± 0.011 **, eval +0.008 ± 0.006; token − PPO cos −0.018 ± 0.012, eval −0.023 ± 0.008 **; entry − PPO cos +0.043 ± 0.003 **, eval −0.031 ± 0.011 **.

Reading: in this low-reuse setting the entry gate gives the better second-epoch gradient; the token gate loses that gain (its gradient is no better than plain PPO's). Neither form of centering improves eval. The token gate's benefit is stability under strong reuse (block 5b), not gradient accuracy.

### Block 1, lag 8, c = 2, batch baseline: 6 seeds

| method | cos | drift share | KL/token | eval | greedy | train reward, last 50 |
|---|---|---|---|---|---|---|
| TIS | 0.856 ± 0.015 | 0.367 ± 0.011 | 0.0210 ± 0.0019 | 0.448 ± 0.012 | 0.600 ± 0.026 | 0.453 ± 0.008 |
| TIS+SC | 0.873 ± 0.003 | 0.337 ± 0.008 | 0.0158 ± 0.0011 | 0.513 ± 0.006 | 0.699 ± 0.015 | 0.496 ± 0.007 |

Paired TIS+SC − TIS: eval +0.066 ± 0.016 **, greedy +0.099 ± 0.019 **, train reward +0.043 ± 0.012 **, KL −0.0052 ± 0.0019 **, cos +0.017 ± 0.015. All six TIS+SC evals (0.490–0.531) are at or above five of the six TIS evals; the eval gap of the 3-seed table (+0.084) holds, slightly smaller.

### Strong reuse (K-pass K=2, 4 epochs, lr 5e-6, from sft-k3-cont): 5 seeds

Held-out sampled accuracy on 256 problems; start 71.7 ± 1.0%. On-policy has 2 seeds only.

| method | eval @300 (%) | mean of evals 250–300 (%) | greedy @300 (%) |
|---|---|---|---|
| on-policy (2 seeds) | 94.5 ± 0.4 | 95.3 ± 0.5 | 98.2 ± 0.2 |
| none | 94.0 ± 0.8 | 93.2 ± 0.3 | 96.1 ± 1.0 |
| TIS | 93.9 ± 0.8 | 91.3 ± 1.4 | 95.3 ± 0.9 |
| SC, token gate | 84.1 ± 5.8 | 87.8 ± 2.3 | 86.9 ± 6.8 |
| SC+TIS, token gate | 93.2 ± 1.3 | 93.8 ± 0.5 | 95.9 ± 1.1 |

Paired: SC − none: @300 −9.8 ± 5.6, mean 250–300 −5.4 ± 2.3 **, greedy −9.2 ± 6.8 (the @300 value is driven partly by seed 2 at 60.9%). TIS − none @300 −0.1 ± 0.8. SC+TIS − TIS @300 −0.7 ± 1.9, mean 250–300 +2.5 ± 1.5. So SC alone is still the worst method under strong reuse; TIS and SC+TIS are not distinguishable from no correction.

### Probe check: which centering the `decompose/*` shares use

Midway E2/E3 ran at 2cf88bd. `rl_nanochat.py` 247–258:

    accumulate(..., likelihood, passes, Correction(), ...)                      # plain
    accumulate(..., likelihood, passes, Correction(center=True), ...)           # centered (on policy, lag and noise)
    if staleness or logit_noise:
        accumulate(..., Correction(tis=float("inf"), center=True), ...)          # reweighted

`losses.py` 69, 79–82:

    weight_fn = (lambda r: r.clamp(max=correction.tis)) if correction.tis is not None else torch.ones_like
    rho = q_tail / p_tail
    alpha = rho * weight_fn(1 / rho)
    head_weight = weight_fn((head_logp.detach() - topk_logq).exp())
    residual = q_head * head_weight - alpha[..., None] * p_head

- `centered` (tis=None): weights are 1, so it subtracts the unweighted E_mu[s_hat] under the sampler's head (tail modeled as the trainer's), both on policy and under lag/noise. On policy the sampler is the exact policy, so this equals an rho-weighted centering with rho = pi_exact/mu = 1.
- `reweighted` (tis=inf, center=True): the weight is r = p_hat/mu with p_hat the trainer's likelihood, so E_mu[r s_hat] = E_p_hat[grad log p_hat] = 0. The centering term vanishes identically (checked: equals full IS without centering to 1e-17 in float64). Under mismatch, `drift` therefore means plain − unweighted-centered, `reweight` means unweighted-centered − full IS, and `score` means full IS − exact-likelihood full IS.
- No probe computes E_mu[rho s_hat] with a rho other than p_hat/mu under lag or noise.

### Midway E1: uncorrected K=2, batch baseline

"0.37 ± 0.24" is the sample standard deviation (ddof 1) over 5 seeds of each seed's mean train reward over steps 551–600: 0.226, 0.532, 0.527, 0.011, 0.533 (mean 0.366; std ddof 1 0.238, ddof 0 0.213, SE 0.106, half-range 0.261). The seeds are bimodal (three near 0.53, two failed). Eval @600 is 0.375 ± 0.245, same definition.

### Strong reuse from sft-k3 (start 46.9% on A6000)

Job 4186720 (20 runs, `mbz-reuse-k3-token-runs.txt`, output `mbz-reuse-fix-k3-token/`), submitted 2026-11-29. Smoke test 3218110 (2026-11-20): start sampled accuracy 48.4% on 256 problems.

### Block 5c: strong reuse from Zhiyun's sft-k3, token-gated SC (job 4186720, done 2026-11-29 13:38 UTC)

Run list `ft/configs/mbz-reuse-k3-token-runs.txt` (mbz/zhiyun-reuse-fix), output `outputs/fbt_rl/nanochat/mbz-reuse-fix-k3-token/`, 20/20 DONE. Same config as block 5, start checkpoint sft-k3. Start sampled accuracy 48.4% (seed 0) and 43.4% (seed 1), mean 45.9% (her A6000 runs: 46.9%). Held-out sampled accuracy at step 300 (256 problems), %, mean ± SE over 2 seeds (SE = half-range); old = her A6000 Table 2, before the PPO+SC fix d93d152.

| method | lr 2e-6 old | lr 2e-6 new @300 | lr 2e-6 mean 250–300 | lr 5e-6 old | lr 5e-6 new @300 | lr 5e-6 mean 250–300 |
|---|---|---|---|---|---|---|
| on-policy | 81.2 | 82.2 ± 0.2 | 81.4 ± 0.6 | 78.5 | 77.9 ± 4.9 | 76.7 ± 2.1 |
| none (reuse 4) | 81.2 | 83.2 ± 1.6 | 82.6 ± 0.9 | 76.9 | 76.0 ± 3.3 | 74.5 ± 1.4 |
| TIS | 79.3 | 82.2 ± 1.0 | 78.6 ± 1.6 | 73.8 | 78.7 ± 1.4 | 75.4 ± 0.5 |
| SC, token gate | 81.6 | 82.6 ± 0.2 | 79.7 ± 0.7 | 71.0 | 72.9 ± 0.6 | 70.4 ± 0.9 |
| SC+TIS, token gate | 81.8 | 77.1 ± 1.0 | 79.2 ± 0.1 | 72.8 | 75.8 ± 2.3 | 76.7 ± 1.6 |

Paired @300 (2 seeds, indicative only): lr 5e-6 SC − none −3.1 ± 2.7, TIS − none +2.7 ± 2.0, SC+TIS − TIS −2.9 ± 1.0; lr 2e-6 SC − none −0.6 ± 1.4, SC+TIS − TIS −5.1 ± 2.0. Mean 4th-epoch PPO KL at lr 5e-6: none 0.008, TIS/SC/SC+TIS 0.007; no collapse.

Expected vs observed: at lr 5e-6 SC stays lowest (72.9 vs her 71.0) and no run collapses under token gating, but her ordering is otherwise not reproduced: TIS (78.7) is now highest instead of 2nd-lowest (73.8), and SC+TIS (75.8) is level with none (76.0). With 2 seeds and seed spreads of 3–10 points, no difference between methods is resolved except that strong reuse at lr 5e-6 costs 4–6 points against lr 2e-6 for every method.
