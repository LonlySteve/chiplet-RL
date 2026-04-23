# Phase 4 RL Stress Probe Random Vs RL2M 30

## 1. Setup

This probe compares 30 random layouts against 30 stochastic `rl_2m` layouts using the Phase 4 risk-label-v2 stress surrogate.

The probe is non-invasive:

- no RL training was run
- no reward was changed during probe generation
- stress score was computed offline from completed layouts

Output directory:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/rl_stress_probe_compare_30`

Files:

- `random_probe.csv`
- `random_probe.summary.json`
- `rl2m_probe.csv`
- `rl2m_probe.summary.json`
- `random_vs_rl2m_comparison.json`
- `random_vs_rl2m_comparison.md`

## 2. Random Results

Sample count:

- `30`

HPWL:

- mean: `2918.6988073450716`
- std: `218.96763080375976`
- min: `2448.162780570298`
- max: `3400.5331022819937`

Placement quality:

- mean: `0.5075599722693995`
- std: `0.01872207294050971`

Stress score v2:

- mean: `3.7668957074483234`
- std: `0.032166473957729626`
- min: `3.707183003425598`
- max: `3.8437973260879517`
- span: `0.13661432266235352`

Correlations:

- HPWL vs stress_score_v2: `-0.17652054891261856`
- placement_quality vs stress_score_v2: `0.17123725900485762`

## 3. RL2M Results

Sample count:

- `30`

Rollout mode:

- stochastic

HPWL:

- mean: `1006.8353426890187`
- std: `57.15424802811755`
- min: `900.7912714062271`
- max: `1158.6865229335717`

Placement quality:

- mean: `0.7488726570510572`
- std: `0.010665022979589222`

Stress score v2:

- mean: `3.3806702375411986`
- std: `0.01123991637279356`
- min: `3.3631913661956787`
- max: `3.4136865735054016`
- span: `0.0504952073097229`

Correlations:

- HPWL vs stress_score_v2: `0.21580689499363995`
- placement_quality vs stress_score_v2: `-0.2138251781575276`

## 4. RL2M Vs Random

Mean HPWL change:

- `-65.5039656659584%`

Mean placement quality change:

- `+47.5436791641984%`

Mean stress_score_v2 change:

- `-10.253150071116571%`

Interpretation:

- `rl_2m` is much better on HPWL.
- `rl_2m` also receives lower predicted stress risk.
- The stress score is not a pure HPWL proxy: within-source correlations are weak in both groups.
- The group-level separation is strong enough to justify designing a conservative small-weight stress reward experiment.

## 5. Decision

Stable enough for small-weight reward experiment:

- `True`

Direct stress reward integration recommended:

- `False`

Recommended first reward experiment:

- keep `--n-envs 1` for easy debugging
- use `--stress-reward-weight 0.02`
- keep `--stress-reward-reference 3.5`
- keep `--stress-reward-clip 1.0`
- compare against a no-stress-reward control with the same seed and timesteps

The first experiment should be treated as A/B smoke validation, not as the final reward design.
