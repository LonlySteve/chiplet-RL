# Phase 4 RL Stress Surrogate Probe Integration

## 1. Purpose

This document records the first non-invasive integration of the Phase 4 risk-label-v2 stress surrogate into the RL path.

The integration is deliberately a probe:

- it does not change reward
- it does not change action masking
- it does not change placement order
- it only scores completed layouts at episode end
- it logs `stress_score_v2` for trend comparison

## 2. Main Code Paths

Stress probe helper:

- `fpc_preprocess/fpc_preprocess/rl_stress_probe.py`

Environment integration:

- `fpc_preprocess/fpc_preprocess/fpc_env.py`

RL train/eval CLI logging:

- `fpc_preprocess/fpc_preprocess/train_fpc_rl.py`

Offline rollout probe:

- `fpc_preprocess/fpc_preprocess/probe_rl_stress_scores.py`

Stress surrogate API v2 support:

- `fpc_preprocess/fpc_preprocess/stress_surrogate.py`

## 3. Logged Fields

At completed episode end, the environment always reports:

- `hpwl`
- `placement_quality`
- `hpwl_reward_proxy`

When the stress probe is enabled, it also reports:

- `stress_score_v2`
- `stress_risk_mean_v2`
- `stress_risk_cvar95_v2`
- `stress_risk_worst_v2`
- `stress_n_loads_evaluated`
- `stress_inference_mode`
- `stress_is_scaffold_only`
- `stress_probe_enabled`
- `stress_reward_weight`

The important safety field is:

- `stress_reward_weight = 0.0`

## 4. Placement Quality Definition

The probe uses a positive HPWL-derived quality score:

```text
placement_quality = 1 / (1 + hpwl / 3000)
```

Higher is better.

The environment also logs:

```text
hpwl_reward_proxy = -hpwl / 3000
```

This mirrors the existing final HPWL reward term for diagnostics only.

## 5. Default Probe Assets

Default surrogate model directory:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/models/stress_surrogate_risk_label_v2_seed42_rmse_select`

Default load cases:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/inputs/load_cases/load_cases_labelv2_pilot.csv`

These defaults are only used when the probe is explicitly enabled and no explicit paths are provided.

## 6. Training With Probe Logging

Example:

```powershell
python .\fpc_preprocess\fpc_preprocess\train_fpc_rl.py train `
  --total-timesteps 50000 `
  --n-envs 1 `
  --enable-stress-probe
```

The probe is loaded in the environment and logs episode-end stress metrics through the callback.

TensorBoard custom metrics include:

- `custom/mean_hpwl`
- `custom/min_hpwl`
- `custom/mean_placement_quality`
- `custom/max_placement_quality`
- `custom/mean_stress_score_v2`
- `custom/min_stress_score_v2`
- `custom/max_stress_score_v2`
- `custom/hpwl_stress_score_corr`

For multi-env training, each subprocess environment loads its own probe model. For early experiments, use `--n-envs 1` unless throughput is more important than memory.

## 7. Evaluation With Probe Logging

Example:

```powershell
python .\fpc_preprocess\fpc_preprocess\train_fpc_rl.py eval `
  --model-path .\fpc_preprocess\fpc_preprocess\fpc_rl_models\...\fpc_v2_final.zip `
  --n-eval 20 `
  --enable-stress-probe `
  --eval-out .\fpc_preprocess\fpc_preprocess\stress_pipeline_layered_labelv2_pilot_30layouts\analysis\rl_stress_probe_eval\eval_probe.csv
```

The CSV contains:

- `episode`
- `hpwl`
- `placement_quality`
- `hpwl_reward_proxy`
- `stress_score_v2`
- `stress_risk_mean_v2`
- `stress_risk_cvar95_v2`
- `stress_risk_worst_v2`
- `stress_n_loads_evaluated`
- `stress_inference_mode`
- `stress_probe_error`

## 8. Offline Probe

Random smoke example:

```powershell
python .\fpc_preprocess\fpc_preprocess\probe_rl_stress_scores.py `
  --source random `
  --num-layouts 10 `
  --out-csv .\fpc_preprocess\fpc_preprocess\stress_pipeline_layered_labelv2_pilot_30layouts\analysis\rl_stress_probe_random\random_probe.csv
```

RL 2M example:

```powershell
python .\fpc_preprocess\fpc_preprocess\probe_rl_stress_scores.py `
  --source rl_2m `
  --num-layouts 20 `
  --policy-mode deterministic `
  --out-csv .\fpc_preprocess\fpc_preprocess\stress_pipeline_layered_labelv2_pilot_30layouts\analysis\rl_stress_probe_rl2m\rl2m_probe.csv
```

## 9. Smoke Result

A 2-layout random smoke probe completed successfully:

- output CSV: `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/rl_stress_probe_smoke/random_probe.csv`
- output summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/rl_stress_probe_smoke/random_probe.summary.json`
- scored layouts: `2`
- inference mode: `learned_model`
- scaffold fallback: `False`

## 10. Next Gate

The next safe step is to run probe-only evaluations for:

- random layouts
- current RL 2M layouts
- any new RL checkpoint

Decision criteria before trying a stress reward term:

- `stress_score_v2` should not collapse to a near-constant value
- trends should be interpretable against HPWL and placement quality
- obvious disagreements should be inspected visually
- no stress probe errors during evaluation
- reward remains unchanged until the probe is trusted

## 11. Small-Weight Reward Switch

After the 30-vs-30 random/RL2M probe, a guarded terminal stress reward switch was added.

It remains disabled by default:

```text
stress_reward_weight = 0.0
```

When explicitly enabled, the terminal reward receives:

```text
stress_reward_adjustment =
  -stress_reward_weight * clip(stress_score_v2 / stress_reward_reference, 0, stress_reward_clip)
```

Default normalization:

- `stress_reward_reference = 3.5`
- `stress_reward_clip = 1.0`

Recommended first experiment:

```powershell
python .\fpc_preprocess\fpc_preprocess\train_fpc_rl.py train `
  --total-timesteps 50000 `
  --n-envs 1 `
  --enable-stress-probe `
  --stress-reward-weight 0.02 `
  --stress-reward-reference 3.5 `
  --stress-reward-clip 1.0
```

This adds approximately a `-0.02` terminal penalty for layouts with stress score near `3.5`, compared with the existing final HPWL reward term around `-0.3` to `-1.0`.

Smoke check:

- with `stress_reward_weight = 0.0`, `stress_reward_adjustment = 0.0`
- with `stress_reward_weight = 0.02`, `stress_reward_adjustment = -0.019972207205636163` for a probe layout with `stress_score_v2 = 3.495136260986328`

The reward switch should only be used for an A/B experiment against a no-stress-reward control.
