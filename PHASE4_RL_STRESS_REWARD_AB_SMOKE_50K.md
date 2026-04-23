# Phase 4 RL Stress Reward A/B Smoke 50k

## Purpose

This smoke test checks whether the learned `stress_score_v2` surrogate can be used as a very small RL terminal reward penalty without immediately damaging placement quality.

This is not a formal reward-integration decision test. It is a first safety smoke before larger seeds, larger probe counts, or curriculum tuning.

## Configuration

- Date: 2026-04-11
- Control arm: stress probe enabled, `stress_reward_weight = 0.0`
- Treatment arm: stress probe enabled, `stress_reward_weight = 0.02`
- Stress reward reference: `3.5`
- Stress reward clip: `1.0`
- Timesteps per arm: `50,000`
- Effective treatment timesteps: `51,200` because PPO completed the final rollout
- PPO device: `cpu`
- Stress probe device: `cpu`
- Offline probe layouts per arm: `20`
- Offline probe policy mode: stochastic

## Outputs

- Analysis root: `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/rl_stress_reward_ab_smoke_50k`
- Control model: `models/control_probe_only/fpc_v2_20260411_155029_new/fpc_v2_50000_steps.zip`
- Treatment model: `models/treat_w002/fpc_v2_20260411_165801_new/fpc_v2_final.zip`
- Control probe: `probes/control_probe_only_probe.csv`
- Treatment probe: `probes/treat_w002_probe.csv`
- Comparison report: `control_vs_treatment_comparison.md`
- Manifest: `ab_smoke_manifest.json`

## Results

| Metric | Control | Treatment | Right-vs-left delta |
|---|---:|---:|---:|
| Probe count | 20 | 20 | - |
| HPWL mean | 2391.7021 | 2437.5707 | +1.9178% |
| Placement quality mean | 0.5575 | 0.5530 | -0.8057% |
| Stress score v2 mean | 3.6613 | 3.6545 | -0.1860% |
| Stress score v2 std | 0.0435 | 0.0386 | - |
| HPWL vs stress corr | 0.2904 | 0.3203 | - |
| Placement quality vs stress corr | -0.2838 | -0.3240 | - |

## Interpretation

The smoke test passed operationally:

- The stress reward path runs end-to-end during PPO training.
- The treatment arm completes training and offline probe evaluation.
- `stress_score_v2` does not collapse to a constant in the probe.
- The comparison artifacts are generated successfully.

The optimization signal is not yet strong enough to justify formal reward coupling:

- The treatment arm lowers mean `stress_score_v2` only slightly.
- The treatment arm worsens mean HPWL and placement quality.
- The probe count is still small, so the tiny stress improvement may be noise.
- The current `0.02` penalty behaves more like a weak regularizer than a decisive stress-aware optimizer.

## Decision

Do not move `stress_score_v2` into the default RL reward yet.

Recommended next step:

- Keep stress scoring as a probe/evaluation channel by default.
- Run a larger repeated A/B evaluation before changing the default reward.
- If continuing reward experiments, test multiple seeds and probe counts before increasing stress weight.

Suggested next experiment:

- Seeds: `42`, `123`, `777`
- Probe layouts per trained model: `50`
- Treatment weights: `0.01`, `0.02`, `0.05`
- Primary gate: stress improves without HPWL mean degradation above 1%.
- Secondary gate: top/bottom stress-ranking overlap remains stable across probe seeds.

## Engineering Notes

Two runner hardening changes were made during this smoke:

- `run_rl_stress_reward_ab_smoke.py` now treats an exact-step checkpoint, such as `fpc_v2_50000_steps.zip`, as a completed model if `fpc_v2_final.zip` is absent.
- The treatment on-disk arm directory was shortened to `treat_w002` to avoid Windows TensorBoard event path length failures.
