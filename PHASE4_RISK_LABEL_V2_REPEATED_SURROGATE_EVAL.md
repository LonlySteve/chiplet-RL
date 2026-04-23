# Phase 4 Risk Label V2 Repeated Surrogate Evaluation

## 1. Purpose

This document records the repeated grouped-split evaluation for the first risk-label-v2 stress surrogate.

The evaluation checks whether the surrogate can preserve useful layout ranking signals across multiple training and split seeds before we consider using it in any RL reward path.

This is a surrogate stability gate, not a final reward-integration approval.

## 2. Evaluation Setup

Dataset:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/surrogate_dataset_risk_label_v2`

Analysis output:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/risk_label_v2_surrogate_repeated_split`

Script:

- `fpc_preprocess/fpc_preprocess/evaluate_risk_label_v2_surrogate_split_stability.py`

Configuration:

- train seeds: `42, 123`
- split seeds: `11, 17, 23, 29, 31`
- total runs: `10`
- epochs per run: `120`
- split mode: `layout_grouped`
- train/val/test layouts: approximately `20 / 5 / 5`
- checkpoint selection: `val_layout_score_rmse`
- ranking loss weight: `1.0`
- regression loss weight: `1.0`
- ranking gap floor: `0.01`

## 3. Outputs

Run table:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/risk_label_v2_surrogate_repeated_split/repeated_split_runs.csv`

Summary JSON:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/risk_label_v2_surrogate_repeated_split/repeated_split_summary.json`

Summary Markdown:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/risk_label_v2_surrogate_repeated_split/repeated_split_summary.md`

Model outputs:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/risk_label_v2_surrogate_repeated_split/models`

## 4. Aggregate Results

All runs completed:

- failed runs: `0`
- completed runs: `10`

Validation split:

- Spearman mean/std/min: `0.57 / 0.1268857754044952 / 0.3`
- layout score RMSE mean/std: `0.15129982084035873 / 0.06350153464310028`
- predicted score span mean/min: `0.44883654117584226 / 0.2219233512878418`
- predicted span collapse count: `0`
- top-3 overlap mean/min: `2.2 / 2.0`
- bottom-3 overlap mean/min: `2.6 / 2.0`

Test split:

- Spearman mean/std/min: `0.5599999999999999 / 0.27999999999999997 / 0.09999999999999999`
- layout score RMSE mean/std: `0.1993644878268242 / 0.04665837709190477`
- predicted score span mean/min: `0.41924822330474854 / 0.18061327934265137`
- predicted span collapse count: `0`
- top-3 overlap mean/min: `2.3 / 1.0`
- bottom-3 overlap mean/min: `2.2 / 1.0`

Train split:

- Spearman mean/std/min: `0.7 / 0.04040750086111386 / 0.6330827067669172`
- layout score RMSE mean/std: `0.2208715245127678 / 0.029572186351096052`
- predicted score span mean/min: `0.4711362600326538 / 0.22082114219665527`
- predicted span collapse count: `0`

## 5. Decision

The repeated split evaluation passes the minimum gate for a controlled RL reward probe:

- no failed runs
- validation predicted score span did not collapse
- test predicted score span did not collapse
- validation mean Spearman is positive
- test mean Spearman is positive
- validation top/bottom-3 overlap is above the minimum threshold
- test top/bottom-3 overlap is above the minimum threshold

But it does not justify direct RL reward integration yet:

- test Spearman has high variance
- worst test Spearman is only `0.1`
- some test splits only recover `1/3` of the true top-3 or bottom-3
- the dataset still has only `30` layouts and `3` loads
- the current load set is not rich enough to claim general mechanics robustness

Decision:

- ready for RL reward probe: `True`
- ready for direct RL integration: `False`

## 6. Engineering Interpretation

The model is no longer degenerate. The predicted score span remains nonzero across all repeated splits, which fixes the earlier near-constant-prediction issue.

The model has useful ranking signal, but the signal is not uniformly stable. It can support a probe where the stress surrogate is monitored as an auxiliary score or soft diagnostic. It should not yet be allowed to dominate the placement reward.

The safest next move is to wire the surrogate into an offline ranking/probe path first:

- score existing random and RL candidate layouts
- compare surrogate ranking against Abaqus v2 labels where available
- inspect disagreements
- keep the RL reward unchanged during the first probe

## 7. Recommended Next Step

Prepare a non-invasive RL reward probe:

- add a stress-score inference hook that can evaluate candidate layouts
- keep it disabled by default
- log stress surrogate score during rollout/evaluation
- do not apply it as reward yet
- compare stress-score trends against HPWL and placement quality

Only after that probe is stable should we test a small weighted reward term.
