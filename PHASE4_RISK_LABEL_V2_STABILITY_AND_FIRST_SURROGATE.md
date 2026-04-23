# Phase 4 Risk Label V2 Stability And First Surrogate

## 1. Scope

This note records the first risk-label-v2 ranking stability analysis and the first exploratory v2 surrogate training pass.

This is not the final RL reward handoff. It is a checkpoint that answers:

- Does risk label v2 produce stable layout rankings under load resampling?
- Is it reasonable to begin a first v2 surrogate experiment?
- Does the first v2 surrogate training path run end-to-end with real v2 targets?

## 2. Stability Analysis

Script:

- `fpc_preprocess/fpc_preprocess/analyze_risk_label_v2_ranking_stability.py`

Input:

- `stress_pipeline_layered_labelv2_pilot_30layouts/risk_labels_v2/risk_labels_v2.csv`
- `stress_pipeline_layered_labelv2_pilot_30layouts/risk_labels_v2/layout_scores_v2.csv`

Output directory:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/analysis/risk_label_v2_ranking_stability`

Trial design:

- shared load subset: all `2-of-3` load subsets
- shared load bootstrap: `500` trials
- independent per-layout load bootstrap: `500` trials
- total trials: `1003`

## 3. Stability Results

Shared-load subset:

- Spearman mean: `0.9981830819173562`
- Spearman min: `0.9973303670745275`
- top-5 overlap mean/min: `5.0 / 5.0`
- bottom-5 overlap mean/min: `5.0 / 5.0`

Shared-load bootstrap:

- Spearman mean: `0.9966756169646724`
- Spearman min: `0.9603829128648731`
- top-5 overlap mean/min: `4.966 / 4.0`
- bottom-5 overlap mean/min: `4.966 / 4.0`

Independent per-layout bootstrap:

- Spearman mean: `0.5689367926870902`
- Spearman min: `-0.04471635150166853`
- top-5 overlap mean/min: `1.624 / 0.0`
- bottom-5 overlap mean/min: `3.236 / 0.0`

Interpretation:

- Shared-load comparisons are stable enough for a first exploratory surrogate pass.
- Independent per-layout bootstrap is intentionally more conservative and exposes that three load cases are still too few for high-confidence load-distribution generalization.
- The correct engineering interpretation is: proceed to first v2 surrogate training, but do not claim final reward readiness.

## 4. Stable Shared-Load Membership

Stable low-risk group under shared load bootstrap:

- `layout_rl_2m_000006`, full rank `1`, top-5 frequency `1.0`
- `layout_rl_2m_000012`, full rank `2`, top-5 frequency `1.0`
- `layout_rl_2m_000002`, full rank `3`, top-5 frequency `1.0`
- `layout_rl_2m_000013`, full rank `5`, top-5 frequency `1.0`
- `layout_rl_2m_000001`, full rank `4`, top-5 frequency `0.966`

Stable high-risk group under shared load bootstrap:

- `layout_random_000009`, full rank `26`, bottom-5 frequency `1.0`
- `layout_random_000001`, full rank `28`, bottom-5 frequency `1.0`
- `layout_random_000004`, full rank `29`, bottom-5 frequency `1.0`
- `layout_random_000010`, full rank `30`, bottom-5 frequency `1.0`
- `layout_random_000015`, full rank `27`, bottom-5 frequency `0.966`

## 5. Code Changes For V2 Surrogate Training

Dataset export now supports v2 targets:

- `fpc_preprocess/fpc_preprocess/stress_surrogate_preprocess.py`
- `fpc_preprocess/fpc_preprocess/build_stress_surrogate_dataset.py`

New target schema:

- `--target-schema risk_label_v2`

V2 target fields:

- `sigma_vm_max_mpa`
- `sigma_vm_p95_mpa`
- `sigma_interface_max_mpa`
- `sigma_ic_region_max_mpa`
- `sigma_connector_region_max_mpa`
- `strain_max_principal_abs`
- `strain_max_principal_p95`
- `strain_ic_region_max`
- `strain_connector_region_max`

Training now supports `risk_config_v2` ranking loss:

- `fpc_preprocess/fpc_preprocess/train_stress_surrogate.py`

The training script now also supports checkpoint selection options:

- `--selection-metric auto`
- `--selection-metric val_loss`
- `--selection-metric val_layout_score_rmse`
- `--selection-metric val_layout_score_spearman`

Reason:

- In tiny validation splits, Spearman can look high even when predicted score span is nearly zero.
- For this first pass, `val_layout_score_rmse` is the safer checkpoint selector.

## 6. First V2 Dataset

Dataset directory:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/surrogate_dataset_risk_label_v2`

Dataset size:

- samples: `90`
- layouts: `30`
- targets: `9`
- layout raster: real rasterization
- load vector: current Phase 4 load vector
- split policy for training: layout-grouped

## 7. First V2 Surrogate Training

Selected model directory:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/models/stress_surrogate_risk_label_v2_seed42_rmse_select`

Training setup:

- seed: `42`
- split seed: `42`
- epochs: `160`
- batch size: `16`
- split mode: `layout_grouped`
- train layouts: `20`
- validation layouts: `5`
- test layouts: `5`
- checkpoint selection: `val_layout_score_rmse`
- ranking gap floor: `0.01`

Best checkpoint:

- best epoch: `34`
- best selection metric: `val_layout_score_rmse = 0.1117076501250267`

Validation:

- layout score MAE: `0.1084614247083664`
- layout score RMSE: `0.1117076501250267`
- layout score Spearman: `0.3`
- predicted score span: `0.41374969482421875`
- true score span: `0.6321406364440918`

Test:

- layout score MAE: `0.10107040405273438`
- layout score RMSE: `0.13668447732925415`
- layout score Spearman: `0.8999999999999998`
- predicted score span: `0.40598201751708984`
- true score span: `0.8155591487884521`

## 8. Interpretation

This first v2 surrogate pass is successful as an end-to-end engineering milestone:

- real v2 targets are exported
- train/val/test are layout-grouped
- ranking loss uses `risk_config_v2`
- model checkpoint is non-degenerate
- test ranking shows useful signal on this split

However, it is not yet reliable enough for RL reward integration:

- validation has only five layouts
- validation Spearman is weak on this split
- test Spearman is strong but may be split-sensitive
- only three load cases are available

## 9. Recommended Next Step

Run repeated grouped-split v2 surrogate evaluation before using the model in RL.

Recommended minimum:

- train seeds: `42, 123`
- split seeds: `11, 17, 23, 29, 31`
- same v2 dataset
- same `val_layout_score_rmse` checkpoint selection

Decision gate for RL reward preparation:

- mean test Spearman should be positive and reasonably stable
- predicted score span should not collapse
- top/bottom layout overlap should remain meaningful across splits
- failure cases should be inspected by source type and load case
