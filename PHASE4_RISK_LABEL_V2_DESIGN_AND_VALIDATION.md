# Phase 4 Risk Label V2 Design And Validation

## 1. Purpose

Risk label v2 is the first Phase 4 label that moves beyond stress-only scoring. It is designed for layered-shell Abaqus responses and is intentionally kept separate from formal surrogate training for now.

The goal is to create a mechanically richer, ranking-oriented label that can later support:

- surrogate pretraining
- repeated split stability evaluation
- layout ranking comparison
- eventual RL reward integration

This label should be treated as a validation-stage engineering label, not yet as a final reward function.

## 2. Input Metrics

Risk label v2 consumes the following response fields from `responses.csv`:

- `sigma_vm_max_mpa`
- `sigma_vm_p95_mpa`
- `sigma_interface_max_mpa`
- `sigma_ic_region_max_mpa`
- `sigma_connector_region_max_mpa`
- `strain_max_principal_abs`
- `strain_max_principal_p95`
- `strain_ic_region_max`
- `strain_connector_region_max`

The required global metrics are:

- `sigma_vm_max_mpa`
- `sigma_vm_p95_mpa`
- `strain_max_principal_abs`
- `strain_max_principal_p95`

The region/interface metrics are currently treated as optional but expected in the layered-shell pipeline:

- `sigma_interface_max_mpa`
- `sigma_ic_region_max_mpa`
- `sigma_connector_region_max_mpa`
- `strain_ic_region_max`
- `strain_connector_region_max`

## 3. Normalization

The current default normalization is deliberately simple and transparent:

```text
normalized_sigma = sigma_mpa / 10.0
normalized_strain = strain_abs / 0.005
```

Current references:

- stress reference: `sigma_ref_mpa = 10.0`
- strain reference: `strain_ref_abs = 0.005`

These are not material allowables yet. They are scale references used to keep stress and strain terms numerically comparable.

## 4. Per-Load Risk Formula

For each successful Abaqus job, the script computes group-level risks:

```text
risk_global_stress =
  0.75 * norm(sigma_vm_max_mpa)
+ 0.45 * norm(sigma_vm_p95_mpa)

risk_interface_stress =
  0.80 * norm(sigma_interface_max_mpa)

risk_ic_region_stress =
  0.55 * norm(sigma_ic_region_max_mpa)

risk_connector_region_stress =
  0.55 * norm(sigma_connector_region_max_mpa)

risk_global_strain =
  0.85 * norm(strain_max_principal_abs)
+ 0.45 * norm(strain_max_principal_p95)

risk_ic_region_strain =
  0.45 * norm(strain_ic_region_max)

risk_connector_region_strain =
  0.45 * norm(strain_connector_region_max)
```

The per-load score is:

```text
risk_per_load_v2 =
  risk_global_stress
+ risk_interface_stress
+ risk_ic_region_stress
+ risk_connector_region_stress
+ risk_global_strain
+ risk_ic_region_strain
+ risk_connector_region_strain
+ missing_metric_penalty
```

Current missing metric penalty:

```text
missing_metric_penalty = 0.0 * missing_metric_count
```

For the current layered-shell validation, all v2 metrics were present, so this penalty did not affect rankings.

## 5. Layout-Level Robust Aggregation

For each layout, the label aggregates across load cases:

```text
score_total_v2 =
  1.0 * mean(risk_per_load_v2)
+ 1.0 * cvar95(risk_per_load_v2)
+ 1.0 * worst(risk_per_load_v2)
```

With three load cases, `cvar95` effectively selects the worst load. This is acceptable for the current 30-layout validation, but when we increase load diversity, `cvar95` will become a more meaningful upper-tail average.

Lower `score_total_v2` means lower predicted mechanical risk.

## 6. Implementation

Main script:

- `fpc_preprocess/fpc_preprocess/stress_risk_labels.py`

Summary script:

- `fpc_preprocess/fpc_preprocess/summarize_risk_label_v2_pilot.py`

Typical command:

```powershell
python .\fpc_preprocess\fpc_preprocess\stress_risk_labels.py `
  --responses fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/aggregated_layered_labelv2_pilot/responses.csv `
  --out-dir fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/risk_labels_v2
```

Summary command:

```powershell
python .\fpc_preprocess\fpc_preprocess\summarize_risk_label_v2_pilot.py `
  --pilot-root fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts `
  --selection-summary fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/inputs/layouts/layered_labelv2_pilot_selection_summary.json `
  --responses fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/aggregated_layered_labelv2_pilot/responses.csv `
  --risk-labels-dir fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts/risk_labels_v2
```

## 7. Output Files

Risk label v2 outputs:

- `risk_labels_v2/risk_labels_v2.csv`
- `risk_labels_v2/layout_scores_v2.csv`
- `risk_labels_v2/risk_config_v2.json`
- `risk_labels_v2/risk_label_manifest.json`

30-layout validation summary:

- `analysis/risk_label_v2_pilot_summary.json`
- `analysis/risk_label_v2_pilot_summary.md`

## 8. 30-Layout Layered-Shell Validation

Pilot root:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_labelv2_pilot_30layouts`

Dataset composition:

- layouts: `30`
- random layouts: `15`
- RL 2M layouts: `15`
- load cases: `3`
- expected jobs: `90`

Solver result:

- succeeded jobs: `90/90`
- failed jobs: `0`

Metric coverage:

- `sigma_interface_max_mpa`: `90/90`
- `sigma_ic_region_max_mpa`: `90/90`
- `sigma_connector_region_max_mpa`: `90/90`
- `strain_max_principal_abs`: `90/90`
- `strain_ic_region_max`: `90/90`
- `strain_connector_region_max`: `90/90`

No v2 metric was missing in the final validation output.

## 9. Validation Results

Overall layout score range:

- min: `3.0432512512834125`
- max: `4.237549050562084`
- span: `1.1942977992786714`
- mean: `3.6242985213776633`

Source comparison:

- random mean score: `3.878555139168218`
- RL 2M mean score: `3.3700419035871096`
- lower is better, so the current label ranks the sampled RL layouts as mechanically safer than the sampled random layouts

Best low-risk layouts:

- rank `1`: `layout_rl_2m_000006`, score `3.0432512512834125`
- rank `2`: `layout_rl_2m_000012`, score `3.180328118798012`
- rank `3`: `layout_rl_2m_000002`, score `3.288630839379815`
- rank `4`: `layout_rl_2m_000001`, score `3.289036121360647`
- rank `5`: `layout_rl_2m_000013`, score `3.2931177657765027`

Highest-risk layouts:

- rank `30`: `layout_random_000010`, score `4.237549050562084`
- rank `29`: `layout_random_000004`, score `4.092215811782516`
- rank `28`: `layout_random_000001`, score `4.072312440001406`
- rank `27`: `layout_random_000015`, score `3.995887206151771`
- rank `26`: `layout_random_000009`, score `3.977734248672302`

## 10. Interpretation

This validation supports three useful conclusions:

- The layered-shell pipeline can now emit global stress, region stress, interface stress, and strain metrics at scale.
- Connector-region labels are no longer empty after the connector-like type mapping fix.
- Risk label v2 produces a non-degenerate ranking over 30 layouts and separates the sampled RL layouts from the sampled random layouts.

The result is directionally encouraging, but not yet enough to claim a final mechanics-aware reward.

## 11. Known Caveats

The connector region currently includes connector-like, pad-like, terminal-like, and contact-like components such as `CT*`, `TP*`, `TX*`, `RX*`, and `TM*`. This is useful for local pad/contact/root-region mechanics, but it should not be interpreted as only physical plug connectors.

The current stress and strain normalization constants are engineering scale references, not calibrated allowables.

The current load set has only three loads. The robust aggregation is structurally ready for CVaR, but true upper-tail behavior needs more load cases.

The current labels are generated from the existing layered-shell abstraction. Before final reward integration, we should still revisit layer material parameters, shell section assumptions, region-set definitions, and mesh sensitivity.

## 12. Recommended Next Step

Do not train the formal surrogate yet. The next good step is to run a repeated ranking stability analysis over these v2 labels and then decide whether to:

- adjust the risk weights
- add more load diversity
- expand to 50-100 layouts
- begin a first surrogate training pass using grouped layout splits
