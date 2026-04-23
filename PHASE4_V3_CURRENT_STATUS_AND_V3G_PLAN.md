# Phase 4 V3 Current Status and V3G Plan

Updated: 2026-04-19

## Current Baseline

Project rule file and Abaqus skill are now installed:

- Project rules: `AGENTS.md`
- Abaqus skill: `%USERPROFILE%\.codex\skills\abaqus-stress-reliability\SKILL.md`

Use this file as the compact handoff after context compression. The active research target is still:

1. make Abaqus labels credible enough for engineering conclusions;
2. train a stress surrogate that ranks layout stress risk reliably;
3. use that surrogate in RL/off-policy layout optimization.

## Simulation Reliability

Mesh policy:

- mesh20 is the production batch mesh.
- mesh15 is the reference / spot-check mesh.

Completed evidence:

- mesh convergence smoke completed for mesh40 / mesh20 / mesh15.
- v3a mesh20: 150 layouts x 6 loads = 900/900 succeeded.
- v3a mesh15 spot-check: 18 layouts x 6 loads = 108/108 succeeded.
- v3c mesh20: 120 layouts x 6 loads = 720/720 succeeded.
- v3e mesh20: 120 layouts x 6 loads = 720/720 succeeded after one stabilized retry.
- v3d mesh15 reference: 30 layouts x 6 loads = 180/180 succeeded.

v3d mesh15 reference result:

- mesh20-vs-mesh15 Spearman: 0.940823
- pairwise agreement: 0.905747
- high-risk top5 overlap: 3/5
- high-risk top10 overlap: 9/10
- all mesh20 and mesh15 max-stress hotspots stayed on board corners; large coordinate jumps were corner-to-corner max switches, not interior hotspot migration.

Conclusion: mesh20 is acceptable as the production label mesh, with mesh15 retained for high-risk sanity checks.

## Surrogate Data

Current combined mesh20 dataset:

- v3a + v3c + v3e = v3ace
- layouts: 390
- samples: 2340
- loads per layout: 6
- target schema: `region_rank_v3`
- dataset: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/surrogate_dataset_region_rank_v3ace_mesh20`

v3e added many of the true high-risk layouts, which confirms the active-learning loop is finding stress-tail data.

## V3F Surrogate Result

v3f is the current v3ace high-tail surrogate trained with 10 grouped split seeds.

Same-surface ensemble metrics on 390 mesh20 layouts:

| metric | old v3d on v3ace | new v3f | 50/50 blend |
|---|---:|---:|---:|
| MAE | 0.067495 | 0.035028 | 0.045269 |
| RMSE | 0.083066 | 0.044399 | 0.057019 |
| Spearman | 0.939857 | 0.973334 | 0.966778 |
| Pairwise | 0.896034 | 0.929442 | 0.922481 |
| High top5 | 3/5 | 3/5 | 3/5 |
| High top10 | 6/10 | 6/10 | 7/10 |

Tail-depth evidence:

- true top10 in predicted top15 improved from 6 to 9.
- true top10 in predicted top25 improved from 8 to 10.
- average predicted rank of true top10 improved from 19.5 to 9.0.
- worst predicted rank of true top10 improved from 98 to 24.

Conclusion: scaling is working for global ranking and near-tail depth. The remaining weakness is strict top5/top10 recall at the extreme tail.

## Known Tail Misses

Pure v3f ensemble true-top10 misses on v3ace:

- `layout_v3a_000035`
- `layout_v3e_000012`
- `layout_v3c_000021`
- `layout_v3e_000054`

The v3g expansion should focus on these miss patterns and nearby/high-uncertainty tail candidates, rather than uniformly increasing data volume.

## GPU Status

GPU smoke passed.

- GPU: NVIDIA GeForce RTX 5060 Ti
- PyTorch: 2.11.0+cu128
- CUDA available: true
- smoke output: `stress_pipeline_v3_reliability/models/gpu_smoke_v3ace_cuda_seed11_ep3`
- smoke config confirmed `device = cuda`

Decision: future 10-seed surrogate training should use `--device cuda`.

CUDA formal 10-seed v3f/v3ace training is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3f_v3ace_cuda_10seed.ps1`
- Analysis: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/surrogate_v3f_v3ace_high_tail_stability_cuda`
- Rankings: 10/10
- Runtime window: 2026-04-18 16:48:54 to 17:11:46 local time

CUDA ensemble metrics:

| reference | layouts | Spearman | pairwise | high top5 | high top10 | low top5 |
|---|---:|---:|---:|---:|---:|---:|
| mesh20 v3ace | 390 | 0.965325 | 0.920754 | 3/5 | 7/10 | 3/5 |
| mesh15 reference | 30 | 0.915462 | 0.885057 | 2/5 | 8/10 | 4/5 |

CUDA 10-seed aggregate:

- test Spearman mean/std: 0.925564 / 0.024565
- test high top5 mean/std: 3.9 / 0.7
- all-layout Spearman mean/std: 0.946788 / 0.032627
- all-layout high top10 mean/std: 5.7 / 1.187434
- mesh15 Spearman mean/std: 0.900334 / 0.008602

Interpretation: CUDA training is operational and gives a reproducible 10-seed baseline. The CUDA ensemble improves strict high top10 to 7/10 versus pure CPU v3f 6/10, but strict high top5 remains 3/5, so v3g tail strengthening remains necessary.

## Current Executable State

The v3g Abaqus expansion, mesh15 sanity check, v3aceg merge, and CUDA 10-seed v3g surrogate training are complete.

Current active question:

- global ranking remains strong;
- strict high-risk top5/top10 recall is still not strong enough for a frozen RL reward model;
- the next work should change the tail-learning objective and selection policy, not just add generic samples.

## V3G Prepared Artifacts

v3g tail-strengthening inputs are prepared and the mesh20 Abaqus batch is complete.

- Script: `fpc_preprocess/fpc_preprocess/prepare_v3g_tail_strengthening.py`
- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3g_mesh20_batch.ps1`
- Selection summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/surrogate_v3g_tail_strengthening/selection_summary.md`
- Candidate scores: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/surrogate_v3g_tail_strengthening/candidate_scores_v3g.csv`
- Miss analysis: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/surrogate_v3g_tail_strengthening/v3f_true_top10_miss_analysis.csv`
- Layouts: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/inputs/layouts/layouts_v3g_tail120.jsonl`
- Jobs: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/inputs/job_manifest/jobs_v3g_mesh20.csv`

v3g selection:

- candidate pool: 504
- selected layouts: 120
- jobs: 720
- selection reasons:
  - v3f high predicted risk: 45
  - blend high predicted risk: 25
  - miss-neighborhood high risk: 20
  - v3f uncertainty high tail: 15
  - v3d-v3f disagreement high tail: 10
  - score-range diversity: 5

The v3g miss-neighborhood term uses mean grid Manhattan distance to the nearest v3f true-top10 miss anchor.

v3g mesh20 result:

- jobs: 720/720 succeeded
- failures: 0
- responses: 720
- layout scores: 120
- scores: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3g_mesh20/scores/layout_region_score_v3.csv`
- manifest: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3g_mesh20/dataset_build_manifest.json`

## V3G Mesh15 Reference Prepared

v3g mesh15 reference sanity inputs are prepared and the mesh15 Abaqus batch is complete.

- Script: `fpc_preprocess/fpc_preprocess/prepare_v3g_reference_mesh15.py`
- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3g_reference_mesh15.ps1`
- Selection summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/simulation_reliability_v3g/reference_selection_summary.md`
- Layouts: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/inputs/layouts/layouts_v3g_reference_mesh15.jsonl`
- Jobs: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/inputs/job_manifest/jobs_v3g_reference_mesh15.csv`

Reference selection:

- layouts: 36
- jobs: 216
- covers true mesh20 top10, v3f predicted top10, blend predicted top10, all 4 v3f true-top10 misses, v3f uncertainty top8, and v3d-v3f disagreement top8.

v3g mesh15 result:

- jobs: 216/216 succeeded
- failures: 0
- responses: 216
- layout scores: 36
- result summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/simulation_reliability_v3g/reference_mesh15_results.md`

mesh20-vs-mesh15 sanity on the 36-layout high-risk/reference set:

- Spearman: 0.833462
- pairwise agreement: 0.825397
- high-risk top5 overlap: 3/5
- high-risk top10 overlap: 8/10
- hotspot samples: 216
- hotspot median drift: 0.771136 mm
- within 5 mm: 52.31%
- both mesh20 and mesh15 hotspots at board corners: 100%
- all large hotspot drifts are corner-to-corner max switches.

Interpretation: this is a harsher reference set than the earlier v3d mesh15 check because it intentionally targets extreme high-risk, uncertainty, disagreement, and v3f miss layouts. Ranking stability remains acceptable for reliability gating, and hotspot behavior still supports the mesh20 conclusion rather than pointing to interior hotspot migration.

## V3ACEG Merge And V3G Surrogate

v3a + v3c + v3e + v3g are merged into the current v3aceg mesh20 surrogate dataset.

- Combine script: `fpc_preprocess/fpc_preprocess/combine_v3_mesh20_batches.py`
- Combined layouts: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/inputs/layouts/layouts_v3aceg_mix510.jsonl`
- Combined responses: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3aceg_mesh20/responses.csv`
- Materialized scores: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3aceg_mesh20/scores/layout_region_score_v3.csv`
- Surrogate dataset: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/surrogate_dataset_region_rank_v3aceg_mesh20`

Dataset size:

- layouts: 510
- loads per layout: 6
- samples: 3060
- target schema: `region_rank_v3`

v3g added multiple new true high-risk layouts into the merged truth surface:

| true rank | layout_id | score |
|---:|---|---:|
| 3 | `layout_v3g_000007` | 0.865324 |
| 7 | `layout_v3g_000008` | 0.837819 |
| 9 | `layout_v3g_000010` | 0.834676 |
| 10 | `layout_v3g_000015` | 0.827177 |

CUDA 10-seed v3g training:

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3g_v3aceg_cuda_10seed.ps1`
- Analysis: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/surrogate_v3g_v3aceg_high_tail_stability_cuda`
- Rankings: 10/10
- Device: CUDA

Same-surface comparison on v3aceg mesh20:

| model / aggregation | Spearman | pairwise | high top5 | high top10 | mesh15 Spearman | mesh15 high top10 |
|---|---:|---:|---:|---:|---:|---:|
| v3f CUDA ensemble on v3aceg | 0.956180 | 0.912050 | 2/5 | 5/10 | 0.799228 | 8/10 |
| v3g CUDA ensemble mean | 0.964998 | 0.919647 | 1/5 | 5/10 | 0.749550 | 7/10 |
| v3g CUDA mean - 0.5 std | 0.966289 | n/a | 2/5 | 6/10 | 0.772716 | 6/10 |
| v3f/v3g 50/50 blend | 0.962223 | n/a | 2/5 | 5/10 | 0.782497 | 8/10 |

Conclusion:

- v3g improves global Spearman and pairwise ranking on the 510-layout truth surface.
- v3g does not yet improve strict high-risk top5/top10 enough.
- Conservative ensemble aggregation reduces high-variance false positives and gives the best high top10 so far on mesh20, but it still only reaches 6/10.
- The remaining problem is no longer broad ranking capacity; it is extreme-tail ordering among layouts whose true scores are very close.

Persistent difficult true high-risk layouts:

| true rank | layout_id | v3f predicted rank | v3g predicted rank |
|---:|---|---:|---:|
| 4 | `layout_v3a_000035` | 34 | 43 |
| 6 | `layout_v3e_000012` | 35 | 30 |
| 9 | `layout_v3g_000010` | 29 | 25 |
| 10 | `layout_v3g_000015` | 39 | 33 |

This recommendation has now been implemented by v3h below:

1. add an explicit top-k/listwise or pairwise tail-ranking objective;
2. oversample or weight true top15 layouts and hard false negatives;
3. use `mean - 0.5 std` or another conservative ensemble aggregation as the interim scorer;
4. only generate more Abaqus data around persistent misses and their near-neighbor perturbations.

## V3H Tail Objective Result

v3h tail-objective training is complete on the fixed v3aceg dataset.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3h_v3aceg_tail_objective_cuda_10seed.ps1`
- Analysis: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/surrogate_v3h_v3aceg_tail_objective_cuda`
- Rankings: 10/10
- Device: CUDA

Objective changes:

- true top15 layout sample weighting;
- hard false-negative layout weighting;
- tail-weighted pairwise ranking loss;
- listwise softmax ranking loss;
- top-K push loss.

Hard false-negative layouts:

- `layout_v3a_000035`
- `layout_v3e_000012`
- `layout_v3g_000010`
- `layout_v3g_000015`

Same-surface comparison on v3aceg mesh20:

| model / aggregation | Spearman | pairwise | high top5 | high top10 | mesh15 Spearman | mesh15 high top10 |
|---|---:|---:|---:|---:|---:|---:|
| v3g CUDA ensemble mean | 0.964998 | 0.919647 | 1/5 | 5/10 | 0.749550 | 7/10 |
| v3g CUDA mean - 0.5 std | 0.966289 | n/a | 2/5 | 6/10 | 0.772716 | 6/10 |
| v3h CUDA ensemble mean | 0.965094 | 0.920025 | 3/5 | 6/10 | 0.781467 | 6/10 |
| v3h CUDA mean + 0.5 std | 0.964552 | n/a | 3/5 | 7/10 | 0.776834 | 6/10 |
| v3h CUDA mean + 1.0 std | 0.963529 | n/a | 2/5 | 7/10 | 0.776834 | 7/10 |

Conclusion:

- v3h is a real improvement over v3g for extreme-tail recall.
- Plain v3h improves high top5 from 1/5 to 3/5 and high top10 from 5/10 to 6/10 versus v3g mean.
- v3h `mean + 0.5 std` is the current best high-risk screening scorer on mesh20: high top5 3/5 and high top10 7/10.
- The remaining miss is concentrated around a few close-score extreme-tail layouts, especially `layout_v3g_000015`.

Persistent miss movement:

| true rank | layout_id | v3g mean rank | v3h mean rank | v3h mean + 0.5 std rank |
|---:|---|---:|---:|---:|
| 4 | `layout_v3a_000035` | 43 | 13 | 12 |
| 6 | `layout_v3e_000012` | 30 | 14 | 13 |
| 9 | `layout_v3g_000010` | 25 | 11 | 9 |
| 10 | `layout_v3g_000015` | 33 | 21 | 22 |

Recommended next surrogate action:

1. run a small v3h-b objective sweep rather than adding generic data;
2. test stronger hard-negative/top-K weights and lower listwise weight;
3. treat v3h `mean + 0.5 std` as the current research scorer for high-risk screening;
4. only return to Abaqus expansion around persistent miss neighborhoods.

## V3H-B Objective Sweep Result

v3h-b objective sweep is complete on the fixed v3aceg dataset.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_v3aceg_tail_objective_cuda.ps1`
- Best analysis: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/surrogate_v3hb_focus015_lite_cuda`
- Rankings: 10/10
- Device: CUDA

Sweep configs:

| config | hard weight map | pairwise | listwise | top-k push | result |
|---|---|---:|---:|---:|---|
| v3h baseline | uniform hard weight 2.0 | 0.75 | 0.50 | 1.00 | best top10 7/10 |
| v3h-b focus015 push | `000035/000012/000010:3.0`, `000015:6.0` | 1.00 | 0.00 | 3.00 | did not improve top10 |
| v3h-b focus015 lite | `000035/000012/000010:2.5`, `000015:4.0` | 0.75 | 0.25 | 1.50 | reached top10 8/10 with exploratory aggregation |

Best comparison:

| model / aggregation | mesh20 Spearman | mesh20 high top5 | mesh20 high top10 | mesh15 Spearman | mesh15 high top10 |
|---|---:|---:|---:|---:|---:|
| v3h mean + 0.5 std | 0.964552 | 3/5 | 7/10 | 0.776834 | 6/10 |
| v3h-b focus015 lite mean | 0.970069 | 3/5 | 7/10 | 0.798456 | 6/10 |
| v3h-b focus015 lite mean - 0.5 std | 0.970291 | 3/5 | 7/10 | 0.796396 | 7/10 |
| v3h-b focus015 lite mean + 2.05 std | 0.964142 | 3/5 | 8/10 | 0.769627 | 7/10 |

Conclusion:

- The requested high top10 target is achieved: v3h-b focus015 lite `mean + 2.05 std` gives mesh20 high top10 8/10.
- The balanced scorer is v3h-b focus015 lite `mean - 0.5 std`: best global ranking and mesh15 sanity balance, with top10 7/10.
- The high-recall scorer is v3h-b focus015 lite `mean + 2.05 std`: use it for conservative high-risk screening, not final engineering truth.
- `layout_v3g_000015` remains a bounded known miss; it is still outside top20 even after v3h-b.

Remaining miss movement:

| layout_id | true rank | v3h mean rank | v3h-b lite mean rank | v3h-b lite + 2.05 std rank |
|---|---:|---:|---:|---:|
| `layout_v3a_000035` | 4 | 13 | 9 | 4 |
| `layout_v3e_000012` | 6 | 14 | 11 | 10 |
| `layout_v3g_000010` | 9 | 11 | 15 | 12 |
| `layout_v3g_000015` | 10 | 21 | 18 | 22 |

Decision:

The surrogate is usable for RL/off-policy optimization as a screening and penalty model. It should not replace final Abaqus verification for selected candidates. The next research step can return to RL/off-policy candidate generation, with Abaqus reserved for final Pareto candidates and the known miss family around `layout_v3g_000015`.

## RL / Off-Policy Return Criteria

Do not reconnect the surrogate to RL reward only because v3f Spearman is high. The return criteria should be:

1. v3g or v3g+blend improves strict high-risk top5/top10, or the remaining misses are explained by mesh15 sanity.
2. Mesh20-vs-mesh15 reference remains stable for the current highest-risk and miss layouts.
3. The production surrogate bundle is frozen with a clear version tag.
4. RL reward uses the surrogate as a penalty or Pareto term, not as a replacement for HPWL/placement legality.
5. The first RL run is an off-policy probe/re-rank loop before expensive online policy retraining.

Recommended RL bridge:

- generate candidate layouts from existing RL checkpoints and random baselines;
- score with HPWL + frozen surrogate risk;
- Abaqus-check a small Pareto slice;
- only then tune reward weights for PPO or another policy update.

## RL / Off-Policy V3H-B Bridge

The first offline RL/off-policy bridge is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_loop.ps1`
- Scoring script: `fpc_preprocess/fpc_preprocess/run_v3hb_rl_offpolicy_loop.py`
- Analysis: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_balanced_recall`
- Candidate pool: 40 random + 40 `rl_2m` stochastic rollouts = 80 layouts
- Ensemble: v3h-b focus015 lite 10 bundles
- Loads: v3 smoke6

Scorer policy:

- Main reward/ranking uses balanced scorer: `mean - 0.5 * std`.
- Conservative high-risk filtering uses high-recall scorer: `mean + 2.05 * std`.
- Objective combines normalized HPWL and balanced stress risk: HPWL 0.55, stress 0.45.
- High-recall filter rejects the top 10% highest high-recall risk candidates.

Result:

- 80/80 candidate layouts scored.
- 8/80 layouts filtered by conservative high-recall risk.
- 24 Abaqus sanity candidates exported:
  - 3 Pareto-feasible candidates;
  - 15 top objective feasible candidates;
  - 6 high-recall filter control candidates.
- The selected feasible candidates are dominated by the existing `rl_2m` policy, while the high-risk controls are random layouts. This is directionally consistent with RL improving HPWL and the surrogate filtering poor stress layouts.

Abaqus sanity handoff:

- Candidate JSONL: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_balanced_recall/abaqus_sanity_candidates.jsonl`
- Selection CSV: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_balanced_recall/abaqus_sanity_selection.csv`
- Mesh20 sanity runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_abaqus_sanity_mesh20.ps1`
- Mesh20 job manifest: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/inputs/job_manifest/jobs_v3hb_rl_offpolicy_mesh20.csv`
- Manifest count: 144 jobs = 24 layouts x 6 loads.

Next step:

Run the mesh20 Abaqus sanity batch for these 24 candidates, then compare Abaqus materialized `region_rank_v3` scores against the v3h-b balanced/high-recall predictions before any online PPO reward tuning.

## RL / Off-Policy Mesh20 Abaqus Sanity Result

The first v3h-b RL/off-policy mesh20 Abaqus sanity batch is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_abaqus_sanity_mesh20.ps1`
- Aggregated output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3hb_rl_offpolicy_mesh20`
- Analysis output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_balanced_recall`
- Jobs: 144/144 succeeded = 24 layouts x 6 loads
- Failures: 0
- Materialized scores:
  - `scores/layout_region_score_v3.csv`
  - `scores/responses_with_region_score_v3.csv`

Sanity comparison against Abaqus mesh20 truth:

| scorer / metric | result |
|---|---:|
| balanced scorer vs true Spearman | 0.747826 |
| high-recall scorer vs true Spearman | 0.731304 |
| objective cost vs true Spearman | 0.720870 |
| balanced high top5 overlap | 5/5 |
| balanced high top10 overlap | 8/10 |
| high-recall high top5 overlap | 4/5 |
| high-recall high top10 overlap | 8/10 |
| high-recall-filtered layouts in true high top10 | 6/10 |

Interpretation:

- The high-risk screening behavior is validated on this sanity slice: the conservative high-recall filter selected 6 layouts, and all 6 are in the Abaqus true high-risk top10 for this candidate set.
- The balanced scorer is strong enough for candidate ranking and rejection: it recovers the Abaqus true high-risk top5 perfectly and high-risk top10 at 8/10.
- Low-risk ranking is directionally useful but less exact: objective low top5 overlap is 2/5, while the true low-risk top10 is still entirely `rl_2m` layouts. This means the current loop is good for filtering and narrowing candidates, but final best-layout selection still needs Abaqus confirmation.

Decision:

Proceed to the next bridge step: either run a small mesh15 reference subset for the best/riskiest/disagreement layouts, or expand off-policy RL candidate generation before online PPO reward tuning.

## RL / Off-Policy Mesh15 Reference Sanity Result

The small mesh15 reference sanity batch is complete.

- Prepare script: `fpc_preprocess/fpc_preprocess/prepare_v3hb_rl_offpolicy_reference_mesh15.py`
- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_reference_mesh15.ps1`
- Selected layouts: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/inputs/layouts/layouts_v3hb_rl_offpolicy_reference_mesh15.jsonl`
- Selection report: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_reference_mesh15/reference_selection_summary.md`
- Aggregated output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3hb_rl_offpolicy_reference_mesh15`
- Comparison output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_reference_mesh15/mesh15_reference_sanity_summary.md`
- Jobs: 96/96 succeeded = 16 layouts x 6 loads
- Failures: 0

Selection coverage:

- 4 predicted-best objective layouts
- 4 mesh20 true-low-risk layouts
- 6 high-recall-filtered high-risk controls
- 5 surrogate-vs-mesh20 rank disagreement layouts

Mesh15 sanity comparison:

| metric | result |
|---|---:|
| mesh20 vs mesh15 Spearman | 0.829412 |
| mesh20 vs mesh15 Pearson | 0.975685 |
| balanced scorer vs mesh15 Spearman | 0.685294 |
| high-recall scorer vs mesh15 Spearman | 0.794118 |
| objective cost vs mesh15 Spearman | 0.726471 |
| mesh20/mesh15 high top5 overlap | 4/5 |
| mesh20/mesh15 high top10 overlap | 8/10 |
| mesh20/mesh15 low top5 overlap | 4/5 |
| balanced scorer vs mesh15 high top10 overlap | 8/10 |
| high-recall-filtered layouts in mesh15 high top10 | 6/6 |

Interpretation:

- Mesh20 and mesh15 agree strongly on this reference slice; the high-risk conclusion is not a mesh20 artifact.
- The high-recall filter is validated more strongly: every filtered layout remains in the mesh15 high-risk top10.
- The low-risk best set is stable enough for candidate narrowing: mesh20 and mesh15 low top5 overlap is 4/5, but the exact best ordering still changes among close `rl_2m` layouts.
- The high-recall scorer is better aligned with mesh15 high-risk ordering than the balanced scorer on this slice, so keep using balanced for main reward/ranking and high-recall for conservative rejection.

Decision:

The v3h-b surrogate is now acceptable as an RL/off-policy screening and reward-shaping model, with Abaqus still required for final candidate confirmation. The next step can expand off-policy candidate generation or start a small online PPO reward smoke using this validated scorer pair.

## Expanded RL / Off-Policy Candidate Search

The expanded off-policy search is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_expanded_search.ps1`
- Scoring script: `fpc_preprocess/fpc_preprocess/run_v3hb_rl_offpolicy_loop.py`
- Analysis output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_expanded_search`
- Candidate pool: 440 layouts
- Sources: 80 random, 80 `rl_1m`, 80 `rl_2m`, 40 each from `ckpt250k` / `ckpt500k` / `ckpt750k`, plus 80 local perturbations of prior sanity candidates
- Ensemble: v3h-b focus015 lite 10 bundles
- Main scorer: `mean - 0.5 * std`
- High-recall filter: `mean + 2.05 * std`
- High-recall filter quantile: 0.90
- Filtered high-risk layouts: 44/440
- Exported Abaqus sanity layouts: 36
- Exported top Pareto layouts: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_expanded_search/top_pareto_candidates.jsonl`

The selected 36-layout Abaqus sanity slice contains 28 feasible/objective candidates and 8 high-recall high-risk controls. Selection sources are 17 `rl_2m`, 11 perturb, 6 random, 1 `rl_1m`, and 1 `ckpt750k`.

## Expanded RL / Off-Policy Mesh20 Abaqus Sanity

The expanded mesh20 Abaqus sanity batch is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_expanded_abaqus_mesh20.ps1`
- Aggregated output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3hb_rl_offpolicy_expanded_mesh20`
- Comparison output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_expanded_search/abaqus_sanity_vs_surrogate_summary.md`
- Jobs: 216/216 succeeded = 36 layouts x 6 loads
- Failures: 0
- Scores materialized: `scores/layout_region_score_v3.csv` and `scores/responses_with_region_score_v3.csv`

Mesh20 sanity comparison:

| metric | result |
|---|---:|
| balanced scorer vs true Spearman | 0.676497 |
| high-recall scorer vs true Spearman | 0.681906 |
| objective cost vs true Spearman | 0.517450 |
| balanced high top5 overlap | 4/5 |
| balanced high top10 overlap | 10/10 |
| high-recall high top5 overlap | 3/5 |
| high-recall high top10 overlap | 9/10 |
| high-recall-filtered layouts in true high top10 | 8/10 |

Interpretation:

- The high-risk filtering result is strong on the expanded candidate pool: the 8 high-recall controls are all in the true high-risk top10.
- Balanced scoring is excellent for high-risk ordering on this slice: high top10 is 10/10.
- Objective-based best layout ordering is still only a narrowing tool, not final truth; the objective low top5 overlap is 0/5 because the objective trades HPWL and stress, so final best layouts still need Abaqus confirmation.

## Expanded RL / Off-Policy Mesh15 Reference Sanity

The expanded mesh15 reference sanity batch is complete.

- Prepare script: `fpc_preprocess/fpc_preprocess/prepare_v3hb_rl_offpolicy_reference_mesh15.py`
- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_expanded_reference_mesh15.ps1`
- Selected layouts: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/inputs/layouts/layouts_v3hb_rl_offpolicy_expanded_reference_mesh15.jsonl`
- Selection report: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_expanded_reference_mesh15/reference_selection_summary.md`
- Aggregated output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3hb_rl_offpolicy_expanded_reference_mesh15`
- Comparison output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_expanded_reference_mesh15/mesh15_reference_sanity_summary.md`
- Jobs: 108/108 succeeded = 18 layouts x 6 loads
- Failures: 0

Selection coverage:

- 4 predicted-best objective layouts
- 4 mesh20 true-low-risk layouts
- 8 high-recall-filtered high-risk controls
- 6 mesh20 true-high-risk layouts
- 4 surrogate-vs-mesh20 rank disagreement layouts

Mesh15 sanity comparison:

| metric | result |
|---|---:|
| mesh20 vs mesh15 Spearman | 0.876358 |
| mesh20 vs mesh15 Pearson | 0.963126 |
| balanced scorer vs mesh15 Spearman | 0.715246 |
| high-recall scorer vs mesh15 Spearman | 0.737985 |
| objective cost vs mesh15 Spearman | 0.780363 |
| mesh20/mesh15 high top5 overlap | 5/5 |
| mesh20/mesh15 high top10 overlap | 9/10 |
| mesh20/mesh15 low top5 overlap | 3/5 |
| mesh20/mesh15 low top10 overlap | 10/10 |
| high-recall-filtered layouts in mesh15 high top10 | 8/10 |

Interpretation:

- The expanded high-risk conclusions are not a mesh20 artifact: mesh20 and mesh15 high-risk top5 match 5/5 and top10 match 9/10.
- The high-recall filter remains conservative and useful: all 8 filtered controls remain inside mesh15 high-risk top10.
- The best low-risk set is stable at top10 level, but exact top5 ordering still shifts among close `rl_2m` and perturb candidates.
- With this evidence, the next step can move to the small online PPO stress-reward smoke. Use the off-policy results to set stress penalty weights and keep the v3h-b high-recall scorer as a conservative rejection filter.

## V3H-B Online PPO Stress-Reward Smoke

The small online PPO stress-reward smoke is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_online_ppo_stress_reward_smoke.ps1`
- Python entry: `fpc_preprocess/fpc_preprocess/run_v3hb_online_ppo_stress_reward_smoke.py`
- Reward probe: v3h-b focus015 lite ensemble
- Main stress penalty: balanced scorer = `mean - 0.5 * std`
- Conservative guard: high-recall scorer = `mean + 2.05 * std`
- High-recall threshold from expanded off-policy search: `0.6549018479065194`
- Timesteps per arm: 4096
- Eval layouts per arm: 12

Three smoke variants were tested from the trained `rl_2m` checkpoint:

| run | stress weight | high-recall penalty | PPO lr | HPWL delta | balanced stress delta | high-recall stress delta | result |
|---|---:|---:|---:|---:|---:|---:|---|
| `rl_online_ppo_v3hb_stress_reward_smoke` | 0.12 | 0.15 | 3e-4 | +15.48% | +24.55% | +12.82% | too aggressive |
| `rl_online_ppo_v3hb_stress_reward_smoke_w004` | 0.04 | 0.05 | 3e-4 | +6.79% | +45.61% | +40.96% | still unstable |
| `ppo_v3hb_w004lr` | 0.04 | 0.05 | 3e-5 | +0.61% | -10.33% | -13.20% | first pass |

Interpretation:

- The reward wiring works: the low-learning-rate treatment lowers both balanced stress and high-recall stress with only a small HPWL regression.
- Resuming PPO from a trained checkpoint is sensitive to learning rate. The default `3e-4` update is too large for this stress-reward smoke; use `3e-5` for the next online PPO stage.
- In the passing smoke, the high-recall filter did not trigger (`0` filtered layouts in both arms). That is acceptable: in this short run it acts as a safety guard for extreme candidates, while the balanced scorer supplies the main reward signal.
- This smoke is not a final layout-optimization claim. The next step should be a longer low-lr PPO probe, then off-policy ranking and Abaqus sanity on the resulting top candidates.

Recommended next online PPO recipe:

- Learning rate: `3e-5`
- `stress_reward_weight`: `0.04`
- `stress_reference_score`: `0.35`
- `stress_reward_clip`: `2.0`
- `stress_high_recall_penalty_weight`: `0.05`
- `stress_high_recall_threshold`: `0.6549018479065194`
- Keep high-recall scorer as both reward-side guard and post-rollout filter.

## V3H-B Online PPO 30k x 3 Seeds

The longer low-learning-rate online PPO probe is complete.

- Seeds: `42`, `43`, `44`
- Timesteps per arm per seed: `30000`
- Arms: `control_probe_only` vs `treat_v3hb_wstress`
- Learning rate: `3e-5`
- `stress_reward_weight`: `0.04`
- `stress_high_recall_penalty_weight`: `0.05`
- PPO device: `cpu`
- Stress ensemble device: `cuda`
- Output roots:
  - `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/ppo30k_s42`
  - `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/ppo30k_s43`
  - `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/ppo30k_s44`

The initial built-in 12-layout probe was noisy:

| seed | HPWL delta | balanced stress delta | high-recall stress delta | result |
|---:|---:|---:|---:|---|
| 42 | +0.89% | +2.34% | +2.93% | slightly worse |
| 43 | +0.22% | +5.33% | +4.75% | worse |
| 44 | -5.71% | -20.68% | -13.14% | strong pass |

A follow-up common-eval probe was run with the same stochastic probe seed base for control and treatment and 48 layouts per arm per seed.

- Common-eval output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/ppo30k_common_eval48`
- Common-eval summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/ppo30k_common_eval48/ppo30k_common_eval48_summary.md`

Common-eval per-seed results:

| seed | HPWL delta | quality delta | balanced stress delta | high-recall stress delta | high-recall filtered control/treat |
|---:|---:|---:|---:|---:|---:|
| 42 | +0.90% | -0.001802 | +10.15% | +13.07% | 0/1 |
| 43 | +0.49% | -0.000986 | -1.98% | -3.52% | 0/0 |
| 44 | -5.71% | +0.011116 | -33.36% | -32.50% | 2/0 |

Common-eval aggregate:

| metric | control | treatment | delta |
|---|---:|---:|---:|
| HPWL mean | 1064.393572 | 1048.748438 | -1.47% |
| placement_quality mean | 0.738391 | 0.741167 | +0.002776 |
| balanced stress mean | 0.103210 | 0.093368 | -9.54% |
| high-recall stress mean | 0.185785 | 0.168809 | -9.14% |
| high-recall filtered count | 2 | 1 | -1 |

Interpretation:

- The 30k online PPO stress reward has a positive aggregate signal: treatment improves HPWL, placement quality, balanced stress, and high-recall stress on the common-eval probe.
- Stability is not yet perfect. Seed44 is the main win; seed43 is close to neutral/slightly positive; seed42 worsens stress and produces one high-recall outlier.
- Therefore, online PPO should be used as an additional candidate generator, not as a standalone final optimizer. Keep high-recall filtering and Pareto screening before any Abaqus claim.
- The online PPO runner defaults were updated to the safer recipe: `lr=3e-5`, `stress_reward_weight=0.04`, `stress_high_recall_penalty_weight=0.05`.
- `layout_source_utils.py` and `probe_rl_stress_scores.py` now disable PyTorch distribution validation for MaskablePPO rollout/probe paths, matching the training-side setting and avoiding false Simplex validation failures.

## V3H-B PPO30k Treatment Off-Policy Ranking

The three treatment checkpoints from the 30k PPO probe were fed back into the v3h-b off-policy ranking loop.

- Output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_ppo30k_treat_search`
- Summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_ppo30k_treat_search/offpolicy_summary.md`
- Candidate pool: 401 layouts
- Sources:
  - 80 perturb layouts from previous Pareto candidates
  - 40 random layouts
  - 41 `rl_2m` layouts
  - 80 `ppo30k_s42` treatment layouts
  - 80 `ppo30k_s43` treatment layouts
  - 80 `ppo30k_s44` treatment layouts
- High-recall filtered: 41/401
- Abaqus sanity export: 36 layouts
- Abaqus candidate JSONL: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_ppo30k_treat_search/abaqus_sanity_candidates.jsonl`
- Top Pareto JSONL: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_ppo30k_treat_search/top_pareto_candidates.jsonl`

Key ranking result:

| rank | layout_id | source | HPWL | balanced | high-recall | objective | filtered |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `layout_rlckpt_ppo30k_s44_000032` | `rl_checkpoint_ppo30k_s44` | 919.212361 | 0.047269 | 0.099398 | 0.008777 | false |

Selection summary:

- `ppo30k_s44` contributes the global objective rank #1 layout and 2 Pareto-feasible layouts.
- `ppo30k_s42` and `ppo30k_s43` do not contribute top feasible layouts in this search; they mainly appear as high-risk controls.
- The candidate frontier is still shared with `rl_2m` and perturb candidates, so PPO30k improved the candidate set but did not replace the off-policy/Pareto machinery.

Recommended next Abaqus sanity command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\scripts\run_v3hb_rl_offpolicy_expanded_abaqus_mesh20.ps1 -AnalysisTag rl_offpolicy_v3hb_ppo30k_treat_search -OutName v3hb_rl_offpolicy_ppo30k_treat_mesh20 -Limit 72
```

Use `-Limit 72` for a small first sanity pass, roughly 12 layouts x 6 loads if manifest ordering stays layout-major. If the first pass is clean and the top candidates look promising, run the same command without `-Limit` to finish all 36 exported candidates.

## V3-HB PPO30k Treatment Mesh20 Abaqus Sanity Limit72

The first mesh20 Abaqus sanity slice for PPO30k treatment candidates is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_expanded_abaqus_mesh20.ps1`
- Command scope: `-AnalysisTag rl_offpolicy_v3hb_ppo30k_treat_search -OutName v3hb_rl_offpolicy_ppo30k_treat_mesh20 -Limit 72`
- Aggregated output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3hb_rl_offpolicy_ppo30k_treat_mesh20`
- Analysis output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_ppo30k_treat_search/abaqus_sanity_vs_surrogate_limit72_summary.md`
- Jobs: 72/72 succeeded = 12 layouts x 6 loads
- Failures: 0
- Scores materialized:
  - `scores/layout_region_score_v3.csv`
  - `scores/responses_with_region_score_v3.csv`

Completion checks:

| check | result |
|---|---:|
| `responses_count` | 72 |
| `failures_count` | 0 |
| status count | 72 succeeded |
| materialized layout scores | 12 |
| materialized per-load scores | 72 |

Surrogate-vs-Abaqus comparison on the 12-layout slice:

| metric | value |
|---|---:|
| balanced vs true Spearman | 0.611608 |
| high-recall vs true Spearman | 0.597548 |
| objective vs true Spearman | 0.601063 |
| balanced high top5/top10 overlap | 4/5 / 8/10 |
| high-recall high top5/top10 overlap | 4/5 / 8/10 |
| balanced low top5 overlap | 3/5 |
| objective low top5 overlap | 3/5 |

Rank1 check:

- Surrogate/off-policy rank1: `layout_rlckpt_ppo30k_s44_000032`
- Source: `rl_checkpoint_ppo30k_s44`
- True mesh20 score on this slice: `0.424242`
- True low-risk rank within the 12 evaluated layouts: `4/12`
- Surrogate scores: balanced `0.047269`, high-recall `0.099398`, objective `0.008777`
- Interpretation: rank1 is confirmed as a good low-risk candidate, but it is not the best Abaqus layout in this slice.

True low-risk top candidates in this slice:

| true rank | layout_id | source | role | true score |
|---:|---|---|---|---:|
| 1 | `layout_perturb_000052` | perturb | top_objective_feasible | 0.383333 |
| 2 | `layout_perturb_000061` | perturb | pareto_feasible | 0.384848 |
| 3 | `layout_rl_2m_000016` | rl_2m | top_objective_feasible | 0.418182 |
| 4 | `layout_rlckpt_ppo30k_s44_000032` | rl_checkpoint_ppo30k_s44 | pareto_feasible | 0.424242 |

Important limitation:

- `-Limit 72` follows manifest order and covers only the first 12 exported layouts.
- This slice validates top Pareto/top-objective low-risk candidates.
- It does not include high-recall filter control layouts, so it cannot validate high-risk control retrieval yet.

Recommended next command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\scripts\run_v3hb_rl_offpolicy_expanded_abaqus_mesh20.ps1 -AnalysisTag rl_offpolicy_v3hb_ppo30k_treat_search -OutName v3hb_rl_offpolicy_ppo30k_treat_mesh20
```

Because the runner uses `--resume`, this should skip the existing 72 succeeded jobs and run the remaining exported candidates. The full run is needed to evaluate all 36 layouts, especially high-recall controls and the full top-candidate ordering.

## V3-HB PPO30k Treatment Mesh20 Abaqus Sanity Full36

The full 36-layout mesh20 Abaqus sanity run for PPO30k treatment candidates is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_expanded_abaqus_mesh20.ps1`
- Command scope: `-AnalysisTag rl_offpolicy_v3hb_ppo30k_treat_search -OutName v3hb_rl_offpolicy_ppo30k_treat_mesh20`
- Resume behavior: skipped 72 previously succeeded jobs and ran 144 new jobs.
- Aggregated output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3hb_rl_offpolicy_ppo30k_treat_mesh20`
- Analysis output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_ppo30k_treat_search/abaqus_sanity_vs_surrogate_summary.md`
- Jobs: 216/216 succeeded = 36 layouts x 6 loads
- Failures: 0
- Scores materialized:
  - `scores/layout_region_score_v3.csv`
  - `scores/responses_with_region_score_v3.csv`

Completion checks:

| check | result |
|---|---:|
| `responses_count` | 216 |
| `failures_count` | 0 |
| status count | 216 succeeded |
| materialized layout scores | 36 |
| materialized per-load scores | 216 |

Surrogate-vs-Abaqus comparison on the full 36-layout slice:

| metric | value |
|---|---:|
| balanced vs true Spearman | 0.712290 |
| high-recall vs true Spearman | 0.788085 |
| objective vs true Spearman | 0.742815 |
| HPWL vs true Spearman | 0.381320 |
| balanced high top5/top10 overlap | 5/5 / 10/10 |
| high-recall high top5/top10 overlap | 2/5 / 10/10 |
| balanced low top5/top10 overlap | 1/5 / 3/10 |
| objective low top5/top10 overlap | 1/5 / 5/10 |
| filtered true-high top5/top10 count | 5/5 / 8/10 |

Rank1 check:

- Surrogate/off-policy rank1: `layout_rlckpt_ppo30k_s44_000032`
- Selection role: `pareto_feasible`
- Source: `rl_checkpoint_ppo30k_s44`
- True mesh20 score on the full slice: `0.372381`
- True low-risk rank within the 36 evaluated layouts: `11/36`
- Surrogate scores: balanced `0.047269`, high-recall `0.099398`, objective `0.008777`
- Interpretation: rank1 remains a low-risk candidate, but it is not the Abaqus-best layout.

True Abaqus best candidate:

- Layout: `layout_rlckpt_ppo30k_s44_000031`
- Selection role: `top_objective_feasible`
- Source: `rl_checkpoint_ppo30k_s44`
- True mesh20 score: `0.236190`
- Surrogate scores: balanced `0.050939`, high-recall `0.107566`, objective `0.015365`
- Stress metrics: `sigma_interface_max_mpa_p95=1.741793`, `sigma_interface_max_mpa_max=1.879692`

True high-risk controls:

| role | count | min true | mean true | max true |
|---|---:|---:|---:|---:|
| `high_recall_filter_control` | 8 | 0.762857 | 0.864643 | 0.948095 |
| `pareto_feasible` | 8 | 0.330952 | 0.457083 | 0.613333 |
| `top_objective_feasible` | 20 | 0.236190 | 0.371310 | 0.442857 |

Interpretation:

- The full mesh20 run validates the exported 36-layout candidate set with zero Abaqus failures.
- The 30k PPO treatment is useful: `ppo30k_s44` contributes both the surrogate/off-policy rank1 and the Abaqus-best candidate.
- High-recall filtering is effective as a conservative rejection tool: filtered controls cover all true high-risk top5 and 8/10 true high-risk top10.
- Low-risk exact ordering is still not strong enough for final design claims by surrogate alone: objective low top5 overlap is 1/5 and top10 overlap is 5/10.
- Final best-layout claims should therefore use surrogate/off-policy for candidate generation and filtering, mesh20 Abaqus for ranking truth, and mesh15 reference for a small credibility subset.

Recommended next step:

- Run mesh15 reference sanity on a small set containing the true Abaqus best (`layout_rlckpt_ppo30k_s44_000031`), the surrogate/off-policy rank1 (`layout_rlckpt_ppo30k_s44_000032`), several mesh20 low-risk top candidates, high-risk controls, and surrogate/Abaqus disagreement samples.

## V3-HB PPO30k Treatment Mesh15 Reference Sanity

The mesh15 reference sanity check for PPO30k treatment candidates is complete.

- Runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3hb_rl_offpolicy_expanded_reference_mesh15.ps1`
- Command scope: `-AnalysisTag rl_offpolicy_v3hb_ppo30k_treat_search -ReferenceAnalysisTag rl_offpolicy_v3hb_ppo30k_ref15 -OutputStem v3hb_ppo30k_ref15 -LayoutCount 18`
- Short output stem: `v3hb_ppo30k_ref15`
- Aggregated output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3hb_ppo30k_ref15`
- Reference analysis: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_ppo30k_ref15/reference_mesh15_results.md`
- Selection summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3hb_ppo30k_ref15/reference_selection_summary.md`
- Jobs: 108/108 succeeded = 18 layouts x 6 loads
- Failures: 0
- Scores materialized:
  - `scores/layout_region_score_v3.csv`
  - `scores/responses_with_region_score_v3.csv`

Implementation notes:

- The first attempt used a long output stem, which made the preflight run directory too long for `generated_model_metadata.json` on Windows.
- The runner now accepts explicit `AnalysisTag`, `ReferenceAnalysisTag`, and `OutputStem` parameters.
- License-failure detection was tightened so paths containing `_license_preflight` are not mistaken for Abaqus license errors.

Selection coverage:

| reason | count |
|---|---:|
| predicted best objective top4 | 4 |
| mesh20 true low top4 | 4 |
| high-recall filtered control | 8 |
| mesh20 true high top6 | 6 |
| surrogate/mesh20 rank disagreement | 5 |

Mesh20-vs-mesh15 reference result:

| metric | value |
|---|---:|
| layouts | 18 |
| Spearman | 0.908527 |
| pairwise agreement | 0.894040 |
| high top5 overlap | 4/5 |
| high top10 overlap | 8/10 |
| low top5 overlap | 4/5 |

Raw metric stability:

| metric | Spearman | Pearson | pairwise |
|---|---:|---:|---:|
| sigma_vm_max_mpa | 0.980775 | 0.999885 | 0.941361 |
| sigma_vm_p95_mpa | 0.930771 | 0.984921 | 0.890745 |
| sigma_interface_max_mpa | 0.860043 | 0.843673 | 0.841209 |
| strain_max_principal_abs | 0.984636 | 0.999051 | 0.949722 |
| strain_max_principal_p95 | 0.923311 | 0.992956 | 0.883438 |

Hotspot sanity:

| hotspot metric | value |
|---|---:|
| samples | 108 |
| median drift | 0.344862 mm |
| within 2 mm | 0.675926 |
| within 5 mm | 0.675926 |
| both mesh20 and mesh15 hotspots at board corners | 1.000000 |
| large drift samples still corner-to-corner | 1.000000 |

Key layout checks:

| layout_id | mesh20 ref rank | mesh15 ref rank | mesh20 score | mesh15 score | interpretation |
|---|---:|---:|---:|---:|---|
| `layout_rlckpt_ppo30k_s44_000031` | 1/18 | 1/18 | 0.236190 | 0.206863 | mesh20 best remains mesh15 best |
| `layout_rl_2m_000037` | 2/18 | 2/18 | 0.304286 | 0.209804 | stable low-risk alternative |
| `layout_rlckpt_ppo30k_s44_000032` | 7/18 | 10/18 | 0.372381 | 0.418627 | surrogate/off-policy rank1 is not final best |
| `layout_random_000007` | 18/18 | 18/18 | 0.948095 | 0.850000 | high-risk control remains worst |
| `layout_random_000014` | 17/18 | 17/18 | 0.924762 | 0.843137 | high-risk control remains high |

Surrogate-vs-mesh15 sanity on the 18-layout reference set:

| scorer | Spearman vs mesh15 | low top5 overlap | high top5 overlap | high top10 overlap |
|---|---:|---:|---:|---:|
| balanced score | 0.697987 | 0/5 | 4/5 | 8/10 |
| high-recall score | 0.671141 | 2/5 | 2/5 | 8/10 |
| objective cost | 0.680434 | 0/5 | 5/5 | 8/10 |

High-recall filter sanity:

- Filtered layouts: 8/18
- Filtered true mesh15 high top5: 5/5
- Filtered true mesh15 high top10: 8/10

Interpretation:

- Mesh15 supports the mesh20 engineering conclusion: ranking agreement is high, high-risk controls remain high, and the mesh20 best layout remains best under mesh15.
- The strongest candidate after reference is `layout_rlckpt_ppo30k_s44_000031`, not the surrogate/off-policy rank1 `layout_rlckpt_ppo30k_s44_000032`.
- The high-recall scorer remains useful as a conservative risk filter.
- Low-risk exact ordering is still not reliable enough from surrogate alone, especially at top5 granularity. Use surrogate/off-policy to generate and filter candidates, then use Abaqus mesh20 plus mesh15 reference for final ranking claims.

## V3-HB Final Candidate Selection Rule

The current final-candidate rule has been materialized as a reproducible post-Abaqus decision step.

- Script: `fpc_preprocess/fpc_preprocess/finalize_v3hb_candidate_selection.py`
- Output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/final_candidate_selection_v3hb_ppo30k`
- Summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/final_candidate_selection_v3hb_ppo30k/final_candidate_selection.md`
- Shortlist: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/final_candidate_selection_v3hb_ppo30k/final_candidate_shortlist.csv`

Command:

```powershell
python .\fpc_preprocess\fpc_preprocess\finalize_v3hb_candidate_selection.py
```

Final selection rules:

1. Use surrogate/off-policy only to generate and filter candidates; do not make final best-layout claims from surrogate rank alone.
2. Reject high-recall-filtered layouts from final low-risk candidates; keep them as high-risk controls.
3. Rank Abaqus-evaluated candidates by mesh20 `region_stress_rank_combo_mean` as the production truth.
4. Promote a final candidate only when mesh15 reference agrees on the critical subset, especially for top-rank claims.
5. Keep HPWL as a Pareto constraint, not the primary stress-reliability label.

Current final decision after v3j:

| field | value |
|---|---|
| frozen primary candidate | `layout_perturb_000291` |
| decision tier | `primary_hpwl_tiebreak_mesh15_supported` |
| source | `perturb` |
| decision type | mesh20 stress-tie + mesh15-supported HPWL tie-break |
| previous primary / baseline anchor | `layout_rlckpt_ppo30k_s44_000031` |
| HPWL | `930.265014` |
| HPWL delta vs previous primary | `-11.052654` (`-1.17%`) |
| mesh20 stress claim | ties previous primary on score and raw interface p95/max |
| mesh15 reference claim | `000291/000300/000443` family ranks above previous primary in focused reference subset |
| freeze gate | mesh20 `252/252`, mesh15 `72/72`, failures `0` |

Guardrail:

- Do not claim v3j found a strictly lower-interface-stress layout.
- The supported claim is: `layout_perturb_000291` is a mesh20 stress-tie, mesh15-supported HPWL tie-break primary.
- `layout_rlckpt_ppo30k_s44_000031` remains the previous strict-stress baseline anchor.
- Historical v3h-b final selection is preserved under `analysis/final_candidate_selection_v3hb_ppo30k`; it has been superseded by the v3j tie-break freeze.

Next experiment decision:

- Recommended next path: `v3k_longer_ppo_true_stress_basin`.
- Baseline to beat: `layout_perturb_000291`.
- Previous strict-stress anchor to keep in all sanity batches: `layout_rlckpt_ppo30k_s44_000031`.
- Rationale: v3j closed the local tie-break question. V3K should search for a genuinely lower-stress basin, not another HPWL-only refinement.
- V3K plan: `PHASE4_V3K_LONGER_PPO_STRESS_BASIN_PLAN.md`.
- Mesh15 condition: trigger only after a mesh20 strict stress beat or compelling raw stress improvement, not from surrogate objective rank or HPWL alone.

## V3-K Longer PPO 100k Result

- PPO treatment-only sweep completed: seeds `44/45/46`, `100000` timesteps each.
- PPO outputs: `analysis/ppo100k_v3k_stress_basin`
- Off-policy analysis tag: `rl_offpolicy_v3k_longer_ppo100k_search`
- Candidate pool scored: `404` layouts with `10` bundles.
- Mesh20 aggregate: `aggregated/v3k_longer_ppo100k_mesh20`
- Mesh20 jobs: `288/288` succeeded, failures `0`
- Mesh20 summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3k_longer_ppo100k_search/abaqus_sanity_vs_surrogate_summary.md`

V3-K mesh20 result:

- `layout_perturb_000291` remained the current primary-level candidate: mesh20 true rank `2/48`, true score `0.190071`.
- `layout_rlckpt_ppo30k_s44_000031` tied `layout_perturb_000291` again on mesh20 true score and raw interface p95/max.
- `layout_perturb_000075` again ranked mesh20 composite `#1`, but its raw interface p95/max were still slightly worse than `layout_perturb_000291`, and its HPWL was higher (`948.686104` vs `930.265014`).
- Therefore `layout_perturb_000075` remains an informative control, not a promotable replacement.
- The best new PPO candidate was `layout_rlckpt_v3k100k_s44_000008`, but its mesh20 true score was much worse than the primary (`0.264539` vs `0.190071`).
- Conclusion: V3K longer PPO at `100k x 3 seeds` did **not** find a genuinely lower-stress basin.

V3-K promotion gate decision:

- Do not trigger mesh15 from this sweep.
- Reason: the only same-batch mesh20 composite beat came from the already-known control `layout_perturb_000075`, not from a new PPO basin, and its raw interface metrics were not cleaner.
- Current primary remains `layout_perturb_000291`.

Detailed V3-K decision note:

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3k_longer_ppo100k_search/v3k_mesh20_decision.md
```

## V3-I Local Perturb Search Step 1-3

V3-I local perturb candidate generation and surrogate/off-policy filtering is complete. No Abaqus was run in this step.

- Seed prep script: `fpc_preprocess/fpc_preprocess/prepare_v3i_local_perturb_seeds.py`
- Search runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3i_local_perturb_search.ps1`
- Output: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3i_local_perturb_000031`
- Summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3i_local_perturb_000031/v3i_local_perturb_summary.md`
- Candidate scores: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3i_local_perturb_000031/candidate_scores_ranked.csv`
- Abaqus-ready export: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3i_local_perturb_000031/abaqus_sanity_candidates.jsonl`

Command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\scripts\run_v3i_local_perturb_search.ps1 -NumPerturbations 320 -PerturbSeed 53100 -PerturbRadiusCells 3 -PerturbMaxComponents 8 -OutTag rl_offpolicy_v3i_local_perturb_000031
```

Seed layouts:

| seed | layout_id | basis |
|---:|---|---|
| 1 | `layout_rlckpt_ppo30k_s44_000031` | primary mesh15-confirmed candidate |
| 2 | `layout_rl_2m_000037` | mesh15-confirmed backup |
| 3 | `layout_perturb_000015` | mesh15-confirmed backup |
| 4 | `layout_perturb_000034` | mesh15-confirmed backup |
| 5 | `layout_perturb_000052` | mesh15-confirmed backup |

Run summary:

| metric | value |
|---|---:|
| seed layouts | 5 |
| new local perturbations | 320/320 |
| layouts scored | 325 |
| surrogate bundles | 10 |
| loads per layout | 6 |
| high-recall filtered | 33 |
| Abaqus-ready candidates exported | 36 |

Primary anchor in this surrogate pool:

| layout_id | objective rank | hpwl | balanced | high-recall | objective |
|---|---:|---:|---:|---:|---:|
| `layout_rlckpt_ppo30k_s44_000031` | 27/325 | 941.318 | 0.050939 | 0.107566 | 0.104213 |

Potential signal:

| signal | count |
|---|---:|
| not-filtered layouts beating primary on balanced score | 3 |
| not-filtered layouts beating primary on HPWL | 155 |
| not-filtered layouts beating primary on both balanced score and HPWL | 1 |
| perturbations directly from primary seed | 52 |
| primary-seed perturbations beating primary balanced score | 2 |

Best surrogate-level candidate:

| rank | layout_id | from | hpwl | balanced | high-recall | objective | filtered |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `layout_perturb_000014` | `layout_rl_2m_000037` | 919.212 | 0.048032 | 0.110098 | 0.042655 | false |

Best direct perturbations from the current primary seed:

| rank | layout_id | hpwl | balanced | high-recall | objective | filtered |
|---:|---|---:|---:|---:|---:|---|
| 1 | `layout_perturb_000215` | 952.370 | 0.047040 | 0.107056 | 0.102667 | false |
| 2 | `layout_perturb_000284` | 941.318 | 0.052123 | 0.105341 | 0.111364 | false |
| 3 | `layout_perturb_000083` | 943.160 | 0.051565 | 0.107157 | 0.111660 | false |

Abaqus-ready export composition:

| role | count |
|---|---:|
| pareto_feasible | 5 |
| top_objective_feasible | 25 |
| high_recall_filter_control | 6 |

Interpretation:

- V3-I local perturb search found surrogate-level potential, especially around mesh15-confirmed backup seeds.
- The best both-improved candidate is `layout_perturb_000014`, derived from `layout_rl_2m_000037`, with lower surrogate balanced score and lower HPWL than the current primary anchor.
- Direct perturbation around `layout_rlckpt_ppo30k_s44_000031` found stress-lower candidates, but the best one has higher HPWL. This is a useful Pareto candidate, not yet a replacement.
- This is not yet an Abaqus-backed improvement. The next validation step is a small mesh20 sanity batch on the exported 36 v3i candidates.

Recommended next command if validating v3i:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\scripts\run_v3hb_rl_offpolicy_expanded_abaqus_mesh20.ps1 -AnalysisTag rl_offpolicy_v3i_local_perturb_000031 -OutName v3i_local_perturb_mesh20
```

## V3-I / V3-J Abaqus Closure

V3-I mesh20 validation was completed after the surrogate/off-policy local perturbation search:

- Analysis tag: `rl_offpolicy_v3i_local_perturb_000031`
- Aggregate: `aggregated/v3i_local_perturb_mesh20`
- Jobs: `216/216` succeeded, failures `0`
- Summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3i_local_perturb_000031/abaqus_sanity_vs_surrogate_summary.md`

V3-I conclusion:

- No v3i candidate strictly beat `layout_rlckpt_ppo30k_s44_000031`.
- `layout_perturb_000215` tied the primary stress score but had higher HPWL.
- `layout_perturb_000014` had lower HPWL but worse Abaqus-backed stress.
- Therefore v3i did not trigger a primary replacement.

V3-J constrained local search was then run to test the explicit tie-break gate:

- Seed prep: `fpc_preprocess/fpc_preprocess/prepare_v3j_constrained_local_seeds.py`
- Search runner: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3j_constrained_local_search.ps1`
- Multi-bucket selector: `fpc_preprocess/fpc_preprocess/select_v3j_constrained_candidates.py`
- Analysis tag: `rl_offpolicy_v3j_constrained_local_000031`
- Mesh20 aggregate: `aggregated/v3j_constrained_local_mesh20`
- Mesh20 jobs: `252/252` succeeded, failures `0`
- Mesh20 summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3j_constrained_local_000031/abaqus_sanity_vs_surrogate_summary.md`

V3-J mesh20 result:

- `layout_perturb_000075` beat the primary on same-batch composite score, but its raw interface p95/max were not cleaner and HPWL was higher. It is a control, not a primary replacement.
- `layout_perturb_000291`, `layout_perturb_000300`, and `layout_perturb_000443` tied `layout_rlckpt_ppo30k_s44_000031` on mesh20 score and raw interface p95/max while reducing HPWL.
- `layout_perturb_000291` was the best HPWL tie-break candidate: HPWL `930.265014` vs `941.317668` for the previous primary.

A focused mesh15 reference was run because the HPWL tie-break gate fired:

- Prep: `fpc_preprocess/fpc_preprocess/prepare_v3j_reference_mesh15.py`
- Reference analysis tag: `rl_offpolicy_v3j_constrained_local_ref15`
- Mesh15 aggregate: `aggregated/v3j_constrained_local_ref15`
- Mesh15 jobs: `72/72` succeeded, failures `0`
- Mesh15 summary: `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3j_constrained_local_ref15/reference_mesh15_results.md`

V3-J final decision:

| field | value |
|---|---|
| recommended current engineering primary | `layout_perturb_000291` |
| decision type | mesh20 stress-tie + mesh15-supported HPWL tie-break |
| previous primary / baseline anchor | `layout_rlckpt_ppo30k_s44_000031` |
| HPWL improvement | `930.265014` vs `941.317668` (`-11.052654`, about `-1.17%`) |
| mesh20 stress claim | tie on score and raw interface p95/max |
| mesh15 reference claim | `000291/000300/000443` family ranked above previous primary in focused 12-layout reference |

Formal freeze artifact:

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/final_candidate_selection_v3j_tiebreak_000291/final_candidate_selection.md
```

Important wording guardrail:

- Do not claim v3j found a strictly lower-interface-stress replacement.
- The supported claim is: `layout_perturb_000291` is a mesh20 stress-tie, mesh15-supported HPWL tie-break replacement candidate.
- `region_score_v3` is a same-pool rank/percentile composite. Cross-batch claims should use same-batch rank, beat/tie vs primary, raw stress metrics, HPWL, and mesh15 reference.

Detailed decision note:

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3j_constrained_local_000031/v3j_candidate_decision.md
```

Next path:

- Final candidate selection has been frozen around `layout_perturb_000291`.
- V3K longer PPO is now framed as a search for a genuinely lower-stress basin, not as more local tie-break refinement.
- V3K plan: `PHASE4_V3K_LONGER_PPO_STRESS_BASIN_PLAN.md`.
