# FlexChip Current Routability RL Flow

This note records the active v6 train-reference flow after the route-score
leakage, physical hetero graph, and evaluation fixes.

## Key Paths

- Source code root: `fpc_preprocess/fpc_preprocess`
- Layout inputs: `stress_pipeline_v3_reliability/inputs/layouts`
- Active dataset: `stress_pipeline_v3_reliability/routability_dataset_v6_legal_tail_hetero_trainref`
- Active GNN prior: `stress_pipeline_v3_reliability/models/placement_quality_multitask_v6_legal_tail_hetero_trainref/best_encoder.pt`
- Latest A/B PPO run: `stress_pipeline_v3_reliability/ppo_runs/v6_trainref_encoder_ab_100k_kmp`
- Accelerated Python: `.venv_pyg_accel/Scripts/python.exe`

## Entry Scripts

- `build_routability_dataset.py`: builds legal layout dataset, route-score reference, grouped splits, and optional hetero graphs.
- `train_placement_quality_multitask_gnn.py`: trains the AlphaChip-style multi-task placement-quality prior.
- `train_transition_aware_encoder.py`: builds layout-process transition samples and exports a physical-hetero encoder prior.
- `train_fpc_rl.py train`: runs MaskablePPO placement training.
- `train_fpc_rl.py eval`: runs deterministic and stochastic checkpoint evaluation.
- `visualize_placement.py`: renders saved layout records when available.

## Dataset Build

Route-score percentiles must be computed from a training-only reference, not
from the full dataset before splitting. The active dataset writes
`route_score_reference.csv` from the primary grouped train split.

```powershell
.\.venv_pyg_accel\Scripts\python.exe fpc_preprocess\fpc_preprocess\build_routability_dataset.py `
  --layout-glob layouts_legal_footprint_v1.jsonl `
  --layout-glob layouts_bad_tail_contrast_v1.jsonl `
  --extra-split-seed 43 `
  --extra-split-seed 44 `
  --emit-hetero-graph `
  --hetero-region-grid 12 `
  --out-dir fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\routability_dataset_v6_legal_tail_hetero_trainref
```

Legality now checks missing, extra, duplicate, overlap, out-of-board, and
invalid-mask counts.

## GNN Prior Training

```powershell
.\.venv_pyg_accel\Scripts\python.exe fpc_preprocess\fpc_preprocess\train_placement_quality_multitask_gnn.py `
  --dataset-dir fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\routability_dataset_v6_legal_tail_hetero_trainref `
  --graph-mode hetero `
  --hetero-layers 2 `
  --epochs 120 `
  --batch-size 32 `
  --hidden-dim 64 `
  --derived-targets constraint_violation,quality_cost `
  --rank-loss-weight 0.05 `
  --rank-targets layout_hpwl_mm,route_score,bad_tail_score,overflow_p99,overflow_max,constraint_violation,quality_cost `
  --contrast-pair-loss-weight 0.75 `
  --contrast-pair-target bad_tail_score `
  --contrast-pair-min-gap 0.01 `
  --keep-contrast-pairs-in-batch `
  --focus-target bad_tail_score `
  --focus-quantile 0.85 `
  --focus-weight 2.0 `
  --device cuda `
  --out-dir fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\models\placement_quality_multitask_v6_legal_tail_hetero_trainref
```

Current test metrics: route-score Spearman 0.9119, bad-tail Spearman 0.9287,
bad-tail high-risk top10 0.70, HPWL Spearman 0.9371.

## PPO Training

Use the train-reference sample index as the route reference. The loader will
prefer the sibling `route_score_reference.csv`.

Common settings:

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'
$env:PYTHONIOENCODING='utf-8'
$PY='.\.venv_pyg_accel\Scripts\python.exe'
$REF='fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\routability_dataset_v6_legal_tail_hetero_trainref\sample_index.csv'
$ENC='fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\models\placement_quality_multitask_v6_legal_tail_hetero_trainref\best_encoder.pt'
```

A baseline:

```powershell
& $PY fpc_preprocess\fpc_preprocess\train_fpc_rl.py train `
  --total-timesteps 100000 --n-steps 2048 --batch-size 256 --n-envs 4 `
  --grid-size 200 --device cuda --seed 42 --hpwl-mode pin `
  --enable-route-probe --route-reference-csv $REF `
  --route-reward-weight 1.0 --route-reward-mode constraint_gated `
  --route-constraint-threshold 0.45 --route-tail-threshold 0.37 `
  --route-tail-weight 3.0 --route-overflow-p99-threshold 18 `
  --route-overflow-max-threshold 110 --route-overflow-weight 1.0 `
  --disable-tensorboard --disable-gat
```

B frozen hetero prior: use the same command but replace `--disable-gat` with:

```powershell
--gat-variant physical_hetero --gat-hidden-dim 64 --gat-hetero-layers 2 --gat-weights-path $ENC --freeze-gat
```

## Evaluation

Evaluation reports one deterministic rollout plus stochastic rollouts and writes
`layout_hash` so repeated deterministic layouts are visible.

```powershell
& $PY fpc_preprocess\fpc_preprocess\train_fpc_rl.py eval `
  --model-path path\to\fpc_v2_final.zip `
  --grid-size 200 `
  --n-eval 20 `
  --eval-mode both `
  --eval-seed-base 20000 `
  --device cuda `
  --enable-route-probe `
  --route-reference-csv $REF `
  --route-reward-weight 0.0 `
  --hpwl-mode pin `
  --eval-out path\to\eval_det_stoch.csv
```

## Latest A/B 100k Result

Run root: `stress_pipeline_v3_reliability/ppo_runs/v6_trainref_encoder_ab_100k_kmp`

Stochastic evaluation, 20 episodes:

| arm | mean HPWL | best HPWL | mean route_score | mean bad_tail | max bad_tail | feasible rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A no-GNN | 2812.0 | 2445.2 | 0.5912 | 0.3382 | 0.3783 | 0.55 |
| B frozen hetero | 2939.8 | 2510.1 | 0.5987 | 0.3331 | 0.3636 | 0.60 |

B slightly improves stochastic bad-tail and feasible rate, but worsens HPWL and
route_score. Do not treat B as a clear win yet; C finetuning should wait for a
stronger B or a revised transfer/reward setup.

## Transition-Aware Model V1

This is a lightweight model-based transition pretraining path. It samples legal
PPO environment transitions `(state, action, next_state)` and trains:

- a physical-hetero state encoder `z_t = encoder(state_t)`;
- an action-conditioned latent dynamics head `z_hat_{t+1} = f(z_t, action)`;
- a shared region decoder that reconstructs current demand and decodes predicted
  next demand;
- a supervised target head for immediate transition labels:

- `delta_hpwl`: immediate pin-aware HPWL change after the action.
- `delta_route_score`: immediate partial-route proxy change from density,
  capacity, demand, and overflow maps.
- `delta_bad_tail`: immediate partial bad-tail proxy change from high-overflow
  and local capacity risk.
- `next_region_demand`: the next state's region-level demand map.

The route and bad-tail labels are partial-state proxies aligned with the
features seen by the PPO hetero encoder. They are not terminal direct
`score_layout_routability(...)` labels, because the direct scorer intentionally
penalizes incomplete layouts for missing components.

Build a small transition dataset:

```powershell
.\.venv_pyg_accel\Scripts\python.exe fpc_preprocess\fpc_preprocess\train_transition_aware_encoder.py build `
  --dataset-dir fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\transition_dataset_v1 `
  --num-transitions 20000 `
  --grid-size 200 `
  --obs-grid-size 40 `
  --region-grid 12 `
  --hpwl-mode pin `
  --max-episodes 400
```

Train and export both the encoder and the one-step latent transition model:

```powershell
.\.venv_pyg_accel\Scripts\python.exe fpc_preprocess\fpc_preprocess\train_transition_aware_encoder.py train `
  --dataset-dir fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\transition_dataset_v1 `
  --init-encoder fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\models\placement_quality_multitask_v6_legal_tail_hetero_trainref\best_encoder.pt `
  --epochs 40 `
  --batch-size 64 `
  --device cuda `
  --out-dir fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\models\transition_aware_v1
```

Use the exported encoder in PPO with the existing physical-hetero path:

```powershell
--gat-variant physical_hetero --gat-weights-path fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\models\transition_aware_v1\best_encoder.pt --freeze-gat
```

`best_transition_model.pt` stores the encoder, latent dynamics, decoder, target
normalization, and metadata. It is suitable for later model-based rollout
scoring or candidate-action filtering, but the current PPO comparison still uses
only `best_encoder.pt`.

## Implementation Notes

- `PhysicalHeteroGNNEncoder.encode_dict(...)` bypasses per-step `HeteroData`
  construction in PPO.
- `train_fpc_rl.py` caches static hetero edges, batch vectors, and pad offsets.
- Net bbox features and net-region projection edges are tensorized.
- Unplaced pads/components are masked out of dynamic region edges.
- Route reward fails fast when route scoring fails while reward coupling is
  enabled.
