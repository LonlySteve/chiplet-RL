# FlexChip Phase 4 Mainline Decision

Last updated: 2026-04-10

## 1. Decision

Phase 4 mechanical-stress work should temporarily adopt **Arm A (baseline shell mesh)** as the mainline.

This means:

- Continue building surrogate datasets from the `A` arm first.
- Do not connect stress reward into RL yet.
- Pause further budget on `B` arm mesh-only expansion.
- Shift the next physics upgrade toward:
  - layered shell modeling
  - interface-aware metrics
  - better risk labels

## 2. Why A Is The Mainline

The v2 expanded A/B pilot used:

- `30` layouts
- `4` load cases
- `120` Abaqus jobs per arm
- repeated grouped split evaluation over:
  - train seeds: `42, 123`
  - split seeds: `11, 17, 23, 29, 31, 37`

Core evidence from [split_stability_summary.json](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/stress_pipeline_ab_pilot_v2_30layouts/analysis/split_stability_v2/split_stability_summary.json):

### Arm A

- truth score span: `0.03894`
- mean Spearman vs truth: `0.259`
- std Spearman vs truth: `0.217`
- mean top-5 overlap vs truth: `1.0 / 5`
- pairwise split Spearman mean: `0.240`

### Arm B

- truth score span: `0.00472`
- mean Spearman vs truth: `-0.072`
- std Spearman vs truth: `0.126`
- mean top-5 overlap vs truth: `0.667 / 5`
- pairwise split Spearman mean: about `-0.026`

Interpretation:

- `A` still provides a more learnable layout-level ranking signal.
- `B` increases local peak stress but reduces layout-level risk separability under the current risk definition.
- In the current single-layer equivalent shell setting, refined mesh alone is not enough to improve ranking quality.

## 3. What A Really Means

Arm A is **not** the final physics model.

It is the current best option for:

- offline data generation
- surrogate pretraining
- ranking experiments
- label/proxy iteration

It is **not yet** strong enough for:

- final engineering conclusions
- interface failure claims
- direct RL reward integration

## 4. Current Mainline Workflow

Use the following sequence as the working Phase 4 mainline:

1. Export layouts from random + `rl_2m`.
2. Run Abaqus Arm A batch jobs.
3. Aggregate `responses.csv`.
4. Build stress surrogate dataset.
5. Train ranking-aware surrogate with repeated grouped split evaluation.
6. Only promote the model if ranking stability stays acceptable across seeds and splits.

Current mainline data roots:

- A aggregated responses: [aggregated_A](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/stress_pipeline_ab_pilot_v2_30layouts/aggregated_A)
- A surrogate dataset: [surrogate_dataset_A](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/stress_pipeline_ab_pilot_v2_30layouts/surrogate_dataset_A)
- A/B stability analysis: [split_stability_v2](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/stress_pipeline_ab_pilot_v2_30layouts/analysis/split_stability_v2)

## 5. What We Are Not Doing Right Now

We are temporarily not doing the following as the mainline:

- further mesh-only scaling on Arm B
- direct stress reward integration into PPO
- claiming refined mesh is automatically better
- treating current shell results as interface-reliable

## 6. Promotion Criteria Before RL

The stress surrogate should not enter RL reward until all of the following improve:

1. A repeated-split mean Spearman vs truth is consistently positive and materially above the current level.
2. Split-to-split ranking stability is no longer highly seed-sensitive.
3. Predicted layout score span is not collapsed.
4. The label definition is stable under modest modeling changes.
5. The physics model has moved beyond the current single-layer equivalent shell abstraction.

## 7. Recommended Next Work

The next round should focus on upgrading the **physics abstraction**, not just mesh density.

Priority order:

1. layered shell representation
2. interface-aware or strain-aware response metrics
3. revised risk aggregation
4. then another surrogate/ranking validation round
5. only after that, revisit RL reward integration

## 8. One-Sentence Summary

For Phase 4 today, **Arm A is the practical mainline for surrogate learning, while Arm B has shown that refined mesh without better physics/labels is not the right next lever.**
