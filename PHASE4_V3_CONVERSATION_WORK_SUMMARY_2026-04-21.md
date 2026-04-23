# Phase 4 V3 Conversation Work Summary

Updated: 2026-04-21

## Scope

This document summarizes the work completed in the current conversation thread for
the FlexChip Phase 4 v3 stress-aware placement line.

The conversation covered two main stages:

1. Freeze the v3j tie-break primary around `layout_perturb_000291`.
2. Execute the v3k longer-PPO search and decide whether it finds a genuinely
   lower-stress basin.

## Starting Point

At the start of this conversation, the project had already established:

- `layout_rlckpt_ppo30k_s44_000031` as the previous Abaqus-backed strict-stress
  anchor.
- v3i local perturb as a completed mesh20-validated negative result for strict
  replacement.
- the engineering interpretation that surrogate/off-policy can generate and
  filter candidates, but final claims require Abaqus-backed mesh20 truth and
  mesh15 reference only when the gate fires.

## Work Completed

### 1. V3J tie-break decision was formalized

We formalized the v3j conclusion that:

- `layout_perturb_000291` is a mesh20 stress-tie with
  `layout_rlckpt_ppo30k_s44_000031`
- the tie-break is supported by the focused mesh15 reference
- the supported promotion claim is HPWL tie-break, not strictly lower interface
  stress

Artifacts produced or updated:

- `fpc_preprocess/fpc_preprocess/finalize_v3j_tiebreak_candidate_selection.py`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/final_candidate_selection_v3j_tiebreak_000291/final_candidate_selection.md`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/final_candidate_selection_v3j_tiebreak_000291/final_candidate_selection.json`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/final_candidate_selection_v3j_tiebreak_000291/final_candidate_shortlist.csv`

### 2. Project-level status and handoff were updated for the v3j freeze

The following status documents were updated so the official project narrative
matches the v3j freeze:

- `PHASE4_V3_RELIABILITY_HANDOFF.md`
- `PHASE4_V3_CURRENT_STATUS_AND_V3G_PLAN.md`

The frozen engineering primary remained:

```text
layout_perturb_000291
```

with the wording:

```text
mesh20 stress-tie + mesh15-supported HPWL tie-break primary
```

### 3. V3K was defined as a new-basin search, not more tie-break refinement

We created a dedicated v3k plan document:

- `PHASE4_V3K_LONGER_PPO_STRESS_BASIN_PLAN.md`

The v3k objective was explicitly defined as:

- search for a genuinely lower-stress basin
- baseline to beat: `layout_perturb_000291`
- keep `layout_rlckpt_ppo30k_s44_000031` as the previous strict-stress anchor
- do not trigger mesh15 unless mesh20 shows a strict stress beat or a compelling
  raw-stress improvement

### 4. V3K implementation infrastructure was added

New scripts added in this conversation:

- `fpc_preprocess/fpc_preprocess/run_v3k_longer_ppo_treatment.py`
- `fpc_preprocess/fpc_preprocess/prepare_v3k_anchor_layouts.py`
- `fpc_preprocess/fpc_preprocess/select_v3k_longer_ppo_candidates.py`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3k_longer_ppo_treatment.ps1`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/run_v3k_offpolicy_search.ps1`

These scripts provide:

- treatment-only longer PPO training
- resumable manifest tracking across seeds
- explicit baseline/control anchor injection
- v3k-specific 48-layout candidate selection for mesh20 sanity

### 5. V3K longer PPO treatment training was executed

We ran the planned treatment-only PPO sweep:

- seeds: `44,45,46`
- timesteps per seed: `100000`
- learning rate: `3e-5`
- stress reward weight: `0.04`
- high-recall penalty weight: `0.05`

Outputs:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/ppo100k_v3k_stress_basin/v3k_ppo_training_manifest.json`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/ppo100k_v3k_stress_basin/v3k_ppo_training_summary.md`

Final training result:

- completed model count: `3`
- labels: `v3k100k_s44`, `v3k100k_s45`, `v3k100k_s46`

### 6. V3K off-policy ranking and 48-layout export were executed

We ran the v3k off-policy search using:

- random source
- `rl_2m` source
- the three new v3k PPO checkpoints
- injected anchors:
  - `layout_perturb_000291`
  - `layout_rlckpt_ppo30k_s44_000031`
  - `layout_perturb_000075`
  - `layout_perturb_000014`

Outputs:

- analysis tag: `rl_offpolicy_v3k_longer_ppo100k_search`
- candidate pool scored: `404 layouts`
- Abaqus sanity export: `48 layouts`

Key output files:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3k_longer_ppo100k_search/offpolicy_summary.md`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3k_longer_ppo100k_search/abaqus_sanity_candidates.jsonl`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3k_longer_ppo100k_search/v3k_candidate_selection_summary.md`

### 7. V3K mesh20 Abaqus sanity was executed end to end

We ran the mesh20 Abaqus sanity batch for the 48 selected layouts:

- output name: `v3k_longer_ppo100k_mesh20`
- expected jobs: `48 x 6 = 288`

Completion checks all passed:

- `responses_count = 288`
- `failures_count = 0`
- `responses.csv` rows = `288`
- `scores/layout_region_score_v3.csv` rows = `48`

Key outputs:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3k_longer_ppo100k_mesh20/dataset_build_manifest.json`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3k_longer_ppo100k_mesh20/responses.csv`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/aggregated/v3k_longer_ppo100k_mesh20/scores/layout_region_score_v3.csv`

### 8. V3K mesh20 result was analyzed and written down

We generated a full surrogate-vs-truth summary:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3k_longer_ppo100k_search/abaqus_sanity_vs_surrogate_summary.md`

Main findings:

- `layout_perturb_000291` and `layout_rlckpt_ppo30k_s44_000031` tied again on
  mesh20 true score and raw interface p95/max.
- `layout_perturb_000075` again ranked mesh20 composite `#1`, but:
  - HPWL remained higher than `layout_perturb_000291`
  - raw interface p95 remained slightly worse
  - raw interface max remained slightly worse
  - it remained an old control, not a new v3k PPO basin discovery
- the best new PPO candidate did not beat the current primary

### 9. Final v3k decision note was added

We created a dedicated decision record:

- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3k_longer_ppo100k_search/v3k_mesh20_decision.md`

Decision:

- do not trigger mesh15 for this v3k sweep
- current primary remains `layout_perturb_000291`
- record v3k `100k x 3 seeds` as a negative result for true lower-stress basin
  discovery

### 10. Handoff and current-status documents were updated again after v3k

The project-level documents were updated so they now reflect both:

- the v3j freeze
- the completed v3k negative result

Updated documents:

- `PHASE4_V3_RELIABILITY_HANDOFF.md`
- `PHASE4_V3_CURRENT_STATUS_AND_V3G_PLAN.md`

## Final State At The End Of This Conversation

The supported engineering conclusion at the end of this conversation is:

```text
Current primary remains layout_perturb_000291.
```

The supported interpretation is:

- v3j produced a mesh20 stress-tie, mesh15-supported HPWL tie-break primary
- v3k longer PPO at `100k x 3 seeds` did not find a genuinely lower-stress basin
- `layout_perturb_000075` remains a useful same-batch composite-beat control, but
  not a promotable replacement

## What Was Not Done

The following items were explicitly not triggered in this conversation:

- no v3k mesh15 reference sanity
- no promotion away from `layout_perturb_000291`
- no `300k` PPO escalation
- no new final candidate freeze beyond the v3j tie-break primary

## Recommended Interpretation For Future Work

This conversation closed the current v3k `100k` sweep cleanly.

If the next step stays inside the same framework, the most natural options are:

1. treat v3k `100k x 3 seeds` as a completed negative result and consolidate the
   paper-ready evidence package
2. escalate to `300k` PPO only if we still want to probe the longer-PPO axis
3. otherwise change the search axis rather than reinterpreting
   `layout_perturb_000075` as a new discovery
