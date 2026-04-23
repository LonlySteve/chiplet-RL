# Phase 4 V3K Longer PPO Stress-Basin Plan

Updated: 2026-04-21

## Purpose

V3K is not a continuation of HPWL tie-break refinement.

The v3j result freezes `layout_perturb_000291` as the current engineering primary because it is stress-equivalent to `layout_rlckpt_ppo30k_s44_000031` and has lower HPWL. V3K should search for a genuinely lower-stress basin that can beat this new primary under Abaqus mesh20 and, if promising, mesh15 reference.

## Current Baselines

| role | layout_id | reason |
|---|---|---|
| current engineering primary | `layout_perturb_000291` | v3j mesh20 stress-tie plus mesh15-supported HPWL tie-break |
| previous strict-stress anchor | `layout_rlckpt_ppo30k_s44_000031` | v3h-b/v3i Abaqus-backed stress baseline before tie-break |
| composite-beat control | `layout_perturb_000075` | v3j mesh20 composite beat, but raw interface p95/max and mesh15 do not support promotion |
| low-HPWL worse-stress control | `layout_perturb_000014` | lower HPWL but worse Abaqus-backed stress |

## Success Criteria

V3K candidate generation can only produce hypotheses. Final claims require Abaqus.

A v3k candidate can challenge `layout_perturb_000291` only if:

1. It survives high-recall conservative filtering or is explicitly retained as a control.
2. It is evaluated in a same-batch mesh20 sanity set that includes `layout_perturb_000291`, `layout_rlckpt_ppo30k_s44_000031`, and key v3j controls.
3. It strictly improves raw stress behavior or same-batch stress composite in a way that is not merely HPWL rank noise.
4. It does not rely on cross-batch absolute `region_score_v3` values.
5. It triggers focused mesh15 reference only after mesh20 shows a strict stress beat or compelling raw metric improvement.

Do not promote a candidate because of surrogate objective rank alone.

## Training Direction

Start with a longer PPO treatment sweep rather than changing the physics or Abaqus settings.

Recommended first v3k sweep:

| parameter | value |
|---|---:|
| seeds | `44,45,46` |
| timesteps per treatment | `100000` |
| learning rate | `3e-5` |
| stress reward weight | `0.04` |
| high-recall penalty weight | `0.05` |
| stress scorer | v3h-b/v3j frozen surrogate ensemble |
| high-recall scorer | conservative filter, not final arbiter |

Escalate to `300000` timesteps only if the 100k sweep produces candidates with clear surrogate-side novelty or stress-basin movement.

## Candidate Generation After PPO

Use off-policy ranking after PPO, not PPO reward curves, to prepare Abaqus candidates.

The v3k export should be multi-bucket:

| bucket | purpose |
|---|---|
| baseline anchors | include `layout_perturb_000291` and `layout_rlckpt_ppo30k_s44_000031` in every mesh20 sanity set |
| stress-low balanced | candidates with low balanced surrogate stress |
| stress-low high-recall | candidates with low conservative high-recall score |
| novelty/new-basin | candidates far from v3j placement signatures, not just small local HPWL moves |
| HPWL controls | lower-HPWL candidates kept only as Pareto controls |
| high-risk controls | high-recall filtered candidates to keep tail calibration visible |

Target mesh20 sanity size:

```text
48 layouts x 6 loads = 288 jobs
```

This keeps v3k comparable to v3i/v3j while giving enough room for new PPO basins.

## Abaqus Gate

Run mesh20 first:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\scripts\run_v3hb_rl_offpolicy_expanded_abaqus_mesh20.ps1 -AnalysisTag <v3k_analysis_tag> -OutName <v3k_mesh20_out_name>
```

Expected completion checks:

| output | expected |
|---|---:|
| `dataset_build_manifest.json` responses | `288` |
| `dataset_build_manifest.json` failures | `0` |
| `responses.csv` rows | `288` |
| `scores/layout_region_score_v3.csv` rows | `48` |

Run mesh15 only if the mesh20 gate fires:

- strict stress beat vs `layout_perturb_000291`; or
- compelling raw stress improvement indicating a new stress basin.

Do not run mesh15 just because HPWL improved or surrogate objective rank improved.

## Reporting Rules

Every v3k report must separate:

- surrogate/off-policy ranking,
- mesh20 same-batch rank and raw stress metrics,
- HPWL and Pareto tradeoff,
- high-recall filtered controls,
- mesh15 reference if triggered.

The supported narrative should be one of:

| result | wording |
|---|---|
| no strict stress beat | v3k did not find a genuinely lower-stress basin; current primary remains `layout_perturb_000291` |
| mesh20 strict beat only | v3k found a mesh20-provisional lower-stress candidate; mesh15 reference required before promotion |
| mesh20 + mesh15 confirmed | v3k found an Abaqus-backed lower-stress primary candidate |

## Immediate Next Implementation

After freezing v3j, implement a v3k runner only after confirming:

1. Which PPO seeds to launch first.
2. Whether to run control arms again or treatment-only longer PPO from the existing final checkpoint.
3. How many checkpoint snapshots per seed should feed off-policy ranking.

Recommended conservative default:

```text
treatment-only PPO, seeds 44/45/46, 100k timesteps, then off-policy candidate export for 48-layout mesh20 sanity.
```
