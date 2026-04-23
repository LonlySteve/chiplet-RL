# FlexChip Agent Rules

## Project Focus

This workspace is the FlexChip stress-aware placement research project. The active line of work is Phase 4 Abaqus reliability plus stress-surrogate training for FPC layouts.

Treat `PHASE4_V3_RELIABILITY_HANDOFF.md` and the newest reports under `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/` as the first source of truth. `CLAUDE.md` is older and may be encoding-corrupted; do not use it as the current handoff.

## Operating Rules

- Work from the repository root: `%USERPROFILE%\Desktop\1`.
- Use PowerShell commands on Windows. Prefer explicit runner scripts over ad hoc Abaqus calls.
- Do not delete Abaqus solver work directories, ODBs, manifests, aggregated CSVs, or model bundles unless the user explicitly asks.
- Before launching a long Abaqus or training run, check whether an equivalent process is already running and whether the expected outputs already exist.
- Keep job manifests, run logs, aggregation manifests, score files, and analysis summaries together. A completed simulation batch is not finished until responses are aggregated and scores are materialized.
- Use mesh20 as the main batch mesh unless the current handoff says otherwise. Use mesh15 as spot-check/reference for reliability checks.
- Preserve layout-grouped evaluation for surrogate validation. Do not mix samples from the same layout across train/test when reporting generalization.

## Abaqus Reliability Workflow

For Abaqus batches:

1. Read the runner script and current handoff.
2. Confirm the job manifest, layout file, load cases, output root, and resume behavior.
3. Run the project runner from the root using `powershell -NoProfile -ExecutionPolicy Bypass -File ...`.
4. Monitor process status and recent logs while the job is running.
5. On completion, check the aggregation manifest for total responses, failures, and status counts.
6. Materialize `region_rank_v3` scores before using the data for surrogate training.

For failures:

- License failure: stop and report clearly; do not keep submitting jobs.
- Deck/build failure: inspect generated metadata and input deck.
- Solver convergence failure: retry only the failed job(s) with a narrow manifest and conservative step controls.
- ODB/postprocess failure: inspect field outputs and region sets before changing model physics.

## Surrogate Evaluation Rules

Report both global ranking and high-risk retrieval:

- Spearman and pairwise ranking agreement.
- MAE/RMSE when available.
- High-risk top-5/top-10 overlap.
- Mesh15 reference sanity when available.
- Whether metrics are from a single split, 10 grouped seeds, or an ensemble.

Do not call a surrogate "improved" only because global Spearman improved. Tail retrieval matters for this project.

## Coding Rules

- Prefer existing scripts and local data formats over new one-off code.
- Use structured readers/writers for CSV/JSON/YAML where possible.
- Keep changes scoped to the current research step.
- Use ASCII for new project files unless a file already requires another encoding.
- When adding scripts, make them resumable or idempotent if they touch long-running Abaqus/training outputs.
- For code writing, review, and refactoring, apply the `karpathy-guidelines` skill: surface assumptions, keep changes surgical and simple, and define verifiable success criteria.
