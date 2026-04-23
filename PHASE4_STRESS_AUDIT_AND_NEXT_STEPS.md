# Phase 4 Stress Audit And Next Steps

## Status

Step 1 is implemented.

The Abaqus batch and postprocessing path now emits explicit audit artifacts so each simulation job can be checked without guessing whether Abaqus actually launched, produced an ODB, or exposed the requested fields.

## Code Changes

- `fpc_preprocess/fpc_preprocess/run_abaqus_batch.py`
  - writes per-job `job_audit.json`
  - writes batch-level `job_audit.csv`
  - writes batch-level `job_audit.jsonl`
  - writes batch-level `job_audit_manifest.json`
  - records solver command, return code, runtime, solver work dir, ODB existence, response summary existence, and postprocess audit existence
  - records launch failures as structured audit rows instead of allowing evidence to disappear behind a Python traceback

- `fpc_preprocess/fpc_preprocess/postprocess_stress_results.py`
  - writes `postprocess_audit.json`
  - records ODB existence, Abaqus Python command, helper script, raw output file, return code, available field outputs, stress field presence, selected strain field, strain field presence, stress/strain value counts, and region label match counts
  - records whether IC, connector, and interface-oriented metrics were actually extracted

## Validation

Completed local validation without requiring a real Abaqus solve:

- Python syntax check passed for both modified scripts.
- `postprocess_stress_results.py --emit-demo-values` writes:
  - `response_summary.json`
  - `postprocess_audit.json`
  - `status.json`
- `run_abaqus_batch.py` fake-solver smoke with `--abaqus-cmd python` writes:
  - `job_audit.csv`
  - `job_audit.jsonl`
  - `job_audit_manifest.json`
  - per-job `job_audit.json`

The fake-solver smoke intentionally fails before ODB creation and confirms that the audit path records the failure evidence.

## Next Step

Proceed to Step 2: layered-shell v2+ smoke.

Recommended minimum run:

- `3-5` layouts
- `2-3` load cases
- builder mode: `built_in_layered_shell`
- `nlgeom=YES`
- audit required:
  - every job has `job_audit.json`
  - batch has `job_audit.csv`
  - successful jobs have `response_summary.json`
  - successful postprocess jobs have `postprocess_audit.json`

## Pass Criteria For Step 2

- Abaqus jobs actually launch.
- ODB files are created for successful jobs.
- `postprocess_audit.json` reports stress field `S` present.
- At least one strain field candidate, preferably `LE` or `E`, is found.
- Region/interface label counts are nonzero for IC and connector jobs.
- `responses.csv` can be regenerated from audited successful jobs.

## Hold Criteria

Do not proceed to the 8-10 layout mini pilot if:

- Abaqus launch evidence is missing.
- ODB files are absent despite solver success statuses.
- strain fields are consistently absent.
- IC/connector/interface region labels do not match.
- job failure reasons are not visible in `job_audit.csv`.
