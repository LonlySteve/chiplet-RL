# Transition-Aware 2M PPO Experiment Plan

This is a preparation note only. Do not start the remote 2M runs until the
transition-aware encoder code and exported encoder checkpoint exist.

## Scope

Compare three 2M-step PPO arms under the same reward, route reference, grid,
seed, and evaluation protocol:

1. `A_no_gnn`: PPO without graph prior.
2. `B_frozen_physical_hetero`: PPO with frozen physical hetero encoder.
3. `C_frozen_transition_aware`: PPO with frozen transition-aware encoder.

For the first transition-aware version, export the state encoder as the same
`PhysicalHeteroGNNEncoder` backbone shape. PPO can then load it through the
existing `--gat-variant physical_hetero --gat-weights-path ... --freeze-gat`
path. The action/decoder heads used for transition pretraining are not needed
inside this first PPO comparison.

## Local Sources

- Current flow note:
  `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/README_CURRENT_FLOW.md`
- PPO entry:
  `fpc_preprocess/fpc_preprocess/train_fpc_rl.py`
- Current train-reference dataset:
  `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/routability_dataset_v6_legal_tail_hetero_trainref`
- Current frozen physical hetero encoder:
  `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/models/placement_quality_multitask_v6_legal_tail_hetero_trainref/best_encoder.pt`
- Planned transition-aware encoder:
  `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/models/transition_aware_v1/best_encoder.pt`

## Remote Layout

Use one self-contained remote root:

```bash
export FLEX_ROOT=/root/shared-nvme/flexchip
export REPO=$FLEX_ROOT/chiplet-RL
export RUN_ID=v6_transition_aware_2m_$(date +%Y%m%d_%H%M%S)
export RUN_ROOT=$REPO/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/ppo_runs/$RUN_ID
export BACKUP_ROOT=$FLEX_ROOT/backups/$RUN_ID
```

Recommended subdirectories:

- `$RUN_ROOT/A_no_gnn/{logs,models,runner_logs,eval}`
- `$RUN_ROOT/B_frozen_physical_hetero/{logs,models,runner_logs,eval}`
- `$RUN_ROOT/C_frozen_transition_aware/{logs,models,runner_logs,eval}`
- `$RUN_ROOT/manifest.json`
- `$RUN_ROOT/commands.sh`
- `$BACKUP_ROOT` for tarballs, summaries, selected checkpoints, `pip freeze`, and git metadata.

## Remote Sync Checklist

SSH login should use `-l` because the remote username contains `@`:

```powershell
ssh -p 2222 -l "root@ackcs-00gjgzip" ssh.zw1.paratera.com
```

Prefer git for code after the implementation branch is committed and pushed.
Then copy only data/model artifacts that are not in git:

```powershell
$REMOTE = "ssh.zw1.paratera.com"
$USER = "root@ackcs-00gjgzip"
$PORT = "2222"
$RROOT = "/root/shared-nvme/flexchip/chiplet-RL"

scp -P $PORT -o User="$USER" -r `
  "$env:USERPROFILE\Desktop\1\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\routability_dataset_v6_legal_tail_hetero_trainref" `
  "${REMOTE}:${RROOT}/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/"

scp -P $PORT -o User="$USER" -r `
  "$env:USERPROFILE\Desktop\1\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\models\placement_quality_multitask_v6_legal_tail_hetero_trainref" `
  "${REMOTE}:${RROOT}/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/models/"

scp -P $PORT -o User="$USER" -r `
  "$env:USERPROFILE\Desktop\1\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\models\transition_aware_v1" `
  "${REMOTE}:${RROOT}/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/models/"
```

If the branch is not pushed yet, do not rely on remote `git clone` alone.
Sync the committed patch or push the branch first.

## Remote Environment

Create an isolated environment. Verify the actual remote `torch` version before
installing PyG wheels.

```bash
cd /root/shared-nvme/flexchip/chiplet-RL
python -m venv .venv_pyg_accel
source .venv_pyg_accel/bin/activate
python -m pip install --upgrade pip

# If torch is already torch 2.11.0+cu128, install matching PyG wheels:
python -m pip install --force-reinstall --no-deps pyg_lib torch_scatter torch_sparse \
  -f https://data.pyg.org/whl/torch-2.11.0+cu128.html

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
try:
    import torch_scatter, torch_sparse, pyg_lib
    print("pyg extensions ok")
except Exception as exc:
    raise SystemExit(f"pyg extension import failed: {exc}")
PY
```

## Common Training Settings

Use the current constraint-gated reward to stay comparable with the 100k A/B
run:

```bash
export PY=$REPO/.venv_pyg_accel/bin/python
export TRAIN=$REPO/fpc_preprocess/fpc_preprocess/train_fpc_rl.py
export PIPE=$REPO/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability
export REF=$PIPE/routability_dataset_v6_legal_tail_hetero_trainref/sample_index.csv
export HETERO_ENC=$PIPE/models/placement_quality_multitask_v6_legal_tail_hetero_trainref/best_encoder.pt
export TRANS_ENC=$PIPE/models/transition_aware_v1/best_encoder.pt

export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

Common args:

```bash
COMMON_ARGS=(
  train
  --total-timesteps 2000000
  --n-steps 2048
  --batch-size 256
  --n-envs 8
  --grid-size 200
  --device cuda
  --seed 42
  --hpwl-mode pin
  --hpwl-reward-weight 1.0
  --enable-route-probe
  --route-reference-csv "$REF"
  --route-reward-weight 1.0
  --route-reward-mode constraint_gated
  --route-constraint-threshold 0.45
  --route-tail-threshold 0.37
  --route-tail-weight 3.0
  --route-overflow-p99-threshold 18
  --route-overflow-max-threshold 110
  --route-overflow-weight 1.0
  --checkpoint-save-freq-steps 50000
  --disable-tensorboard
)
```

## Three 2M Commands

`A_no_gnn` on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" "$TRAIN" "${COMMON_ARGS[@]}" \
  --log-dir "$RUN_ROOT/A_no_gnn/logs" \
  --save-dir "$RUN_ROOT/A_no_gnn/models" \
  --disable-gat
```

`B_frozen_physical_hetero` on GPU 1:

```bash
CUDA_VISIBLE_DEVICES=1 "$PY" "$TRAIN" "${COMMON_ARGS[@]}" \
  --log-dir "$RUN_ROOT/B_frozen_physical_hetero/logs" \
  --save-dir "$RUN_ROOT/B_frozen_physical_hetero/models" \
  --gat-variant physical_hetero \
  --gat-hidden-dim 64 \
  --gat-hetero-layers 2 \
  --gat-weights-path "$HETERO_ENC" \
  --freeze-gat
```

`C_frozen_transition_aware` after `TRANS_ENC` exists:

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" "$TRAIN" "${COMMON_ARGS[@]}" \
  --log-dir "$RUN_ROOT/C_frozen_transition_aware/logs" \
  --save-dir "$RUN_ROOT/C_frozen_transition_aware/models" \
  --gat-variant physical_hetero \
  --gat-hidden-dim 64 \
  --gat-hetero-layers 2 \
  --gat-weights-path "$TRANS_ENC" \
  --freeze-gat
```

Use A and B in parallel first. Run C on the first free GPU after the
transition-aware encoder checkpoint is available.

## Resume Strategy

Checkpoints are saved every 50k environment steps. If a run stops:

1. Find the largest `fpc_v2_*_steps.zip` under that arm's `models` directory.
2. Compute `remaining = 2000000 - checkpoint_step`.
3. Resume with `--resume path/to/checkpoint.zip --total-timesteps $remaining`.

Do not pass `2000000` again on resume, because `train_fpc_rl.py` treats
`--total-timesteps` as additional training after loading the checkpoint.

## Evaluation

Run official deterministic plus stochastic evaluation for each final model:

```bash
"$PY" "$TRAIN" eval \
  --model-path "$MODEL" \
  --grid-size 200 \
  --n-eval 64 \
  --eval-mode both \
  --eval-seed-base 20000 \
  --device cuda \
  --enable-route-probe \
  --route-reference-csv "$REF" \
  --route-reward-weight 0.0 \
  --route-reward-mode constraint_gated \
  --route-constraint-threshold 0.45 \
  --route-tail-threshold 0.37 \
  --route-tail-weight 3.0 \
  --route-overflow-p99-threshold 18 \
  --route-overflow-max-threshold 110 \
  --route-overflow-weight 1.0 \
  --hpwl-mode pin \
  --eval-out "$ARM_ROOT/eval/eval_det_stoch64.csv"
```

For `common80` and checkpoint selection, use the existing selector as a second
pass:

```bash
"$PY" "$REPO/fpc_preprocess/fpc_preprocess/select_alphachip_ppo_checkpoints.py" \
  --models-root "$ARM_ROOT/models" \
  --out-dir "$ARM_ROOT/eval/checkpoint_selection_common80" \
  --route-reference-csv "$REF" \
  --grid-size 200 \
  --device cuda \
  --seed-base 20000 \
  --stage1-eval 16 \
  --stage2-eval 64 \
  --stride-steps 250000 \
  --tail-max-gate 0.38 \
  --common80-gate 0.37
```

Report at minimum:

- HPWL mean/best.
- route_score mean.
- bad_tail mean and max.
- common80 bad_tail mean.
- feasible rate using route_score <= 0.45 and bad_tail <= 0.37.
- duplicate layout count from `layout_hash`.

## Backup

Create a compact remote backup after each arm finishes and after final
evaluation:

```bash
mkdir -p "$BACKUP_ROOT"
git -C "$REPO" rev-parse HEAD > "$BACKUP_ROOT/git_commit.txt"
git -C "$REPO" status --short > "$BACKUP_ROOT/git_status_short.txt"
"$PY" -m pip freeze > "$BACKUP_ROOT/pip_freeze.txt"
tar -czf "$BACKUP_ROOT/${RUN_ID}_logs_eval_selected_ckpts.tar.gz" \
  -C "$RUN_ROOT" \
  manifest.json commands.sh \
  A_no_gnn/runner_logs A_no_gnn/eval \
  B_frozen_physical_hetero/runner_logs B_frozen_physical_hetero/eval \
  C_frozen_transition_aware/runner_logs C_frozen_transition_aware/eval
```

Copy the backup to local:

```powershell
New-Item -ItemType Directory -Force `
  "$env:USERPROFILE\Desktop\1\remote_backups\v6_transition_aware_2m" | Out-Null

scp -P 2222 -o User="root@ackcs-00gjgzip" `
  "ssh.zw1.paratera.com:/root/shared-nvme/flexchip/backups/<RUN_ID>/*.tar.gz" `
  "$env:USERPROFILE\Desktop\1\remote_backups\v6_transition_aware_2m\"
```

## Speed Risks

- `route_score_v3` is mostly CPU-side and terminal-episode heavy; GPU usage will
  not stay at 100% just by increasing `n_envs`.
- `n_envs=8` per GPU is the recommended starting point for 2x4090/120GB.
  Try a 20k-step throughput smoke before committing to 2M. Increase to 12 only
  if CPU and RAM remain comfortable. Earlier local tests showed very high
  `n_envs` can reduce throughput.
- Keep `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` to avoid CPU thread
  oversubscription across subprocess environments.
- PyG extension mismatch will silently make hetero message passing slower or
  fail at import time. Verify `torch_scatter`, `torch_sparse`, and `pyg_lib`
  before long runs.
- Frozen encoders are cheaper and more stable for this comparison. Finetuning,
  encoder regularization, and transition auxiliary loss should be a later C-v2
  experiment after C beats B on fixed evaluation.
