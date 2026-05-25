#!/usr/bin/env bash
set -euo pipefail

# Draft runner for the 2M no-GNN / frozen physical hetero /
# frozen transition-aware PPO comparison.
#
# Default behavior is dry-run: it writes the planned commands and exits.
# Preferred use is to inspect commands.sh and launch A/B in separate remote
# sessions. EXECUTE=1 is intentionally simple and serial; use it only for a
# controlled smoke or if serial execution is acceptable.

EXECUTE="${EXECUTE:-0}"
FLEX_ROOT="${FLEX_ROOT:-/root/shared-nvme/flexchip}"
REPO="${REPO:-$FLEX_ROOT/chiplet-RL}"
PY="${PY:-$REPO/.venv_pyg_accel/bin/python}"
RUN_ID="${RUN_ID:-v6_transition_aware_2m_$(date +%Y%m%d_%H%M%S)}"
PIPE="$REPO/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability"
TRAIN="$REPO/fpc_preprocess/fpc_preprocess/train_fpc_rl.py"
SELECTOR="$REPO/fpc_preprocess/fpc_preprocess/select_alphachip_ppo_checkpoints.py"
RUN_ROOT="${RUN_ROOT:-$PIPE/ppo_runs/$RUN_ID}"
BACKUP_ROOT="${BACKUP_ROOT:-$FLEX_ROOT/backups/$RUN_ID}"

TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-2000000}"
N_ENVS="${N_ENVS:-8}"
N_STEPS="${N_STEPS:-2048}"
BATCH_SIZE="${BATCH_SIZE:-256}"
GRID_SIZE="${GRID_SIZE:-200}"
SEED="${SEED:-42}"
CHECKPOINT_FREQ="${CHECKPOINT_FREQ:-50000}"

REF="${REF:-$PIPE/routability_dataset_v6_legal_tail_hetero_trainref/sample_index.csv}"
HETERO_ENC="${HETERO_ENC:-$PIPE/models/placement_quality_multitask_v6_legal_tail_hetero_trainref/best_encoder.pt}"
TRANS_ENC="${TRANS_ENC:-$PIPE/models/transition_aware_v1/best_encoder.pt}"

export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$RUN_ROOT" "$BACKUP_ROOT"
COMMANDS="$RUN_ROOT/commands.sh"
: > "$COMMANDS"

write_manifest() {
  cat > "$RUN_ROOT/manifest.json" <<JSON
{
  "schema_version": "v6_transition_aware_2m_draft_v1",
  "run_id": "$RUN_ID",
  "run_root": "$RUN_ROOT",
  "repo": "$REPO",
  "python": "$PY",
  "total_timesteps": $TOTAL_TIMESTEPS,
  "n_envs": $N_ENVS,
  "n_steps": $N_STEPS,
  "batch_size": $BATCH_SIZE,
  "grid_size": $GRID_SIZE,
  "seed": $SEED,
  "route_reference_csv": "$REF",
  "hetero_encoder": "$HETERO_ENC",
  "transition_encoder": "$TRANS_ENC",
  "execute": "$EXECUTE"
}
JSON
}

common_args=(
  train
  --total-timesteps "$TOTAL_TIMESTEPS"
  --n-steps "$N_STEPS"
  --batch-size "$BATCH_SIZE"
  --n-envs "$N_ENVS"
  --grid-size "$GRID_SIZE"
  --device cuda
  --seed "$SEED"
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
  --checkpoint-save-freq-steps "$CHECKPOINT_FREQ"
  --disable-tensorboard
)

quote_cmd() {
  printf '%q ' "$@"
}

latest_checkpoint_step() {
  local arm_root="$1"
  find "$arm_root/models" -type f -name 'fpc_v2_*_steps.zip' 2>/dev/null \
    | sed -E 's/.*fpc_v2_([0-9]+)_steps\.zip/\1 &/' \
    | sort -n \
    | tail -n 1
}

build_train_command() {
  local arm="$1"
  local gpu="$2"
  shift 2
  local arm_root="$RUN_ROOT/$arm"
  local log_dir="$arm_root/logs"
  local model_dir="$arm_root/models"
  local runner_dir="$arm_root/runner_logs"
  mkdir -p "$log_dir" "$model_dir" "$runner_dir" "$arm_root/eval"

  local args=("${common_args[@]}" --log-dir "$log_dir" --save-dir "$model_dir" "$@")
  local final
  final="$(find "$model_dir" -type f -name 'fpc_v2_final.zip' 2>/dev/null | sort | tail -n 1 || true)"
  if [[ -n "$final" ]]; then
    echo "# $arm already has final model: $final" >> "$COMMANDS"
    return
  fi

  local latest
  latest="$(latest_checkpoint_step "$arm_root" || true)"
  if [[ -n "$latest" ]]; then
    local step path remaining
    step="$(awk '{print $1}' <<< "$latest")"
    path="$(cut -d' ' -f2- <<< "$latest")"
    remaining=$(( TOTAL_TIMESTEPS - step ))
    if (( remaining > 0 )); then
      args=(train --total-timesteps "$remaining" "${args[@]:3}" --resume "$path")
    fi
  fi

  local cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$TRAIN" "${args[@]}")
  echo "cd '$REPO'" >> "$COMMANDS"
  quote_cmd "${cmd[@]}" >> "$COMMANDS"
  echo " > '$runner_dir/train.out.log' 2> '$runner_dir/train.err.log'" >> "$COMMANDS"

  if [[ "$EXECUTE" == "1" ]]; then
    (
      cd "$REPO"
      "${cmd[@]}" > "$runner_dir/train.out.log" 2> "$runner_dir/train.err.log"
    )
  fi
}

build_eval_command() {
  local arm="$1"
  local gpu="$2"
  local arm_root="$RUN_ROOT/$arm"
  local model
  model="$(find "$arm_root/models" -type f -name 'fpc_v2_final.zip' 2>/dev/null | sort | tail -n 1 || true)"
  if [[ -z "$model" ]]; then
    echo "# eval skipped for $arm: no final model yet" >> "$COMMANDS"
    return
  fi
  local out_csv="$arm_root/eval/eval_det_stoch64.csv"
  local cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$TRAIN" eval
    --model-path "$model"
    --grid-size "$GRID_SIZE"
    --n-eval 64
    --eval-mode both
    --eval-seed-base 20000
    --device cuda
    --enable-route-probe
    --route-reference-csv "$REF"
    --route-reward-weight 0.0
    --route-reward-mode constraint_gated
    --route-constraint-threshold 0.45
    --route-tail-threshold 0.37
    --route-tail-weight 3.0
    --route-overflow-p99-threshold 18
    --route-overflow-max-threshold 110
    --route-overflow-weight 1.0
    --hpwl-mode pin
    --eval-out "$out_csv")

  echo "cd '$REPO'" >> "$COMMANDS"
  quote_cmd "${cmd[@]}" >> "$COMMANDS"
  echo >> "$COMMANDS"
  if [[ "$EXECUTE" == "1" ]]; then
    ( cd "$REPO"; "${cmd[@]}" )
  fi

  local sel_cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY" "$SELECTOR"
    --models-root "$arm_root/models"
    --out-dir "$arm_root/eval/checkpoint_selection_common80"
    --route-reference-csv "$REF"
    --grid-size "$GRID_SIZE"
    --device cuda
    --seed-base 20000
    --stage1-eval 16
    --stage2-eval 64
    --stride-steps 250000
    --tail-max-gate 0.38
    --common80-gate 0.37)

  echo "cd '$REPO'" >> "$COMMANDS"
  quote_cmd "${sel_cmd[@]}" >> "$COMMANDS"
  echo >> "$COMMANDS"
  if [[ "$EXECUTE" == "1" ]]; then
    ( cd "$REPO"; "${sel_cmd[@]}" )
  fi
}

write_manifest

if [[ ! -f "$REF" ]]; then
  echo "missing route reference: $REF" >&2
  exit 2
fi
if [[ ! -f "$HETERO_ENC" ]]; then
  echo "missing physical hetero encoder: $HETERO_ENC" >&2
  exit 2
fi
if [[ "$EXECUTE" == "1" && ! -f "$TRANS_ENC" ]]; then
  echo "missing transition-aware encoder: $TRANS_ENC" >&2
  exit 2
fi

build_train_command A_no_gnn 0 --disable-gat
build_train_command B_frozen_physical_hetero 1 \
  --gat-variant physical_hetero \
  --gat-hidden-dim 64 \
  --gat-hetero-layers 2 \
  --gat-weights-path "$HETERO_ENC" \
  --freeze-gat

if [[ -f "$TRANS_ENC" ]]; then
  build_train_command C_frozen_transition_aware 0 \
    --gat-variant physical_hetero \
    --gat-hidden-dim 64 \
    --gat-hetero-layers 2 \
    --gat-weights-path "$TRANS_ENC" \
    --freeze-gat
else
  echo "# C_frozen_transition_aware blocked: missing $TRANS_ENC" >> "$COMMANDS"
fi

build_eval_command A_no_gnn 0
build_eval_command B_frozen_physical_hetero 1
build_eval_command C_frozen_transition_aware 0

cat > "$BACKUP_ROOT/backup_commands.txt" <<EOF
git -C "$REPO" rev-parse HEAD > "$BACKUP_ROOT/git_commit.txt"
git -C "$REPO" status --short > "$BACKUP_ROOT/git_status_short.txt"
"$PY" -m pip freeze > "$BACKUP_ROOT/pip_freeze.txt"
tar -czf "$BACKUP_ROOT/${RUN_ID}_logs_eval_selected_ckpts.tar.gz" -C "$RUN_ROOT" .
EOF

echo "Draft commands written to: $COMMANDS"
echo "Manifest written to: $RUN_ROOT/manifest.json"
echo "Backup command draft: $BACKUP_ROOT/backup_commands.txt"
if [[ "$EXECUTE" != "1" ]]; then
  echo "Dry run only. Inspect commands.sh and launch A/B in separate sessions for parallel GPU use."
fi
