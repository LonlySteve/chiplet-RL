# FlexChip Stress-Aware Offline RL Agent Handoff

Date: 2026-05-27
Workspace: `%USERPROFILE%\Desktop\1`
Current research line: `physical_hetero_v2` / `PhysicalHeteroGNNEncoder` + PPO teacher, then distillation and offline stress optimization.

This document is for the next agent taking over the same workspace. It summarizes the current decisions, verified artifacts, unfinished experiment state, and the next concrete actions.

## 0. Read First

Before making changes, read these files:

```text
AGENTS.md
FLEXCHIP_ALGORITHM_NOTES_2026-05-21.md
MACBOOK_REMOTE_RESEARCH_HANDOFF_2026-05-26.md
PHASE4_V3_RELIABILITY_HANDOFF.md
FLEXCHIP_STRESS_OFFLINE_RL_RESEARCH_LOG_2026-05-27.md
```

Treat this latest PPO result as the current baseline:

```text
remote_backups/plots/v6_D_to_E_cumulative_3M_20260526
```

For Phase 4 Abaqus reliability work, `PHASE4_V3_RELIABILITY_HANDOFF.md` and the newest reports under this directory remain the first source of truth:

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/
```

Do not use `CLAUDE.md` as the current handoff. It is older and may be encoding-corrupted.

## 1. Current Research Decision

The current PPO algorithm structure is considered good enough to serve as a layout proposal policy. The next research stage should not replace it immediately.

Current plan:

```text
PPO teacher
-> distilled student / behavior prior
-> offline Abaqus-labelled stress dataset
-> stress surrogate / reliability critic
-> conservative offline stress improvement
-> Abaqus validation of selected candidates
```

Main reasoning:

- Abaqus interaction is too slow for on-policy PPO data collection.
- Stress optimization conflicts with HPWL: closer chip placement can reduce HPWL but may concentrate stress.
- HPWL is not necessarily the most important final objective; legal placement and routability can be more important.
- HPWL should become a configurable boundary or Pareto axis, not a hard universal minimum.
- Stress optimization should happen inside a legal, routable, HPWL-acceptable region.
- Offline improvement must stay close to the PPO/student behavior distribution to avoid surrogate exploitation.

Candidate offline methods to study later:

```text
weighted behavior cloning
CRR / AWAC
IQL / CQL
surrogate-guided reranking
constrained offline RL / KL-anchored policy improvement
```

## 2. Boundaries And Non-Goals

Do not run Abaqus yet for the current immediate step.

Do not put Abaqus directly inside PPO rollouts.

Do not optimize stress with an unconstrained scalar reward before defining:

- legal placement constraints;
- routability / bad-tail constraints;
- HPWL regime or threshold;
- stress/reliability label definition;
- final Abaqus validation protocol.

Do not claim a stress surrogate is improved only because global Spearman improves. Tail retrieval matters. When surrogate evaluation starts, report:

- Spearman;
- pairwise ranking agreement;
- MAE/RMSE if available;
- high-risk top-5/top-10 overlap;
- mesh15 sanity check when available;
- whether metrics are from one split, grouped 10 seeds, or an ensemble.

Preserve layout-grouped train/test evaluation. Do not mix samples from the same layout across train/test when reporting generalization.

## 3. Latest PPO Teacher

Teacher checkpoint decision:

```text
E_frozen_continue 3M
```

Remote checkpoint path:

```text
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/ppo_runs/v6_d_continue_1m_compare_20260526_112302/E_frozen_continue/models_phase1/fpc_v2_20260526_112309_resume/fpc_v2_final.zip
```

Remote run root:

```text
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/ppo_runs/v6_d_continue_1m_compare_20260526_112302/E_frozen_continue
```

Local evidence paths:

```text
remote_backups/plots/v6_d_continue_1m_compare_20260526_112302/E_frozen_continue.log
remote_backups/plots/v6_d_continue_1m_compare_20260526_112302/EF_ppo_learning_summary.csv
remote_backups/plots/v6_D_to_E_cumulative_3M_20260526/D_to_E_cumulative_summary.csv
remote_backups/plots/v6_D_to_E_cumulative_3M_20260526/D_to_E_cumulative_ppo_learning_curves.csv
```

Recorded final E continuation training metrics:

```text
custom/mean_hpwl = 1270.0
custom/mean_route_score = 0.310
custom/mean_route_bad_tail_score = 0.336
custom/mean_route_constraint_violation = 0.0
custom/max_route_bad_tail_score = 0.362
custom/max_route_score = 0.387
```

These are training-curve metrics. Final decisions should use deterministic + stochastic evaluation and Pareto/common80 style selection, not training curves alone.

## 4. Verified Remote Inventory

Remote inventory was saved locally:

```text
remote_backups/remote_inventory_E_frozen_continue_20260527.txt
```

Confirmed remote host:

```text
p-5b35b29f1a0b-ackcs-00gjgzip
```

Confirmed files:

```text
models_phase1/fpc_v2_20260526_112309_resume/fpc_v2_final.zip
eval/eval_phase1_det_stoch64.csv
runner_logs/train_phase1.log
runner_logs/eval_phase1.log
runner_logs/chain.log
```

Checkpoint size:

```text
55,955,139 bytes
```

Remote environment:

```text
REPO=/root/shared-nvme/flexchip/chiplet-RL
PY=/root/shared-nvme/flexchip/chiplet-RL/.venv_pyg_accel/bin/python
```

Typical remote setup:

```bash
cd /root/shared-nvme/flexchip/chiplet-RL
source .venv_pyg_accel/bin/activate
python -V
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
git status
```

## 5. SSH And Security State

Do not write the server password into any config, script, Markdown file, prompt, or log.

The user provided the password during the session, but it must not be persisted. If the next agent needs SSH and key login still fails, ask the user to enter the password interactively in a PowerShell window.

Current preferred connection method:

```powershell
ssh flexchip-direct
scp local_file flexchip-direct:/remote/path
```

This direct route has been verified with public-key auth and does not require a password.

Direct SSH alias:

```text
Host flexchip-direct
  HostName 36.103.203.203
  Port 21360
  User root
  IdentityFile ~/.ssh/flexchip_4090
  PreferredAuthentications publickey
  PasswordAuthentication no
  BatchMode yes
  ServerAliveInterval 30
  ServerAliveCountMax 6
  StrictHostKeyChecking accept-new
  UserKnownHostsFile C:/flexchip_ssh/flexchip_direct_known_hosts
```

Verification already passed:

```powershell
ssh flexchip-direct "hostname; whoami; cd /root/shared-nvme/flexchip/chiplet-RL && git status --short --branch"
scp -o BatchMode=yes C:\flexchip_ssh\flexchip_direct_known_hosts flexchip-direct:/tmp/flexchip_direct_known_hosts_test
```

Remote custom SSH service:

```text
container service port: 22222
platform external endpoint: 36.103.203.203:21360
sshd binary: /base/mambaforge/bin/sshd
config: /root/.ssh/sshd_config_flexchip_22222
host key: /root/.ssh/flexchip_ssh_host_ed25519_key
log: /root/.ssh/flexchip_sshd_22222.log
```

Do not delete the platform open-port mapping for service port `22222`. The earlier mapping for service port `2222` was wrong and should not be used.

If the direct SSH service stops during the same running container session, restart it from WebSSH or an existing shell:

```bash
pkill -f 'sshd_config_flexchip_22222' || true
/base/mambaforge/bin/sshd -t -f /root/.ssh/sshd_config_flexchip_22222
nohup bash -lc 'while true; do /base/mambaforge/bin/sshd -D -e -f /root/.ssh/sshd_config_flexchip_22222; sleep 3; done' > /root/.ssh/flexchip_sshd_22222.log 2>&1 &
```

Then verify:

```bash
ps -ef | grep -E '[s]shd.*sshd_config_flexchip_22222' || true
tail -n 30 /root/.ssh/flexchip_sshd_22222.log
```

Important limitation:

- The platform warning says released/stopped containers may lose system-disk data.
- This direct SSH route is configured for the current running container and open-port mapping.
- If the container is released or recreated, regenerate or reapply the custom sshd setup and update the external port.

Local SSH key generated:

```text
%USERPROFILE%\.ssh\flexchip_4090
%USERPROFILE%\.ssh\flexchip_4090.pub
```

Local SSH config entry was added:

```text
Host flexchip-4090
    HostName ssh.zw1.paratera.com
    Port 2222
    User root@ackcs-00gjgzip
    IdentityFile ~/.ssh/flexchip_4090
    ServerAliveInterval 30
    ServerAliveCountMax 6
    UpdateHostKeys no
```

Important caveat:

- The original Paratera gateway `ssh.zw1.paratera.com:2222` still showed password-only authentication.
- That gateway path is retained as fallback only.
- The working public-key route is the custom container SSH service through `flexchip-direct`.
- Windows SSH ControlMaster/multiplexing failed with `getsockname failed: Not a socket`.
- If `flexchip-direct` fails because the container was restarted or the open port changed, fall back temporarily to Paramiko/password, then restart the custom service.

Preferred remote command method for the next agent:

- Prefer `ssh flexchip-direct`; it has been verified with public-key auth.
- Use Paramiko password login only as fallback.
- Store the password only in the current PowerShell process environment.
- Read the password from `FLEXCHIP_REMOTE_PASSWORD`.
- Never persist the password to `.md`, scripts, git, logs, or prompts.
- The username must be exactly `root@ackcs-00gjgzip`.

Set the password for the current terminal session only:

```powershell
$env:FLEXCHIP_REMOTE_PASSWORD = Read-Host "Remote password"
```

Then run remote commands through Paramiko:

```powershell
@'
import os
import paramiko

HOST = "ssh.zw1.paratera.com"
PORT = 2222
USER = "root@ackcs-00gjgzip"
PASSWORD = os.environ["FLEXCHIP_REMOTE_PASSWORD"]

cmd = r"""
cd /root/shared-nvme/flexchip/chiplet-RL
date '+%F %T %Z'
hostname
nvidia-smi
git status --short --branch
"""

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(
    hostname=HOST,
    port=PORT,
    username=USER,
    password=PASSWORD,
    timeout=30,
    banner_timeout=30,
    auth_timeout=30,
)

stdin, stdout, stderr = client.exec_command(cmd, timeout=120)
print(stdout.read().decode("utf-8", errors="replace"))
err = stderr.read().decode("utf-8", errors="replace")
if err.strip():
    print("STDERR:", err)

client.close()
'@ | & "$env:USERPROFILE\Desktop\1\.venv_pyg_accel\Scripts\python.exe" -
```

Raw login form when not using the SSH config:

```powershell
ssh -p 2222 -l "root@ackcs-00gjgzip" ssh.zw1.paratera.com
```

For `scp`, prefer `-o User=...` because the username itself contains `@`:

```powershell
scp -P 2222 -o User=root@ackcs-00gjgzip -o UpdateHostKeys=no -o StrictHostKeyChecking=accept-new -r ssh.zw1.paratera.com:/remote/path C:\local\path
```

When checking Python training/export processes, avoid `grep`/`pgrep` self-matches. Prefer filtering `comm` to Python:

```bash
ps -eo pid,comm,etime,stat,pcpu,pmem,args | awk '$2 ~ /^python/ && /export_teacher_distillation_rollouts.py/ {print}'
```

One-line rule for remote work:

```text
Use ssh flexchip-direct for normal remote work. Use Paramiko with FLEXCHIP_REMOTE_PASSWORD only as fallback, and never write the password to disk.
```

## 6. Files Added Or Touched In This Stage

New research log:

```text
FLEXCHIP_STRESS_OFFLINE_RL_RESEARCH_LOG_2026-05-27.md
```

New exporter:

```text
fpc_preprocess/fpc_preprocess/export_teacher_distillation_rollouts.py
```

Remote inventory backup:

```text
remote_backups/remote_inventory_E_frozen_continue_20260527.txt
```

This handoff:

```text
FLEXCHIP_STRESS_OFFLINE_RL_AGENT_HANDOFF_2026-05-27.md
```

Local syntax check for the exporter passed:

```powershell
python -m py_compile .\fpc_preprocess\fpc_preprocess\export_teacher_distillation_rollouts.py
```

Local `--help` did not run because the Windows Python environment lacks `numpy`. That is an environment limitation; the remote venv should have the needed packages.

## 7. Teacher Distillation Exporter

Purpose:

- Read a frozen `MaskablePPO` checkpoint.
- Roll out the PPO teacher.
- Export compact per-step teacher supervision for future distillation.
- Write only a new dataset directory.
- Do not modify checkpoints.
- Do not run Abaqus.

Default output schema:

```text
manifest.json
episodes.jsonl
layouts.jsonl
shard_manifest.json
shards/rollout_shard_*.npz
summary.json
```

Compact step arrays include:

```text
episode_index
step_index
action
valid_action_count
selected_prob
selected_logprob
entropy
value
reward
done
topk_offsets
topk_actions
topk_probs
topk_logits
```

Design choice:

- Full 200x200 observations are not stored by default.
- Default `--obs-mode none` stores seed + action sequence so states can be reconstructed by replaying the environment.
- Optional `--obs-mode full` is only for tiny debugging exports because full observations are large.

## 8. Remote Smoke Export State

The exporter was uploaded to the remote repo:

```text
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/export_teacher_distillation_rollouts.py
```

The user reported that the 2-episode remote smoke command completed.

Remote smoke output path:

```text
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_smoke_20260527
```

Smoke command used:

```bash
REPO=/root/shared-nvme/flexchip/chiplet-RL
PY=$REPO/.venv_pyg_accel/bin/python
CKPT=$REPO/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/ppo_runs/v6_d_continue_1m_compare_20260526_112302/E_frozen_continue/models_phase1/fpc_v2_20260526_112309_resume/fpc_v2_final.zip
OUT=$REPO/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_smoke_20260527

"$PY" "$REPO/fpc_preprocess/fpc_preprocess/export_teacher_distillation_rollouts.py" \
  --model-path "$CKPT" \
  --out-dir "$OUT" \
  --num-episodes 2 \
  --seed-base 30000 \
  --policy-mode stochastic \
  --grid-size 200 \
  --device cuda \
  --top-k 128 \
  --enable-route-probe \
  --overwrite
```

Smoke verification result:

- The smoke output was fetched and inspected locally.
- `completed_episodes = 2`
- `failed_episodes = 0`
- `episodes = 2`
- `layouts = 2`
- `shards = 1`
- `steps = 224`
- `topk_entries = 28,694`
- Step counts, `done` flags, `topk_offsets`, and finite-value checks passed.

Suggested local backup destination:

```text
%USERPROFILE%\Desktop\1\remote_backups\distill_datasets\e_frozen_3m_teacher_smoke_20260527
```

Suggested fetch command:

```powershell
scp -P 2222 -o User=root@ackcs-00gjgzip -o UpdateHostKeys=no -o StrictHostKeyChecking=accept-new -r ssh.zw1.paratera.com:/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_smoke_20260527 "$env:USERPROFILE\Desktop\1\remote_backups\distill_datasets\"
```

If `scp` waits for a password, ask the user to type it once in the interactive PowerShell window.

## 8.1 Stoch64 Teacher Behavior Dataset

The first stable PPO teacher behavior dataset has been exported and validated.

Remote output:

```text
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_stoch64_20260527
```

Local backup:

```text
remote_backups/distill_datasets/e_frozen_3m_teacher_stoch64_20260527
```

Status file:

```text
remote_backups/e_frozen_3m_teacher_stoch64_20260527_paramiko_status.json
```

Runner helper:

```text
remote_backups/run_remote_teacher_export_stoch64_20260527.ps1
```

Validation summary:

```text
completed_episodes = 64
failed_episodes = 0
episodes = 64
layouts = 64
shards = 4
steps = 7,168
topk_entries = 918,229
done_count = 64
unique_layout_hashes = 64
```

Terminal metric ranges:

```text
hpwl_min_mean_max = 1138.6030780214128, 1251.9226712817622, 1414.1203432541151
route_score_min_mean_max = 0.20791226008617314, 0.3073409346846847, 0.3789659224441833
route_bad_tail_min_mean_max = 0.31880245960386033, 0.3354921544053745, 0.3758298321219266
route_constraint_violation_min_mean_max = 0.0, 0.0, 0.0
route_feasible_count = 63 / 64
```

One route-tail outlier is present:

```text
episode_index = 41
seed = 31041
layout_id = layout_teacher_000042
layout_hash = 613e048027f87e6a
route_bad_tail_score = 0.3758298321219266
route_feasible = false
```

Interpretation:

- Use all 64 episodes for the first behavior-prior distillation loader unless a strict feasible-only subset is required.
- For future stress-candidate selection, filter by route feasibility and exclude the outlier.

## 9. Current Pre-Abaqus Status After 2026-05-28 Run

This supersedes the older "build the first student loader" next action below.

Completed pre-Abaqus artifacts:

```text
replay validators:
fpc_preprocess/fpc_preprocess/distill_replay_utils.py

student distillation trainer:
fpc_preprocess/fpc_preprocess/train_student_distillation.py

paired rollout comparison:
fpc_preprocess/fpc_preprocess/compare_rollout_datasets.py

pre-Abaqus candidate selector:
fpc_preprocess/fpc_preprocess/select_preabaqus_candidates.py
```

Teacher replay validation:

```text
remote:
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_stoch64_20260527/replay_validation_full.json

local:
remote_backups/distill_datasets/e_frozen_3m_teacher_stoch64_20260527/replay_validation_full.json

status:
passed = true
episodes = 64
steps = 7168
```

Student checkpoint and training logs:

```text
remote:
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/student_distill_runs/e_frozen_3m_student_bc3_20260528_0138

local:
remote_backups/student_distill_runs/e_frozen_3m_student_bc3_20260528_0138
```

Key files:

```text
student_best.zip
student_final.zip
training_metrics.csv
training_summary.json
train.log
```

Training configuration:

```text
teacher init from E_frozen_continue 3M
epochs = 3
batch_size = 16
lr = 1e-5
dataset = e_frozen_3m_teacher_stoch64_20260527
```

Final validation metrics:

```text
val_loss = 3.195787344168831
val_nll = 2.6384769732153024
val_topk_ce = 2.229241491674067
val_invalid_mass = 0.0
val_top1_acc = 0.4793956043956044
val_top5_acc = 0.6840659340659341
val_top128_acc = 0.9004120879120879
```

Student rollout dataset:

```text
remote:
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_student_bc3_stoch64_20260528_0142

local:
remote_backups/distill_datasets/e_frozen_3m_student_bc3_stoch64_20260528_0142
```

Student replay validation:

```text
passed = true
episodes = 64
steps = 7168
```

Teacher vs student rollout eval:

```text
remote:
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/rollout_comparisons/teacher_vs_student_bc3_stoch64_20260528

local:
remote_backups/rollout_comparisons/teacher_vs_student_bc3_stoch64_20260528
```

Key paired metrics, `student - teacher`:

```text
paired_count = 64
mean_hpwl_delta = 0.9121548868514218
mean_route_score_delta = 0.001771200548374458
mean_route_bad_tail_delta = 0.0014333945809270401
student_better_hpwl_pairs = 30
student_better_route_score_pairs = 30
student_better_bad_tail_pairs = 28
teacher_feasible_student_infeasible = 1
```

Pre-Abaqus candidate pools:

```text
remote:
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/preabaqus_candidate_pools/e_frozen_teacher_student_bc3_stoch64_20260528

local:
remote_backups/preabaqus_candidate_pools/e_frozen_teacher_student_bc3_stoch64_20260528
```

Pool counts:

```text
tight = 27
balanced = 54
relaxed = 27
quarantine = 20
candidate_all_unique = 108
```

The candidate manifest records:

```text
status = pre_abaqus_only
stress_labels_present = false
abaqus_not_run = true
```

Recommended next real action:

1. Inspect `filter_summary.json` and decide first Abaqus batch size.
2. Build a mesh20 Abaqus job manifest from `candidate_all_unique.jsonl` or a smaller stratified subset.
3. Run mesh15 only as a spot-check/reference after the first mesh20 labels look healthy.

## 10. Older Immediate Actions, Now Mostly Completed

Step 1: build the first student distillation loader/trainer.

Use the validated stoch64 dataset:

```text
remote_backups/distill_datasets/e_frozen_3m_teacher_stoch64_20260527
```

The loader should reconstruct layout states from `(seed, action prefix)` and supervise against:

```text
action
selected_logprob
topk_actions
topk_probs
topk_logits
valid_action_count
```

Step 2: keep the old smoke checks available for regression.

Check remotely:

```bash
OUT=/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_smoke_20260527
find "$OUT" -maxdepth 3 -type f -printf "%TY-%Tm-%Td %TH:%TM %.10T@ %s %p\n" | sort
cat "$OUT/summary.json"
head -n 2 "$OUT/episodes.jsonl"
head -n 2 "$OUT/layouts.jsonl"
cat "$OUT/shard_manifest.json"
```

Step 2: inspect first NPZ shard.

Use the remote venv:

```bash
REPO=/root/shared-nvme/flexchip/chiplet-RL
PY=$REPO/.venv_pyg_accel/bin/python
OUT=$REPO/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_smoke_20260527

"$PY" - <<'PY'
from pathlib import Path
import numpy as np

out = Path("/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_smoke_20260527")
shards = sorted((out / "shards").glob("*.npz"))
print("shards", [p.name for p in shards])
data = np.load(shards[0])
for k in data.files:
    arr = data[k]
    print(k, arr.shape, arr.dtype, arr[:5] if arr.ndim == 1 else "")
PY
```

Step 3: only if smoke is valid, run a small 32 or 64 episode export.

Recommended first non-smoke output:

```text
/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_stoch64_20260527
```

Suggested command:

```bash
REPO=/root/shared-nvme/flexchip/chiplet-RL
PY=$REPO/.venv_pyg_accel/bin/python
CKPT=$REPO/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/ppo_runs/v6_d_continue_1m_compare_20260526_112302/E_frozen_continue/models_phase1/fpc_v2_20260526_112309_resume/fpc_v2_final.zip
OUT=$REPO/fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/distill_datasets/e_frozen_3m_teacher_stoch64_20260527

CUDA_VISIBLE_DEVICES=0 "$PY" "$REPO/fpc_preprocess/fpc_preprocess/export_teacher_distillation_rollouts.py" \
  --model-path "$CKPT" \
  --out-dir "$OUT" \
  --num-episodes 64 \
  --seed-base 31000 \
  --policy-mode stochastic \
  --grid-size 200 \
  --device cuda \
  --top-k 128 \
  --enable-route-probe
```

Step 4: after a valid small dataset, design the student loader/training script.

Initial student verification metrics:

```text
teacher selected-action negative log likelihood
top-k teacher distribution KL / cross entropy
student rollout legal rate
HPWL distribution
route_score distribution
bad_tail distribution
route feasibility
teacher/student action agreement on replayed states
```

## 11. Suggested Research Roadmap

MVP-0:

- Validate the rollout exporter.
- Produce a small compact distillation dataset.
- Confirm the dataset can replay environment states from seed + action prefix.

MVP-1:

- Train a student behavior prior from teacher rollouts.
- Evaluate student against teacher under deterministic and stochastic rollouts.
- Use no Abaqus yet.

MVP-2:

- Generate diverse final layouts from teacher/student policies.
- Apply legal, route, bad-tail, and configurable HPWL filters.
- Select a small candidate set for future Abaqus labels.

MVP-3:

- Use Abaqus labels to train stress surrogate / reliability critic.
- Validate with layout-grouped splits and tail retrieval.

MVP-4:

- Run conservative offline stress improvement.
- Keep BC/KL anchoring to the student/teacher behavior prior.
- Generate candidate layouts.
- Abaqus-validate final selected candidates.

## 12. Key Assumptions To Preserve

- The current PPO teacher is valuable and should not be discarded.
- HPWL threshold can be designed by experiment; it does not have to be globally minimal.
- Stress improvement should be evaluated under legal and routable constraints.
- Abaqus remains final validation, not a cheap training-loop oracle.
- Surrogate predictions are useful for ranking and weighting near the covered distribution, not for unlimited extrapolation.
- The first practical milestone is data plumbing and reproducibility, not stress optimization itself.
