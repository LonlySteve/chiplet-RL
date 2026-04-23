param(
    [string]$Sources = "random,rl_1m,rl_2m",
    [int]$NumLayoutsPerSource = 80,
    [int]$SeedBase = 42000,
    [string]$PolicyMode = "stochastic",
    [string]$RlDevice = "cpu",
    [string]$StressDevice = "cuda",
    [string]$CheckpointPaths = "",
    [string]$CheckpointLabels = "ckpt250k,ckpt500k,ckpt750k",
    [int]$NumLayoutsPerCheckpoint = 40,
    [string]$PerturbLayoutJsonl = "",
    [int]$NumPerturbations = 80,
    [int]$PerturbSeed = 12345,
    [int]$PerturbRadiusCells = 2,
    [int]$PerturbMaxComponents = 8,
    [double]$BalancedStdLambda = -0.5,
    [double]$HighRecallStdLambda = 2.05,
    [double]$HpwlWeight = 0.55,
    [double]$StressWeight = 0.45,
    [double]$HighRecallFilterQuantile = 0.90,
    [int]$NumAbaqusCandidates = 36,
    [int]$NumHighRiskControls = 8,
    [string]$LayoutJsonl = "",
    [string]$OutTag = "rl_offpolicy_v3hb_expanded_search",
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")

$Runner = Join-Path $CodeDir "run_v3hb_rl_offpolicy_loop.py"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"
$BundleGlob = Join-Path $PipelineRoot "bundles\surrogate_v3hb_focus015_lite_cuda_train42_split*_bundle"
$OutDir = Join-Path $PipelineRoot "analysis\$OutTag"
$LogsDir = Join-Path $PipelineRoot "logs"

$DefaultCheckpoints = @(
    (Join-Path $CodeDir "fpc_rl_models\fpc_v2_20260401_215309_resume\fpc_v2_250000_steps.zip"),
    (Join-Path $CodeDir "fpc_rl_models\fpc_v2_20260401_215309_resume\fpc_v2_500000_steps.zip"),
    (Join-Path $CodeDir "fpc_rl_models\fpc_v2_20260401_215309_resume\fpc_v2_750000_steps.zip")
)
if (-not $CheckpointPaths) {
    $CheckpointPaths = ($DefaultCheckpoints -join ",")
}
if (-not $PerturbLayoutJsonl) {
    $PerturbLayoutJsonl = Join-Path $PipelineRoot "analysis\rl_offpolicy_v3hb_balanced_recall\abaqus_sanity_candidates.jsonl"
}
if ($Smoke) {
    $Sources = "random"
    $NumLayoutsPerSource = 2
    $CheckpointPaths = $DefaultCheckpoints[0]
    $CheckpointLabels = "ckpt250k"
    $NumLayoutsPerCheckpoint = 1
    $NumPerturbations = 2
    $NumAbaqusCandidates = 4
    $NumHighRiskControls = 1
    $OutTag = "${OutTag}_smoke"
    $OutDir = Join-Path $PipelineRoot "analysis\$OutTag"
}

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3hb_rl_offpolicy_expanded_search_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

try {
    Write-Host "=== Running v3h-b expanded RL/off-policy candidate search ==="
    Write-Host "sources=$Sources"
    Write-Host "num_layouts_per_source=$NumLayoutsPerSource"
    Write-Host "checkpoint_paths=$CheckpointPaths"
    Write-Host "num_layouts_per_checkpoint=$NumLayoutsPerCheckpoint"
    Write-Host "perturb_layout_jsonl=$PerturbLayoutJsonl"
    Write-Host "num_perturbations=$NumPerturbations"
    Write-Host "balanced_scorer=mean + ($BalancedStdLambda) * std"
    Write-Host "high_recall_scorer=mean + ($HighRecallStdLambda) * std"
    Write-Host "high_recall_filter_quantile=$HighRecallFilterQuantile"
    Write-Host "out_dir=$OutDir"

    $ArgsList = @(
        $Runner,
        "--sources", $Sources,
        "--num-layouts-per-source", "$NumLayoutsPerSource",
        "--seed-base", "$SeedBase",
        "--policy-mode", $PolicyMode,
        "--rl-device", $RlDevice,
        "--stress-device", $StressDevice,
        "--checkpoint-paths", $CheckpointPaths,
        "--checkpoint-labels", $CheckpointLabels,
        "--num-layouts-per-checkpoint", "$NumLayoutsPerCheckpoint",
        "--perturb-layout-jsonl", $PerturbLayoutJsonl,
        "--num-perturbations", "$NumPerturbations",
        "--perturb-seed", "$PerturbSeed",
        "--perturb-radius-cells", "$PerturbRadiusCells",
        "--perturb-max-components", "$PerturbMaxComponents",
        "--bundle-glob", $BundleGlob,
        "--loads", $Loads,
        "--balanced-std-lambda", "$BalancedStdLambda",
        "--high-recall-std-lambda", "$HighRecallStdLambda",
        "--hpwl-weight", "$HpwlWeight",
        "--stress-weight", "$StressWeight",
        "--high-recall-filter-quantile", "$HighRecallFilterQuantile",
        "--num-abaqus-candidates", "$NumAbaqusCandidates",
        "--num-high-risk-controls", "$NumHighRiskControls",
        "--out-dir", $OutDir
    )
    if ($LayoutJsonl) {
        $ArgsList += @("--layout-jsonl", $LayoutJsonl)
    }

    & python @ArgsList
    Write-Host "v3h-b expanded RL/off-policy candidate search finished."
}
finally {
    Stop-Transcript | Out-Null
}
