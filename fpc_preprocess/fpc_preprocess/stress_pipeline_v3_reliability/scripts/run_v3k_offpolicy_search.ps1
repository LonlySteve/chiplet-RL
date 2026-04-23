param(
    [string]$PpoAnalysisTag = "ppo100k_v3k_stress_basin",
    [string]$OutTag = "rl_offpolicy_v3k_longer_ppo100k_search",
    [string]$Sources = "random,rl_2m",
    [int]$NumLayoutsPerSource = 80,
    [int]$SeedBase = 62000,
    [string]$PolicyMode = "stochastic",
    [string]$RlDevice = "cpu",
    [string]$StressDevice = "cuda",
    [int]$NumLayoutsPerCheckpoint = 80,
    [double]$BalancedStdLambda = -0.5,
    [double]$HighRecallStdLambda = 2.05,
    [double]$HpwlWeight = 0.55,
    [double]$StressWeight = 0.45,
    [double]$HighRecallFilterQuantile = 0.90,
    [int]$NumAbaqusCandidates = 48,
    [int]$NumHighRiskControls = 8,
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"
$Runner = Join-Path $CodeDir "run_v3hb_rl_offpolicy_loop.py"
$AnchorPrep = Join-Path $CodeDir "prepare_v3k_anchor_layouts.py"
$Selector = Join-Path $CodeDir "select_v3k_longer_ppo_candidates.py"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"
$BundleGlob = Join-Path $PipelineRoot "bundles\surrogate_v3hb_focus015_lite_cuda_train42_split*_bundle"
$OutDir = Join-Path $PipelineRoot "analysis\$OutTag"
$PpoManifest = Join-Path $PipelineRoot "analysis\$PpoAnalysisTag\v3k_ppo_training_manifest.json"
$AnchorLayouts = Join-Path $PipelineRoot "inputs\layouts\layouts_v3k_baseline_anchors.jsonl"

if ($Smoke) {
    $Sources = "random"
    $NumLayoutsPerSource = 3
    $NumLayoutsPerCheckpoint = 2
    $NumAbaqusCandidates = 8
    $NumHighRiskControls = 2
    $OutTag = "${OutTag}_smoke"
    $OutDir = Join-Path $PipelineRoot "analysis\$OutTag"
}

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3k_offpolicy_search_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

try {
    Write-Host "=== Preparing v3k baseline anchors ==="
    & python $AnchorPrep

    if (-not (Test-Path $PpoManifest)) {
        throw "Missing v3k PPO training manifest: $PpoManifest. Run run_v3k_longer_ppo_treatment.ps1 first."
    }
    $Manifest = Get-Content -Path $PpoManifest -Raw -Encoding UTF8 | ConvertFrom-Json
    $Completed = @($Manifest.models | Where-Object { $_.status -eq "completed" -and $_.model_path })
    if ($Completed.Count -lt 1) {
        throw "No completed v3k PPO models found in manifest: $PpoManifest"
    }

    $CheckpointPaths = ($Completed | ForEach-Object { $_.model_path }) -join ","
    $CheckpointLabels = ($Completed | ForEach-Object { $_.label }) -join ","

    Write-Host "=== Running v3k longer-PPO off-policy candidate search ==="
    Write-Host "ppo_manifest=$PpoManifest"
    Write-Host "checkpoint_paths=$CheckpointPaths"
    Write-Host "checkpoint_labels=$CheckpointLabels"
    Write-Host "sources=$Sources"
    Write-Host "num_layouts_per_source=$NumLayoutsPerSource"
    Write-Host "num_layouts_per_checkpoint=$NumLayoutsPerCheckpoint"
    Write-Host "anchors=$AnchorLayouts"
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
        "--layout-jsonl", $AnchorLayouts,
        "--allow-duplicates",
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

    & python @ArgsList

    Write-Host "=== Applying v3k 48-layout candidate selector ==="
    & python $Selector --analysis-tag $OutTag --num-candidates $NumAbaqusCandidates --num-high-risk-controls $NumHighRiskControls

    Write-Host "v3k longer-PPO off-policy search finished."
}
finally {
    Stop-Transcript | Out-Null
}
