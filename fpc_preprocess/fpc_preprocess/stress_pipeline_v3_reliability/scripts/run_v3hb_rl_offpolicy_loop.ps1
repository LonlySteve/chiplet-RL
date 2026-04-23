param(
    [string]$Sources = "random,rl_2m",
    [int]$NumLayoutsPerSource = 40,
    [int]$SeedBase = 32000,
    [string]$PolicyMode = "stochastic",
    [string]$RlDevice = "cpu",
    [string]$StressDevice = "cuda",
    [double]$BalancedStdLambda = -0.5,
    [double]$HighRecallStdLambda = 2.05,
    [double]$HpwlWeight = 0.55,
    [double]$StressWeight = 0.45,
    [double]$HighRecallFilterQuantile = 0.90,
    [int]$NumAbaqusCandidates = 24,
    [int]$NumHighRiskControls = 6,
    [string]$LayoutJsonl = "",
    [string]$OutTag = "rl_offpolicy_v3hb_balanced_recall"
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

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3hb_rl_offpolicy_loop_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

try {
    Write-Host "=== Running v3h-b RL/off-policy candidate loop ==="
    Write-Host "sources=$Sources"
    Write-Host "num_layouts_per_source=$NumLayoutsPerSource"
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
    Write-Host "v3h-b RL/off-policy candidate loop finished."
}
finally {
    Stop-Transcript | Out-Null
}
