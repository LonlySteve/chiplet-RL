param(
    [int]$Timesteps = 4096,
    [int]$Seed = 42,
    [int]$NSteps = 512,
    [int]$BatchSize = 128,
    [double]$Lr = 3e-5,
    [string]$Device = "cpu",
    [string]$StressProbeDevice = "cuda",
    [double]$StressRewardWeight = 0.04,
    [double]$StressRewardReference = 0.35,
    [double]$StressRewardClip = 2.0,
    [double]$HighRecallPenaltyWeight = 0.05,
    [int]$EvalLayouts = 12,
    [switch]$ForceTrain,
    [switch]$ForceProbe,
    [switch]$StreamOutput
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"
$Runner = Join-Path $CodeDir "run_v3hb_online_ppo_stress_reward_smoke.py"
$AnalysisRoot = Join-Path $PipelineRoot "analysis\rl_online_ppo_v3hb_stress_reward_smoke"
$Resume = Join-Path $CodeDir "fpc_rl_models\fpc_v2_20260401_215309_resume\fpc_v2_final.zip"
$BundleGlob = Join-Path $PipelineRoot "bundles\surrogate_v3hb_focus015_lite_cuda_train42_split*_bundle"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3hb_online_ppo_stress_reward_smoke_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

try {
    Write-Host "=== Running v3h-b online PPO stress-reward smoke ==="
    Write-Host "timesteps=$Timesteps"
    Write-Host "resume=$Resume"
    Write-Host "analysis_root=$AnalysisRoot"
    Write-Host "stress_reward_weight=$StressRewardWeight"
    Write-Host "high_recall_penalty_weight=$HighRecallPenaltyWeight"

    $ArgsList = @(
        $Runner,
        "--analysis-root", $AnalysisRoot,
        "--resume", $Resume,
        "--timesteps", "$Timesteps",
        "--seed", "$Seed",
        "--n-steps", "$NSteps",
        "--batch-size", "$BatchSize",
        "--lr", "$Lr",
        "--device", $Device,
        "--stress-probe-device", $StressProbeDevice,
        "--bundle-glob", $BundleGlob,
        "--loads", $Loads,
        "--stress-reward-weight", "$StressRewardWeight",
        "--stress-reward-reference", "$StressRewardReference",
        "--stress-reward-clip", "$StressRewardClip",
        "--high-recall-penalty-weight", "$HighRecallPenaltyWeight",
        "--eval-layouts", "$EvalLayouts"
    )
    if ($ForceTrain) {
        $ArgsList += "--force-train"
    }
    if ($ForceProbe) {
        $ArgsList += "--force-probe"
    }
    if ($StreamOutput) {
        $ArgsList += "--stream-output"
    }

    & python @ArgsList
    Write-Host "v3h-b online PPO stress-reward smoke finished."
}
finally {
    Stop-Transcript | Out-Null
}
