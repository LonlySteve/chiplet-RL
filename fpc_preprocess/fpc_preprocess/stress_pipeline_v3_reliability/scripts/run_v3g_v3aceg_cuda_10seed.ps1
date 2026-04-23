param(
    [int]$Epochs = 80,
    [int]$BatchSize = 64,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"
$AnalysisTag = "surrogate_v3g_v3aceg_high_tail_stability_cuda"
$RunPrefix = "surrogate_v3g_v3aceg_high_tail_cuda"

$DatasetDir = Join-Path $PipelineRoot "surrogate_dataset_region_rank_v3aceg_mesh20"
$Layouts = Join-Path $PipelineRoot "inputs\layouts\layouts_v3aceg_mix510.jsonl"
$Mesh20Scores = Join-Path $PipelineRoot "aggregated\v3aceg_mesh20\scores\layout_region_score_v3.csv"
$Mesh15Scores = Join-Path $PipelineRoot "aggregated\v3g_reference_mesh15\scores\layout_region_score_v3.csv"
$AnalysisDir = Join-Path $PipelineRoot "analysis\$AnalysisTag"
$RankingsDir = Join-Path $AnalysisDir "rankings"
$EvalScript = Join-Path $CodeDir "evaluate_surrogate_v3b_stability.py"
$EnsembleScript = Join-Path $CodeDir "build_surrogate_ensemble_mean.py"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3g_v3aceg_cuda_10seed_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

try {
    Write-Host "=== Running v3g/v3aceg CUDA 10-seed stability ==="
    Write-Host "dataset=$DatasetDir"
    Write-Host "analysis=$AnalysisDir"

    $EvalArgs = @(
        $EvalScript,
        "--pipeline-root", $PipelineRoot,
        "--analysis-tag", $AnalysisTag,
        "--run-prefix", $RunPrefix,
        "--dataset-dir", $DatasetDir,
        "--layouts", $Layouts,
        "--mesh20-layout-scores", $Mesh20Scores,
        "--mesh15-layout-scores", $Mesh15Scores,
        "--split-seeds", "11,17,23,29,31,37,41,43,47,53",
        "--train-seed", "42",
        "--epochs", "$Epochs",
        "--batch-size", "$BatchSize",
        "--device", "cuda",
        "--val-layouts", "20",
        "--test-layouts", "20",
        "--min-train-layouts", "80",
        "--ranking-loss-weight", "1.0",
        "--regression-loss-weight", "1.0",
        "--ranking-gap-floor", "5e-4",
        "--high-tail-target", "region_stress_rank_combo_load_percentile",
        "--high-tail-threshold", "0.8",
        "--high-tail-weight", "2.5"
    )
    if ($Force) {
        $EvalArgs += "--force"
    }
    & python @EvalArgs

    Write-Host "=== Building CUDA ensemble mean summary ==="
    & python $EnsembleScript `
        --rankings-dir $RankingsDir `
        --pattern "*_ranking.csv" `
        --out-dir $AnalysisDir `
        --mesh20-layout-scores $Mesh20Scores `
        --mesh15-layout-scores $Mesh15Scores `
        --label "Surrogate V3G V3ACEG CUDA Ensemble Mean"

    Write-Host "v3g/v3aceg CUDA 10-seed training finished."
}
finally {
    Stop-Transcript | Out-Null
}
