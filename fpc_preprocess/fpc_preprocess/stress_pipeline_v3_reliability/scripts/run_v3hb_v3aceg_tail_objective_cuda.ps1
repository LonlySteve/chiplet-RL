param(
    [int]$Epochs = 80,
    [int]$BatchSize = 64,
    [string]$SplitSeeds = "11,17,23,29,31,37,41,43,47,53",
    [string]$AnalysisTag = "surrogate_v3hb_v3aceg_focus015_push_cuda",
    [string]$RunPrefix = "surrogate_v3hb_v3aceg_focus015_push_cuda",
    [int]$TailLayoutTopK = 15,
    [double]$TailLayoutSampleWeight = 1.5,
    [double]$HardLayoutWeight = 2.0,
    [string]$HardLayoutWeightMap = "layout_v3a_000035:3.0,layout_v3e_000012:3.0,layout_v3g_000010:3.0,layout_v3g_000015:6.0",
    [double]$TailPairwiseLossWeight = 1.0,
    [double]$TailListwiseLossWeight = 0.0,
    [double]$TailTopKLossWeight = 3.0,
    [double]$TailListwiseTemperature = 0.08,
    [double]$TailTopKMargin = 0.03,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"

$DatasetDir = Join-Path $PipelineRoot "surrogate_dataset_region_rank_v3aceg_mesh20"
$Layouts = Join-Path $PipelineRoot "inputs\layouts\layouts_v3aceg_mix510.jsonl"
$Mesh20Scores = Join-Path $PipelineRoot "aggregated\v3aceg_mesh20\scores\layout_region_score_v3.csv"
$Mesh15Scores = Join-Path $PipelineRoot "aggregated\v3g_reference_mesh15\scores\layout_region_score_v3.csv"
$AnalysisDir = Join-Path $PipelineRoot "analysis\$AnalysisTag"
$RankingsDir = Join-Path $AnalysisDir "rankings"
$EvalScript = Join-Path $CodeDir "evaluate_surrogate_v3b_stability.py"
$EnsembleScript = Join-Path $CodeDir "build_surrogate_ensemble_mean.py"
$AggregationScript = Join-Path $CodeDir "evaluate_surrogate_ensemble_aggregation_sensitivity.py"

$HardLayoutIds = "layout_v3a_000035,layout_v3e_000012,layout_v3g_000010,layout_v3g_000015"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3hb_v3aceg_tail_objective_cuda_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

try {
    Write-Host "=== Running v3h-b/v3aceg CUDA tail-objective stability ==="
    Write-Host "dataset=$DatasetDir"
    Write-Host "analysis=$AnalysisDir"
    Write-Host "split_seeds=$SplitSeeds"
    Write-Host "hard_layout_weight_map=$HardLayoutWeightMap"

    $EvalArgs = @(
        $EvalScript,
        "--pipeline-root", $PipelineRoot,
        "--analysis-tag", $AnalysisTag,
        "--run-prefix", $RunPrefix,
        "--dataset-dir", $DatasetDir,
        "--layouts", $Layouts,
        "--mesh20-layout-scores", $Mesh20Scores,
        "--mesh15-layout-scores", $Mesh15Scores,
        "--split-seeds", $SplitSeeds,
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
        "--selection-metric", "auto",
        "--high-tail-target", "region_stress_rank_combo_load_percentile",
        "--high-tail-threshold", "0.8",
        "--high-tail-weight", "2.5",
        "--tail-layout-top-k", "$TailLayoutTopK",
        "--tail-layout-sample-weight", "$TailLayoutSampleWeight",
        "--hard-layout-ids", $HardLayoutIds,
        "--hard-layout-weight", "$HardLayoutWeight",
        "--hard-layout-weight-map", $HardLayoutWeightMap,
        "--tail-pairwise-loss-weight", "$TailPairwiseLossWeight",
        "--tail-listwise-loss-weight", "$TailListwiseLossWeight",
        "--tail-topk-loss-weight", "$TailTopKLossWeight",
        "--tail-listwise-temperature", "$TailListwiseTemperature",
        "--tail-topk-margin", "$TailTopKMargin"
    )
    if ($Force) {
        $EvalArgs += "--force"
    }
    & python @EvalArgs

    Write-Host "=== Building v3h-b CUDA ensemble mean summary ==="
    & python $EnsembleScript `
        --rankings-dir $RankingsDir `
        --pattern "*_ranking.csv" `
        --out-dir $AnalysisDir `
        --mesh20-layout-scores $Mesh20Scores `
        --mesh15-layout-scores $Mesh15Scores `
        --label "Surrogate V3H-B V3ACEG Tail Objective CUDA Ensemble Mean"

    Write-Host "=== Evaluating v3h-b ensemble aggregation sensitivity ==="
    & python $AggregationScript `
        --ensemble-ranking (Join-Path $AnalysisDir "ensemble_mean_ranking.csv") `
        --out-dir $AnalysisDir `
        --mesh20-layout-scores $Mesh20Scores `
        --mesh15-layout-scores $Mesh15Scores `
        "--lambdas=-1,-0.5,0,0.25,0.5,0.75,1,1.5,2"

    Write-Host "v3h-b/v3aceg CUDA tail-objective training finished."
}
finally {
    Stop-Transcript | Out-Null
}

