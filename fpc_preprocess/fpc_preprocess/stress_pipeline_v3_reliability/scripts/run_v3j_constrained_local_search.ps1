param(
    [int]$NumPerturbations = 480,
    [int]$PerturbSeed = 54100,
    [int]$PerturbRadiusCells = 2,
    [int]$PerturbMaxComponents = 4,
    [string]$StressDevice = "cuda",
    [double]$BalancedStdLambda = -0.5,
    [double]$HighRecallStdLambda = 2.05,
    [double]$HpwlWeight = 0.40,
    [double]$StressWeight = 0.60,
    [double]$HighRecallFilterQuantile = 0.90,
    [int]$NumAbaqusCandidates = 42,
    [int]$NumHighRiskControls = 6,
    [string]$SeedLayoutJsonl = "",
    [string]$OutTag = "rl_offpolicy_v3j_constrained_local_000031",
    [switch]$SkipPrepare,
    [switch]$SkipSelect
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$Runner = Join-Path $CodeDir "run_v3hb_rl_offpolicy_loop.py"
$PrepareSeeds = Join-Path $CodeDir "prepare_v3j_constrained_local_seeds.py"
$SelectCandidates = Join-Path $CodeDir "select_v3j_constrained_candidates.py"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"
$BundleGlob = Join-Path $PipelineRoot "bundles\surrogate_v3hb_focus015_lite_cuda_train42_split*_bundle"
$OutDir = Join-Path $PipelineRoot "analysis\$OutTag"
$LogsDir = Join-Path $PipelineRoot "logs"

if (-not $SeedLayoutJsonl) {
    $SeedLayoutJsonl = Join-Path $PipelineRoot "inputs\layouts\layouts_v3j_constrained_local_seeds.jsonl"
}

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3j_constrained_local_search_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

try {
    if (-not $SkipPrepare) {
        Write-Host "=== Preparing v3j constrained-local weighted anchor seed pool ==="
        & python $PrepareSeeds --pipeline-root $PipelineRoot
        if ($LASTEXITCODE -ne 0) {
            throw "v3j seed preparation failed with exit code $LASTEXITCODE"
        }
    }

    Write-Host "=== Running v3j constrained-local surrogate/off-policy search ==="
    Write-Host "seed_layout_jsonl=$SeedLayoutJsonl"
    Write-Host "num_perturbations=$NumPerturbations"
    Write-Host "perturb_radius_cells=$PerturbRadiusCells"
    Write-Host "perturb_max_components=$PerturbMaxComponents"
    Write-Host "stress_device=$StressDevice"
    Write-Host "out_dir=$OutDir"

    & python $Runner `
        --sources none `
        --checkpoint-paths none `
        --checkpoint-labels none `
        --layout-jsonl $SeedLayoutJsonl `
        --perturb-layout-jsonl $SeedLayoutJsonl `
        --num-perturbations "$NumPerturbations" `
        --perturb-seed "$PerturbSeed" `
        --perturb-radius-cells "$PerturbRadiusCells" `
        --perturb-max-components "$PerturbMaxComponents" `
        --bundle-glob $BundleGlob `
        --loads $Loads `
        --stress-device $StressDevice `
        --balanced-std-lambda "$BalancedStdLambda" `
        --high-recall-std-lambda "$HighRecallStdLambda" `
        --hpwl-weight "$HpwlWeight" `
        --stress-weight "$StressWeight" `
        --high-recall-filter-quantile "$HighRecallFilterQuantile" `
        --num-abaqus-candidates "$NumAbaqusCandidates" `
        --num-high-risk-controls "$NumHighRiskControls" `
        --out-dir $OutDir
    if ($LASTEXITCODE -ne 0) {
        throw "v3j constrained-local search failed with exit code $LASTEXITCODE"
    }

    if (-not $SkipSelect) {
        Write-Host "=== Selecting v3j constrained-local multi-bucket Abaqus candidates ==="
        & python $SelectCandidates `
            --pipeline-root $PipelineRoot `
            --analysis-tag $OutTag `
            --num-candidates "$NumAbaqusCandidates" `
            --num-high-risk-controls "$NumHighRiskControls"
        if ($LASTEXITCODE -ne 0) {
            throw "v3j constrained-local candidate selection failed with exit code $LASTEXITCODE"
        }
    }

    Write-Host "v3j constrained-local surrogate/off-policy search finished."
}
finally {
    Stop-Transcript | Out-Null
}
