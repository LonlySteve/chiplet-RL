param(
    [string]$AbaqusCmd = "abaqus",
    [int]$Cpus = 1,
    [int]$Limit = 0,
    [switch]$SkipPreflight,
    [switch]$SkipPrepare
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"
$Layouts = Join-Path $PipelineRoot "inputs\layouts\layouts_v3e_active120.jsonl"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"
$JobManifest = Join-Path $PipelineRoot "inputs\job_manifest\jobs_v3e_mesh20.csv"
$PostprocessScript = Join-Path $CodeDir "postprocess_stress_results.py"
$RunAbaqus = Join-Path $CodeDir "run_abaqus_batch.py"
$BuildDataset = Join-Path $CodeDir "build_stress_dataset.py"
$Prepare = Join-Path $CodeDir "prepare_v3d_reliability_and_v3e.py"
$MaterializeScores = Join-Path $CodeDir "materialize_v3_ranking_scores.py"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3e_mesh20_batch_$Stamp.log"
$PrepareLog = Join-Path $LogsDir "prepare_v3e_mesh20_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

function Invoke-V3eMesh20 {
    param(
        [string]$PhaseName,
        [string]$OutName,
        [int]$RunLimit
    )

    $OutRoot = Join-Path $PipelineRoot "runs\$OutName"
    $AggDir = Join-Path $PipelineRoot "aggregated\$OutName"
    $SolverWorkRoot = "C:\flexchip_abaqus_work\v3e\$OutName"
    $MeshLog = Join-Path $LogsDir "${OutName}_$Stamp.log"

    New-Item -ItemType Directory -Force -Path $OutRoot, $AggDir, $SolverWorkRoot | Out-Null

    Write-Host ""
    Write-Host "=== Running $PhaseName / $OutName (mesh20, limit=$RunLimit) ==="
    Write-Host "layouts=$Layouts"
    Write-Host "loads=$Loads"
    Write-Host "job_manifest=$JobManifest"
    Write-Host "out_root=$OutRoot"
    Write-Host "solver_work_root=$SolverWorkRoot"

    $RunArgs = @(
        $RunAbaqus,
        "--layouts", $Layouts,
        "--loads", $Loads,
        "--job-manifest", $JobManifest,
        "--out-root", $OutRoot,
        "--material-version", "02_layered",
        "--mesh-version", "v3_mesh20",
        "--builder-mode", "built_in_layered_shell",
        "--abaqus-cmd", $AbaqusCmd,
        "--cpus", "$Cpus",
        "--solver-timeout-s", "1800",
        "--post-timeout-s", "300",
        "--solver-work-root", $SolverWorkRoot,
        "--mesh-size-mm", "2.0",
        "--base-substrate-thickness-mm", "0.10",
        "--bend-scale", "0.02",
        "--step-initial-inc", "0.05",
        "--step-total-time", "1.0",
        "--step-min-inc", "1e-06",
        "--step-max-inc", "0.05",
        "--step-stabilize-dissipation", "2e-04",
        "--postprocess-script", $PostprocessScript,
        "--resume"
    )
    if ($RunLimit -gt 0) {
        $RunArgs += @("--limit", "$RunLimit")
    }

    & python @RunArgs 2>&1 | Tee-Object -FilePath $MeshLog -Append

    Write-Host "=== Aggregating $OutName ==="
    & python $BuildDataset --runs-root $OutRoot --out-dir $AggDir 2>&1 | Tee-Object -FilePath $MeshLog -Append

    $FailuresPath = Join-Path $AggDir "failures.csv"
    if (Test-Path $FailuresPath) {
        $LicenseFailures = @(Import-Csv $FailuresPath | Where-Object {
            ($_.error_code -match "license") -or ($_.error_message -match "License")
        })
        if ($LicenseFailures.Count -gt 0) {
            throw "Abaqus license checkout failed during $OutName. Stop before launching remaining v3e jobs."
        }
    }

    $ResponsesPath = Join-Path $AggDir "responses.csv"
    $ScoresDir = Join-Path $AggDir "scores"
    if (Test-Path $ResponsesPath) {
        Write-Host "=== Materializing v3 ranking scores for $OutName ==="
        & python $MaterializeScores --responses $ResponsesPath --out-dir $ScoresDir 2>&1 | Tee-Object -FilePath $MeshLog -Append
    }
}

try {
    if (-not $SkipPrepare) {
        Write-Host "=== Preparing v3e active-learning inputs and mesh20 manifest ==="
        & python $Prepare --pipeline-root $PipelineRoot --skip-baseline --skip-reference 2>&1 |
            Tee-Object -FilePath $PrepareLog -Append
    }

    if (-not $SkipPreflight) {
        Invoke-V3eMesh20 -PhaseName "license_preflight" -OutName "_license_preflight_v3e_mesh20" -RunLimit 1
    }
    Invoke-V3eMesh20 -PhaseName "full_batch" -OutName "v3e_mesh20" -RunLimit $Limit
    Write-Host ""
    Write-Host "v3e mesh20 batch finished."
}
finally {
    Stop-Transcript | Out-Null
}
