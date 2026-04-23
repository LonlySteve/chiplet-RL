param(
    [string]$AbaqusCmd = "abaqus",
    [int]$Cpus = 1,
    [int]$LayoutCount = 18,
    [int]$Limit = 0
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"
$Layouts = Join-Path $PipelineRoot "inputs\layouts\layouts_v3a_mesh15_spotcheck.jsonl"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"
$JobManifest = Join-Path $PipelineRoot "inputs\job_manifest\jobs_v3a_mesh15_spotcheck.csv"
$PostprocessScript = Join-Path $CodeDir "postprocess_stress_results.py"
$RunAbaqus = Join-Path $CodeDir "run_abaqus_batch.py"
$BuildDataset = Join-Path $CodeDir "build_stress_dataset.py"
$MaterializeScores = Join-Path $CodeDir "materialize_v3_ranking_scores.py"
$SelectSpotchecks = Join-Path $CodeDir "select_v3a_mesh15_spotchecks.py"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3a_mesh15_spotcheck_$Stamp.log"
$SelectionLog = Join-Path $LogsDir "select_v3a_mesh15_spotcheck_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

try {
    Write-Host "=== Selecting v3a mesh15 spot-check layouts ==="
    & python $SelectSpotchecks --pipeline-root $PipelineRoot --layout-count $LayoutCount 2>&1 | Tee-Object -FilePath $SelectionLog -Append

    $OutRoot = Join-Path $PipelineRoot "runs\v3a_mesh15_spotcheck"
    $AggDir = Join-Path $PipelineRoot "aggregated\v3a_mesh15_spotcheck"
    $SolverWorkRoot = "C:\flexchip_abaqus_work\v3a\v3a_mesh15_spotcheck"
    $MeshLog = Join-Path $LogsDir "v3a_mesh15_spotcheck_$Stamp.log"

    New-Item -ItemType Directory -Force -Path $OutRoot, $AggDir, $SolverWorkRoot | Out-Null

    Write-Host ""
    Write-Host "=== Running v3a mesh15 spot-check (layouts=$LayoutCount, limit=$Limit) ==="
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
        "--mesh-version", "v3_mesh15",
        "--builder-mode", "built_in_layered_shell",
        "--abaqus-cmd", $AbaqusCmd,
        "--cpus", "$Cpus",
        "--solver-timeout-s", "1800",
        "--post-timeout-s", "300",
        "--solver-work-root", $SolverWorkRoot,
        "--mesh-size-mm", "1.5",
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
    if ($Limit -gt 0) {
        $RunArgs += @("--limit", "$Limit")
    }

    & python @RunArgs 2>&1 | Tee-Object -FilePath $MeshLog -Append

    Write-Host "=== Aggregating v3a mesh15 spot-check ==="
    & python $BuildDataset --runs-root $OutRoot --out-dir $AggDir 2>&1 | Tee-Object -FilePath $MeshLog -Append

    $ResponsesPath = Join-Path $AggDir "responses.csv"
    $ScoresDir = Join-Path $AggDir "scores"
    if (Test-Path $ResponsesPath) {
        Write-Host "=== Materializing v3 ranking scores for v3a mesh15 spot-check ==="
        & python $MaterializeScores --responses $ResponsesPath --out-dir $ScoresDir 2>&1 | Tee-Object -FilePath $MeshLog -Append
    }

    Write-Host ""
    Write-Host "v3a mesh15 spot-check finished."
}
finally {
    Stop-Transcript | Out-Null
}
