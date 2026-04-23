param(
    [string]$AbaqusCmd = "abaqus",
    [int]$Cpus = 1,
    [int]$LayoutCount = 16,
    [int]$Limit = 0,
    [switch]$SkipPreflight,
    [switch]$SkipPrepare,
    [switch]$BuildManifestOnly
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"
$Layouts = Join-Path $PipelineRoot "inputs\layouts\layouts_v3hb_rl_offpolicy_reference_mesh15.jsonl"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"
$JobManifest = Join-Path $PipelineRoot "inputs\job_manifest\jobs_v3hb_rl_offpolicy_reference_mesh15.csv"
$PostprocessScript = Join-Path $CodeDir "postprocess_stress_results.py"
$RunAbaqus = Join-Path $CodeDir "run_abaqus_batch.py"
$BuildDataset = Join-Path $CodeDir "build_stress_dataset.py"
$Prepare = Join-Path $CodeDir "prepare_v3hb_rl_offpolicy_reference_mesh15.py"
$MaterializeScores = Join-Path $CodeDir "materialize_v3_ranking_scores.py"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_v3hb_rl_offpolicy_reference_mesh15_$Stamp.log"
$PrepareLog = Join-Path $LogsDir "prepare_v3hb_rl_offpolicy_reference_mesh15_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

function Invoke-OffPolicyReferenceMesh15 {
    param(
        [string]$PhaseName,
        [string]$OutName,
        [int]$RunLimit,
        [switch]$ManifestOnly
    )

    $OutRoot = Join-Path $PipelineRoot "runs\$OutName"
    $AggDir = Join-Path $PipelineRoot "aggregated\$OutName"
    $SolverWorkRoot = "C:\flexchip_abaqus_work\v3hb_rl_offpolicy\$OutName"
    $MeshLog = Join-Path $LogsDir "${OutName}_$Stamp.log"

    New-Item -ItemType Directory -Force -Path $OutRoot, $AggDir, $SolverWorkRoot | Out-Null

    Write-Host ""
    Write-Host "=== Running $PhaseName / $OutName (mesh15, layouts=$LayoutCount, limit=$RunLimit) ==="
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
    if ($RunLimit -gt 0) {
        $RunArgs += @("--limit", "$RunLimit")
    }
    if ($ManifestOnly) {
        $RunArgs += "--build-manifest-only"
    }

    & python @RunArgs 2>&1 | Tee-Object -FilePath $MeshLog -Append

    if ($ManifestOnly) {
        return
    }

    Write-Host "=== Aggregating $OutName ==="
    & python $BuildDataset --runs-root $OutRoot --out-dir $AggDir 2>&1 | Tee-Object -FilePath $MeshLog -Append

    $FailuresPath = Join-Path $AggDir "failures.csv"
    if (Test-Path $FailuresPath) {
        $LicenseFailures = @(Import-Csv $FailuresPath | Where-Object {
            ($_.error_code -match "license") -or ($_.error_message -match "License")
        })
        if ($LicenseFailures.Count -gt 0) {
            throw "Abaqus license checkout failed during $OutName. Stop before launching remaining mesh15 jobs."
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
        Write-Host "=== Preparing v3h-b RL/off-policy mesh15 reference inputs ==="
        & python $Prepare --pipeline-root $PipelineRoot --layout-count $LayoutCount 2>&1 |
            Tee-Object -FilePath $PrepareLog -Append
    }

    if ($BuildManifestOnly) {
        Invoke-OffPolicyReferenceMesh15 -PhaseName "manifest_only" -OutName "v3hb_rl_offpolicy_reference_mesh15" -RunLimit $Limit -ManifestOnly
    }
    else {
        if (-not $SkipPreflight) {
            Invoke-OffPolicyReferenceMesh15 -PhaseName "license_preflight" -OutName "_license_preflight_v3hb_rl_offpolicy_reference_mesh15" -RunLimit 1
        }
        Invoke-OffPolicyReferenceMesh15 -PhaseName "full_reference" -OutName "v3hb_rl_offpolicy_reference_mesh15" -RunLimit $Limit
    }

    Write-Host ""
    Write-Host "v3h-b RL/off-policy mesh15 reference sanity batch finished."
}
finally {
    Stop-Transcript | Out-Null
}
