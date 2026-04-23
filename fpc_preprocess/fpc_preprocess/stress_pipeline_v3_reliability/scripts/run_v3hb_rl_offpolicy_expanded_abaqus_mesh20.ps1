param(
    [string]$AbaqusCmd = "abaqus",
    [int]$Cpus = 1,
    [int]$Limit = 0,
    [string]$AnalysisTag = "rl_offpolicy_v3hb_expanded_search",
    [string]$OutName = "v3hb_rl_offpolicy_expanded_mesh20",
    [switch]$SkipPreflight,
    [switch]$BuildManifestOnly
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"

$Layouts = Join-Path $PipelineRoot "analysis\$AnalysisTag\abaqus_sanity_candidates.jsonl"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"
$JobManifest = Join-Path $PipelineRoot "inputs\job_manifest\jobs_${OutName}.csv"
$PostprocessScript = Join-Path $CodeDir "postprocess_stress_results.py"
$RunAbaqus = Join-Path $CodeDir "run_abaqus_batch.py"
$BuildDataset = Join-Path $CodeDir "build_stress_dataset.py"
$MaterializeScores = Join-Path $CodeDir "materialize_v3_ranking_scores.py"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_${OutName}_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

function Invoke-ExpandedOffPolicyMesh20 {
    param(
        [string]$PhaseName,
        [string]$RunOutName,
        [int]$RunLimit,
        [switch]$ManifestOnly
    )

    $OutRoot = Join-Path $PipelineRoot "runs\$RunOutName"
    $AggDir = Join-Path $PipelineRoot "aggregated\$RunOutName"
    $SolverWorkRoot = "C:\flexchip_abaqus_work\v3hb_rl_offpolicy_expanded\$RunOutName"
    $MeshLog = Join-Path $LogsDir "${RunOutName}_$Stamp.log"

    if (-not (Test-Path $Layouts)) {
        throw "Missing expanded off-policy Abaqus candidate layouts: $Layouts. Run run_v3hb_rl_offpolicy_expanded_search.ps1 first."
    }

    New-Item -ItemType Directory -Force -Path $OutRoot, $AggDir, $SolverWorkRoot | Out-Null

    Write-Host ""
    Write-Host "=== Running $PhaseName / $RunOutName (mesh20, limit=$RunLimit) ==="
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
    if ($ManifestOnly) {
        $RunArgs += "--build-manifest-only"
    }

    & python @RunArgs 2>&1 | Tee-Object -FilePath $MeshLog -Append

    if ($ManifestOnly) {
        return
    }

    Write-Host "=== Aggregating $RunOutName ==="
    & python $BuildDataset --runs-root $OutRoot --out-dir $AggDir 2>&1 | Tee-Object -FilePath $MeshLog -Append

    $FailuresPath = Join-Path $AggDir "failures.csv"
    if (Test-Path $FailuresPath) {
        $LicenseFailures = @(Import-Csv $FailuresPath | Where-Object {
            ($_.error_code -match "license") -or ($_.error_message -match "License")
        })
        if ($LicenseFailures.Count -gt 0) {
            throw "Abaqus license checkout failed during $RunOutName. Stop before launching remaining sanity jobs."
        }
    }

    $ResponsesPath = Join-Path $AggDir "responses.csv"
    $ScoresDir = Join-Path $AggDir "scores"
    if (Test-Path $ResponsesPath) {
        Write-Host "=== Materializing v3 ranking scores for $RunOutName ==="
        & python $MaterializeScores --responses $ResponsesPath --out-dir $ScoresDir 2>&1 | Tee-Object -FilePath $MeshLog -Append
    }
}

try {
    if ($BuildManifestOnly) {
        Invoke-ExpandedOffPolicyMesh20 -PhaseName "manifest_only" -RunOutName $OutName -RunLimit $Limit -ManifestOnly
    }
    else {
        if (-not $SkipPreflight) {
            Invoke-ExpandedOffPolicyMesh20 -PhaseName "license_preflight" -RunOutName "_license_preflight_$OutName" -RunLimit 1
        }
        Invoke-ExpandedOffPolicyMesh20 -PhaseName "full_sanity" -RunOutName $OutName -RunLimit $Limit
    }

    Write-Host ""
    Write-Host "v3h-b expanded RL/off-policy mesh20 Abaqus sanity runner finished."
}
finally {
    Stop-Transcript | Out-Null
}
