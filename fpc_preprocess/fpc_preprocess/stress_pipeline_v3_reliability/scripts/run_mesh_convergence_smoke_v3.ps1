param(
    [string]$AbaqusCmd = "abaqus",
    [int]$Cpus = 1
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PipelineRoot = Resolve-Path (Join-Path $ScriptDir "..")
$CodeDir = Resolve-Path (Join-Path $PipelineRoot "..")
$LogsDir = Join-Path $PipelineRoot "logs"
$Layouts = Join-Path $PipelineRoot "inputs\layouts\layouts_v3_smoke5.jsonl"
$Loads = Join-Path $PipelineRoot "inputs\load_cases\load_cases_v3_smoke6.csv"
$PostprocessScript = Join-Path $CodeDir "postprocess_stress_results.py"
$RunAbaqus = Join-Path $CodeDir "run_abaqus_batch.py"
$BuildDataset = Join-Path $CodeDir "build_stress_dataset.py"
$Summarize = Join-Path $CodeDir "summarize_mesh_convergence_v3.py"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Transcript = Join-Path $LogsDir "run_mesh_convergence_smoke_v3_$Stamp.log"
Start-Transcript -Path $Transcript -Append | Out-Null

function Invoke-MeshLevel {
    param(
        [string]$MeshName,
        [string]$MeshVersion,
        [double]$MeshSizeMm,
        [int]$Limit = 0,
        [string]$PhaseLabel = "full",
        [string]$ManifestMeshName = ""
    )

    if ([string]::IsNullOrWhiteSpace($ManifestMeshName)) {
        $ManifestMeshName = $MeshName
    }
    $JobManifest = Join-Path $PipelineRoot "inputs\job_manifest\jobs_v3_smoke_$ManifestMeshName.csv"
    $OutRoot = Join-Path $PipelineRoot "runs\smoke_mesh_convergence\$MeshName"
    $AggDir = Join-Path $PipelineRoot "aggregated\smoke_mesh_convergence\$MeshName"
    $SolverWorkRoot = "C:\flexchip_abaqus_work\v3_mesh_convergence\$MeshName"
    $MeshLog = Join-Path $LogsDir "mesh_convergence_${MeshName}_$Stamp.log"

    New-Item -ItemType Directory -Force -Path $OutRoot, $AggDir, $SolverWorkRoot | Out-Null

    Write-Host ""
    Write-Host "=== Running $MeshName ($MeshVersion, mesh_size_mm=$MeshSizeMm, phase=$PhaseLabel, limit=$Limit) ==="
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
        "--mesh-version", $MeshVersion,
        "--builder-mode", "built_in_layered_shell",
        "--abaqus-cmd", $AbaqusCmd,
        "--cpus", "$Cpus",
        "--solver-timeout-s", "1800",
        "--post-timeout-s", "300",
        "--solver-work-root", $SolverWorkRoot,
        "--mesh-size-mm", "$MeshSizeMm",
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

    Write-Host "=== Aggregating $MeshName ==="
    & python $BuildDataset --runs-root $OutRoot --out-dir $AggDir 2>&1 | Tee-Object -FilePath $MeshLog -Append

    $FailuresPath = Join-Path $AggDir "failures.csv"
    if (Test-Path $FailuresPath) {
        $LicenseFailures = @(Import-Csv $FailuresPath | Where-Object {
            ($_.error_code -match "license") -or ($_.error_message -match "License")
        })
        if ($LicenseFailures.Count -gt 0) {
            throw "Abaqus license checkout failed during $MeshName/$PhaseLabel. Stop before launching the remaining mesh convergence jobs."
        }
    }

    Write-Host "=== Refreshing mesh convergence report after $MeshName ==="
    & python $Summarize --pipeline-root $PipelineRoot 2>&1 | Tee-Object -FilePath $MeshLog -Append
}

try {
    Invoke-MeshLevel -MeshName "_license_preflight_mesh40" -ManifestMeshName "mesh40" -MeshVersion "v3_mesh40" -MeshSizeMm 4.0 -Limit 1 -PhaseLabel "license_preflight"
    Invoke-MeshLevel -MeshName "mesh40" -MeshVersion "v3_mesh40" -MeshSizeMm 4.0
    Invoke-MeshLevel -MeshName "mesh20" -MeshVersion "v3_mesh20" -MeshSizeMm 2.0
    Invoke-MeshLevel -MeshName "mesh15" -MeshVersion "v3_mesh15" -MeshSizeMm 1.5
    Write-Host ""
    Write-Host "Mesh convergence smoke finished."
    & python $Summarize --pipeline-root $PipelineRoot
}
finally {
    Stop-Transcript | Out-Null
}
