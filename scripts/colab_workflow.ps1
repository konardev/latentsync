<#
.SYNOPSIS
  LatentSync v5 Phase 0: Standardized Google Colab CLI + Google Drive Workflow.

.DESCRIPTION
  Automates remote GPU sessions, code sync, dataset staging, training, ephemeral sweeps,
  session log archival, and packed weight (~220 KB) downloads via `google-colab-cli`.

.EXAMPLE
  # 1. Provision A100 session (then run `colab drivemount -s latentsync` interactively once!)
  .\scripts\colab_workflow.ps1 -Action new -Gpu A100

  # 2. Sync repo code & install deps into the remote VM
  .\scripts\colab_workflow.ps1 -Action sync

  # 3. Stage 19-DoF EOD dataset into /content/drive/MyDrive/latentsync/datasets/
  .\scripts\colab_workflow.ps1 -Action stage-dataset -Preset standard

  # 4. Launch preemption-resilient training (auto-resumes from Drive checkpoints)
  .\scripts\colab_workflow.ps1 -Action train -Config compact -Epochs 80

  # 5. Archive session log & download packed ~220 KB weights locally
  .\scripts\colab_workflow.ps1 -Action pull -RunName latentsync_v5_eod19 -Config compact

  # 6. Release billable GPU VM when finished!
  .\scripts\colab_workflow.ps1 -Action stop
#>

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("new", "sync", "stage-dataset", "train", "sweep", "pull", "status", "stop")]
    [string]$Action,

    [string]$Session = "latentsync",
    [ValidateSet("T4", "L4", "A100", "H100")]
    [string]$Gpu = "A100",
    [ValidateSet("smoke", "standard", "large")]
    [string]$Preset = "standard",
    [ValidateSet("compact", "standard")]
    [string]$Config = "compact",
    [int]$Epochs = 80,
    [string]$RunName = "latentsync_v5_eod19",
    [string]$DriveRoot = "/content/drive/MyDrive/latentsync"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

function Upload-RepoFiles {
    Write-Host "[colab-workflow] Syncing LatentSync v5 source & URDF assets to session '$Session'..." -ForegroundColor Cyan
    $initPy = @"
import os
for d in ['/content/latentsync/src', '/content/latentsync/assets/urdf']:
    os.makedirs(d, exist_ok=True)
print('Remote workspace ready.')
"@
    $initPy | colab exec -s $Session

    $files = @(
        @("assets/urdf/eod_quadruped_arm_19dof.urdf", "/content/latentsync/assets/urdf/eod_quadruped_arm_19dof.urdf"),
        @("assets/urdf/manipulator_7dof.urdf",         "/content/latentsync/assets/urdf/manipulator_7dof.urdf"),
        @("src/colab_utils.py",                        "/content/latentsync/src/colab_utils.py"),
        @("src/urdf_fk.py",                            "/content/latentsync/src/urdf_fk.py"),
        @("src/wire_v3.py",                            "/content/latentsync/src/wire_v3.py"),
        @("src/robotics_dataset.py",                   "/content/latentsync/src/robotics_dataset.py"),
        @("src/model_robotics.py",                     "/content/latentsync/src/model_robotics.py"),
        @("src/export_robotics.py",                    "/content/latentsync/src/export_robotics.py"),
        @("src/stage_dataset.py",                      "/content/latentsync/src/stage_dataset.py"),
        @("src/train_robotics.py",                     "/content/latentsync/src/train_robotics.py"),
        @("src/eval_ddil_robotics.py",                 "/content/latentsync/src/eval_ddil_robotics.py"),
        @("src/baselines_robotics.py",                 "/content/latentsync/src/baselines_robotics.py"),
        @("requirements.txt",                          "/content/latentsync/requirements.txt")
    )
    foreach ($pair in $files) {
        $localPath = Join-Path $RepoRoot $pair[0]
        $remotePath = $pair[1]
        colab upload -s $Session $localPath $remotePath
    }
}

switch ($Action) {
    "new" {
        Write-Host "[colab-workflow] Provisioning session '$Session' with GPU=$Gpu..." -ForegroundColor Cyan
        colab new -s $Session --gpu $Gpu
        Write-Host ""
        Write-Host "NEXT STEP (interactive human OAuth - run once in your terminal):" -ForegroundColor Yellow
        Write-Host "  colab drivemount -s $Session" -ForegroundColor White
        Write-Host "Then run:" -ForegroundColor Yellow
        Write-Host "  .\scripts\colab_workflow.ps1 -Action sync -Session $Session" -ForegroundColor White
    }

    "sync" {
        Upload-RepoFiles
        Write-Host "[colab-workflow] Installing requirements.txt on '$Session'..." -ForegroundColor Cyan
        colab install -s $Session -r (Join-Path $RepoRoot "requirements.txt")
        $mkDrive = @"
import os
root = '$DriveRoot'
if os.path.isdir('/content/drive/MyDrive'):
    for sub in ('datasets', 'checkpoints', 'exports', 'benchmarks'):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    print('Google Drive layout verified:', root)
else:
    print('WARNING: /content/drive/MyDrive is not mounted yet! Run: colab drivemount -s $Session')
"@
        $mkDrive | colab exec -s $Session
    }

    "stage-dataset" {
        $cmd = @"
import subprocess, sys
rc = subprocess.call([
    sys.executable, '-u', '/content/latentsync/src/stage_dataset.py',
    '--preset', '$Preset',
    '--drive-root', '$DriveRoot'
])
assert rc == 0, f'stage_dataset exited with {rc}'
"@
        $cmd | colab exec -s $Session
    }

    "train" {
        $cmd = @"
import subprocess, sys
rc = subprocess.call([
    sys.executable, '-u', '/content/latentsync/src/train_robotics.py',
    '--config', '$Config',
    '--epochs', '$Epochs',
    '--run-name', '$RunName',
    '--lod', '12', '8', '5',
    '--drive-root', '$DriveRoot',
    '--resume', 'auto',
    '--checkpoint-every', '5'
])
assert rc == 0, f'train_robotics exited with {rc}'
"@
        $cmd | colab exec -s $Session
    }

    "sweep" {
        Write-Host "[colab-workflow] Launching ephemeral $Gpu sweep via colab run..." -ForegroundColor Cyan
        colab run --gpu $Gpu (Join-Path $RepoRoot "src\train_robotics.py") --config $Config --epochs $Epochs --run-name $RunName --lod 12 8 5 --out "$DriveRoot/checkpoints"
    }

    "pull" {
        $localExports = Join-Path $RepoRoot "artifacts\exports"
        $localBench = Join-Path $RepoRoot "artifacts\benchmarks"
        New-Item -ItemType Directory -Force -Path $localExports, $localBench | Out-Null

        $logPath = Join-Path $localBench "${RunName}_colab_log.md"
        Write-Host "[colab-workflow] Exporting session log -> $logPath" -ForegroundColor Cyan
        colab log -s $Session -o $logPath

        $remoteWeight = "$DriveRoot/exports/${RunName}_${Config}_fp16.sldcw"
        $localWeight = Join-Path $localExports "${RunName}_${Config}_fp16.sldcw"
        Write-Host "[colab-workflow] Downloading packed weights $remoteWeight -> $localWeight" -ForegroundColor Cyan
        colab download -s $Session $remoteWeight $localWeight

        $remoteCsv = "$DriveRoot/benchmarks/${RunName}_summary.csv"
        $localCsv = Join-Path $localBench "${RunName}_summary.csv"
        colab download -s $Session $remoteCsv $localCsv
    }

    "status" {
        colab status -s $Session
        colab usage
    }

    "stop" {
        Write-Host "[colab-workflow] Stopping session '$Session' to release GPU compute units..." -ForegroundColor Yellow
        colab stop -s $Session
    }
}
