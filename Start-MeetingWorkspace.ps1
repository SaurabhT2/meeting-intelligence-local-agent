[CmdletBinding()]
param(
    # Force pip to re-install dependencies even if pyproject.toml is unchanged.
    [switch]$Reinstall,
    # Turn on speaker labels (diarization). Asks once for a Hugging Face token and installs
    # pyannote.audio. The setting is remembered in worker.env.
    [switch]$EnableDiarization,
    # Turn speaker labels off again. The saved token stays in worker.env.
    [switch]$DisableDiarization,
    # Turn on live transcription: the agent also transcribes ~30 s chunks streamed from the phone.
    # Requires the canonical hardened live-transcription migration to exist in the target Supabase project.
    [switch]$EnableLiveTranscription,
    [switch]$DisableLiveTranscription,
    # Install dependencies and run preflight checks, but do not poll or process any Supabase jobs.
    [switch]$PreflightOnly
)

$ErrorActionPreference = "Stop"
$bundleRoot = $PSScriptRoot
$localRoot = Join-Path $env:LOCALAPPDATA "MeetingWorkspace"
$venvDir = Join-Path $localRoot "venv"
$envDir = Join-Path $env:APPDATA "MeetingWorkspace"
$envFile = Join-Path $envDir "worker.env"
$logDir = Join-Path $localRoot "logs"
$pythonExe = Join-Path $venvDir "Scripts\python.exe"

function Get-EnvValue([string]$Path, [string]$Name) {
    $pattern = "^\s*" + [regex]::Escape($Name) + "\s*="
    $line = @([IO.File]::ReadAllLines($Path) | Where-Object { $_ -match $pattern }) | Select-Object -Last 1
    if ($null -eq $line) { return $null }
    return ($line -split "=", 2)[1].Trim()
}

function Set-EnvValue([string]$Path, [string]$Name, [string]$Value) {
    $pattern = "^\s*" + [regex]::Escape($Name) + "\s*="
    $lines = [System.Collections.Generic.List[string]]::new()
    $written = $false
    foreach ($existing in [IO.File]::ReadAllLines($Path)) {
        if ($existing -match $pattern) {
            if (-not $written) { $lines.Add("$Name=$Value"); $written = $true }
        } else {
            $lines.Add($existing)
        }
    }
    if (-not $written) { $lines.Add("$Name=$Value") }
    [IO.File]::WriteAllLines($Path, $lines, [Text.UTF8Encoding]::new($false))
}

if ($EnableDiarization -and $DisableDiarization) {
    throw "Use either -EnableDiarization or -DisableDiarization, not both."
}
if ($EnableLiveTranscription -and $DisableLiveTranscription) {
    throw "Use either -EnableLiveTranscription or -DisableLiveTranscription, not both."
}

$required = @(
    "pyproject.toml",
    "worker\runner.py",
    "worker\bootstrap.py",
    "worker\transcription_processor.py",
    "transcription\transcription_engine.py",
    "run_worker_windows.py",
    "preflight_windows.py"
)
foreach ($item in $required) {
    if (-not (Test-Path (Join-Path $bundleRoot $item) -PathType Leaf)) {
        throw "Package is incomplete. Missing $item. Extract the entire ZIP without changing its folder structure."
    }
}

Write-Host ""
Write-Host "Meeting Workspace — Windows local agent"
Write-Host "Transcription runtime: native Windows / RTX GPU"
Write-Host "Transcription package: $($bundleRoot)\transcription"
Write-Host ""

# Prefer the same Python generation used by the previously successful utility.
$basePython = $null
if (Get-Command py.exe -ErrorAction SilentlyContinue) {
    & py.exe -3.13 -c "import sys; print(sys.version)" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $basePython = "py.exe"
    }
}
if (-not $basePython) {
    $candidate = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $candidate) { throw "Install Python 3.13 (recommended) or Python 3.11+ and reopen PowerShell." }
    & $candidate.Source -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)"
    if ($LASTEXITCODE -ne 0) { throw "Python 3.11 or newer is required." }
    $basePython = $candidate.Source
}

New-Item -ItemType Directory -Force -Path $localRoot, $envDir, $logDir | Out-Null

if (-not (Test-Path $pythonExe -PathType Leaf)) {
    Write-Host "Creating isolated Windows Python environment..."
    if ($basePython -eq "py.exe") {
        & py.exe -3.13 -m venv $venvDir
    } else {
        & $basePython -m venv $venvDir
    }
    if ($LASTEXITCODE -ne 0) { throw "Could not create the Windows Python virtual environment." }
}

if (-not (Test-Path $envFile -PathType Leaf)) {
    Write-Host ""
    Write-Host "One-time setup: enter the Supabase server-side secret key."
    Write-Host "It will be stored outside this package, restricted to your Windows account."
    $secureKey = Read-Host "Supabase secret/service-role key" -AsSecureString
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
    try {
        $serviceKey = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    }
    if ([string]::IsNullOrWhiteSpace($serviceKey) -or $serviceKey.Length -lt 30) {
        throw "The supplied key is empty or too short. No configuration file was created."
    }

    $lines = @(
        "SUPABASE_URL=https://nxkooahxizfbqgrsnvjd.supabase.co",
        "SUPABASE_SERVICE_ROLE_KEY=$serviceKey",
        "AUDIO_STORAGE_BUCKET=meeting-audio",
        "WHISPER_MODEL_SIZE=medium",
        "WHISPER_DEVICE=cuda",
        "WHISPER_COMPUTE_TYPE=int8_float16",
        "WORKER_POLL_INTERVAL_SECONDS=2",
        "WORKER_LEASE_SECONDS=300",
        "WORKER_HEARTBEAT_SECONDS=60",
        "WORKER_RETRY_DELAY_SECONDS=30",
        "DIARIZATION_ENABLED=false",
        "MEETING_NOTES_BASE_URL=",
        "MEETING_NOTES_MODEL=qwen2.5:7b",
        "MEETING_NOTES_API_KEY="
    )
    [IO.File]::WriteAllLines($envFile, $lines, [Text.UTF8Encoding]::new($false))
    $serviceKey = $null
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    & icacls.exe $envFile /inheritance:r /grant:r "${identity}:(R,W)" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Could not restrict permissions on $envFile." }
}

$notesBaseUrl = Get-EnvValue $envFile "MEETING_NOTES_BASE_URL"
if (-not [string]::IsNullOrWhiteSpace($notesBaseUrl)) {
    try {
        $ollama = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 8
    } catch {
        throw "Meeting notes are configured but Ollama is not reachable at http://127.0.0.1:11434."
    }
    $modelName = Get-EnvValue $envFile "MEETING_NOTES_MODEL"
    if ([string]::IsNullOrWhiteSpace($modelName)) { $modelName = "qwen2.5:7b" }
    $installedModels = @($ollama.models | ForEach-Object { [string]$_.name })
    if (-not ($installedModels | Where-Object { $_ -eq $modelName -or $_.StartsWith($modelName + ":") })) {
        throw "Configured meeting-notes model '$modelName' is not installed in Ollama."
    }
    Write-Host "Ollama reachable; $modelName is installed."
}

if ($DisableDiarization) {
    Set-EnvValue $envFile "DIARIZATION_ENABLED" "false"
    Write-Host "Speaker labels are now OFF. Run with -EnableDiarization to turn them back on."
}

if ($EnableDiarization) {
    $savedToken = Get-EnvValue $envFile "DIARIZATION_HF_TOKEN"
    if ([string]::IsNullOrWhiteSpace($savedToken)) {
        Write-Host ""
        Write-Host "Speaker labels use pyannote models hosted on Hugging Face (free, but gated). One-time setup:"
        Write-Host "  1. Sign in at https://huggingface.co and accept the conditions on BOTH pages:"
        Write-Host "       https://huggingface.co/pyannote/speaker-diarization-3.1"
        Write-Host "       https://huggingface.co/pyannote/segmentation-3.0"
        Write-Host "  2. Create a read-only access token at https://huggingface.co/settings/tokens"
        Write-Host ""
        $secureToken = Read-Host "Hugging Face access token" -AsSecureString
        $tokenPtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureToken)
        try {
            $hfToken = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($tokenPtr)
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($tokenPtr)
        }
        if ([string]::IsNullOrWhiteSpace($hfToken) -or -not $hfToken.StartsWith("hf_")) {
            throw "That does not look like a Hugging Face token (it should start with 'hf_'). Nothing was changed."
        }
        Set-EnvValue $envFile "DIARIZATION_HF_TOKEN" $hfToken
        $hfToken = $null
    }
    if ($null -eq (Get-EnvValue $envFile "DIARIZATION_DEVICE")) {
        Set-EnvValue $envFile "DIARIZATION_DEVICE" "auto"
    }
    Set-EnvValue $envFile "DIARIZATION_ENABLED" "true"
    Write-Host "Speaker labels are now ON."
}

if ($DisableLiveTranscription) {
    Set-EnvValue $envFile "LIVE_TRANSCRIPTION_ENABLED" "false"
    Write-Host "Live transcription is now OFF."
}
if ($EnableLiveTranscription) {
    Set-EnvValue $envFile "LIVE_TRANSCRIPTION_ENABLED" "true"
    Write-Host "Live transcription is now ON."
    Write-Host "The canonical hardened live-transcription migration must already be applied to this Supabase project."
    Write-Host "The preflight check below will verify that its tables and functions are reachable."
}

$diarizationOn = (Get-EnvValue $envFile "DIARIZATION_ENABLED") -eq "true"
$extras = if ($diarizationOn) { "gpu,diarization" } else { "gpu" }

# pip runs only when pyproject.toml changed (or -Reinstall is given); the package is installed
# in editable mode, so ordinary code changes never need a re-install.
$stampFile = Join-Path $localRoot "install.stamp"
$pyprojectHash = (Get-FileHash -Algorithm SHA256 -Path (Join-Path $bundleRoot "pyproject.toml")).Hash + "|" + $extras
$installedHash = if (Test-Path $stampFile -PathType Leaf) { (Get-Content $stampFile -Raw).Trim() } else { "" }
if ($Reinstall -or $installedHash -ne $pyprojectHash) {
    Write-Host "Installing/verifying the pinned Windows transcription dependencies..."
    & $pythonExe -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
    & $pythonExe -m pip install -e "${bundleRoot}[$extras]"
    if ($LASTEXITCODE -ne 0) { throw "Meeting Workspace dependencies ($extras) could not be installed." }
    Set-Content -Path $stampFile -Value $pyprojectHash -NoNewline
} else {
    Write-Host "Dependencies unchanged since the last install; skipping pip. (Use -Reinstall to force.)"
}

# Make pip-installed CUDA 12 cuBLAS/cuDNN DLLs visible to CTranslate2.
$sitePackages = Join-Path $venvDir "Lib\site-packages"
$cudnnBin = Join-Path $sitePackages "nvidia\cudnn\bin"
$cublasBin = Join-Path $sitePackages "nvidia\cublas\bin"
$env:PATH = "$cudnnBin;$cublasBin;$env:PATH"

if ($diarizationOn) {
    $torchCuda = & $pythonExe -c "import torch; print(torch.cuda.is_available())" 2>$null
    if ($torchCuda -ne "True") {
        Write-Warning "PyTorch cannot see your GPU, so speaker labels will run on the CPU (slow on long meetings)."
        Write-Warning "For GPU speed install a CUDA build once (match the CUDA version to your driver at https://pytorch.org):"
        Write-Warning "  & '$pythonExe' -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128"
        Write-Warning "If pip says 'already satisfied', add --force-reinstall."
    }
}

$env:MEETING_WORKSPACE_ENV_FILE = $envFile
$env:MEETING_WORKSPACE_LOG_DIR = $logDir

Write-Host ""
Write-Host "Running Windows GPU, Supabase and private-storage preflight..."
& $pythonExe (Join-Path $bundleRoot "preflight_windows.py")
if ($LASTEXITCODE -ne 0) { throw "Preflight failed. No worker was started." }

if ($PreflightOnly) {
    Write-Host ""
    Write-Host "Preflight passed. -PreflightOnly was supplied; no Supabase jobs were claimed or processed."
    return
}

Write-Host ""
Write-Host "Starting the combined Windows transcription and meeting-notes worker."
Write-Host "Keep this PowerShell window open. Press Ctrl+C to stop the local agent."
Write-Host "Logs: $logDir"
Write-Host ""

& $pythonExe (Join-Path $bundleRoot "run_worker_windows.py")
if ($LASTEXITCODE -ne 0) {
    throw "The Windows worker exited with code $LASTEXITCODE. Review the log files in $logDir."
}
