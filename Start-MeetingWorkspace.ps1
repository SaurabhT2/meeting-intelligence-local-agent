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
    # Enables live-chunk inference tasks brokered by the API.
    [switch]$EnableLiveTranscription,
    [switch]$DisableLiveTranscription,
    # Install dependencies and check the API broker, but do not claim or process jobs.
    [switch]$PreflightOnly,
    # Optional fail-closed scheduler threshold, set only after measuring safe VRAM headroom.
    [ValidateRange(0, 1048576)]
    [int]$GpuMinFreeMiB = 0,
    [ValidateRange(0, 15)]
    [int]$GpuIndex = 0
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

function Remove-EnvValue([string]$Path, [string]$Name) {
    $pattern = "^\s*" + [regex]::Escape($Name) + "\s*="
    $lines = @([IO.File]::ReadAllLines($Path) | Where-Object { $_ -notmatch $pattern })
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
Write-Host "Transcription runtime: native Windows / local inference"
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
    [IO.File]::WriteAllLines($envFile, @(
        "API_BASE_URL=",
        "LOCAL_AGENT_TOKEN=",
        "WHISPER_PROVIDER=faster-whisper",
        "WHISPER_MODEL_SIZE=medium",
        "WHISPER_CPP_BINARY=whisper-cli",
        "WHISPER_CPP_MODEL_PATH=",
        "WHISPER_CPP_THREADS=4",
        "WHISPER_CPP_TIMEOUT_SECONDS=1800",
        "WHISPER_DEVICE=cuda",
        "WHISPER_COMPUTE_TYPE=int8_float16",
        "WORKER_POLL_INTERVAL_SECONDS=2",
        "WORKER_LEASE_SECONDS=300",
        "WORKER_HEARTBEAT_SECONDS=60",
        "WORKER_RETRY_DELAY_SECONDS=30",
        "GPU_MIN_FREE_MIB=0",
        "GPU_INDEX=0",
        "LIVE_TRANSCRIPTION_ENABLED=false",
        "DIARIZATION_ENABLED=false"
    ), [Text.UTF8Encoding]::new($false))
}

if ($PSBoundParameters.ContainsKey("GpuMinFreeMiB")) {
    Set-EnvValue $envFile "GPU_MIN_FREE_MIB" ([string]$GpuMinFreeMiB)
}
if ($PSBoundParameters.ContainsKey("GpuIndex")) {
    Set-EnvValue $envFile "GPU_INDEX" ([string]$GpuIndex)
}

$apiBaseUrl = Get-EnvValue $envFile "API_BASE_URL"
if ([string]::IsNullOrWhiteSpace($apiBaseUrl)) {
    $apiBaseUrl = Read-Host "Meeting Intelligence API base URL (HTTPS)"
    if ([string]::IsNullOrWhiteSpace($apiBaseUrl) -or -not $apiBaseUrl.StartsWith("https://")) {
        throw "API_BASE_URL must be an HTTPS URL."
    }
    Set-EnvValue $envFile "API_BASE_URL" ($apiBaseUrl.TrimEnd("/"))
}

$localToken = Get-EnvValue $envFile "LOCAL_AGENT_TOKEN"
if ([string]::IsNullOrWhiteSpace($localToken)) {
    Write-Host "Enter the dedicated Local Agent token configured on the API (not a Supabase key)."
    $secureToken = Read-Host "Local Agent API token" -AsSecureString
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureToken)
    try {
        $localToken = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    }
    if ([string]::IsNullOrWhiteSpace($localToken) -or $localToken.Length -lt 32) {
        throw "LOCAL_AGENT_TOKEN must contain at least 32 characters."
    }
    Set-EnvValue $envFile "LOCAL_AGENT_TOKEN" $localToken
    $localToken = $null
}

# Remove the former high-privilege direct database credential and obsolete notes settings.
foreach ($oldKey in @(
    "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "AUDIO_STORAGE_BUCKET",
    "MEETING_NOTES_BASE_URL", "MEETING_NOTES_MODEL", "MEETING_NOTES_API_KEY"
)) {
    Remove-EnvValue $envFile $oldKey
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
& icacls.exe $envFile /inheritance:r /grant:r "${identity}:(R,W)" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Could not restrict permissions on $envFile." }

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
    Write-Host "The API broker will provide live-chunk tasks to the local inference runtime."
}

$diarizationOn = (Get-EnvValue $envFile "DIARIZATION_ENABLED") -eq "true"
$whisperProvider = Get-EnvValue $envFile "WHISPER_PROVIDER"
if ([string]::IsNullOrWhiteSpace($whisperProvider)) { $whisperProvider = "faster-whisper" }
if ($whisperProvider -notin @("faster-whisper", "whisper.cpp")) {
    throw "WHISPER_PROVIDER must be faster-whisper or whisper.cpp."
}
if ($whisperProvider -eq "whisper.cpp") {
    $cppModel = Get-EnvValue $envFile "WHISPER_CPP_MODEL_PATH"
    if ([string]::IsNullOrWhiteSpace($cppModel)) {
        throw "Set WHISPER_CPP_MODEL_PATH in $envFile to an installed local GGML model."
    }
    Set-EnvValue $envFile "WHISPER_DEVICE" "cpu"
    Set-EnvValue $envFile "GPU_MIN_FREE_MIB" "0"
    $extras = if ($diarizationOn) { "diarization" } else { "" }
} else {
    $extras = if ($diarizationOn) { "gpu,diarization" } else { "gpu" }
}

# pip runs only when pyproject.toml changed (or -Reinstall is given); the package is installed
# in editable mode, so ordinary code changes never need a re-install.
$stampFile = Join-Path $localRoot "install.stamp"
$pyprojectHash = (Get-FileHash -Algorithm SHA256 -Path (Join-Path $bundleRoot "pyproject.toml")).Hash + "|" + $extras
$installedHash = if (Test-Path $stampFile -PathType Leaf) { (Get-Content $stampFile -Raw).Trim() } else { "" }
if ($Reinstall -or $installedHash -ne $pyprojectHash) {
    Write-Host "Installing/verifying the pinned Windows transcription dependencies..."
    & $pythonExe -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
    if ([string]::IsNullOrWhiteSpace($extras)) {
        & $pythonExe -m pip install -e $bundleRoot
    } else {
        & $pythonExe -m pip install -e "${bundleRoot}[$extras]"
    }
    if ($LASTEXITCODE -ne 0) { throw "Meeting Workspace dependencies could not be installed (provider=$whisperProvider; extras=$extras)." }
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
Write-Host "Running local inference and authenticated API-broker preflight..."
& $pythonExe (Join-Path $bundleRoot "preflight_windows.py")
if ($LASTEXITCODE -ne 0) { throw "Preflight failed. No worker was started." }

if ($PreflightOnly) {
    Write-Host ""
    Write-Host "Preflight passed. -PreflightOnly was supplied; no jobs were claimed or processed."
    return
}

Write-Host ""
Write-Host "Starting the Windows local inference agent."
Write-Host "Keep this PowerShell window open. Press Ctrl+C to stop the local agent."
Write-Host "Logs: $logDir"
Write-Host ""

& $pythonExe (Join-Path $bundleRoot "run_worker_windows.py")
if ($LASTEXITCODE -ne 0) {
    throw "The Windows worker exited with code $LASTEXITCODE. Review the log files in $logDir."
}
