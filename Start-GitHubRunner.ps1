[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$runnerRoot = Join-Path $PSScriptRoot "github-runner"
$expectedRepository = "https://github.com/SaurabhT2/meeting-intelligence-android"
$registrationFile = Join-Path $runnerRoot ".runner"
$runCommand = Join-Path $runnerRoot "run.cmd"

if (-not (Test-Path $registrationFile -PathType Leaf)) {
    throw "GitHub Actions runner is not configured. Register it from the repository Settings > Actions > Runners page first."
}
if (-not (Test-Path $runCommand -PathType Leaf)) {
    throw "GitHub Actions runner executable was not found at $runCommand."
}

$registration = Get-Content $registrationFile -Raw | ConvertFrom-Json
if ($registration.gitHubUrl.TrimEnd("/") -ne $expectedRepository.TrimEnd("/")) {
    throw "Runner is registered to '$($registration.gitHubUrl)', not '$expectedRepository'. Refusing to start the wrong runner."
}

$existing = Get-Process -Name "Runner.Listener" -ErrorAction SilentlyContinue
if ($existing) {
    throw "A GitHub Actions Runner.Listener process is already running (PID: $($existing.Id -join ', ')). Do not start a duplicate."
}

Write-Host "Starting GitHub Actions runner '$($registration.agentName)' for $expectedRepository"
Write-Host "Runner directory: $runnerRoot"
Write-Host "Keep this window open while jobs are running. Press Ctrl+C to stop."
Push-Location $runnerRoot
try {
    & $runCommand
    if ($LASTEXITCODE -ne 0) {
        throw "GitHub Actions runner exited with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
