# Samvad GitHub Actions runner

## Purpose

This is the repository-scoped GitHub Actions runner used by `meeting-intelligence-android` for Windows-hosted Android emulator acceptance. It is separate from the Meeting Workspace local transcription worker.

## Host location

Install the official Windows x64 GitHub Actions runner under:

`Meeting_Workspace_Local_Agent_Windows\github-runner\`

Do not install it at `C:\actions-runner` or inside the Python `worker\` package.

## Registration

From the repository's **Settings → Actions → Runners → New self-hosted runner** page, select Windows and x64, then configure from the `github-runner` directory using the current token shown by GitHub.

Use:
- Repository URL: `https://github.com/SaurabhT2/meeting-intelligence-android`
- Runner group: `Default` (press Enter at the group prompt)
- Runner name: `Samvad`
- Labels: `self-hosted`, `Windows`, `X64`
- Work folder: `_work`
- Service installation: currently no; run interactively

Never save the temporary registration token in this repository or in support messages.

## Start and stop

From the package root:

```powershell
.\\Start-GitHubRunner.ps1
```

The launcher verifies that the registration targets the expected repository and refuses to start a duplicate listener. Keep the terminal open. Press `Ctrl+C` to stop the runner.

## Security and lifecycle

- The runner installation directory is ignored by Git because it contains executables, registration credentials and job workspaces.
- Do not commit `.runner`, `.credentials`, `.credentials_rsaparams`, or runner binaries.
- GitHub explicitly warns about self-hosted runners on public repositories. Do not let untrusted fork pull-request workflows execute on Samvad.
- The runner is not a Windows service in the current setup.
- The old standalone installation at `C:\actions-runner` is retired only after it has been deregistered from its old repository and the new runner is confirmed operational. Do not delete it while the new runner is executing a job.
- The transcription worker is launched separately with `Start-MeetingWorkspace.ps1`; it has its own Supabase queue credentials and lifecycle.
