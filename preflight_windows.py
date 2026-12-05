"""Pre-start checks, run by Start-MeetingWorkspace.ps1."""

from worker.preflight import main

if __name__ == "__main__":
    main()
