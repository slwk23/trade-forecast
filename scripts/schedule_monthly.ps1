# Register the monthly job with Windows Task Scheduler (or remove it).
#
# Register:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\schedule_monthly.ps1
# Remove:    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\schedule_monthly.ps1 -Remove
# Check:     schtasks /Query /TN TradeForecastMonthly /V /FO LIST
# Run now:   schtasks /Run /TN TradeForecastMonthly
#
# Default: the 10th of every month at 09:00, after Statistics Canada's monthly trade release.
# If the computer is off at that time, the task runs as soon as it is back on.

param(
    [switch]$Remove,
    [int]$Day = 10,
    [string]$Time = "09:00"
)

$name = "TradeForecastMonthly"

if ($Remove) {
    schtasks /Delete /TN $name /F
    exit $LASTEXITCODE
}

$script = Join-Path $PSScriptRoot "run_monthly.ps1"
if ($script -match " ") {
    Write-Error "The project path contains a space ($script). Move the project to a path without spaces."
    exit 1
}

$action = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script"
schtasks /Create /TN $name /SC MONTHLY /D $Day /ST $Time /TR $action /F
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Run a missed month as soon as the computer is available again. This uses the Task Scheduler
# COM interface, because Set-ScheduledTask cannot re-save a task with a monthly trigger.
try {
    $service = New-Object -ComObject Schedule.Service
    $service.Connect()
    $folder = $service.GetFolder("\")
    $definition = $folder.GetTask($name).Definition
    $definition.Settings.StartWhenAvailable = $true
    # 4 = update the existing task, 3 = run as the signed-in user
    $folder.RegisterTaskDefinition($name, $definition, 4, $null, $null, 3) | Out-Null
} catch {
    Write-Warning "Task created, but 'run when available' could not be set: $($_.Exception.Message)"
}

Write-Host "Scheduled '$name': day $Day of every month at $Time. Logs go to logs\monthly_<date>.log"
