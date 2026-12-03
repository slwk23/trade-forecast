# The monthly job (Windows): fetch newly published months from Statistics Canada,
# forecast every series, then run the monitor.
# Each run writes one log file to logs\monthly_<date>.log.
#
# Run by hand:   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_monthly.ps1
# Schedule it:   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\schedule_monthly.ps1
#
# Exit code 0 when every step succeeds, 1 when a step fails. A failed fetch (no network, or a
# file that fails validation) leaves the data unchanged, and the forecast still runs on the data
# already held. If the data fail validation, the batch job writes no forecasts and the monitor
# reports the failure.

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

New-Item -ItemType Directory -Force -Path (Join-Path $root "logs") | Out-Null
$log = Join-Path $root ("logs\monthly_{0:yyyy-MM-dd_HHmm}.log" -f (Get-Date))
$status = 0

foreach ($step in @("src.data.fetch", "src.serving.batch_forecast", "src.monitoring.monitor")) {
    Add-Content $log ("=== $step started {0:yyyy-MM-dd HH:mm:ss} ===" -f (Get-Date))
    $out = New-TemporaryFile
    $err = New-TemporaryFile
    $p = Start-Process -FilePath $python -ArgumentList @("-m", $step) -WorkingDirectory $root `
        -NoNewWindow -PassThru -RedirectStandardOutput $out -RedirectStandardError $err
    $null = $p.Handle  # keeps the exit code available after the process ends
    $p.WaitForExit()
    Get-Content $out, $err | Add-Content $log
    Remove-Item $out, $err
    if ($p.ExitCode -eq 0) {
        Add-Content $log "=== $step finished OK ==="
    } else {
        Add-Content $log "=== $step FAILED (exit code $($p.ExitCode)) ==="
        $status = 1
    }
}

Write-Host "Monthly run finished with exit code $status. Log: $log"
exit $status
