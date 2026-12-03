#!/usr/bin/env bash
# The monthly job (Linux/macOS): fetch newly published months from Statistics Canada,
# forecast every series, then run the monitor.
# Each run writes one log file to logs/monthly_<date>.log.
#
# Run by hand:      bash scripts/run_monthly.sh
# Schedule (cron):  0 9 10 * *  bash /full/path/to/trade-forecast/scripts/run_monthly.sh
#
# Exit code 0 when every step succeeds, 1 when a step fails. A failed fetch (no network, or a
# file that fails validation) leaves the data unchanged, and the forecast still runs on the data
# already held. If the data fail validation, the batch job writes no forecasts and the monitor
# reports the failure.

set -u
cd "$(dirname "$0")/.."

PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

mkdir -p logs
LOG="logs/monthly_$(date +%Y-%m-%d_%H%M).log"
status=0

for step in src.data.fetch src.serving.batch_forecast src.monitoring.monitor; do
    echo "=== $step started $(date '+%Y-%m-%d %H:%M:%S') ===" >> "$LOG"
    if "$PY" -m "$step" >> "$LOG" 2>&1; then
        echo "=== $step finished OK ===" >> "$LOG"
    else
        echo "=== $step FAILED ===" >> "$LOG"
        status=1
    fi
done

echo "Monthly run finished with exit code $status. Log: $LOG"
exit $status
