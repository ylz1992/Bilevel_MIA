#!/usr/bin/env bash
set -e

mkdir -p logs
LOGFILE="logs/approx_$(date +"%Y%m%d_%H%M%S").log"

echo "Logging to $LOGFILE"
python3 -u si_bp.py 2>&1 | tee "$LOGFILE"