#!/usr/bin/env bash
set -e

mkdir -p logs
LOGFILE="logs/bilevel_$(date +"%Y%m%d_%H%M%S").log"

echo "Logging to $LOGFILE"
python -u cifar_bilevel.py 2>&1 | tee "$LOGFILE"