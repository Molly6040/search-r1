#!/usr/bin/env bash
set -euo pipefail
# Run in its own session, stop the monitor PID after training. CSV includes absolute timestamps.
exec nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit --format=csv -l "${1:-5}"
