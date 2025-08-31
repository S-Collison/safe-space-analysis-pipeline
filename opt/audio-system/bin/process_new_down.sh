#!/usr/bin/env bash
set -euo pipefail
RAW_DIR="/data/audio_gf/raw"
LOG_DIR="/data/audio/logs"
mkdir -p "$LOG_DIR"

shopt -s nullglob
for f in "$RAW_DIR"/*.flac; do
  base="${f%.flac}"
  # Skip if metrics already exist
  if [ -f "${base}_floor1_metrics.json" ]; then
    continue
  fi
  /opt/audio-floor1/bin/process_hour_floor1.py "$f" >> "$LOG_DIR/floor1_processor.log" 2>&1 || true
done

