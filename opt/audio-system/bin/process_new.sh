#!/usr/bin/env bash
set -euo pipefail
RAW_DIR="/data/audio/raw"
LOG_DIR="/data/audio/logs"
mkdir -p "$LOG_DIR"

shopt -s nullglob
for f in "$RAW_DIR"/*_Nch.flac; do
  base="${f%_Nch.flac}"
  # If a clean file is already present, skip
  if ls "${base}"_*_beam_clean.flac >/dev/null 2>&1; then
    continue
  fi
  echo "[process] $f"
  /opt/audio-system/bin/process_hour_file.py "$f" >> "$LOG_DIR/processor.log" 2>&1 || true
done

