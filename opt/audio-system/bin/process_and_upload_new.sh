#!/usr/bin/env bash
set -euo pipefail
. /opt/audio-system/env.sh

mkdir -p "$LOG_DIR"

# Consider a segment "finished" if mtime older than 2*segment read/write jitter.
AGE_MIN=2  # in minutes; segmenter closes instantly, but be safe.

# Process any raw files that do NOT have a corresponding clean file
mapfile -t FILES < <(find "$RAW_DIR" -maxdepth 1 -type f -name "*_Nch.flac" -mmin +$AGE_MIN -printf "%f\n" | sort)

for f in "${FILES[@]}"; do
  base="${f%.flac}"
  raw="${RAW_DIR}/${f}"
  clean="${RAW_DIR}/${base}_beam_clean.flac"
  if [ ! -f "$clean" ]; then
    echo "[process] $f"
    /opt/audio-system/bin/process_hour_file.py "$raw" >> "$LOG_DIR/processor.log" 2>&1 || true
  fi
  # upload raw + processed
  /opt/audio-system/bin/upload_segment.sh "$raw" >> "$LOG_DIR/uploader.log" 2>&1 || true
done

# -------- ring buffer pruning by age --------
# processed first
if [ "$LOCAL_RETENTION_MIN_PROC" -gt 0 ]; then
  find "$RAW_DIR" -maxdepth 1 -type f -name "*_beam_clean.flac" -mmin +"$LOCAL_RETENTION_MIN_PROC" -print0 | xargs -0 -r rm -f
  find "$RAW_DIR" -maxdepth 1 -type f -name "*_beam.wav" -mmin +"$LOCAL_RETENTION_MIN_PROC" -print0 | xargs -0 -r rm -f
  find "$RAW_DIR" -maxdepth 1 -type f -name "*_beam_cancel.wav" -mmin +"$LOCAL_RETENTION_MIN_PROC" -print0 | xargs -0 -r rm -f
  find "$RAW_DIR" -maxdepth 1 -type f -name "*_tones.csv" -mmin +"$LOCAL_RETENTION_MIN_PROC" -print0 | xargs -0 -r rm -f
  find "$RAW_DIR" -maxdepth 1 -type f -name "*_metrics.json" -mmin +"$LOCAL_RETENTION_MIN_PROC" -print0 | xargs -0 -r rm -f
fi
# raw next
if [ "$LOCAL_RETENTION_MIN_RAW" -gt 0 ]; then
  find "$RAW_DIR" -maxdepth 1 -type f -name "*_Nch.flac" -mmin +"$LOCAL_RETENTION_MIN_RAW" -print0 | xargs -0 -r rm -f
  find "$RAW_DIR" -maxdepth 1 -type f -name "*_Nch.flac.sha256" -mmin +"$LOCAL_RETENTION_MIN_RAW" -print0 | xargs -0 -r rm -f
fi

# -------- ring buffer pruning by size caps (optional) --------
bytes_used() { du -sb "$1" | awk '{print $1}'; }
prune_by_size() {
  local pattern="$1" cap_mib="$2"
  [ "$cap_mib" -le 0 ] && return 0
  local cap_bytes=$((cap_mib*1024*1024))
  # repeatedly delete oldest matching files until under cap
  while :; do
    local total=$(find "$RAW_DIR" -maxdepth 1 -type f -name "$pattern" -printf "%T@ %p\n" | sort -n | awk '{sum+=$1;print}' >/dev/null; \
                  find "$RAW_DIR" -maxdepth 1 -type f -name "$pattern" -printf "%s %T@ %p\n" | sort -k2n | awk '{s+=$1} END{print s}')
    [ -z "$total" ] && break
    if [ "$total" -le "$cap_bytes" ]; then break; fi
    # delete the oldest one
    oldest=$(find "$RAW_DIR" -maxdepth 1 -type f -name "$pattern" -printf "%T@ %p\n" | sort -n | head -n1 | cut -d' ' -f2-)
    echo "[prune] $oldest"
    rm -f "$oldest" "${oldest}.sha256" 2>/dev/null || true
  done
}

prune_by_size "*_beam_clean.flac" "$LOCAL_SIZE_CAP_PROC_MIB"
prune_by_size "*_Nch.flac"        "$LOCAL_SIZE_CAP_RAW_MIB"

