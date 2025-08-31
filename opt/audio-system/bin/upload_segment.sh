#!/usr/bin/env bash
set -euo pipefail
. /opt/audio-system/env.sh

in="$1"  # path to raw FLAC
base="$(basename "${in}" .flac)"
raw="${in}"

# processed derivative we care to review
proc="${RAW_DIR}/${base}_beam_clean.flac"

# ensure NAS dirs
mkdir -p "$NAS_UPSTAIRS_RAW" "$NAS_UPSTAIRS_PROC"

# function to push one file with sha + READY
push_one() {
  local src="$1" dst_dir="$2"
  [ -f "$src" ] || return 0
  local name="$(basename "$src")"
  local sha="${src}.sha256"
  sha256sum "$src" | awk '{print $1}' > "$sha"
  rsync -a --inplace --chmod=Du=rwx,Dgo=rx,Fu=rw,Fgo=r "$src" "$sha" "$dst_dir"/
  # READY marker on NAS indicates the pair is complete
  touch "$dst_dir/${name}.READY"
}

push_one "$raw"  "$NAS_UPSTAIRS_RAW"
push_one "$proc" "$NAS_UPSTAIRS_PROC"

