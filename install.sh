#!/usr/bin/env bash
set -euo pipefail

# ----------- system dependencies -----------
echo "[*] Installing dependencies..."
sudo apt-get update
sudo apt-get install -y \
  python3 python3-pip ffmpeg alsa-utils libatlas-base-dev

pip3 install --upgrade numpy scipy soundfile

# ----------- directories -----------
echo "[*] Creating directories..."
sudo mkdir -p /opt/audio-system/bin /opt/audio-floor1/bin
sudo mkdir -p /data/audio/{raw,processed,logs}
sudo mkdir -p /data/audio_gf/raw
sudo chown -R $USER:$USER /opt/audio-system /opt/audio-floor1 /data/audio /data/audio_gf

# ----------- copy configs & scripts -----------
echo "[*] Copying configs and scripts..."
# assuming you cloned repo into ~/audio-monitor
REPO_DIR="$(pwd)"

# upstairs
cp "$REPO_DIR/config/config_upstairs.json" /opt/audio-system/config.json
cp "$REPO_DIR/bin/process_hour_file.py"    /opt/audio-system/bin/
cp "$REPO_DIR/bin/process_new.sh"          /opt/audio-system/bin/
chmod +x /opt/audio-system/bin/*.py /opt/audio-system/bin/*.sh

# downstairs
cp "$REPO_DIR/config/config_floor1.json"   /opt/audio-floor1/config.json
cp "$REPO_DIR/bin/process_hour_floor1.py"  /opt/audio-floor1/bin/
cp "$REPO_DIR/bin/process_new_floor1.sh"   /opt/audio-floor1/bin/
chmod +x /opt/audio-floor1/bin/*.py /opt/audio-floor1/bin/*.sh

# ----------- systemd units -----------
echo "[*] Installing systemd units..."

# upstairs capture + process
sudo cp "$REPO_DIR/systemd/audio-capture.service"  /etc/systemd/system/
sudo cp "$REPO_DIR/systemd/audio-process.service"  /etc/systemd/system/
sudo cp "$REPO_DIR/systemd/audio-process.timer"    /etc/systemd/system/

# downstairs (floor1) process only
sudo cp "$REPO_DIR/systemd/audio-process-floor1.service" /etc/systemd/system/
sudo cp "$REPO_DIR/systemd/audio-process-floor1.timer"   /etc/systemd/system/

# ----------- reload and enable -----------
echo "[*] Reloading systemd..."
sudo systemctl daemon-reload

echo "[*] Enabling upstairs capture + processing..."
sudo systemctl enable --now audio-capture.service
sudo systemctl enable --now audio-process.timer

echo "[*] Floor-1 processor units installed (not enabled)."
echo "    To enable: sudo systemctl enable --now audio-process-floor1.timer"

echo "[*] Installation complete."

