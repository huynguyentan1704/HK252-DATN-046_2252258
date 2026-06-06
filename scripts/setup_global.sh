#!/usr/bin/env bash
set -e
echo "[setup] Install rsync (if missing)"
apt update && apt install -y rsync

echo "[setup] Python:"
python3 -V

echo "[setup] Upgrade pip (global)"
python3 -m pip install --upgrade pip

echo "[setup] Upgrade base tools"
python3 -m pip install --upgrade wheel setuptools

echo "[setup] Install libraries"
python3 -m pip install -r ../requirements.txt

echo "[setup] DONE"

