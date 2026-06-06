#!/usr/bin/env bash
set -e
cd /workspace/mer

python3 - <<'PY'
import timm, torchvision, torch
print("timm      :", timm.__version__)
print("torchvision:", torchvision.__version__)
print("torch cuda :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu name  :", torch.cuda.get_device_name(0))
PY
echo "[env] DONE"