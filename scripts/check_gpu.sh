#!/usr/bin/env bash
set -euo pipefail

echo "=== GPU / CUDA / Driver quick check (no PyTorch) ==="
echo "[sys] uname: $(uname -a)"
echo "[sys] python: $(python3 -V)"
echo "[env] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo

echo ">>> nvidia-smi -L"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L || true
else
  echo "nvidia-smi not found (driver/tooling missing in image?)"
fi
echo

echo ">>> nvidia-smi (top info)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi | sed -n '1,40p' || true
else
  echo "skip"
fi
echo

echo ">>> nvcc --version"
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version || true
else
  echo "nvcc not found (CUDA toolkit may not be installed; this is OK)"
fi
echo

echo ">>> NVML via pynvml (python)"
python3 - <<'PY'
try:
    import pynvml
    pynvml.nvmlInit()
    n = pynvml.nvmlDeviceGetCount()
    print("NVML device count:", n)
    for i in range(n):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        name = pynvml.nvmlDeviceGetName(h)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        cc = pynvml.nvmlDeviceGetCudaComputeCapability(h)
        if isinstance(name, bytes):
            name = name.decode()
        print(f"- GPU {i}: {name}")
        print(f"  VRAM: {mem.total/1024**3:.2f} GB total, {mem.free/1024**3:.2f} GB free")
        print(f"  Compute Capability: {cc[0]}.{cc[1]}")
    pynvml.nvmlShutdown()
except Exception as e:
    print("NVML check failed:", repr(e))
PY

echo "[gpu] DONE"