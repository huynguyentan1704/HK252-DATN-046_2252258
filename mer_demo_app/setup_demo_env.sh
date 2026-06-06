#!/bin/bash
# mer_demo_app/setup_demo_env.sh
#
# Setup môi trường demo MER LaTeX OCR
# Yêu cầu : macOS Apple Silicon + Homebrew + Anaconda
# Chạy    : bash mer_demo_app/setup_demo_env.sh
# Sau đó  : conda activate mer_demo
#           cd /workspace/mer
#           PYTHONPATH=/workspace/mer streamlit run mer_demo_app/app.py

set -e

ENV_NAME="mer_demo"
PYTHON_VERSION="3.10"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
REQUIREMENTS="$SCRIPT_DIR/../requirements.txt"

echo "=================================================="
echo "  MER Demo App — Setup (macOS Apple Silicon)"
echo "=================================================="
echo "  Project root : $PROJECT_ROOT"
echo "  Conda env    : $ENV_NAME"

# ─── Step 1: BasicTeX ─────────────────────────────────────────────────────────
echo ""
echo "[1/6] Kiểm tra pdflatex..."

if command -v pdflatex &>/dev/null; then
    echo "  pdflatex đã có: $(which pdflatex)"
else
    echo "  Chưa có pdflatex → cài BasicTeX qua Homebrew..."
    brew install --cask basictex

    # Reload PATH
    export PATH="/Library/TeX/texbin:$PATH"
    eval "$(/usr/libexec/path_helper)"

    if ! command -v pdflatex &>/dev/null; then
        echo ""
        echo "  ERROR: pdflatex không tìm thấy sau khi cài."
        echo "  Chạy lệnh sau rồi chạy lại script:"
        echo "    export PATH=/Library/TeX/texbin:\$PATH"
        exit 1
    fi
    echo "  pdflatex OK: $(which pdflatex)"
fi

# Đảm bảo PATH có texbin cho các bước sau
export PATH="/Library/TeX/texbin:$PATH"

# ─── Step 2: LaTeX packages ───────────────────────────────────────────────────
echo ""
echo "[2/6] Cài LaTeX packages..."

sudo tlmgr update --self --verify-repo=none 2>/dev/null || true
sudo tlmgr install \
    standalone \
    preview \
    amsmath \
    amssymb \
    amsfonts \
    fonts-recommended \
    collection-fontsrecommended \
    2>/dev/null || true

echo "  LaTeX packages OK"

# ─── Step 3: Tạo conda env ────────────────────────────────────────────────────
echo ""
echo "[3/6] Tạo conda env: $ENV_NAME (Python $PYTHON_VERSION)..."

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "  env '$ENV_NAME' đã tồn tại → xoá và tạo lại..."
    conda env remove -n "$ENV_NAME" -y
fi

# Dùng conda-forge để có ARM-native packages
conda create -n "$ENV_NAME" python="$PYTHON_VERSION" -c conda-forge -y
echo "  conda env OK"

# ─── Helpers ──────────────────────────────────────────────────────────────────
CONDA_BASE=$(conda info --base)
PIP="$CONDA_BASE/envs/$ENV_NAME/bin/pip"
PYTHON="$CONDA_BASE/envs/$ENV_NAME/bin/python"

# ─── Step 4: requirements.txt ─────────────────────────────────────────────────
echo ""
echo "[4/6] Cài requirements.txt..."

"$PIP" install --upgrade pip --quiet

# Torch native Apple Silicon — KHÔNG dùng --index-url cpu
# pip install torch torchvision tự detect ARM build
"$PIP" install torch torchvision --quiet

# Cài phần còn lại trong requirements.txt (bỏ torch/torchvision đã cài)
grep -v -E "^(torch|torchvision|#|$)" "$REQUIREMENTS" | \
    "$PIP" install -r /dev/stdin --quiet

echo "  requirements.txt OK"

# ─── Step 5: Thêm packages cho demo app ───────────────────────────────────────
echo ""
echo "[5/6] Cài packages bổ sung cho demo app..."

"$PIP" install streamlit pyyaml --quiet

echo "  streamlit + pyyaml OK"

# ─── Step 6: Verify ───────────────────────────────────────────────────────────
echo ""
echo "[6/6] Verify..."

# pdflatex
echo "  pdflatex : $(pdflatex --version | head -1)"

# Python packages
"$PYTHON" - <<'PYEOF'
import sys
print(f"  python    : {sys.version.split()[0]}")

import torch
mps = torch.backends.mps.is_available()
print(f"  torch     : {torch.__version__}")
print(f"  MPS       : {'✅ available — dùng device=mps' if mps else '❌ không có — dùng cpu'}")

import torchvision
print(f"  torchvision: {torchvision.__version__}")

import streamlit
print(f"  streamlit : {streamlit.__version__}")

import PIL
print(f"  pillow    : {PIL.__version__}")

import yaml
print(f"  pyyaml    : OK")

import numpy as np
print(f"  numpy     : {np.__version__}")
PYEOF

# pdflatex smoke test
echo ""
echo "  pdflatex smoke test..."
"$PYTHON" - <<'PYEOF'
import subprocess, tempfile, pathlib, os

tex = r"""
\documentclass[preview,border=2pt]{standalone}
\usepackage{amsmath,amssymb}
\begin{document}
$\frac{x^2+1}{\sqrt{y}} = \sum_{i=0}^{n} i^2$
\end{document}
"""

env = os.environ.copy()
env["PATH"] = "/Library/TeX/texbin:" + env.get("PATH", "")

with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d)
    (p / "test.tex").write_text(tex)
    r = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode",
         "-output-directory", d, str(p / "test.tex")],
        capture_output=True, text=True, env=env
    )
    if (p / "test.pdf").exists():
        print("  pdflatex smoke test : ✅ OK")
    else:
        print("  pdflatex smoke test : ❌ FAIL")
        # In 10 dòng cuối log để debug
        lines = r.stdout.strip().split("\n")
        for l in lines[-10:]:
            print(f"    {l}")
PYEOF

# ─── Done ─────────────────────────────────────────────────────────────────────
echo ""
echo "=================================================="
echo "  Setup DONE"
echo ""
echo "  Nếu MPS available, sửa demo.yaml:"
echo "    device: mps"
echo ""
echo "  Chạy app:"
echo "    conda activate $ENV_NAME"
echo "    cd /workspace/mer"
echo "    PYTHONPATH="." streamlit run mer_demo_app/app.py"

# /Users/University/Final capstone/week1112-setup/requirements.txt
echo "=================================================="