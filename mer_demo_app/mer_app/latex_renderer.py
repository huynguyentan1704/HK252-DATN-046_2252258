# mer_demo_app/mer_app/latex_renderer.py
"""
Render LaTeX string → PIL.Image trong RAM

Pipeline:
  latex_str
    → wrap standalone template
    → pdflatex trong tempdir (tự xoá)
    → pdf → PIL.Image qua pdf2image hoặc ghostscript
    → crop tight + white background

Public API:
  render_latex_to_image(
      latex_str: str,
      dpi: int = 150,
  ) -> tuple[PIL.Image | None, bool, str | None]
"""

import os
import subprocess
import tempfile
import pathlib
from PIL import Image

# PATH đảm bảo tìm được pdflatex trên macOS
_TEX_BIN = "/Library/TeX/texbin"

LATEX_TEMPLATE = r"""\documentclass[preview,border=8pt]{{standalone}}
\usepackage{{amsmath}}
\usepackage{{amssymb}}
\usepackage{{amsfonts}}
\begin{{document}}
${}$
\end{{document}}
"""


def _get_env() -> dict:
    """Trả về os.environ với PATH có texbin."""
    env = os.environ.copy()
    if _TEX_BIN not in env.get("PATH", ""):
        env["PATH"] = _TEX_BIN + ":" + env.get("PATH", "")
    return env


def _pdf_to_pil(pdf_path: str, dpi: int) -> Image.Image | None:
    """
    Convert PDF → PIL.Image.
    Thử pdf2image trước, fallback ghostscript.
    """
    # ── Strategy 1: pdf2image ─────────────────────────────────────────────
    try:
        from pdf2image import convert_from_path
        pages = convert_from_path(pdf_path, dpi=dpi)
        if pages:
            return pages[0].convert("RGB")
    except Exception:
        pass

    # ── Strategy 2: ghostscript subprocess ───────────────────────────────
    try:
        out_png = pdf_path.replace(".pdf", "_gs.png")
        r = subprocess.run(
            [
                "gs",
                "-dNOPAUSE", "-dBATCH", "-dSAFER",
                f"-r{dpi}",
                "-sDEVICE=png16m",
                f"-sOutputFile={out_png}",
                pdf_path,
            ],
            capture_output=True, text=True,
            env=_get_env(),
        )
        if pathlib.Path(out_png).exists():
            return Image.open(out_png).convert("RGB")
    except Exception:
        pass

    return None


def _crop_tight(img: Image.Image) -> Image.Image:
    """
    Crop bỏ viền trắng thừa xung quanh công thức.
    Giữ padding nhỏ 4px.
    """
    import numpy as np
    arr = np.array(img.convert("L"))
    # Tìm vùng không phải trắng (pixel < 250)
    mask = arr < 250
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return img
    r_min, r_max = np.where(rows)[0][[0, -1]]
    c_min, c_max = np.where(cols)[0][[0, -1]]
    pad = 4
    r_min = max(0, r_min - pad)
    r_max = min(arr.shape[0], r_max + pad)
    c_min = max(0, c_min - pad)
    c_max = min(arr.shape[1], c_max + pad)
    return img.crop((c_min, r_min, c_max, r_max))


def render_latex_to_image(
    latex_str: str,
    dpi: int = 150,
) -> tuple[Image.Image | None, bool, str | None]:
    """
    Input : latex_str — LaTeX string (không cần $ wrapper, đã add trong template)
    Output: (PIL.Image | None, compile_ok, error_msg)
    """
    # Guard: rỗng
    if not latex_str or not latex_str.strip():
        return None, False, "empty latex string"

    # Guard: pdflatex có không
    env = _get_env()
    try:
        subprocess.run(
            ["pdflatex", "--version"],
            capture_output=True, env=env, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None, False, "pdflatex not found — chạy setup_demo_env.sh"

    with tempfile.TemporaryDirectory() as tmpdir:
        d = pathlib.Path(tmpdir)
        tex_path = d / "formula.tex"
        pdf_path = d / "formula.pdf"

        # Ghi .tex
        tex_content = LATEX_TEMPLATE.format(latex_str)
        tex_path.write_text(tex_content, encoding="utf-8")

        # Chạy pdflatex
        result = subprocess.run(
            [
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory", str(d),
                str(tex_path),
            ],
            capture_output=True,
            text=True,
            env=env,
        )

        # Kiểm tra PDF
        if not pdf_path.exists():
            # Lấy 8 dòng cuối log để debug
            log_lines = result.stdout.strip().split("\n")
            error_msg = "\n".join(log_lines[-8:])
            return None, False, error_msg

        # PDF → PIL
        img = _pdf_to_pil(str(pdf_path), dpi=dpi)
        if img is None:
            return None, False, "pdf convert failed — thiếu pdf2image hoặc ghostscript"

        # Crop tight
        img = _crop_tight(img)

        # Đảm bảo min height dễ nhìn
        if img.height < 60:
            scale = 60 / img.height
            img = img.resize(
                (int(img.width * scale), 60),
                Image.LANCZOS
            )

        return img, True, None


# ─── Smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":

    tests = [
        ("simple fraction",    r"\frac{x^2+1}{\sqrt{y}}"),
        ("sum notation",       r"\sum_{i=0}^{n} i^2 = \frac{n(n+1)(2n+1)}{6}"),
        ("empty string",       ""),
        ("invalid latex",      r"\frac{{{"),
    ]

    for name, latex in tests:
        img, ok, err = render_latex_to_image(latex, dpi=150)
        status = "✅ OK" if ok else "❌ FAIL"
        print(f"[{name}]")
        print(f"  compile_ok : {status}")
        if ok:
            print(f"  image size : {img.size}")
        else:
            print(f"  error      : {err[:80] if err else None}")
        print()

    print("✅ latex_renderer.py — smoke test done")