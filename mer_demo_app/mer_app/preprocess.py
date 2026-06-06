# mer_demo_app/mer_app/preprocess.py
"""
Preprocess PIL Image → Tensor [1, 1, 96, 1280]

Pipeline:
  PIL.Image (bất kỳ size/mode)
    → grayscale
    → resize giữ aspect ratio, fit H=96
    → pad white canvas 96×1280 align-left
    → normalize [0, 1]
    → invert nếu background tối (nền đen → nền trắng)
    → Tensor [1, 1, 96, 1280] float32

Public API:
  preprocess_image(pil_img, height=96, width=1280) -> Tensor
"""

import torch
import numpy as np
from PIL import Image


def preprocess_image(
    pil_img: Image.Image,
    target_h: int = 96,
    target_w: int = 1280,
) -> torch.Tensor:
    """
    Input : PIL.Image — bất kỳ mode, size
    Output: torch.Tensor [1, 1, 96, 1280] float32
            convention: 0.0 = đen (mực), 1.0 = trắng (nền)
    """
    # 1. Grayscale
    img = pil_img.convert("L")

    # 2. Resize giữ aspect ratio → H = target_h
    orig_w, orig_h = img.size
    scale = target_h / orig_h
    new_w = int(orig_w * scale)
    new_w = min(new_w, target_w)    # không vượt canvas width
    new_w = max(new_w, 1)           # tối thiểu 1px
    img = img.resize((new_w, target_h), Image.LANCZOS)

    # 3. Pad vào canvas trắng 96×1280 align-left
    canvas = Image.new("L", (target_w, target_h), color=255)
    canvas.paste(img, (0, 0))

    # 4. Normalize [0, 1]
    arr = np.array(canvas, dtype=np.float32) / 255.0   # [96, 1280]

    # 5. Invert nếu background tối
    #    Convention của dataset: nền trắng (~1.0), mực đen (~0.0)
    #    Nếu mean > 0.5 → nền trắng → giữ nguyên
    #    Nếu mean < 0.5 → nền tối   → invert
    if arr.mean() < 0.5:
        arr = 1.0 - arr

    # 6. Tensor [1, 1, H, W]
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1,1,96,1280]

    return tensor


# ─── Smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Case 1: ảnh RGB bình thường
    img_rgb = Image.new("RGB", (640, 48), color=(255, 255, 255))
    t = preprocess_image(img_rgb)
    print(f"[Case 1] RGB input  → shape: {tuple(t.shape)}  min={t.min():.2f} max={t.max():.2f}")
    assert t.shape == (1, 1, 96, 1280), f"Shape sai: {t.shape}"
    print("  ✓ PASSED")

    # Case 2: ảnh nhỏ
    img_small = Image.new("L", (100, 30), color=200)
    t2 = preprocess_image(img_small)
    print(f"[Case 2] Small input → shape: {tuple(t2.shape)}")
    assert t2.shape == (1, 1, 96, 1280)
    print("  ✓ PASSED")

    # Case 3: ảnh nền tối → phải invert
    img_dark = Image.new("L", (400, 40), color=20)   # nền đen
    t3 = preprocess_image(img_dark)
    print(f"[Case 3] Dark input  → mean={t3.mean():.3f}  (expect > 0.5 sau invert)")
    assert t3.mean() > 0.5, "Invert không hoạt động"
    print("  ✓ PASSED")

    # Case 4: ảnh rộng hơn canvas → clamp width
    img_wide = Image.new("L", (5000, 96), color=255)
    t4 = preprocess_image(img_wide)
    print(f"[Case 4] Wide input  → shape: {tuple(t4.shape)}")
    assert t4.shape == (1, 1, 96, 1280)
    print("  ✓ PASSED")

    print("\n✅ preprocess.py — ALL PASSED")