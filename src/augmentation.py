# src/augmentation.py
"""
Image augmentation cho MER — chỉ apply lúc training.

Input : PIL Image hoặc Tensor [1, H, W] grayscale
Output: Tensor [1, H, W] — cùng size, giá trị [0, 1]

Augmentation nhẹ, không làm mất cấu trúc ký hiệu toán học:
  - RandomAffine  : translate ±2%, scale 95-105%  — shift/zoom nhẹ
  - GaussianBlur  : kernel=3, sigma=0.1-0.5        — simulate scan quality
  - RandomErasing : p=0.10, scale=1-3% area        — simulate ink dropout

KHÔNG dùng:
  - Rotation > 2°      — công thức nhạy cảm góc nghiêng
  - HorizontalFlip     — đảo thứ tự đọc
  - ColorJitter        — grayscale, vô nghĩa
  - RandomCrop         — cắt mất ký hiệu đầu/cuối
"""

from __future__ import annotations
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ── Train augmentation pipeline ──────────────────────────────────────────────

def build_train_transform(
    img_h: int = 96,
    img_w: int = 1280,
    translate: float  = 0.02,   # ±2% mỗi chiều
    scale_min: float  = 0.95,
    scale_max: float  = 1.05,
    blur_p:    float  = 0.3,    # xác suất apply blur
    blur_sigma: tuple = (0.1, 0.5),
    erase_p:   float  = 0.10,
    erase_scale: tuple = (0.01, 0.03),
) -> T.Compose:
    """
    Build train transform pipeline.
    Input : PIL Image grayscale
    Output: Tensor [1, H, W] float32 [0, 1]
    """
    return T.Compose([
        # 1. PIL → Tensor [1, H, W], normalize [0,1]
        T.ToTensor(),

        # 2. Affine: translate ±2%, scale 95-105%, không rotate
        T.RandomAffine(
            degrees     = 0,
            translate   = (translate, translate),
            scale       = (scale_min, scale_max),
            fill        = 1.0,   # fill = trắng (background)
        ),

        # 3. GaussianBlur — simulate scan quality
        T.RandomApply([
            T.GaussianBlur(kernel_size=3, sigma=blur_sigma)
        ], p=blur_p),

        # 4. RandomErasing — simulate ink dropout nhỏ
        T.RandomErasing(
            p           = erase_p,
            scale       = erase_scale,
            ratio       = (0.3, 3.3),
            value       = 1.0,   # erase = trắng
            inplace     = False,
        ),

        # 5. Clamp về [0, 1] phòng affine tạo ra giá trị ngoài range
        T.Lambda(lambda x: x.clamp(0.0, 1.0)),
    ])


def build_val_transform() -> T.Compose:
    """
    Val/test transform — chỉ ToTensor, không augment.
    Input : PIL Image grayscale
    Output: Tensor [1, H, W] float32 [0, 1]
    """
    return T.Compose([
        T.ToTensor(),
    ])


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import numpy as np
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  src/augmentation.py — Smoke Test")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    H, W = 96, 1280

    # Tạo fake ảnh grayscale PIL
    arr = (np.random.rand(H, W) * 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")

    # ── Test 1: val transform ─────────────────────────────────────────────
    print("\n[Test 1] Val transform — no augment")
    val_tfm = build_val_transform()
    t = val_tfm(img)
    print(f"  Output shape  : {tuple(t.shape)}  ← [1, {H}, {W}]")
    print(f"  Value range   : [{t.min():.3f}, {t.max():.3f}]")
    assert t.shape  == (1, H, W), f"Shape sai: {t.shape}"
    assert t.min()  >= 0.0
    assert t.max()  <= 1.0
    # Val transform phải deterministic
    t2 = val_tfm(img)
    assert torch.equal(t, t2), "Val transform phải deterministic"
    print("  ✓ Test 1 PASSED")

    # ── Test 2: train transform shape + range ─────────────────────────────
    print("\n[Test 2] Train transform — shape + range")
    train_tfm = build_train_transform()
    torch.manual_seed(42)
    t_aug = train_tfm(img)
    print(f"  Output shape  : {tuple(t_aug.shape)}  ← [1, {H}, {W}]")
    print(f"  Value range   : [{t_aug.min():.3f}, {t_aug.max():.3f}]")
    assert t_aug.shape == (1, H, W), f"Shape sai: {t_aug.shape}"
    assert t_aug.min() >= 0.0,  "Min phải >= 0"
    assert t_aug.max() <= 1.0,  "Max phải <= 1"
    print("  ✓ Test 2 PASSED")

    # ── Test 3: train transform tạo ra variation ──────────────────────────
    print("\n[Test 3] Train transform — variation check")
    outputs = [train_tfm(img) for _ in range(20)]
    diffs = sum(1 for o in outputs[1:] if not torch.equal(o, outputs[0]))
    print(f"  Khác nhau qua 20 runs: {diffs}/19  (expect > 0)")
    assert diffs > 0, "Train transform phải tạo ra variation"
    print("  ✓ Test 3 PASSED")

    # ── Test 4: fill=1.0 (white background) ──────────────────────────────
    print("\n[Test 4] Fill = white (1.0) khi affine")
    # Ảnh toàn đen → sau affine translate, vùng fill phải = 1.0 (trắng)
    black_arr = np.zeros((H, W), dtype=np.uint8)
    black_img = Image.fromarray(black_arr, mode="L")
    # Force translate để có vùng fill
    forced_tfm = T.Compose([
        T.ToTensor(),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1), fill=1.0),
        T.Lambda(lambda x: x.clamp(0.0, 1.0)),
    ])
    torch.manual_seed(0)
    t_black = forced_tfm(black_img)
    has_white = (t_black > 0.9).any().item()
    print(f"  Có vùng trắng sau translate: {has_white}  (expect True)")
    assert has_white, "Vùng fill sau affine phải = trắng (1.0)"
    print("  ✓ Test 4 PASSED")

    # ── Test 5: build_train_transform custom params ───────────────────────
    print("\n[Test 5] Custom params")
    custom_tfm = build_train_transform(
        translate=0.05, scale_min=0.90, scale_max=1.10,
        blur_p=0.5, erase_p=0.20,
    )
    t_custom = custom_tfm(img)
    assert t_custom.shape == (1, H, W)
    assert t_custom.min() >= 0.0
    assert t_custom.max() <= 1.0
    print(f"  Custom transform shape: {tuple(t_custom.shape)}  ✓")
    print("  ✓ Test 5 PASSED")

    print(f"\n{'='*60}")
    print("  ✅  src/augmentation.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")