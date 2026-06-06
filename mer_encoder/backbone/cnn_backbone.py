# mer_encoder/backbone/cnn_backbone.py
"""
CNN Backbone — 3 ResNet-style blocks với stride trick.

Stride trick (CRITICAL — HVT paper +15% acc):
  Block 2, 3 dùng MaxPool(1,2) thay MaxPool(2,2)
  → chỉ downsample W, giữ H=48
  → chiều ngang chứa thứ tự đọc token, không được mất spatial separation

Output shapes (input B,1,96,1280):
  f_low  : [B, 128, 48, 640]
  f_mid  : [B, 256, 48, 320]
  f_high : [B, 512, 48, 160]

Test: python -m mer_encoder.backbone.cnn_backbone
"""

import torch
import torch.nn as nn
from typing import Tuple


class ConvBnRelu(nn.Sequential):
    """Conv2d → BatchNorm2d → ReLU"""
    def __init__(self, in_ch: int, out_ch: int,
                 kernel: int = 3, stride: int = 1, padding: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                      padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class CNNBackbone(nn.Module):
    """
    3-block CNN backbone.

    Block 1: MaxPool(2,2) → f_low  (B, 128, 48, 640)   ← downsample H và W
    Block 2: MaxPool(1,2) → f_mid  (B, 256, 48, 320)   ← stride trick: giữ H
    Block 3: MaxPool(1,2) → f_high (B, 512, 48, 160)   ← stride trick: giữ H
    """

    def __init__(self):
        super().__init__()

        # ── Block 1 ───────────────────────────────────────────────────────
        self.block1 = nn.Sequential(
            ConvBnRelu(1,   32),
            ConvBnRelu(32,  64),
            ConvBnRelu(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),   # H: 96→48, W: 1280→640
        )

        # ── Block 2 ───────────────────────────────────────────────────────
        self.block2 = nn.Sequential(
            ConvBnRelu(128, 128),
            ConvBnRelu(128, 256),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),  # H: 48→48 (giữ), W: 640→320
        )

        # ── Block 3 ───────────────────────────────────────────────────────
        self.block3 = nn.Sequential(
            ConvBnRelu(256, 256),
            ConvBnRelu(256, 512),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),  # H: 48→48 (giữ), W: 320→160
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x      : [B, 1, 96, 1280]
        return : f_low  [B, 128, 48, 640]
                 f_mid  [B, 256, 48, 320]
                 f_high [B, 512, 48, 160]
        """
        f_low  = self.block1(x)
        f_mid  = self.block2(f_low)
        f_high = self.block3(f_mid)
        return f_low, f_mid, f_high


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    model = CNNBackbone().to(device)

    # ── Test 1: shape assertions ───────────────────────────────────────────
    print("\n[Test 1] Shape assertions")
    B = 2
    x = torch.randn(B, 1, 96, 1280, device=device)

    f_low, f_mid, f_high = model(x)
    print(f"  input  : {tuple(x.shape)}")
    print(f"  f_low  : {tuple(f_low.shape)}")
    print(f"  f_mid  : {tuple(f_mid.shape)}")
    print(f"  f_high : {tuple(f_high.shape)}")

    assert f_low.shape  == (B, 128, 48, 640), f"f_low shape sai:  {f_low.shape}"
    assert f_mid.shape  == (B, 256, 48, 320), f"f_mid shape sai:  {f_mid.shape}"
    assert f_high.shape == (B, 512, 48, 160), f"f_high shape sai: {f_high.shape}"

    # Kiểm tra H=48 được giữ nguyên ở block 2, 3
    assert f_low.shape[2]  == 48, "Block 1: H phải là 48"
    assert f_mid.shape[2]  == 48, "Block 2: stride trick H phải giữ 48"
    assert f_high.shape[2] == 48, "Block 3: stride trick H phải giữ 48"
    print("  ✓ Test 1 PASSED — stride trick H=48 confirmed")

    # ── Test 2: gradient flow ──────────────────────────────────────────────
    print("\n[Test 2] Gradient flow")
    x_g = torch.randn(B, 1, 96, 1280, device=device, requires_grad=True)
    f_low_g, f_mid_g, f_high_g = model(x_g)
    loss = f_low_g.mean() + f_mid_g.mean() + f_high_g.mean()
    loss.backward()
    assert x_g.grad is not None
    print(f"  input grad norm: {x_g.grad.norm():.4f}")
    print("  ✓ Test 2 PASSED")

    # ── Test 3: batch size = 16 (RTX 4090 target) ─────────────────────────
    print("\n[Test 3] Batch size=16 (RTX 4090 target)")
    x16 = torch.randn(16, 1, 96, 1280, device=device)
    with torch.no_grad():
        fl, fm, fh = model(x16)
    assert fl.shape == (16, 128, 48, 640)
    assert fm.shape == (16, 256, 48, 320)
    assert fh.shape == (16, 512, 48, 160)
    if device.type == "cuda":
        mem = torch.cuda.memory_allocated() / 1024**2
        print(f"  VRAM used: {mem:.1f} MB")
    print("  ✓ Test 3 PASSED")

    # ── Test 4: param count ────────────────────────────────────────────────
    print("\n[Test 4] Parameter count")
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params     : {total:,}")
    print(f"  Trainable params : {train:,}")
    print("  ✓ Test 4 PASSED")

    print(f"\n{'='*60}")
    print("✅  cnn_backbone.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")