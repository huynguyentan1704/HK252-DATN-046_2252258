# mer_encoder/fusion/multiscale_fusion.py
"""
Multi-Scale Fusion — gộp f_low + f_mid + f_high → fused [B, 256, 48, 640]

Pipeline:
  1. Conv1x1 project mỗi scale về d_model=256
  2. Upsample f_mid (48,320) và f_high (48,160) về size f_low (48,640)
     — chỉ upsample W vì H đã bằng nhau (stride trick giữ H=48)
  3. Cộng 3 scale lại → FuseConv (Conv1x1 → BN → ReLU) → fused

Output: [B, 256, 48, 640]

Test: python -m mer_encoder.fusion.multiscale_fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleFusion(nn.Module):
    """
    Inputs : f_low  [B, 128, 48, 640]
              f_mid  [B, 256, 48, 320]
              f_high [B, 512, 48, 160]
    Output : fused  [B, d_model, 48, 640]
    """

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.d_model = d_model

        # ── Project mỗi scale về d_model ──────────────────────────────────
        self.proj_low  = nn.Conv2d(128, d_model, kernel_size=1, bias=False)
        self.proj_mid  = nn.Conv2d(256, d_model, kernel_size=1, bias=False)
        self.proj_high = nn.Conv2d(512, d_model, kernel_size=1, bias=False)

        # ── FuseConv: Conv1x1 → BN → ReLU ─────────────────────────────────
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self,
                f_low  : torch.Tensor,   # [B, 128, 48, 640]
                f_mid  : torch.Tensor,   # [B, 256, 48, 320]
                f_high : torch.Tensor,   # [B, 512, 48, 160]
                ) -> torch.Tensor:       # [B, 256, 48, 640]

        target_h = f_low.shape[2]   # 48
        target_w = f_low.shape[3]   # 640

        # Bước 1: project về d_model
        p_low  = self.proj_low(f_low)    # [B, 256, 48, 640]
        p_mid  = self.proj_mid(f_mid)    # [B, 256, 48, 320]
        p_high = self.proj_high(f_high)  # [B, 256, 48, 160]

        # Bước 2: upsample về size f_low (chỉ W thay đổi, H đã bằng nhau)
        p_mid  = F.interpolate(p_mid,  size=(target_h, target_w),
                               mode="bilinear", align_corners=False)
        p_high = F.interpolate(p_high, size=(target_h, target_w),
                               mode="bilinear", align_corners=False)

        # Bước 3: cộng 3 scale + FuseConv
        fused = self.fuse_conv(p_low + p_mid + p_high)   # [B, 256, 48, 640]
        return fused


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    # Import CNN backbone để test end-to-end
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))
    from mer_encoder.backbone.cnn_backbone import CNNBackbone

    cnn   = CNNBackbone().to(device)
    model = MultiScaleFusion(d_model=256).to(device)

    # ── Test 1: shape assertions ───────────────────────────────────────────
    print("\n[Test 1] Shape assertions")
    B = 2
    x = torch.randn(B, 1, 96, 1280, device=device)

    with torch.no_grad():
        f_low, f_mid, f_high = cnn(x)
        fused = model(f_low, f_mid, f_high)

    print(f"  f_low  : {tuple(f_low.shape)}")
    print(f"  f_mid  : {tuple(f_mid.shape)}")
    print(f"  f_high : {tuple(f_high.shape)}")
    print(f"  fused  : {tuple(fused.shape)}")

    assert fused.shape == (B, 256, 48, 640), \
        f"fused shape sai: {fused.shape}"
    assert fused.shape[2] == 48,  "H phải giữ nguyên 48"
    assert fused.shape[3] == 640, "W phải là 640"
    print("  ✓ Test 1 PASSED")

    # ── Test 2: gradient flow qua cả CNN + Fusion ──────────────────────────
    print("\n[Test 2] Gradient flow CNN → Fusion")
    x_g = torch.randn(B, 1, 96, 1280, device=device, requires_grad=True)
    fl, fm, fh = cnn(x_g)
    fused_g    = model(fl, fm, fh)
    fused_g.mean().backward()
    assert x_g.grad is not None
    print(f"  input grad norm : {x_g.grad.norm():.4f}")
    print("  ✓ Test 2 PASSED")

    # ── Test 3: batch=16 VRAM check ───────────────────────────────────────
    print("\n[Test 3] Batch=16 VRAM check")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x16 = torch.randn(16, 1, 96, 1280, device=device)
    with torch.no_grad():
        fl16, fm16, fh16 = cnn(x16)
        fused16 = model(fl16, fm16, fh16)
    assert fused16.shape == (16, 256, 48, 640)
    if device.type == "cuda":
        mem = torch.cuda.memory_allocated() / 1024**2
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  VRAM current : {mem:.1f} MB")
        print(f"  VRAM peak    : {peak:.1f} MB")
    print("  ✓ Test 3 PASSED")

    # ── Test 4: param count ────────────────────────────────────────────────
    print("\n[Test 4] Parameter count")
    total = sum(p.numel() for p in model.parameters())
    print(f"  Fusion params : {total:,}")
    print("  ✓ Test 4 PASSED")

    print(f"\n{'='*60}")
    print("✅  multiscale_fusion.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")