# mer_encoder/fusion/positional_encoding_2d.py
"""
2D Positional Encoding — Additive (CRITICAL — prerequisite CoMER ARM Phase 3)

Thiết kế:
  PE_h : sinusoidal theo H → (H, d_model/2) = (48, 128)
  PE_w : sinusoidal theo W → (W, d_model/2) = (640, 128)
  2DPE = concat[PE_h expanded, PE_w expanded] → (H, W, d_model) = (48, 640, 256)

ADD vào fused (không concat vào channel):
  fused = fused + 2DPE.permute(2,0,1).unsqueeze(0)   # broadcast B

Tại sao additive (không concat):
  - Giữ nguyên d_model=256, không tăng channel
  - Decoder CrossAttn(query=x_t, key=A) tự học attend đúng vị trí
  - Phase 3 CoMER ARM cần A shape [B, 480, 256] — concat sẽ phá vỡ

Test: python -m mer_encoder.fusion.positional_encoding_2d
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding2D(nn.Module):
    """
    Sinusoidal 2D PE, additive vào feature map.

    Args:
        d_model : int = 256  — phải chẵn (d_model/2 cho mỗi chiều)
        max_h   : int = 48   — chiều cao feature map sau CNN
        max_w   : int = 640  — chiều rộng feature map sau CNN + Fusion
    """

    def __init__(self, d_model: int = 256, max_h: int = 48, max_w: int = 640):
        super().__init__()
        assert d_model % 2 == 0, f"d_model phải chẵn, got {d_model}"

        self.d_model = d_model
        d_half = d_model // 2   # 128 — mỗi chiều dùng d_model/2 dims

        # ── PE_h: sinusoidal theo H ────────────────────────────────────────
        # shape: (max_h, d_half)
        pe_h = self._sinusoidal_encoding(max_h, d_half)   # (48, 128)

        # ── PE_w: sinusoidal theo W ────────────────────────────────────────
        # shape: (max_w, d_half)
        pe_w = self._sinusoidal_encoding(max_w, d_half)   # (640, 128)

        # ── Expand và concat thành 2DPE (H, W, d_model) ───────────────────
        # PE_h: (48, 128) → (48, 1, 128) → expand (48, 640, 128)
        # PE_w: (640, 128) → (1, 640, 128) → expand (48, 640, 128)
        pe_h_exp = pe_h.unsqueeze(1).expand(max_h, max_w, d_half)
        pe_w_exp = pe_w.unsqueeze(0).expand(max_h, max_w, d_half)

        # concat theo dim=-1 → (48, 640, 256)
        pe_2d = torch.cat([pe_h_exp, pe_w_exp], dim=-1)   # (H, W, d_model)

        # Register as buffer — không train, tự move khi .to(device)
        self.register_buffer("pe_2d", pe_2d)   # (H, W, d_model)

    @staticmethod
    def _sinusoidal_encoding(length: int, d: int) -> torch.Tensor:
        """
        Sinusoidal encoding chuẩn.
        position: (length, 1)
        div_term : (d/2,) — frequency
        → (length, d)
        """
        pe     = torch.zeros(length, d)
        pos    = torch.arange(length, dtype=torch.float).unsqueeze(1)   # (L, 1)
        div    = torch.exp(
            torch.arange(0, d, 2, dtype=torch.float) * (-math.log(10000.0) / d)
        )   # (d/2,)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe   # (length, d)

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        """
        fused : [B, d_model, H, W]
        return: [B, d_model, H, W]  — fused + 2DPE (additive)

        2DPE shape: (H, W, d_model) → permute(2,0,1) → (d_model, H, W)
                    → unsqueeze(0) → (1, d_model, H, W) → broadcast B
        """
        # pe_2d: (H, W, d_model) → (1, d_model, H, W)
        pe = self.pe_2d.permute(2, 0, 1).unsqueeze(0)   # (1, 256, 48, 640)
        return fused + pe


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

    from mer_encoder.backbone.cnn_backbone import CNNBackbone
    from mer_encoder.fusion.multiscale_fusion import MultiScaleFusion

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    cnn   = CNNBackbone().to(device)
    fuse  = MultiScaleFusion(d_model=256).to(device)
    pe2d  = PositionalEncoding2D(d_model=256, max_h=48, max_w=640).to(device)

    # ── Test 1: shape ──────────────────────────────────────────────────────
    print("\n[Test 1] Shape — fused + 2DPE không thay đổi shape")
    B = 2
    x = torch.randn(B, 1, 96, 1280, device=device)
    with torch.no_grad():
        fl, fm, fh = cnn(x)
        fused      = fuse(fl, fm, fh)
        out        = pe2d(fused)

    print(f"  fused before PE : {tuple(fused.shape)}")
    print(f"  fused after PE  : {tuple(out.shape)}")
    assert out.shape == fused.shape == (B, 256, 48, 640), \
        f"Shape sai: {out.shape}"
    print("  ✓ Test 1 PASSED — shape bất biến")

    # ── Test 2: PE thực sự thay đổi giá trị (không phải identity) ─────────
    print("\n[Test 2] PE != zero — additive có tác dụng")
    diff = (out - fused).abs()
    print(f"  |out - fused| mean : {diff.mean():.4f}  (expect > 0)")
    print(f"  |out - fused| max  : {diff.max():.4f}")
    assert diff.mean() > 0, "PE không có tác dụng!"
    print("  ✓ Test 2 PASSED")

    # ── Test 3: PE là deterministic buffer (không đổi qua 2 lần forward) ──
    print("\n[Test 3] PE deterministic — buffer không thay đổi")
    with torch.no_grad():
        out1 = pe2d(fused)
        out2 = pe2d(fused)
    assert torch.equal(out1, out2), "PE không deterministic!"
    print("  ✓ Test 3 PASSED")

    # ── Test 4: PE_h và PE_w encode vị trí khác nhau ──────────────────────
    print("\n[Test 4] PE_h và PE_w khác nhau theo vị trí")
    pe_buf = pe2d.pe_2d   # (48, 640, 256)
    # Cùng W position, khác H → PE_h khác nhau
    pe_row0 = pe_buf[0,  0, :128]    # H=0, PE_h part
    pe_row1 = pe_buf[10, 0, :128]    # H=10, PE_h part
    assert not torch.equal(pe_row0, pe_row1), "PE_h không encode H position!"
    # Cùng H position, khác W → PE_w khác nhau
    pe_col0 = pe_buf[0,   0, 128:]   # W=0,  PE_w part
    pe_col1 = pe_buf[0, 100, 128:]   # W=100, PE_w part
    assert not torch.equal(pe_col0, pe_col1), "PE_w không encode W position!"
    print(f"  PE_h[H=0]  vs PE_h[H=10]  diff mean: {(pe_row0-pe_row1).abs().mean():.4f}")
    print(f"  PE_w[W=0]  vs PE_w[W=100] diff mean: {(pe_col0-pe_col1).abs().mean():.4f}")
    print("  ✓ Test 4 PASSED")

    # ── Test 5: gradient flow ──────────────────────────────────────────────
    print("\n[Test 5] Gradient flow qua PE (buffer không train)")
    x_g   = torch.randn(B, 1, 96, 1280, device=device, requires_grad=True)
    fl, fm, fh = cnn(x_g)
    fused_g    = fuse(fl, fm, fh)
    out_g      = pe2d(fused_g)
    out_g.mean().backward()
    assert x_g.grad is not None
    pe_params  = list(pe2d.parameters())
    print(f"  PE trainable params : {len(pe_params)}  (expect 0 — buffer only)")
    print(f"  input grad norm     : {x_g.grad.norm():.4f}")
    assert len(pe_params) == 0, "PE không được có trainable params!"
    print("  ✓ Test 5 PASSED — PE là buffer, không train")

    # ── Test 6: batch=16 VRAM ─────────────────────────────────────────────
    print("\n[Test 6] Batch=16 VRAM check")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x16 = torch.randn(16, 1, 96, 1280, device=device)
    with torch.no_grad():
        fl16, fm16, fh16 = cnn(x16)
        fused16          = fuse(fl16, fm16, fh16)
        out16            = pe2d(fused16)
    assert out16.shape == (16, 256, 48, 640)
    if device.type == "cuda":
        mem  = torch.cuda.memory_allocated() / 1024**2
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  VRAM current : {mem:.1f} MB")
        print(f"  VRAM peak    : {peak:.1f} MB")
    print("  ✓ Test 6 PASSED")

    print(f"\n{'='*60}")
    print("✅  positional_encoding_2d.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")