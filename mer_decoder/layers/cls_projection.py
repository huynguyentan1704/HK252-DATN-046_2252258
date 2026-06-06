# mer_decoder/layers/cls_projection.py
"""
CLS Projection — inject h_cls vào BOS timestep của decoder.

Thiết kế:
  cls_proj = Sequential(Linear(256,256), Tanh())
  x[:, 0:1] += cls_proj(h_cls).unsqueeze(1)

Lý do:
  h_cls biết tổng quát formula (struct, length, first tokens)
  → inject vào BOS → CrossAttn bước đầu tiên chính xác hơn từ đầu
  → HVT ablation: +8% BLEU

Chỉ inject vào timestep 0 (BOS), không ảnh hưởng các timestep khác.

Test: python -m mer_decoder.layers.cls_projection
"""

import torch
import torch.nn as nn


class CLSProjection(nn.Module):
    """
    Args:
        d_model : int = 256
    """

    def __init__(self, d_model: int = 256):
        super().__init__()
        self.cls_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.cls_proj[0].weight)
        nn.init.zeros_(self.cls_proj[0].bias)

    def forward(self,
                x     : torch.Tensor,   # [B, T, 256] — decoder embeddings
                h_cls : torch.Tensor,   # [B, 256]    — encoder CLS output
                ) -> torch.Tensor:      # [B, T, 256]
        """
        Inject cls_proj(h_cls) vào timestep 0 (BOS) của x.
        Các timestep khác giữ nguyên.
        """
        # cls_proj(h_cls): (B, 256) → (B, 1, 256)
        cls_vec = self.cls_proj(h_cls).unsqueeze(1)   # (B, 1, 256)

        # Clone để không modify in-place (safe với autograd)
        x = x.clone()
        x[:, 0:1] = x[:, 0:1] + cls_vec

        return x   # [B, T, 256]


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    B, T, D = 4, 30, 256
    model = CLSProjection(d_model=D).to(device)

    # ── Test 1: output shape ───────────────────────────────────────────────
    print("\n[Test 1] Output shape")
    x     = torch.randn(B, T, D, device=device)
    h_cls = torch.randn(B, D,    device=device)
    out   = model(x, h_cls)
    print(f"  input  : {tuple(x.shape)}")
    print(f"  output : {tuple(out.shape)}")
    assert out.shape == (B, T, D), f"Shape sai: {out.shape}"
    print("  ✓ Test 1 PASSED")

    # ── Test 2: chỉ timestep 0 thay đổi ───────────────────────────────────
    print("\n[Test 2] Chỉ timestep 0 bị modify")
    with torch.no_grad():
        out2 = model(x, h_cls)

    # Timestep 0 phải khác
    diff_t0 = (out2[:, 0, :] - x[:, 0, :]).abs().mean().item()
    # Timestep 1+ phải giống hệt
    diff_rest = (out2[:, 1:, :] - x[:, 1:, :]).abs().max().item()

    print(f"  |out[:,0] - x[:,0]| mean : {diff_t0:.4f}   (expect > 0)")
    print(f"  |out[:,1:] - x[:,1:]| max: {diff_rest:.6f}  (expect = 0)")
    assert diff_t0   >  0,    "Timestep 0 phải thay đổi!"
    assert diff_rest == 0.0,  "Timestep 1+ không được thay đổi!"
    print("  ✓ Test 2 PASSED — chỉ BOS timestep bị inject")

    # ── Test 3: Tanh bound — output bounded [-1+x, 1+x] ──────────────────
    print("\n[Test 3] Tanh output bounded")
    cls_vec = model.cls_proj(h_cls)
    print(f"  cls_proj output range: [{cls_vec.min():.4f}, {cls_vec.max():.4f}]")
    assert cls_vec.min() >= -1.0 - 1e-6, "Tanh phải >= -1"
    assert cls_vec.max() <=  1.0 + 1e-6, "Tanh phải <= 1"
    print("  ✓ Test 3 PASSED — Tanh bounded [-1, 1]")

    # ── Test 4: gradient flow ──────────────────────────────────────────────
    print("\n[Test 4] Gradient flow")
    x_g     = torch.randn(B, T, D, device=device, requires_grad=True)
    h_cls_g = torch.randn(B, D,    device=device, requires_grad=True)
    out_g   = model(x_g, h_cls_g)
    out_g.mean().backward()

    assert x_g.grad     is not None, "x không có grad!"
    assert h_cls_g.grad is not None, "h_cls không có grad!"
    print(f"  x.grad     norm : {x_g.grad.norm():.4f}")
    print(f"  h_cls.grad norm : {h_cls_g.grad.norm():.4f}")

    # Grad của h_cls phải đến từ timestep 0
    # Grad của x timestep 0 phải = 1 (identity + inject)
    # Grad của x timestep 1+ phải = 1 (identity, không đổi)
    assert x_g.grad[:, 1:].abs().mean() > 0, "Grad phải flow qua tất cả timesteps"
    print("  ✓ Test 4 PASSED")

    # ── Test 5: h_cls khác nhau → timestep 0 khác nhau ────────────────────
    print("\n[Test 5] h_cls khác nhau → inject khác nhau")
    h1 = torch.zeros(B, D, device=device)
    h2 = torch.ones(B, D,  device=device)
    with torch.no_grad():
        out_h1 = model(x, h1)
        out_h2 = model(x, h2)
    diff_inject = (out_h1[:, 0] - out_h2[:, 0]).abs().mean().item()
    diff_rest   = (out_h1[:, 1:] - out_h2[:, 1:]).abs().max().item()
    print(f"  Timestep 0 diff (h1 vs h2) : {diff_inject:.4f}  (expect > 0)")
    print(f"  Timestep 1+ diff            : {diff_rest:.6f}  (expect = 0)")
    assert diff_inject > 0
    assert diff_rest   == 0.0
    print("  ✓ Test 5 PASSED")

    # ── Test 6: param count ────────────────────────────────────────────────
    print("\n[Test 6] Parameter count")
    total = sum(p.numel() for p in model.parameters())
    print(f"  CLSProjection params : {total:,}  (Linear 256×256 + bias)")
    assert total == 256 * 256 + 256, f"Param count sai: {total}"
    print("  ✓ Test 6 PASSED")

    print(f"\n{'='*60}")
    print("✅  cls_projection.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")