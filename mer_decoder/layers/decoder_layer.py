# mer_decoder/layers/decoder_layer.py
"""
Decoder Layer v4 — Pre-LayerNorm, L=4

Pipeline mỗi layer:
  [1] Masked Self-Attention  : x = x + MHSA(LN(x), causal_mask)
  [2] Coverage Cross-Attn   : x = x + CrossAttentionWithARM(LN(x), A, arm_self, arm_fusion, prev_attn)
  [3] FFN                   : x = x + FFN(LN(x))  256→1024→256

ARM routing (theo plan v4):
  Layer 0 (i=0): arm_self only,  prev_attn=None   → self-coverage
  Layer 1–3 (i>0): arm_self + arm_fusion + prev_attn → fusion-coverage

ARM instances được pass từ ngoài (init ở decoder.py, shared giữa layer 1–3).

DecoderStack:
  - Nhận arm_self, arm_fusion từ decoder.py
  - Quản lý prev_attn_head qua các layers
  - prev_attn_head được detach bên trong CrossAttentionWithARM (không cần làm ở đây)
  - coverage_sum update dùng attn_mean [B, T, N] (đã là prob distribution sạch)

Returns (DecoderStack):
  logits       : [B, T, vocab_size]
  coverage_sum : [B, N]
  all_attn     : list[Tensor[B, T, N]]  — attn_mean từng layer, cho loss/metric

Test: python -m mer_decoder.layers.decoder_layer
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

from mer_decoder.attention.coverage_attention import ARM1D, CrossAttentionWithARM


# ══════════════════════════════════════════════════════════════════════════════
# DecoderLayer
# ══════════════════════════════════════════════════════════════════════════════

class DecoderLayer(nn.Module):
    """
    1 decoder layer — Pre-LayerNorm.

    KHÔNG init ARM ở đây — ARM được pass từ ngoài để share giữa các layers.

    Args:
        d_model : int   = 256
        n_heads : int   = 8
        ffn_dim : int   = 1024
        dropout : float = 0.1
    """

    def __init__(self,
                 d_model : int   = 256,
                 n_heads : int   = 8,
                 ffn_dim : int   = 1024,
                 dropout : float = 0.1):
        super().__init__()

        # [1] Masked Self-Attention
        self.norm1     = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim   = d_model,
            num_heads   = n_heads,
            dropout     = dropout,
            batch_first = True,
        )

        # [2] Coverage Cross-Attention (custom, không dùng nn.MHA)
        self.norm2      = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttentionWithARM(
            d_model = d_model,
            n_heads = n_heads,
            dropout = dropout,
        )

        # [3] FFN
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self,
                x          : torch.Tensor,                # [B, T, D]
                A          : torch.Tensor,                # [B, N, D]
                arm_self   : Optional[ARM1D]        = None,
                arm_fusion : Optional[ARM1D]        = None,
                prev_attn  : Optional[torch.Tensor] = None,  # [B, H, T, N] | None
                causal_mask: Optional[torch.Tensor] = None,  # [T, T]
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            x          : [B, T, D]      — updated hidden states
            attn_mean  : [B, T, N]      — averaged attn (prob, pre-dropout) → coverage_sum
            attn_head  : [B, H, T, N]   — per-head attn → prev_attn layer kế tiếp
        """
        # [1] Masked Self-Attention (Pre-LN)
        normed = self.norm1(x)
        sa_out, _ = self.self_attn(
            normed, normed, normed,
            attn_mask    = causal_mask,
            need_weights = False,
        )
        x = x + sa_out

        # [2] Coverage Cross-Attention (Pre-LN)
        x_ca, attn_mean, attn_head = self.cross_attn(
            self.norm2(x), A,
            arm_self   = arm_self,
            arm_fusion = arm_fusion,
            prev_attn  = prev_attn,
        )
        x = x + x_ca

        # [3] FFN (Pre-LN)
        x = x + self.ffn(self.norm3(x))

        return x, attn_mean, attn_head


# ══════════════════════════════════════════════════════════════════════════════
# DecoderStack
# ══════════════════════════════════════════════════════════════════════════════

class DecoderStack(nn.Module):
    """
    Stack L=4 DecoderLayers + final LayerNorm + output projection.

    ARM routing:
      Layer 0      : arm_self only, prev_attn=None
      Layer 1–(L-1): arm_self + arm_fusion + prev_attn (head-wise từ layer trước)

    arm_self và arm_fusion được pass từ decoder.py (shared instances).
    Nếu arm_self=None → chạy như cross-attn thường (fallback safe).

    coverage_sum update:
      Dùng attn_mean [B, T, N] — prob distribution sạch (pre-dropout).
      Update per-layer sau mỗi DecoderLayer.
      clamp(max=10.0) để tránh unbounded growth (plan v4 section 10.2).

    Returns:
      logits       : [B, T, vocab_size]
      coverage_sum : [B, N]
      all_attn     : list[Tensor[B, T, N]]  — attn_mean 4 layers
    """

    def __init__(self,
                 d_model    : int   = 256,
                 vocab_size : int   = 282,
                 n_layers   : int   = 4,
                 n_heads    : int   = 8,
                 ffn_dim    : int   = 1024,
                 dropout    : float = 0.1):
        super().__init__()
        self.n_layers = n_layers

        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model = d_model,
                n_heads = n_heads,
                ffn_dim = ffn_dim,
                dropout = dropout,
            )
            for _ in range(n_layers)
        ])

        self.norm_out = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, vocab_size)

    @staticmethod
    def make_causal_mask(T: int, device: torch.device) -> torch.Tensor:
        """Upper triangular causal mask [T, T]. True = masked."""
        return torch.triu(
            torch.ones(T, T, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(self,
                x            : torch.Tensor,              # [B, T, D]
                A            : torch.Tensor,              # [B, N, D]
                coverage_sum : torch.Tensor,              # [B, N]
                arm_self     : Optional[ARM1D]     = None,
                arm_fusion   : Optional[ARM1D]     = None,
                ) -> Tuple[torch.Tensor, torch.Tensor, list]:

        T      = x.size(1)
        causal = self.make_causal_mask(T, x.device)

        all_attn      = []
        prev_attn_head = None   # [B, H, T, N] — update sau mỗi layer

        for i, layer in enumerate(self.layers):
            # Layer 0: self-coverage only
            # Layer 1–3: fusion-coverage (arm_fusion + prev_attn)
            cur_arm_fusion = arm_fusion if i > 0 else None
            cur_prev_attn  = prev_attn_head if i > 0 else None

            x, attn_mean, attn_head = layer(
                x, A,
                arm_self    = arm_self,
                arm_fusion  = cur_arm_fusion,
                prev_attn   = cur_prev_attn,
                causal_mask = causal,
            )

            # Coverage update: dùng attn_mean (prob sạch, pre-dropout)
            coverage_sum   = (coverage_sum + attn_mean.mean(dim=1)).clamp(max=10.0)

            # prev_attn_head: CrossAttentionWithARM đã detach nội bộ,
            # nhưng giữ thêm .detach() ở đây để đảm bảo graph không phình
            prev_attn_head = attn_head.detach()

            all_attn.append(attn_mean)   # [B, T, N] cho loss/metric

        logits = self.out_proj(self.norm_out(x))   # [B, T, vocab_size]

        return logits, coverage_sum, all_attn


# ══════════════════════════════════════════════════════════════════════════════
# Smoke Tests
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  decoder_layer.py v4 — smoke tests")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    B, T, N, D, V, H = 4, 30, 480, 256, 282, 8

    # Khởi tạo shared ARM (như decoder.py sẽ làm)
    arm_self   = ARM1D(in_heads=H,   out_heads=H, dc=32, kernel=5).to(device)
    arm_fusion = ARM1D(in_heads=2*H, out_heads=H, dc=32, kernel=5).to(device)

    x   = torch.randn(B, T, D, device=device)
    A   = torch.randn(B, N, D, device=device)
    cov = torch.zeros(B, N,    device=device)

    # ── Test 1: DecoderLayer Layer 0 (self-coverage only) ────────────────────
    print("\n[Test 1] DecoderLayer — Layer 0 (arm_self only, prev_attn=None)")
    layer = DecoderLayer(d_model=D, n_heads=H, ffn_dim=1024).to(device)

    x_out, attn_mean, attn_head = layer(
        x, A, arm_self=arm_self, arm_fusion=None, prev_attn=None
    )
    print(f"  x_out     : {tuple(x_out.shape)}      ← [B, T, D]")
    print(f"  attn_mean : {tuple(attn_mean.shape)}   ← [B, T, N]")
    print(f"  attn_head : {tuple(attn_head.shape)}   ← [B, H, T, N]")
    assert x_out.shape     == (B, T, D)
    assert attn_mean.shape == (B, T, N)
    assert attn_head.shape == (B, H, T, N)
    # attn_mean là prob distribution
    attn_sum = attn_mean.sum(dim=-1)
    assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-4), \
        f"attn_mean không sum=1: {attn_sum.min():.4f}~{attn_sum.max():.4f}"
    print("  ✓ Test 1 PASSED")

    # ── Test 2: DecoderLayer Layer 1–3 (fusion-coverage) ─────────────────────
    print("\n[Test 2] DecoderLayer — Layer 1 (arm_self + arm_fusion + prev_attn)")
    prev_attn = attn_head   # chưa detach — layer tự xử lý

    x_out2, attn_mean2, attn_head2 = layer(
        x, A,
        arm_self   = arm_self,
        arm_fusion = arm_fusion,
        prev_attn  = prev_attn,
    )
    assert x_out2.shape     == (B, T, D)
    assert attn_mean2.shape == (B, T, N)
    assert attn_head2.shape == (B, H, T, N)
    attn_sum2 = attn_mean2.sum(dim=-1)
    assert torch.allclose(attn_sum2, torch.ones_like(attn_sum2), atol=1e-4)
    diff = (attn_head2 - attn_head).abs().mean().item()
    print(f"  attn diff layer0 vs layer1: {diff:.4f}  (expect > 0, fusion active)")
    assert diff > 0, "Fusion-coverage phải tạo ra attn khác layer 0!"
    print("  ✓ Test 2 PASSED")

    # ── Test 3: DecoderStack — shapes + ARM routing ───────────────────────────
    print("\n[Test 3] DecoderStack — shapes + ARM routing")
    stack = DecoderStack(
        d_model=D, vocab_size=V, n_layers=4, n_heads=H,
    ).to(device)

    logits, cov_out, all_attn = stack(
        x, A, cov,
        arm_self   = arm_self,
        arm_fusion = arm_fusion,
    )
    print(f"  logits      : {tuple(logits.shape)}    ← [B, T, vocab]")
    print(f"  coverage_sum: {tuple(cov_out.shape)}      ← [B, N]")
    print(f"  all_attn    : {len(all_attn)} tensors × {tuple(all_attn[0].shape)}")
    assert logits.shape       == (B, T, V)
    assert cov_out.shape      == (B, N)
    assert len(all_attn)      == 4
    assert all_attn[0].shape  == (B, T, N)
    # coverage_sum phải tăng (attn > 0) và bị clamp ≤ 10
    assert cov_out.mean() > 0,    "coverage_sum phải tăng sau 4 layers"
    assert cov_out.max()  <= 10.0, "coverage_sum phải bị clamp ≤ 10"
    print(f"  coverage_sum mean: {cov_out.mean():.4f}  max: {cov_out.max():.4f}")
    print("  ✓ Test 3 PASSED")

    # ── Test 4: Causal mask ───────────────────────────────────────────────────
    print("\n[Test 4] Causal mask")
    mask = DecoderStack.make_causal_mask(5, device)
    assert mask[0, 1] == True,  "t=0 không được attend t=1"
    assert mask[1, 0] == False, "t=1 được attend t=0"
    assert mask[2, 2] == False, "diagonal phải False"
    print(f"  Causal mask [5×5]:\n{mask.int().cpu().numpy()}")
    print("  ✓ Test 4 PASSED")

    # ── Test 5: coverage_sum clamp ────────────────────────────────────────────
    print("\n[Test 5] Coverage clamp — không vượt 10.0 sau nhiều steps")
    cov_large = torch.full((B, N), 9.9, device=device)
    with torch.no_grad():
        _, cov_clamped, _ = stack(x, A, cov_large, arm_self=arm_self)
    assert cov_clamped.max() <= 10.0, \
        f"coverage_sum vượt clamp: {cov_clamped.max():.4f}"
    print(f"  coverage_sum max sau clamp: {cov_clamped.max():.4f}  (≤ 10.0)")
    print("  ✓ Test 5 PASSED")

    # ── Test 6: Gradient flow ─────────────────────────────────────────────────
    print("\n[Test 6] Gradient flow — backward qua full DecoderStack")
    x_g   = torch.randn(B, T, D, device=device, requires_grad=True)
    A_g   = torch.randn(B, N, D, device=device, requires_grad=True)
    cov_g = torch.zeros(B, N,    device=device)

    logits_g, _, _ = stack(x_g, A_g, cov_g, arm_self=arm_self, arm_fusion=arm_fusion)
    logits_g.mean().backward()

    assert x_g.grad is not None,  "x không có grad!"
    assert A_g.grad is not None,  "A không có grad!"
    print(f"  x.grad norm : {x_g.grad.norm():.4f}")
    print(f"  A.grad norm : {A_g.grad.norm():.4f}")
    print("  ✓ Test 6 PASSED")

    # ── Test 7: Stack không có ARM (fallback safe) ────────────────────────────
    print("\n[Test 7] DecoderStack — fallback không có ARM")
    with torch.no_grad():
        logits_noarm, _, all_attn_noarm = stack(x, A, cov)
    assert logits_noarm.shape == (B, T, V)
    assert all_attn_noarm[0].shape == (B, T, N)
    print(f"  logits_noarm: {tuple(logits_noarm.shape)}  ← OK")
    print("  ✓ Test 7 PASSED")

    # ── Test 8: Batch=16, T=150 VRAM ─────────────────────────────────────────
    print("\n[Test 8] Batch=16, T=150 VRAM check")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x16   = torch.randn(16, 150, D, device=device)
    A16   = torch.randn(16, N,   D, device=device)
    cov16 = torch.zeros(16, N,      device=device)
    with torch.no_grad():
        logits16, cov16_out, _ = stack(
            x16, A16, cov16, arm_self=arm_self, arm_fusion=arm_fusion
        )
    assert logits16.shape == (16, 150, V)
    assert cov16_out.max() <= 10.0
    if device.type == "cuda":
        print(f"  VRAM current : {torch.cuda.memory_allocated()/1024**2:.1f} MB")
        print(f"  VRAM peak    : {torch.cuda.max_memory_allocated()/1024**2:.1f} MB")
    print("  ✓ Test 8 PASSED")

    # ── Test 9: Param count ───────────────────────────────────────────────────
    print("\n[Test 9] Parameter counts")
    def count(m): return sum(p.numel() for p in m.parameters())
    print(f"  ARM1D (H→H)   : {count(arm_self):>8,}")
    print(f"  ARM1D (2H→H)  : {count(arm_fusion):>8,}")
    print(f"  DecoderLayer  : {count(layer):>8,}")
    print(f"  DecoderStack  : {count(stack):>8,}  (4 layers + norm + proj)")
    print(f"  Grand total   : {count(arm_self)+count(arm_fusion)+count(stack):>8,}")
    print("  ✓ Test 9 PASSED")

    print(f"\n{'='*60}")
    print("✅  decoder_layer.py v4 — ALL TESTS PASSED")
    print(f"{'='*60}\n")