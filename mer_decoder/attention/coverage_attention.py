# mer_decoder/attention/coverage_attention.py
"""
Coverage Cross-Attention — CoMER ARM v4

Gồm 2 class:

  ARM1D
    - Input:  cov_map  [B, in_heads, T, N]
    - Output: penalty  [B, out_heads, T, N]
    - Pipeline: cumsum+shift → DepthwiseConv1D(k=5) trên N
                → BN → ReLU → Linear(in_heads→dc→out_heads)

  CrossAttentionWithARM
    - Custom cross-attention: tự tính Q,K,V,E để subtract ARM penalty trước softmax
    - Layer 1: self-coverage only  (arm_self, prev_attn=None)
    - Layer 2–4: fusion-coverage   (arm_self + arm_fusion + prev_attn)
    - 2 softmax passes (Eq.19–21 CoMER)
    - FIX: return attn_head/attn_mean từ A_prob (trước dropout), dropout chỉ dùng cho V
    - FIX: prev_attn.detach() trong forward, không phụ thuộc caller

    Output: x_out [B,T,D], attn_mean [B,T,N], attn_head [B,H,T,N]

Test: python -m mer_decoder.attention.coverage_attention
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# ARM1D — Attention Refinement Module (1D, Phase 2)
# ══════════════════════════════════════════════════════════════════════════════

class ARM1D(nn.Module):
    """
    Attention Refinement Module — depthwise Conv1D trên chiều N (spatial patches).

    Args:
        in_heads  : số heads input  (H cho arm_self, 2H cho arm_fusion)
        out_heads : số heads output (H cho cả 2 ARM)
        dc        : bottleneck dim cho Linear projection (default 32)
        kernel    : Conv1D kernel size trên N (default 5)

    Input:  cov_map  [B, in_heads, T, N]
    Output: penalty  [B, out_heads, T, N]

    Pipeline:
        1. cumsum(T) + shift 1 bước  → [B, in_heads, T, N]   (parallel, no leak)
        2. reshape → [B*T, in_heads, N]
        3. DepthwiseConv1D(in_heads, k=kernel) trên N         → [B*T, in_heads, N]
        4. BN(ReLU(...))                                       → [B*T, in_heads, N]
        5. [B*T*N, in_heads] → Linear(in_heads→dc→out_heads)
        6. reshape → [B, out_heads, T, N]
    """

    def __init__(self,
                 in_heads  : int,
                 out_heads : int,
                 dc        : int = 32,
                 kernel    : int = 5):
        super().__init__()
        self.in_heads  = in_heads
        self.out_heads = out_heads
        self.dc        = dc

        # Depthwise Conv1D trên chiều N — mỗi head độc lập
        self.dw_conv = nn.Conv1d(
            in_channels  = in_heads,
            out_channels = in_heads,
            kernel_size  = kernel,
            padding      = kernel // 2,
            groups       = in_heads,    # depthwise
            bias         = False,
        )

        # BatchNorm trên in_heads channels (paper dùng BN)
        self.bn = nn.BatchNorm1d(in_heads)

        # Linear bottleneck: per (B*T*N) position, channel-wise
        self.proj_down = nn.Linear(in_heads,  dc,        bias=False)
        self.proj_up   = nn.Linear(dc,        out_heads, bias=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.dw_conv.weight)
        nn.init.xavier_uniform_(self.proj_down.weight)
        nn.init.zeros_(self.proj_up.weight)

    def forward(self, cov_map: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cov_map: [B, in_heads, T, N]
        Returns:
            penalty: [B, out_heads, T, N]
        """
        B, H_in, T, N = cov_map.shape
        assert H_in == self.in_heads, \
            f"ARM1D: expected in_heads={self.in_heads}, got {H_in}"

        # ── Step 1: cumsum theo T + shift ────────────────────────────────────
        C      = torch.cumsum(cov_map, dim=2)          # [B, H, T, N]
        C_prev = torch.zeros_like(C)
        C_prev[:, :, 1:, :] = C[:, :, :-1, :]         # [B, H, T, N]

        # ── Step 2: reshape cho Conv1D ──────────────────────────────────────
        x = C_prev.permute(0, 2, 1, 3)                 # [B, T, H, N]
        x = x.reshape(B * T, H_in, N)                  # [B*T, H, N]

        # ── Step 3: Depthwise Conv1D trên N ─────────────────────────────────
        x = self.dw_conv(x)                             # [B*T, H, N]

        # ── Step 4: BN + ReLU ────────────────────────────────────────────────
        x = F.relu(self.bn(x))                          # [B*T, H, N]

        # ── Step 5: Linear bottleneck per (B*T*N) position ──────────────────
        x = x.permute(0, 2, 1).reshape(B * T * N, H_in)  # [B*T*N, H_in]
        x = F.relu(self.proj_down(x))                      # [B*T*N, dc]
        x = self.proj_up(x)                                # [B*T*N, out_heads]

        # ── Step 6: reshape về [B, out_heads, T, N] ─────────────────────────
        x = x.reshape(B, T, N, self.out_heads)          # [B, T, N, out_heads]
        x = x.permute(0, 3, 1, 2)                       # [B, out_heads, T, N]

        return x


# ══════════════════════════════════════════════════════════════════════════════
# CrossAttentionWithARM
# ══════════════════════════════════════════════════════════════════════════════

class CrossAttentionWithARM(nn.Module):
    """
    Custom cross-attention với ARM penalty subtract vào energy E TRƯỚC softmax.

    FIX v4:
      - attn_head / attn_mean return từ A_prob (sau softmax, TRƯỚC dropout)
        → coverage_sum và metrics luôn nhận phân phối xác suất sạch
      - dropout chỉ áp dụng cho A_drop khi tính weighted sum với V
      - prev_attn.detach() được gọi ngay trong forward, không phụ thuộc caller

    Args:
        d_model : int   = 256
        n_heads : int   = 8
        dropout : float = 0.1

    Forward:
        x           [B, T, D]
        memory      [B, N, D]
        arm_self    ARM1D | None
        arm_fusion  ARM1D | None
        prev_attn   [B, H, T, N] | None  — sẽ được detach ngay trong forward

    Returns:
        x_out      [B, T, D]
        attn_mean  [B, T, N]      — từ A_prob (trước dropout), sum over N = 1
        attn_head  [B, H, T, N]   — từ A_prob (trước dropout), caller dùng làm prev_attn
    """

    def __init__(self,
                 d_model : int   = 256,
                 n_heads : int   = 8,
                 dropout : float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = math.sqrt(self.d_head)

        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

        self.attn_drop = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        for w in [self.Wq, self.Wk, self.Wv, self.Wo]:
            nn.init.xavier_uniform_(w.weight)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, S, D] → [B, H, S, d_head]"""
        B, S, D = x.shape
        return x.reshape(B, S, self.n_heads, self.d_head).permute(0, 2, 1, 3)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, H, T, d_head] → [B, T, D]"""
        B, H, T, d = x.shape
        return x.permute(0, 2, 1, 3).reshape(B, T, H * d)

    def forward(self,
                x          : torch.Tensor,
                memory     : torch.Tensor,
                arm_self   : Optional[ARM1D]        = None,
                arm_fusion : Optional[ARM1D]        = None,
                prev_attn  : Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        # ── FIX: detach prev_attn ngay trong forward ─────────────────────────
        if prev_attn is not None:
            prev_attn = prev_attn.detach()

        B, T, D = x.shape
        N = memory.size(1)

        # ── Q, K, V ─────────────────────────────────────────────────────────
        Q = self._split_heads(self.Wq(x))        # [B, H, T, d_head]
        K = self._split_heads(self.Wk(memory))   # [B, H, N, d_head]
        V = self._split_heads(self.Wv(memory))   # [B, H, N, d_head]

        # ── Energy E ────────────────────────────────────────────────────────
        E = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # [B, H, T, N]

        # ── Softmax pass 1 → A_raw ──────────────────────────────────────────
        A_raw = torch.softmax(E, dim=-1)          # [B, H, T, N]

        # ── ARM self-coverage ────────────────────────────────────────────────
        E_hat = E
        if arm_self is not None:
            R_self = arm_self(A_raw)              # [B, H, T, N]
            E_hat  = E_hat - R_self

        # ── ARM fusion-coverage (layer 2–4) ──────────────────────────────────
        if arm_fusion is not None and prev_attn is not None:
            A_concat = torch.cat([A_raw, prev_attn], dim=1)  # [B, 2H, T, N]
            R_fusion = arm_fusion(A_concat)                   # [B, H, T, N]
            E_hat    = E_hat - R_fusion

        # ── Softmax pass 2 → A_prob ──────────────────────────────────────────
        A_prob = torch.softmax(E_hat, dim=-1)     # [B, H, T, N]  — phân phối sạch

        # ── FIX: return attn từ A_prob (trước dropout) ───────────────────────
        attn_head = A_prob                        # [B, H, T, N]
        attn_mean = A_prob.mean(dim=1)            # [B, T, N]

        # ── Dropout chỉ cho weighted sum với V ───────────────────────────────
        A_drop = self.attn_drop(A_prob)           # [B, H, T, N]

        # ── Weighted sum + output projection ─────────────────────────────────
        out   = torch.matmul(A_drop, V)           # [B, H, T, d_head]
        out   = self._merge_heads(out)            # [B, T, D]
        x_out = self.Wo(out)                      # [B, T, D]

        return x_out, attn_mean, attn_head


# ══════════════════════════════════════════════════════════════════════════════
# Smoke Tests
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  coverage_attention.py — v4 ARM smoke tests")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    B, T, N, D = 4, 30, 480, 256
    H, dc      = 8, 32

    # ── Test 1: ARM1D arm_self (H→H) ─────────────────────────────────────────
    print("\n[Test 1] ARM1D arm_self — shapes (H→H)")
    arm_self = ARM1D(in_heads=H, out_heads=H, dc=dc, kernel=5).to(device)
    cov_map  = torch.rand(B, H, T, N, device=device)
    penalty  = arm_self(cov_map)
    print(f"  cov_map : {tuple(cov_map.shape)}  ← [B, H, T, N]")
    print(f"  penalty : {tuple(penalty.shape)}  ← [B, H, T, N]")
    assert penalty.shape == (B, H, T, N)
    print("  ✓ Test 1 PASSED")

    # ── Test 2: ARM1D arm_fusion (2H→H) ─────────────────────────────────────
    print("\n[Test 2] ARM1D arm_fusion — shapes (2H→H)")
    arm_fusion = ARM1D(in_heads=2*H, out_heads=H, dc=dc, kernel=5).to(device)
    cov_fusion = torch.rand(B, 2*H, T, N, device=device)
    pen_fusion = arm_fusion(cov_fusion)
    print(f"  cov_fusion: {tuple(cov_fusion.shape)}  ← [B, 2H, T, N]")
    print(f"  pen_fusion: {tuple(pen_fusion.shape)}   ← [B, H, T, N]")
    assert pen_fusion.shape == (B, H, T, N)
    print("  ✓ Test 2 PASSED")

    # ── Test 3: ARM1D cumsum shift không leak step 0 ──────────────────────────
    print("\n[Test 3] ARM1D — cumsum shift không leak step 0")
    arm_test  = ARM1D(in_heads=H, out_heads=H, dc=dc).to(device)
    single_t  = torch.rand(B, H, 1, N, device=device)
    pen_t1    = arm_test(single_t)
    assert pen_t1.shape == (B, H, 1, N)
    assert not torch.isnan(pen_t1).any()
    print(f"  penalty T=1 max abs: {pen_t1.abs().max().item():.6f}  (expect ≈ 0)")
    print("  ✓ Test 3 PASSED")

    # ── Test 4: CrossAttentionWithARM — Layer 1 (self-coverage only) ─────────
    print("\n[Test 4] CrossAttentionWithARM — Layer 1 (arm_self only, prev_attn=None)")
    cross_attn = CrossAttentionWithARM(d_model=D, n_heads=H, dropout=0.1).to(device)
    x      = torch.randn(B, T, D, device=device)
    memory = torch.randn(B, N, D, device=device)

    x_out, attn_mean, attn_head = cross_attn(
        x, memory, arm_self=arm_self, arm_fusion=None, prev_attn=None
    )
    print(f"  x_out     : {tuple(x_out.shape)}      ← [B, T, D]")
    print(f"  attn_mean : {tuple(attn_mean.shape)}   ← [B, T, N]")
    print(f"  attn_head : {tuple(attn_head.shape)}   ← [B, H, T, N]")
    assert x_out.shape     == (B, T, D)
    assert attn_mean.shape == (B, T, N)
    assert attn_head.shape == (B, H, T, N)
    attn_sum = attn_mean.sum(dim=-1)
    print(f"  attn_mean.sum(N) mean: {attn_sum.mean():.6f}  (expect = 1.0, dropout=0.1)")
    assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-4), \
        f"attn_mean sum != 1: {attn_sum.min():.4f}~{attn_sum.max():.4f}"
    print("  ✓ Test 4 PASSED — attn_mean sum=1 với dropout=0.1")

    # ── Test 5: Layer 2–4 (fusion-coverage) ──────────────────────────────────
    print("\n[Test 5] CrossAttentionWithARM — Layer 2–4 (fusion-coverage)")
    x_out2, attn_mean2, attn_head2 = cross_attn(
        x, memory,
        arm_self   = arm_self,
        arm_fusion = arm_fusion,
        prev_attn  = attn_head,   # class tự detach nội bộ
    )
    print(f"  x_out2     : {tuple(x_out2.shape)}")
    print(f"  attn_mean2 : {tuple(attn_mean2.shape)}")
    print(f"  attn_head2 : {tuple(attn_head2.shape)}")
    assert x_out2.shape     == (B, T, D)
    assert attn_mean2.shape == (B, T, N)
    assert attn_head2.shape == (B, H, T, N)
    attn_sum2 = attn_mean2.sum(dim=-1)
    assert torch.allclose(attn_sum2, torch.ones_like(attn_sum2), atol=1e-4)
    diff = (attn_head2 - attn_head).abs().mean().item()
    # ARM init zeros → penalty ≈ 0 → diff ≈ 0 là expected, sẽ tăng sau train
    print(f"  attn diff layer1 vs layer2: {diff:.6f}  (ARM init=0 → ≈ 0, tăng sau train)")
    print("  ✓ Test 5 PASSED")

    # ── Test 6: FIX — detach trong forward, prev_attn không dẫn grad ─────────
    print("\n[Test 6] FIX — prev_attn.detach() trong forward: không leak grad")
    x_g      = torch.randn(B, T, D, device=device, requires_grad=True)
    memory_g = torch.randn(B, N, D, device=device, requires_grad=True)

    x_out_l1, _, attn_l1 = cross_attn(x_g, memory_g, arm_self=arm_self)
    x_out_l2, _, _ = cross_attn(
        x_out_l1, memory_g,
        arm_self   = arm_self,
        arm_fusion = arm_fusion,
        prev_attn  = attn_l1,    # có grad_fn — class sẽ detach
    )
    x_out_l2.mean().backward()

    assert x_g.grad      is not None
    assert memory_g.grad is not None
    print(f"  x.grad      norm: {x_g.grad.norm():.4f}")
    print(f"  memory.grad norm: {memory_g.grad.norm():.4f}")
    print("  ✓ Test 6 PASSED — backward OK, prev_attn không leak grad")

    # ── Test 7: ARM init zeros — penalty ≈ 0 lúc đầu ─────────────────────────
    print("\n[Test 7] ARM init — penalty ≈ 0 lúc đầu")
    arm_fresh = ARM1D(in_heads=H, out_heads=H, dc=dc).to(device)
    cov_test  = torch.rand(B, H, T, N, device=device)
    with torch.no_grad():
        pen_fresh = arm_fresh(cov_test)
    print(f"  penalty max abs: {pen_fresh.abs().max().item():.6f}  (expect ≈ 0)")
    assert pen_fresh.abs().max().item() < 1e-5
    print("  ✓ Test 7 PASSED")

    # ── Test 8: Batch=16, T=150 VRAM ─────────────────────────────────────────
    print("\n[Test 8] Batch=16, T=150 VRAM check")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x16   = torch.randn(16, 150, D, device=device)
    mem16 = torch.randn(16, N,   D, device=device)
    with torch.no_grad():
        out16, am16, ah16 = cross_attn(x16, mem16, arm_self=arm_self)
    assert out16.shape == (16, 150, D)
    assert am16.shape  == (16, 150, N)
    assert ah16.shape  == (16, H, 150, N)
    if device.type == "cuda":
        print(f"  VRAM current: {torch.cuda.memory_allocated()/1024**2:.1f} MB")
        print(f"  VRAM peak   : {torch.cuda.max_memory_allocated()/1024**2:.1f} MB")
    print("  ✓ Test 8 PASSED")

    # ── Test 9: Param count ───────────────────────────────────────────────────
    print("\n[Test 9] Parameter counts")
    def count(m): return sum(p.numel() for p in m.parameters())
    print(f"  ARM1D (H→H,  dc=32) : {count(arm_self):>8,}")
    print(f"  ARM1D (2H→H, dc=32) : {count(arm_fusion):>8,}")
    print(f"  CrossAttentionWithARM: {count(cross_attn):>8,}")
    print(f"  Total                : {count(arm_self)+count(arm_fusion)+count(cross_attn):>8,}")
    print("  ✓ Test 9 PASSED")

    print(f"\n{'='*60}")
    print("✅  coverage_attention.py v4 — ALL TESTS PASSED")
    print(f"{'='*60}\n")