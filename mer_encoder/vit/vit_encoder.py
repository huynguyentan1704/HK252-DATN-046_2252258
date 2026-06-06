# mer_encoder/vit/vit_encoder.py
"""
ViT Encoder — patch embedding + [CLS] token + 6x ViT Block (Pre-LayerNorm)

Pipeline:
  1. patch_embed: Conv2d(256, 256, kernel=8, stride=8)
     fused (B,256,48,640) → (B, 480, 256)   [H/8 × W/8 = 6×80 = 480 patches]
  2. cls_token learnable (1,1,256) → concat → (B, 481, 256)
  3. 6× ViT Block Pre-LN:
       x = x + MHSA(LN(x))   — full attention, no causal
       x = x + FFN(LN(x))    — 256 → 1024 → 256
  4. Output:
       h_cls = output[:, 0]    → (B, 256)
       A     = output[:, 1:]   → (B, 480, 256)

Constants:
  H_PATCH = 48/8 = 6
  W_PATCH = 640/8 = 80
  N = 6 × 80 = 480 patches

Test: python -m mer_encoder.vit.vit_encoder
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


# ─── ViT Block ────────────────────────────────────────────────────────────────
class ViTBlock(nn.Module):
    """
    Pre-LayerNorm ViT Block:
      x = x + MHSA(LN(x))
      x = x + FFN(LN(x))

    Args:
        return_attn : bool = False
            False → Phase 1/2, need_weights=False (nhanh hơn)
            True  → Phase 3, trả về attention weights cho CoMER ARM / viz
    """

    def __init__(self,
                 d_model     : int   = 256,
                 n_heads     : int   = 8,
                 ffn_dim     : int   = 1024,
                 dropout     : float = 0.1,
                 return_attn : bool  = False):
        super().__init__()
        assert d_model % n_heads == 0, \
            f"d_model={d_model} phải chia hết cho n_heads={n_heads}"

        self.return_attn = return_attn

        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(
            embed_dim   = d_model,
            num_heads   = n_heads,
            dropout     = dropout,
            batch_first = True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        x : [B, T, d_model]
        return:
            x      : [B, T, d_model]
            attn_w : [B, T, T] nếu return_attn=True, else None
        """
        normed   = self.norm1(x)
        attn_out, attn_w = self.attn(
            normed, normed, normed,
            need_weights=self.return_attn,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_w   # attn_w = None khi need_weights=False


# ─── ViT Encoder ──────────────────────────────────────────────────────────────
class ViTEncoder(nn.Module):
    """
    Input : fused_with_pe  [B, d_model, 48, 640]
    Output: h_cls          [B, 256]
            A              [B, 480, 256]
    """

    H_PATCH = 6    # 48 / 8
    W_PATCH = 80   # 640 / 8
    N       = 480  # H_PATCH × W_PATCH

    def __init__(self,
                 d_model    : int   = 256,
                 n_layers   : int   = 6,
                 n_heads    : int   = 8,
                 ffn_dim    : int   = 1024,
                 dropout    : float = 0.1,
                 patch_size : int   = 8,
                 return_attn: bool  = False):
        super().__init__()
        self.d_model    = d_model
        self.n_layers   = n_layers
        self.patch_size = patch_size
        self.return_attn = return_attn

        # Patch embedding
        self.patch_embed = nn.Conv2d(
            d_model, d_model,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )

        # [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # ViT blocks
        self.blocks = nn.ModuleList([
            ViTBlock(
                d_model=d_model, n_heads=n_heads,
                ffn_dim=ffn_dim, dropout=dropout,
                return_attn=return_attn,
            )
            for _ in range(n_layers)
        ])

        # Final LayerNorm
        self.norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        # ── FIX: Conv2d dùng kaiming, không phải xavier ──────────────────
        nn.init.kaiming_normal_(
            self.patch_embed.weight, mode="fan_out", nonlinearity="relu"
        )
        if self.patch_embed.bias is not None:
            nn.init.zeros_(self.patch_embed.bias)

    def forward(
        self, fused: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        fused : [B, 256, 48, 640]
        return:
            h_cls : [B, 256]
            A     : [B, 480, 256]
        """
        B = fused.size(0)

        # Patch embedding
        x = self.patch_embed(fused)          # (B, 256, 6, 80)
        x = x.flatten(2).transpose(1, 2)     # (B, 480, 256)

        # Prepend [CLS]
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)     # (B, 481, 256)

        # ViT blocks
        for block in self.blocks:
            x, _ = block(x)                  # bỏ attn_w trừ khi cần viz

        x = self.norm(x)                     # (B, 481, 256)

        h_cls = x[:, 0]    # (B, 256)
        A     = x[:, 1:]   # (B, 480, 256)

        return h_cls, A

    def forward_with_attn(
        self, fused: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, list]:
        """
        Dùng cho Phase 3 viz / CoMER ARM — trả về attention weights tất cả layers.
        Chỉ gọi khi return_attn=True lúc khởi tạo.

        return:
            h_cls     : [B, 256]
            A         : [B, 480, 256]
            attn_maps : list of [B, T, T], len=n_layers
        """
        B = fused.size(0)

        x = self.patch_embed(fused)
        x = x.flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)

        attn_maps = []
        for block in self.blocks:
            x, attn_w = block(x)
            attn_maps.append(attn_w)

        x = self.norm(x)
        return x[:, 0], x[:, 1:], attn_maps


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

    from mer_encoder.backbone.cnn_backbone import CNNBackbone
    from mer_encoder.fusion.multiscale_fusion import MultiScaleFusion
    from mer_encoder.fusion.positional_encoding_2d import PositionalEncoding2D

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    cnn  = CNNBackbone().to(device)
    fuse = MultiScaleFusion(d_model=256).to(device)
    pe2d = PositionalEncoding2D(d_model=256, max_h=48, max_w=640).to(device)
    vit  = ViTEncoder(d_model=256, n_layers=6, n_heads=8,
                      ffn_dim=1024, patch_size=8).to(device)

    B = 2
    x = torch.randn(B, 1, 96, 1280, device=device)

    # ── Test 1: shape contract ─────────────────────────────────────────────
    print("\n[Test 1] Shape assertions")
    with torch.no_grad():
        fl, fm, fh = cnn(x)
        fused      = fuse(fl, fm, fh)
        fused_pe   = pe2d(fused)
        h_cls, A   = vit(fused_pe)

    print(f"  h_cls : {tuple(h_cls.shape)}   ← [B, 256]")
    print(f"  A     : {tuple(A.shape)}  ← [B, 480, 256]")
    assert h_cls.shape == (B, 256)
    assert A.shape     == (B, 480, 256)
    print("  ✓ Test 1 PASSED")

    # ── Test 2: patch constants ────────────────────────────────────────────
    print("\n[Test 2] Patch constants")
    assert ViTEncoder.H_PATCH * ViTEncoder.W_PATCH == ViTEncoder.N
    print(f"  H_PATCH={ViTEncoder.H_PATCH}  W_PATCH={ViTEncoder.W_PATCH}  N={ViTEncoder.N}")
    print("  ✓ Test 2 PASSED")

    # ── Test 3: gradient flow ──────────────────────────────────────────────
    print("\n[Test 3] Gradient flow")
    x_g = torch.randn(B, 1, 96, 1280, device=device, requires_grad=True)
    fl, fm, fh   = cnn(x_g)
    fused_g      = fuse(fl, fm, fh)
    fused_pe_g   = pe2d(fused_g)
    h_cls_g, A_g = vit(fused_pe_g)
    (h_cls_g.mean() + A_g.mean()).backward()
    assert x_g.grad is not None
    print(f"  input grad norm : {x_g.grad.norm():.4f}")
    print("  ✓ Test 3 PASSED")

    # ── Test 4: cls_token grad ─────────────────────────────────────────────
    print("\n[Test 4] CLS token trainable")
    assert vit.cls_token.requires_grad
    assert vit.cls_token.grad is not None
    print(f"  cls_token grad norm : {vit.cls_token.grad.norm():.4f}")
    print("  ✓ Test 4 PASSED")

    # ── Test 5: forward_with_attn (return_attn=True) ───────────────────────
    print("\n[Test 5] forward_with_attn — Phase 3 viz")
    vit_attn = ViTEncoder(d_model=256, n_layers=6, n_heads=8,
                          ffn_dim=1024, patch_size=8,
                          return_attn=True).to(device)
    with torch.no_grad():
        fl, fm, fh = cnn(x)
        fused      = fuse(fl, fm, fh)
        fused_pe   = pe2d(fused)
        h_cls_a, A_a, attn_maps = vit_attn.forward_with_attn(fused_pe)
    assert len(attn_maps) == 6
    assert h_cls_a.shape == (B, 256)
    print(f"  attn_maps : {len(attn_maps)} layers, each {tuple(attn_maps[0].shape)}")
    print("  ✓ Test 5 PASSED")

    # ── Test 6: VRAM batch=16 ─────────────────────────────────────────────
    print("\n[Test 6] Batch=16 VRAM check")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x16 = torch.randn(16, 1, 96, 1280, device=device)
    with torch.no_grad():
        fl, fm, fh = cnn(x16)
        fused16    = fuse(fl, fm, fh)
        fpe16      = pe2d(fused16)
        h16, A16   = vit(fpe16)
    assert h16.shape == (16, 256)
    assert A16.shape == (16, 480, 256)
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  VRAM peak : {peak:.1f} MB")
    print("  ✓ Test 6 PASSED")

    # ── Test 7: param count ────────────────────────────────────────────────
    print("\n[Test 7] Param count")
    total = sum(p.numel() for p in vit.parameters())
    print(f"  ViT params : {total:,}")
    print("  ✓ Test 7 PASSED")

    print(f"\n{'='*60}")
    print("✅  vit_encoder.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")