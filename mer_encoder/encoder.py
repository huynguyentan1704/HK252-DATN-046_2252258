# mer_encoder/encoder.py
"""
MER Encoder — ghép toàn bộ Phase 1 pipeline.

Pipeline:
  image [B,1,96,1280]
    → CNNBackbone      → f_low, f_mid, f_high
    → MultiScaleFusion → fused [B,256,48,640]
    → PE2D             → fused_pe [B,256,48,640]
    → ViTEncoder       → h_cls [B,256], A [B,480,256]
    → AuxiliaryHeads   → aux_out {struct, token1, token2}

Interface Contract (bất biến sau Phase 1):
  Input : image        Tensor[B, 1, 96, 1280]
  Output:
    h_cls       Tensor[B, 256]       — global repr, decoder init state
    A           Tensor[B, 480, 256]  — annotation vectors, decoder cross-attn
    memory_mask None                 — tất cả patch valid
    aux_out     dict{struct[B,7], token1[B,V], token2[B,V]}

Test: python -m mer_encoder.encoder
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional

from mer_encoder.backbone.cnn_backbone import CNNBackbone
from mer_encoder.fusion.multiscale_fusion import MultiScaleFusion
from mer_encoder.fusion.positional_encoding_2d import PositionalEncoding2D
from mer_encoder.vit.vit_encoder import ViTEncoder
from mer_encoder.vit.auxiliary_heads import AuxiliaryHeads


# ─── Output dataclass ────────────────────────────────────────────────────────
@dataclass
class EncoderOutput:
    h_cls       : torch.Tensor          # [B, 256]
    A           : torch.Tensor          # [B, 480, 256]
    memory_mask : None                  # always None — tất cả patch valid
    aux_out     : dict                  # {struct, token1, token2}


# ─── Encoder ─────────────────────────────────────────────────────────────────
class MEREncoder(nn.Module):
    """
    Args:
        d_model    : int  = 256
        vocab_size : int  = 282
        n_layers   : int  = 6     — ViT blocks
        n_heads    : int  = 8
        ffn_dim    : int  = 1024
        patch_size : int  = 8
        dropout    : float = 0.1
        use_count  : bool  = False — TẮT trong v1
    """

    def __init__(self,
                 d_model    : int   = 256,
                 vocab_size : int   = 282,
                 n_layers   : int   = 6,
                 n_heads    : int   = 8,
                 ffn_dim    : int   = 1024,
                 patch_size : int   = 8,
                 dropout    : float = 0.1,
                 use_count  : bool  = False):
        super().__init__()

        self.cnn   = CNNBackbone()
        self.fuse  = MultiScaleFusion(d_model=d_model)
        self.pe2d  = PositionalEncoding2D(
            d_model=d_model, max_h=48, max_w=640
        )
        self.vit   = ViTEncoder(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            ffn_dim=ffn_dim, dropout=dropout, patch_size=patch_size,
        )
        self.heads = AuxiliaryHeads(
            d_model=d_model, vocab_size=vocab_size, use_count=use_count,
        )

    def forward(self, image: torch.Tensor) -> EncoderOutput:
        """
        image : [B, 1, 96, 1280]
        """
        # CNN → multi-scale features
        f_low, f_mid, f_high = self.cnn(image)

        # Fusion → fused [B, 256, 48, 640]
        fused = self.fuse(f_low, f_mid, f_high)

        # 2D PE additive
        fused = self.pe2d(fused)

        # ViT → h_cls, A
        h_cls, A = self.vit(fused)

        # Auxiliary heads trên h_cls
        aux_out = self.heads(h_cls)

        return EncoderOutput(
            h_cls       = h_cls,
            A           = A,
            memory_mask = None,
            aux_out     = aux_out,
        )

    def freeze(self):
        """Freeze toàn bộ encoder — gọi khi bắt đầu Phase 2."""
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze(self):
        """Unfreeze — gọi khi bắt đầu Phase 3."""
        for p in self.parameters():
            p.requires_grad = True

    def partial_unfreeze(self, lr_scale: float = 0.1):
        """
        Phase 2 option: không freeze hoàn toàn mà giảm LR encoder × 0.1.
        Trả về param groups để pass vào optimizer.
        """
        return [
            {"params": self.parameters(), "lr_scale": lr_scale}
        ]


# ─── Smoke Test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parent))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    encoder = MEREncoder(
        d_model=256, vocab_size=282, n_layers=6,
        n_heads=8, ffn_dim=1024, patch_size=8,
    ).to(device)

    B = 2
    image = torch.randn(B, 1, 96, 1280, device=device)

    # ── Test 1: Interface contract ─────────────────────────────────────────
    print("\n[Test 1] Interface contract")
    with torch.no_grad():
        out = encoder(image)

    print(f"  h_cls       : {tuple(out.h_cls.shape)}     ← [B, 256]")
    print(f"  A           : {tuple(out.A.shape)}  ← [B, 480, 256]")
    print(f"  memory_mask : {out.memory_mask}             ← None")
    print(f"  aux struct  : {tuple(out.aux_out['struct'].shape)}      ← [B, 7]")
    print(f"  aux token1  : {tuple(out.aux_out['token1'].shape)}   ← [B, vocab]")
    print(f"  aux token2  : {tuple(out.aux_out['token2'].shape)}   ← [B, vocab]")

    assert out.h_cls.shape              == (B, 256)
    assert out.A.shape                  == (B, 480, 256)
    assert out.memory_mask              is None
    assert out.aux_out["struct"].shape  == (B, 7)
    assert out.aux_out["token1"].shape  == (B, 282)
    assert out.aux_out["token2"].shape  == (B, 282)
    print("  ✓ Test 1 PASSED — interface contract OK")

    # ── Test 2: Gradient flow end-to-end ──────────────────────────────────
    print("\n[Test 2] Gradient flow end-to-end")
    img_g = torch.randn(B, 1, 96, 1280, device=device, requires_grad=True)
    out_g = encoder(img_g)
    loss  = (out_g.h_cls.mean()
           + out_g.A.mean()
           + out_g.aux_out["struct"].mean()
           + out_g.aux_out["token1"].mean()
           + out_g.aux_out["token2"].mean())
    loss.backward()
    assert img_g.grad is not None
    print(f"  input grad norm : {img_g.grad.norm():.4f}")
    # Kiểm tra tất cả params có grad
    no_grad = [n for n, p in encoder.named_parameters()
               if p.requires_grad and p.grad is None]
    assert len(no_grad) == 0, f"Params không có grad: {no_grad}"
    print(f"  Tất cả {sum(1 for p in encoder.parameters() if p.requires_grad):,} params có grad ✓")
    print("  ✓ Test 2 PASSED")

    # ── Test 3: freeze / unfreeze ──────────────────────────────────────────
    print("\n[Test 3] freeze() / unfreeze()")
    encoder.freeze()
    frozen = sum(1 for p in encoder.parameters() if not p.requires_grad)
    total  = sum(1 for p in encoder.parameters())
    print(f"  Sau freeze  : {frozen}/{total} params frozen")
    assert frozen == total, "Chưa freeze hết!"

    encoder.unfreeze()
    unfrozen = sum(1 for p in encoder.parameters() if p.requires_grad)
    print(f"  Sau unfreeze: {unfrozen}/{total} params trainable")
    assert unfrozen == total
    print("  ✓ Test 3 PASSED")

    # ── Test 4: batch=16 VRAM ─────────────────────────────────────────────
    print("\n[Test 4] Batch=16 VRAM check (RTX 4090 target)")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x16 = torch.randn(16, 1, 96, 1280, device=device)
    with torch.no_grad():
        out16 = encoder(x16)
    assert out16.h_cls.shape == (16, 256)
    assert out16.A.shape     == (16, 480, 256)
    if device.type == "cuda":
        mem  = torch.cuda.memory_allocated() / 1024**2
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"  VRAM current : {mem:.1f} MB")
        print(f"  VRAM peak    : {peak:.1f} MB")
    print("  ✓ Test 4 PASSED")

    # ── Test 5: param count tổng ───────────────────────────────────────────
    print("\n[Test 5] Tổng param count")
    def count(m): return sum(p.numel() for p in m.parameters())
    print(f"  CNN backbone  : {count(encoder.cnn):>12,}")
    print(f"  Fusion        : {count(encoder.fuse):>12,}")
    print(f"  PE 2D         : {count(encoder.pe2d):>12,}  (0 — buffer)")
    print(f"  ViT           : {count(encoder.vit):>12,}")
    print(f"  Aux heads     : {count(encoder.heads):>12,}")
    print(f"  {'─'*30}")
    print(f"  TOTAL         : {count(encoder):>12,}")
    print("  ✓ Test 5 PASSED")

    # ── Test 6: loss integration Phase 1 ──────────────────────────────────
    print("\n[Test 6] Loss integration — Phase 1")
    from src.loss import compute_loss, LossWeights, LossFlags

    img_l  = torch.randn(B, 1, 96, 1280, device=device)
    # Fake decoder logits (Phase 1 — decoder chưa train đúng)
    logits = torch.randn(B, 20, 282, device=device)
    tgt    = torch.randint(0, 282, (B, 20), device=device)
    tgt[:, 15:] = 0   # PAD

    s_tgt  = torch.randint(0, 2, (B, 7)).float().to(device)
    t1_tgt = torch.randint(1, 282, (B,)).to(device)
    t2_tgt = torch.randint(1, 282, (B,)).to(device)

    out_l  = encoder(img_l)
    loss_out = compute_loss(
        logits, tgt,
        out_l.aux_out["struct"], s_tgt,
        out_l.aux_out["token1"], t1_tgt,
        out_l.aux_out["token2"], t2_tgt,
        weights=LossWeights(ce=0.10, struct=0.30, token1=0.20, token2=0.10),
    )
    print(f"  {loss_out.log_dict()}")
    assert loss_out.total.item() > 0
    print("  ✓ Test 6 PASSED")

    print(f"\n{'='*60}")
    print("✅  encoder.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")