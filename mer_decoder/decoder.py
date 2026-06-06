# mer_decoder/decoder.py
"""
MER Decoder v4 — ghép toàn bộ Phase 2/3 pipeline.

Pipeline:
  input_ids [B,T]
    → DecoderEmbedding        → x [B,T,256]
    → CLSProjection           → x [B,T,256]  (inject h_cls vào BOS, fix in-place)
    → DecoderStack (L=4)      → logits [B,T,V], coverage_sum [B,N], all_attn

ARM init tại đây (shared, pass xuống stack):
  arm_self   = ARM1D(H→H,   dc=32, kernel=5)  — dùng tất cả layers
  arm_fusion = ARM1D(2H→H,  dc=32, kernel=5)  — dùng layer 1–3

Interface Contract:
  Input:
    tgt_ids           Tensor[B, T]
    memory            Tensor[B, 480, 256]
    h_cls             Tensor[B, 256]
    batch             dict {
        token1_ids        [B]
        token2_ids        [B]
        length_bucket_ids [B]
        struct_flag_ids   [B, 7]
    }
  Output:
    DecoderOutput:
      logits       Tensor[B, T, vocab_size]
      coverage_sum Tensor[B, 480]
      all_attn     list[Tensor[B, T, 480]]  — attn_mean 4 layers

Test: python -m mer_decoder.decoder
"""

import torch
import torch.nn as nn
from dataclasses import dataclass

from mer_decoder.attention.coverage_attention import ARM1D
from mer_decoder.layers.embedding             import DecoderEmbedding
from mer_decoder.layers.cls_projection        import CLSProjection
from mer_decoder.layers.decoder_layer         import DecoderStack


# ─── Output dataclass ─────────────────────────────────────────────────────────
@dataclass
class DecoderOutput:
    logits       : torch.Tensor   # [B, T, vocab_size]
    coverage_sum : torch.Tensor   # [B, 480]
    all_attn     : list           # list[Tensor[B, T, 480]]


# ─── Decoder ──────────────────────────────────────────────────────────────────
class MERDecoder(nn.Module):
    """
    Args:
        vocab_size    : int   = 282
        d_model       : int   = 256
        n_layers      : int   = 4
        n_heads       : int   = 8
        ffn_dim       : int   = 1024
        dropout       : float = 0.1
        aux_drop_rate : float = 0.30
        arm_dc        : int   = 32    — bottleneck dim cho ARM
        arm_kernel    : int   = 5     — Conv1D kernel size
    """

    def __init__(self,
                 vocab_size    : int   = 282,
                 d_model       : int   = 256,
                 n_layers      : int   = 4,
                 n_heads       : int   = 8,
                 ffn_dim       : int   = 1024,
                 dropout       : float = 0.1,
                 aux_drop_rate : float = 0.30,
                 arm_dc        : int   = 32,
                 arm_kernel    : int   = 5):
        super().__init__()

        # ── Embedding + aux conditioning ──────────────────────────────────
        self.embedding = DecoderEmbedding(
            vocab_size    = vocab_size,
            d_model       = d_model,
            aux_drop_rate = aux_drop_rate,
        )

        # ── CLS injection (BOS timestep) ──────────────────────────────────
        self.cls_proj = CLSProjection(d_model=d_model)

        # ── Shared ARM — init ở đây, pass xuống stack ─────────────────────
        # arm_self  : dùng layer 0–3 (tất cả), H→H
        # arm_fusion: dùng layer 1–3 (có prev_attn), 2H→H
        self.arm_self   = ARM1D(
            in_heads  = n_heads,
            out_heads = n_heads,
            dc        = arm_dc,
            kernel    = arm_kernel,
        )
        self.arm_fusion = ARM1D(
            in_heads  = 2 * n_heads,
            out_heads = n_heads,
            dc        = arm_dc,
            kernel    = arm_kernel,
        )

        # ── Decoder stack ─────────────────────────────────────────────────
        self.stack = DecoderStack(
            d_model    = d_model,
            vocab_size = vocab_size,
            n_layers   = n_layers,
            n_heads    = n_heads,
            ffn_dim    = ffn_dim,
            dropout    = dropout,
        )

    def forward(self,
                tgt_ids : torch.Tensor,   # [B, T]
                memory  : torch.Tensor,   # [B, N, 256]
                h_cls   : torch.Tensor,   # [B, 256]
                batch   : dict,
                ) -> DecoderOutput:
        """
        batch phải có: token1_ids, token2_ids,
                       length_bucket_ids, struct_flag_ids
        """
        B, N = tgt_ids.size(0), memory.size(1)

        # Init coverage_sum = zeros [B, N]
        coverage_sum = torch.zeros(B, N, device=tgt_ids.device,
                                   dtype=memory.dtype)

        # Bước 1: embedding + aux conditioning
        x = self.embedding(
            input_ids         = tgt_ids,
            token1_ids        = batch["token1_ids"],
            token2_ids        = batch["token2_ids"],
            length_bucket_ids = batch["length_bucket_ids"],
            struct_flag_ids   = batch["struct_flag_ids"],
        )   # [B, T, 256]

        # Bước 2: inject h_cls vào BOS timestep (fix in-place ở cls_proj)
        x = self.cls_proj(x, h_cls)   # [B, T, 256]

        # Bước 3: decoder stack — pass shared ARM
        logits, coverage_sum, all_attn = self.stack(
            x, memory, coverage_sum,
            arm_self   = self.arm_self,
            arm_fusion = self.arm_fusion,
        )

        return DecoderOutput(
            logits       = logits,
            coverage_sum = coverage_sum,
            all_attn     = all_attn,
        )

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze(self):
        for p in self.parameters():
            p.requires_grad = True


# ══════════════════════════════════════════════════════════════════════════════
# Smoke Tests
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parent))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  decoder.py v4 — smoke tests")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    B, T, N, D, V = 4, 30, 480, 256, 282

    decoder = MERDecoder(
        vocab_size    = V,
        d_model       = D,
        n_layers      = 4,
        n_heads       = 8,
        ffn_dim       = 1024,
        aux_drop_rate = 0.30,
        arm_dc        = 32,
        arm_kernel    = 5,
    ).to(device)

    def make_batch(B, T, V, device):
        return {
            "input_ids"         : torch.randint(1, V, (B, T),   device=device),
            "token1_ids"        : torch.randint(1, V, (B,),     device=device),
            "token2_ids"        : torch.randint(1, V, (B,),     device=device),
            "length_bucket_ids" : torch.randint(0, 5, (B,),     device=device),
            "struct_flag_ids"   : torch.randint(0, 2, (B, 7)).float().to(device),
        }

    batch  = make_batch(B, T, V, device)
    memory = torch.randn(B, N, D, device=device)
    h_cls  = torch.randn(B, D,    device=device)

    # ── Test 1: Interface contract ────────────────────────────────────────────
    print("\n[Test 1] Interface contract")
    decoder.eval()
    with torch.no_grad():
        out = decoder(batch["input_ids"], memory, h_cls, batch)

    print(f"  logits       : {tuple(out.logits.shape)}    ← [B, T, vocab]")
    print(f"  coverage_sum : {tuple(out.coverage_sum.shape)}      ← [B, N]")
    print(f"  all_attn     : {len(out.all_attn)} × {tuple(out.all_attn[0].shape)}")
    assert out.logits.shape       == (B, T, V)
    assert out.coverage_sum.shape == (B, N)
    assert len(out.all_attn)      == 4
    assert out.all_attn[0].shape  == (B, T, N)
    print("  ✓ Test 1 PASSED")

    # ── Test 2: ARM shared — cùng instance giữa layers ───────────────────────
    print("\n[Test 2] ARM shared instances")
    arm_self_id   = id(decoder.arm_self)
    arm_fusion_id = id(decoder.arm_fusion)
    # arm_self và arm_fusion phải là nn.Module có params
    assert sum(p.numel() for p in decoder.arm_self.parameters())   > 0
    assert sum(p.numel() for p in decoder.arm_fusion.parameters()) > 0
    print(f"  arm_self   params : {sum(p.numel() for p in decoder.arm_self.parameters()):,}")
    print(f"  arm_fusion params : {sum(p.numel() for p in decoder.arm_fusion.parameters()):,}")
    print("  ✓ Test 2 PASSED — ARM shared modules tồn tại")

    # ── Test 3: coverage_sum init=0, tăng sau forward ────────────────────────
    print("\n[Test 3] coverage_sum init=0, tăng sau forward")
    print(f"  coverage_sum mean : {out.coverage_sum.mean():.6f}  (expect > 0)")
    print(f"  coverage_sum max  : {out.coverage_sum.max():.6f}   (expect ≤ 10.0)")
    assert out.coverage_sum.mean() > 0
    assert out.coverage_sum.min()  >= 0
    assert out.coverage_sum.max()  <= 10.0
    print("  ✓ Test 3 PASSED")

    # ── Test 4: Gradient flow encoder → decoder ───────────────────────────────
    print("\n[Test 4] Gradient flow memory + h_cls → decoder → backward")
    decoder.train()
    batch_g = make_batch(B, T, V, device)
    mem_g   = torch.randn(B, N, D, device=device, requires_grad=True)
    hcls_g  = torch.randn(B, D,    device=device, requires_grad=True)

    out_g = decoder(batch_g["input_ids"], mem_g, hcls_g, batch_g)
    out_g.logits.mean().backward()

    assert mem_g.grad  is not None, "memory không có grad!"
    assert hcls_g.grad is not None, "h_cls không có grad!"
    print(f"  memory.grad norm : {mem_g.grad.norm():.4f}")
    print(f"  h_cls.grad  norm : {hcls_g.grad.norm():.4f}")
    print("  ✓ Test 4 PASSED")

    # ── Test 5: Loss integration ──────────────────────────────────────────────
    print("\n[Test 5] Loss integration Phase 2")
    from src.loss import compute_loss, LossWeights, LossFlags

    struct_pred = torch.randn(B, 7,  device=device)
    struct_tgt  = torch.randint(0, 2, (B, 7)).float().to(device)
    tok1_pred   = torch.randn(B, V,  device=device)
    tok1_tgt    = torch.randint(1, V, (B,)).to(device)
    tok2_pred   = torch.randn(B, V,  device=device)
    tok2_tgt    = torch.randint(1, V, (B,)).to(device)

    tgt_aligned    = batch_g["input_ids"][:, 1:]
    logits_aligned = out_g.logits[:, :tgt_aligned.size(1), :]

    loss_out = compute_loss(
        logits            = logits_aligned,
        tgt               = tgt_aligned,
        struct_pred       = struct_pred,
        struct_tgt        = struct_tgt,
        token1_pred       = tok1_pred,
        token1_tgt        = tok1_tgt,
        token2_pred       = tok2_pred,
        token2_tgt        = tok2_tgt,
        coverage_sum      = out_g.coverage_sum,
        all_attn          = out_g.all_attn,
        weights           = LossWeights(ce=1.0, struct=0.30,
                                        token1=0.20, token2=0.10,
                                        coverage=0.03),
        flags             = LossFlags(use_coverage=True),
    )
    print(f"  total loss : {loss_out.total.item():.4f}")
    assert loss_out.total.item() > 0
    print("  ✓ Test 5 PASSED")

    # ── Test 6: freeze / unfreeze ─────────────────────────────────────────────
    print("\n[Test 6] freeze / unfreeze")
    decoder.freeze()
    frozen = sum(1 for p in decoder.parameters() if not p.requires_grad)
    total  = sum(1 for p in decoder.parameters())
    print(f"  Sau freeze  : {frozen}/{total} params frozen")
    assert frozen == total, "freeze() phải freeze toàn bộ params!"

    decoder.unfreeze()
    unfrozen = sum(1 for p in decoder.parameters() if p.requires_grad)
    print(f"  Sau unfreeze: {unfrozen}/{total} params trainable")
    assert unfrozen == total
    print("  ✓ Test 6 PASSED")

    # ── Test 7: Batch=16, T=150 VRAM ─────────────────────────────────────────
    print("\n[Test 7] Batch=16, T=150 VRAM check")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    batch16 = make_batch(16, 150, V, device)
    mem16   = torch.randn(16, N, D, device=device)
    hcls16  = torch.randn(16, D,    device=device)
    decoder.eval()
    with torch.no_grad():
        out16 = decoder(batch16["input_ids"], mem16, hcls16, batch16)
    assert out16.logits.shape       == (16, 150, V)
    assert out16.coverage_sum.max() <= 10.0
    if device.type == "cuda":
        print(f"  VRAM current : {torch.cuda.memory_allocated()/1024**2:.1f} MB")
        print(f"  VRAM peak    : {torch.cuda.max_memory_allocated()/1024**2:.1f} MB")
    print("  ✓ Test 7 PASSED")

    # ── Test 8: Param count ───────────────────────────────────────────────────
    print("\n[Test 8] Parameter counts")
    def count(m): return sum(p.numel() for p in m.parameters())
    print(f"  ARM1D self        : {count(decoder.arm_self):>10,}")
    print(f"  ARM1D fusion      : {count(decoder.arm_fusion):>10,}")
    print(f"  Embedding         : {count(decoder.embedding):>10,}")
    print(f"  CLSProjection     : {count(decoder.cls_proj):>10,}")
    print(f"  DecoderStack      : {count(decoder.stack):>10,}")
    print(f"  {'─'*35}")
    print(f"  TOTAL MERDecoder  : {count(decoder):>10,}")
    print("  ✓ Test 8 PASSED")

    print(f"\n{'='*60}")
    print("✅  decoder.py v4 — ALL TESTS PASSED")
    print(f"{'='*60}\n")