# mer_encoder/vit/auxiliary_heads.py
"""
Auxiliary Heads — train trên h_cls từ ViT encoder.

Heads active trong v1:
  struct_head  : [B, 7]     — BCEWithLogitsLoss, λ=0.30  — BẬT
  token1_head  : [B, vocab] — CrossEntropyLoss,  λ=0.20  — BẬT
  token2_head  : [B, vocab] — CrossEntropyLoss,  λ=0.10  — BẬT
  count_head   : [B, vocab] — BCEWithLogitsLoss, λ=0.05  — TẮT (OPTIONAL)

Input: h_cls [B, 256] — global repr từ [CLS] token

Test: python -m mer_encoder.vit.auxiliary_heads
"""

import torch
import torch.nn as nn
from typing import Optional


class AuxiliaryHeads(nn.Module):
    """
    Args:
        d_model    : int = 256   — h_cls dimension
        vocab_size : int = 282   — im2latex vocab
        use_count  : bool = False — TẮT trong v1
    """

    def __init__(self,
                 d_model    : int  = 256,
                 vocab_size : int  = 282,
                 use_count  : bool = False):
        super().__init__()
        self.use_count = use_count

        # ── struct_head: Linear → 7 binary flags ──────────────────────────
        self.struct_head = nn.Linear(d_model, 7)

        # ── token1_head: Linear → vocab (predict token đầu sau BOS) ───────
        self.token1_head = nn.Linear(d_model, vocab_size)

        # ── token2_head: Linear → vocab (predict token thứ hai) ───────────
        self.token2_head = nn.Linear(d_model, vocab_size)

        # ── count_head: Linear → vocab (TẮT trong v1) ─────────────────────
        if use_count:
            self.count_head = nn.Linear(d_model, vocab_size)
        else:
            self.count_head = None

        self._init_weights()

    def _init_weights(self):
        for head in [self.struct_head, self.token1_head,
                     self.token2_head]:
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)
        if self.count_head is not None:
            nn.init.xavier_uniform_(self.count_head.weight)
            nn.init.zeros_(self.count_head.bias)

    def forward(self, h_cls: torch.Tensor) -> dict:
        """
        h_cls  : [B, 256]
        return : dict {
            "struct"  : [B, 7]      — logits, BCEWithLogitsLoss
            "token1"  : [B, vocab]  — logits, CrossEntropyLoss
            "token2"  : [B, vocab]  — logits, CrossEntropyLoss
            "count"   : [B, vocab]  — logits, BCEWithLogitsLoss (nếu use_count)
        }
        """
        out = {
            "struct" : self.struct_head(h_cls),   # [B, 7]
            "token1" : self.token1_head(h_cls),   # [B, vocab]
            "token2" : self.token2_head(h_cls),   # [B, vocab]
        }
        if self.count_head is not None:
            out["count"] = self.count_head(h_cls)
        return out


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    B, D, V = 4, 256, 282

    # ── Test 1: output shapes ──────────────────────────────────────────────
    print("\n[Test 1] Output shapes — use_count=False (v1 default)")
    heads = AuxiliaryHeads(d_model=D, vocab_size=V, use_count=False).to(device)
    h_cls = torch.randn(B, D, device=device)

    out = heads(h_cls)
    print(f"  struct : {tuple(out['struct'].shape)}   ← [B, 7]")
    print(f"  token1 : {tuple(out['token1'].shape)}  ← [B, vocab]")
    print(f"  token2 : {tuple(out['token2'].shape)}  ← [B, vocab]")
    print(f"  count  : {'DISABLED (v1)' if 'count' not in out else out['count'].shape}")

    assert out["struct"].shape  == (B, 7),  f"struct shape sai: {out['struct'].shape}"
    assert out["token1"].shape  == (B, V),  f"token1 shape sai: {out['token1'].shape}"
    assert out["token2"].shape  == (B, V),  f"token2 shape sai: {out['token2'].shape}"
    assert "count" not in out,              "count phải bị tắt trong v1"
    print("  ✓ Test 1 PASSED")

    # ── Test 2: use_count=True (optional) ─────────────────────────────────
    print("\n[Test 2] use_count=True (OPTIONAL)")
    heads_c = AuxiliaryHeads(d_model=D, vocab_size=V, use_count=True).to(device)
    out_c   = heads_c(h_cls)
    assert "count" in out_c
    assert out_c["count"].shape == (B, V)
    print(f"  count  : {tuple(out_c['count'].shape)}  ✓")
    print("  ✓ Test 2 PASSED")

    # ── Test 3: gradient flow ──────────────────────────────────────────────
    print("\n[Test 3] Gradient flow")
    h_g  = torch.randn(B, D, device=device, requires_grad=True)
    out3 = heads(h_g)
    loss = out3["struct"].mean() + out3["token1"].mean() + out3["token2"].mean()
    loss.backward()
    assert h_g.grad is not None
    print(f"  h_cls grad norm : {h_g.grad.norm():.4f}")
    for name, param in heads.named_parameters():
        assert param.grad is not None, f"{name} không có grad!"
    print("  ✓ Test 3 PASSED — gradient flow qua tất cả heads")

    # ── Test 4: loss tích hợp với src/loss.py ─────────────────────────────
    print("\n[Test 4] Loss integration với src/loss.py")
    from src.loss import loss_struct, loss_token

    struct_tgt = torch.randint(0, 2, (B, 7)).float().to(device)
    tok1_tgt   = torch.randint(1, V, (B,)).to(device)
    tok2_tgt   = torch.randint(1, V, (B,)).to(device)

    l_struct = loss_struct(out["struct"], struct_tgt)
    l_tok1   = loss_token(out["token1"], tok1_tgt)
    l_tok2   = loss_token(out["token2"], tok2_tgt)

    print(f"  L_struct : {l_struct.item():.4f}")
    print(f"  L_token1 : {l_tok1.item():.4f}")
    print(f"  L_token2 : {l_tok2.item():.4f}")
    assert l_struct.item() > 0
    assert l_tok1.item()   > 0
    assert l_tok2.item()   > 0
    print("  ✓ Test 4 PASSED")

    # ── Test 5: param count ────────────────────────────────────────────────
    print("\n[Test 5] Parameter count")
    total = sum(p.numel() for p in heads.parameters())
    print(f"  AuxHeads params (no count) : {total:,}")
    total_c = sum(p.numel() for p in heads_c.parameters())
    print(f"  AuxHeads params (w/ count) : {total_c:,}")
    print("  ✓ Test 5 PASSED")

    print(f"\n{'='*60}")
    print("✅  auxiliary_heads.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")