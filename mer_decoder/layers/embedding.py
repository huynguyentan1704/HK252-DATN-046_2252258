# mer_decoder/layers/embedding.py
"""
Decoder Input Embedding + Auxiliary Conditioning + Dropout

Pipeline:
  1. Embed_token(input_ids)          → (B, T, 256)
  2. aux_cond = Linear(concat[
       Embed_t1(token1_id),          → (B, 256)
       Embed_t2(token2_id),          → (B, 256)
       Embed_len(length_bucket_id)   → (B, 256)
     ], 768→256)                     → (B, 256)
  3. struct_cond = sum(
       Embed_struct(struct_flag_ids) → (B, 7, 256)
     , dim=1)                        → (B, 256)
  4. Aux Dropout 30% khi training:
       mask = (rand(B) > 0.3)
       aux_cond   *= mask
       struct_cond *= mask
     Mục đích: 30% samples decoder phải dùng CrossAttn để hiểu ảnh
               không shortcut qua aux pattern
  5. x = Embed_token + aux_cond.unsqueeze(1) + struct_cond.unsqueeze(1)
         broadcast T → (B, T, 256)

Test: python -m mer_decoder.layers.embedding
"""

import torch
import torch.nn as nn
from src.dataset import (
    PAD_ID, NUM_STRUCT_FLAGS, NUM_LENGTH_BUCKETS
)


class DecoderEmbedding(nn.Module):
    """
    Args:
        vocab_size    : int   = 282
        d_model       : int   = 256
        aux_drop_rate : float = 0.30  — tỉ lệ zero out aux conditioning
        pad_idx       : int   = 0
    """

    def __init__(self,
                 vocab_size    : int   = 282,
                 d_model       : int   = 256,
                 aux_drop_rate : float = 0.30,
                 pad_idx       : int   = PAD_ID):
        super().__init__()
        self.d_model       = d_model
        self.aux_drop_rate = aux_drop_rate

        # ── Token embedding ───────────────────────────────────────────────
        self.embed_token = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)

        # ── Aux embeddings ────────────────────────────────────────────────
        # token1_id, token2_id: vocab-size embeddings
        self.embed_t1  = nn.Embedding(vocab_size, d_model)
        self.embed_t2  = nn.Embedding(vocab_size, d_model)
        # length_bucket_id: 5 buckets
        self.embed_len = nn.Embedding(NUM_LENGTH_BUCKETS, d_model)

        # aux_cond projection: concat(t1, t2, len) → 768 → 256
        self.aux_proj = nn.Linear(d_model * 3, d_model)

        # ── Struct conditioning ───────────────────────────────────────────
        # 7 struct flags, mỗi flag có embedding riêng
        # struct_flag_ids là float binary [0,1] → dùng Linear thay Embedding
        # vì flags là continuous (0.0 hoặc 1.0), không phải discrete index
        self.embed_struct = nn.Linear(NUM_STRUCT_FLAGS, d_model, bias=False)

        # ── Dropout ───────────────────────────────────────────────────────
        self.embed_drop = nn.Dropout(p=0.1)   # token embedding dropout

        self._init_weights()

    # def _init_weights(self):
    #     nn.init.normal_(self.embed_token.weight, std=0.02)
    #     nn.init.normal_(self.embed_t1.weight,    std=0.02)
    #     nn.init.normal_(self.embed_t2.weight,    std=0.02)
    #     nn.init.normal_(self.embed_len.weight,   std=0.02)
    #     nn.init.xavier_uniform_(self.aux_proj.weight)
    #     nn.init.zeros_(self.aux_proj.bias)
    #     nn.init.xavier_uniform_(self.embed_struct.weight)

    def _init_weights(self):
        nn.init.normal_(self.embed_token.weight, std=0.02)
        # Manually zero PAD row — padding_idx chỉ zero grad, không zero weight
        self.embed_token.weight.data[PAD_ID].zero_()

        nn.init.normal_(self.embed_t1.weight,    std=0.02)
        nn.init.normal_(self.embed_t2.weight,    std=0.02)
        nn.init.normal_(self.embed_len.weight,   std=0.02)
        nn.init.xavier_uniform_(self.aux_proj.weight)
        nn.init.zeros_(self.aux_proj.bias)
        nn.init.xavier_uniform_(self.embed_struct.weight)

    def forward(self,
                input_ids       : torch.Tensor,   # [B, T]  long
                token1_ids      : torch.Tensor,   # [B]     long
                token2_ids      : torch.Tensor,   # [B]     long
                length_bucket_ids: torch.Tensor,  # [B]     long
                struct_flag_ids : torch.Tensor,   # [B, 7]  float32
                ) -> torch.Tensor:                # [B, T, 256]
        B = input_ids.size(0)

        # Bước 1: token embedding
        x = self.embed_drop(self.embed_token(input_ids))   # [B, T, 256]

        # Bước 2: aux conditioning
        e_t1  = self.embed_t1(token1_ids)           # [B, 256]
        e_t2  = self.embed_t2(token2_ids)           # [B, 256]
        e_len = self.embed_len(length_bucket_ids)   # [B, 256]
        aux_cond = self.aux_proj(
            torch.cat([e_t1, e_t2, e_len], dim=-1)  # [B, 768]
        )                                            # [B, 256]

        # Bước 3: struct conditioning
        struct_cond = self.embed_struct(struct_flag_ids)   # [B, 256]

        # Bước 4: Aux Dropout 30% (training only)
        if self.training:
            # mask shape [B, 1] — cùng mask cho aux và struct
            mask = (torch.rand(B, 1, device=input_ids.device)
                    > self.aux_drop_rate).float()   # [B, 1]
            aux_cond    = aux_cond    * mask         # [B, 256]
            struct_cond = struct_cond * mask         # [B, 256]

        # Bước 5: cộng vào token embedding (broadcast T)
        x = x + aux_cond.unsqueeze(1) + struct_cond.unsqueeze(1)

        return x   # [B, T, 256]


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    B, T, V = 4, 30, 282
    emb = DecoderEmbedding(vocab_size=V, d_model=256,
                           aux_drop_rate=0.30).to(device)

    def make_batch(B, T, V, device):
        return dict(
            input_ids        = torch.randint(1, V, (B, T), device=device),
            token1_ids       = torch.randint(1, V, (B,),   device=device),
            token2_ids       = torch.randint(1, V, (B,),   device=device),
            length_bucket_ids= torch.randint(0, 5, (B,),   device=device),
            struct_flag_ids  = torch.randint(0, 2, (B, 7)).float().to(device),
        )

    # ── Test 1: output shape ───────────────────────────────────────────────
    print("\n[Test 1] Output shape")
    batch = make_batch(B, T, V, device)
    emb.eval()
    with torch.no_grad():
        out = emb(**batch)
    print(f"  input_ids : {tuple(batch['input_ids'].shape)}")
    print(f"  output    : {tuple(out.shape)}  ← [B, T, 256]")
    assert out.shape == (B, T, 256), f"Shape sai: {out.shape}"
    print("  ✓ Test 1 PASSED")

    # ── Test 2: Aux Dropout — training mode ───────────────────────────────
    print("\n[Test 2] Aux Dropout 30% — training mode")
    emb.train()
    torch.manual_seed(0)
    # Chạy nhiều lần để thấy dropout có tác dụng
    outputs = []
    for _ in range(20):
        with torch.no_grad():
            o = emb(**batch)
        outputs.append(o)
    # Nếu dropout hoạt động → outputs không hoàn toàn giống nhau
    diffs = sum(1 for o in outputs[1:]
                if not torch.equal(o, outputs[0]))
    print(f"  Khác nhau qua 20 runs: {diffs}/19  (expect > 0 — dropout active)")
    assert diffs > 0, "Aux dropout không hoạt động!"
    print("  ✓ Test 2 PASSED")

    # ── Test 3: Eval mode — deterministic ─────────────────────────────────
    print("\n[Test 3] Eval mode — deterministic (no dropout)")
    emb.eval()
    with torch.no_grad():
        o1 = emb(**batch)
        o2 = emb(**batch)
    assert torch.equal(o1, o2), "Eval mode phải deterministic!"
    print("  ✓ Test 3 PASSED")

    # ── Test 4: PAD token → embedding = 0 ─────────────────────────────────
    print("\n[Test 4] PAD token embedding = 0")
    emb.eval()
    pad_ids = torch.zeros(1, 5, dtype=torch.long, device=device)
    pad_out = emb.embed_token(pad_ids)
    assert pad_out.abs().sum() == 0, "PAD embedding phải là zero vector!"
    print(f"  embed_token(PAD=0) sum : {pad_out.abs().sum().item():.4f}  ✓")
    print("  ✓ Test 4 PASSED")

    # ── Test 5: gradient flow ──────────────────────────────────────────────
    print("\n[Test 5] Gradient flow")
    emb.train()
    batch_g = make_batch(B, T, V, device)
    out_g   = emb(**batch_g)
    out_g.mean().backward()
    for name, param in emb.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"{name} không có grad!"
    print(f"  embed_token grad norm : "
          f"{emb.embed_token.weight.grad.norm():.4f}")
    print(f"  aux_proj grad norm    : "
          f"{emb.aux_proj.weight.grad.norm():.4f}")
    print("  ✓ Test 5 PASSED")

    # ── Test 6: param count ────────────────────────────────────────────────
    print("\n[Test 6] Parameter count")
    total = sum(p.numel() for p in emb.parameters())
    print(f"  DecoderEmbedding params : {total:,}")
    print("  ✓ Test 6 PASSED")

    print(f"\n{'='*60}")
    print("✅  embedding.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")