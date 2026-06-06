# src/loss.py
"""
Loss functions — dùng chung cho Phase 1, 2, 3.

Phase 1:  ce=0.05, struct=0.45, token1=0.15, token2=0.08
Phase 2+: ce=1.0,  struct=0.30, token1=0.20, token2=0.10

Struct pos_weight (tính từ full train split, N≈70910):
  flags : [frac,  sqrt,  sum,   int,   prod,  sup,  sub ]
  weight: [1.04,  3.27,  3.16,  2.59,  8.06,  1.0,  1.0 ]
  công thức: sqrt((N - pos) / pos).clamp(min=1.0, max=10.0)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Struct pos_weight fallback — tính từ full train split ────────────────────
# Chỉ dùng khi trainer không pass struct_pos_weight từ config
# flags: [frac, sqrt, sum, int, prod, sup, sub]
STRUCT_POS_WEIGHT = torch.tensor([1.04, 3.27, 3.16, 2.59, 8.06, 1.0, 1.0])


# ── Weight dataclass ──────────────────────────────────────────────────────────
@dataclass
class LossWeights:
    ce:       float = 1.0
    struct:   float = 0.30
    token1:   float = 0.20
    token2:   float = 0.10
    coverage: float = 0.10
    contrast: float = 0.05

    @classmethod
    def phase1(cls) -> "LossWeights":
        """Phase 1 resume — push struct harder."""
        return cls(ce=0.05, struct=0.45, token1=0.15, token2=0.08)

    @classmethod
    def phase2(cls) -> "LossWeights":
        return cls(ce=1.0, struct=0.30, token1=0.20, token2=0.10)

    @classmethod
    def phase3(cls) -> "LossWeights":
        return cls(ce=1.0, struct=0.30, token1=0.20, token2=0.10)


# ── Flag dataclass ────────────────────────────────────────────────────────────
@dataclass
class LossFlags:
    use_coverage: bool = False
    use_contrast: bool = False


# ── Output dataclass ──────────────────────────────────────────────────────────
@dataclass
class LossOutput:
    total:    torch.Tensor
    ce:       torch.Tensor
    struct:   torch.Tensor
    token1:   torch.Tensor
    token2:   torch.Tensor
    coverage: Optional[torch.Tensor] = None
    contrast: Optional[torch.Tensor] = None

    def log_dict(self) -> dict:
        d = {
            "loss_total":  round(self.total.item(),  4),
            "loss_ce":     round(self.ce.item(),     4),
            "loss_struct": round(self.struct.item(), 4),
            "loss_token1": round(self.token1.item(), 4),
            "loss_token2": round(self.token2.item(), 4),
        }
        if self.coverage is not None:
            d["loss_coverage"] = round(self.coverage.item(), 4)
        if self.contrast is not None:
            d["loss_contrast"] = round(self.contrast.item(), 4)
        return d


# ── Individual loss functions ─────────────────────────────────────────────────

def loss_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    CrossEntropy với ignore_index=0 (PAD).
    logits : [B, T, vocab]
    targets: [B, T]  — đã bỏ BOS, giữ EOS
    """
    B, T, V = logits.shape
    return F.cross_entropy(
        logits.reshape(B * T, V),
        targets.reshape(B * T),
        ignore_index=0,
    )


def loss_struct(
    logits:     torch.Tensor,
    targets:    torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    BCEWithLogitsLoss cho 7 struct flags.
    logits    : [B, 7]  — raw logits từ struct_head
    targets   : [B, 7]  — float 0/1
    pos_weight: [7]     — None → dùng STRUCT_POS_WEIGHT fallback
    """
    if pos_weight is None:
        pos_weight = STRUCT_POS_WEIGHT.to(logits.device)
    else:
        pos_weight = pos_weight.to(logits.device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return criterion(logits, targets.float())


def loss_token(
    logits:  torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """
    CrossEntropy cho token1 / token2 head.
    logits : [B, vocab]
    targets: [B]
    """
    return F.cross_entropy(logits, targets)


def loss_coverage(coverage_sum: torch.Tensor) -> torch.Tensor:
    """
    Coverage penalty — mean(exp(-coverage_sum)).
    coverage_sum: [B, N]
    """
    return torch.mean(torch.exp(-coverage_sum))


def loss_contrast(all_attn: torch.Tensor) -> torch.Tensor:
    """
    Attention contrast — khuyến khích attention không uniform.
    all_attn: [B, T, N] — trainer phải stack/concat trước khi truyền vào.
              Nếu decoder trả về list[Tensor], trainer làm:
                  torch.stack(attn_list, dim=0).mean(dim=0)  → [B, T, N]
    Chỉ bật Phase 3 nếu Test 3 fail.
    """
    # entropy cao = uniform = xấu → minimize entropy
    entropy = -(all_attn * (all_attn + 1e-9).log()).sum(dim=-1)  # [B, T]
    return entropy.mean()


# ── Main compute_loss ─────────────────────────────────────────────────────────

def compute_loss(
    # CE
    logits:          torch.Tensor,        # [B, T, vocab]
    tgt:             torch.Tensor,        # [B, T]
    # Struct
    struct_pred:     torch.Tensor,        # [B, 7]
    struct_tgt:      torch.Tensor,        # [B, 7]
    # Token aux
    token1_pred:     torch.Tensor,        # [B, vocab]
    token1_tgt:      torch.Tensor,        # [B]
    token2_pred:     torch.Tensor,        # [B, vocab]
    token2_tgt:      torch.Tensor,        # [B]
    # Optional
    coverage_sum:          Optional[torch.Tensor] = None,  # [B, N]
    all_attn:              Optional[torch.Tensor] = None,  # [B, T, N]
    struct_pos_weight:     Optional[torch.Tensor] = None,  # [7]
    weights: LossWeights = LossWeights(),
    flags:   LossFlags   = LossFlags(),
) -> LossOutput:
    """
    Tổng hợp loss theo phase.
    struct_pos_weight: truyền từ config xuống.
                       None → dùng STRUCT_POS_WEIGHT fallback trong loss_struct.
    """
    l_ce     = loss_ce(logits, tgt)
    l_struct = loss_struct(struct_pred, struct_tgt, struct_pos_weight)
    l_token1 = loss_token(token1_pred, token1_tgt)
    l_token2 = loss_token(token2_pred, token2_tgt)

    total = (weights.ce     * l_ce
           + weights.struct * l_struct
           + weights.token1 * l_token1
           + weights.token2 * l_token2)

    l_cov = l_con = None

    if flags.use_coverage and coverage_sum is not None:
        l_cov = loss_coverage(coverage_sum)
        total = total + weights.coverage * l_cov

    if flags.use_contrast and all_attn is not None:
        l_con = loss_contrast(all_attn)
        total = total + weights.contrast * l_con

    return LossOutput(
        total=total,
        ce=l_ce, struct=l_struct,
        token1=l_token1, token2=l_token2,
        coverage=l_cov, contrast=l_con,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Smoke test
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  src/loss.py — Smoke Test")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    B, T, V, N = 4, 20, 282, 480

    # ── Test 1: STRUCT_POS_WEIGHT values ─────────────────────────────────
    print("\n[Test 1] STRUCT_POS_WEIGHT fallback values")
    FLAG_NAMES = ["frac", "sqrt", "sum", "int", "prod", "sup", "sub"]
    for name, w in zip(FLAG_NAMES, STRUCT_POS_WEIGHT.tolist()):
        print(f"  {name:<8}: {w:.3f}")
    assert STRUCT_POS_WEIGHT[4].item() > STRUCT_POS_WEIGHT[0].item(), \
        "prod phải có weight cao hơn frac"
    assert STRUCT_POS_WEIGHT[5].item() == 1.0, "sup phải = 1.0"
    assert STRUCT_POS_WEIGHT[6].item() == 1.0, "sub phải = 1.0"
    print("  ✓ Test 1 PASSED")

    # ── Test 2: loss_struct — fallback vs custom pos_weight ───────────────
    print("\n[Test 2] loss_struct — fallback vs custom pos_weight")
    s_logits = torch.zeros(B, 7, device=device)
    s_tgt    = torch.ones(B, 7, device=device)

    l_fallback = loss_struct(s_logits, s_tgt, pos_weight=None)
    custom_pw  = torch.tensor([2.0, 4.0, 4.0, 3.0, 9.0, 1.0, 1.0])
    l_custom   = loss_struct(s_logits, s_tgt, pos_weight=custom_pw)

    print(f"  loss (fallback pw) : {l_fallback.item():.4f}")
    print(f"  loss (custom pw)   : {l_custom.item():.4f}")
    assert l_fallback.item() > 0
    assert l_custom.item()   > 0
    print("  ✓ Test 2 PASSED")

    # ── Test 3: prod gradient > frac gradient ────────────────────────────
    print("\n[Test 3] prod gradient > frac gradient (imbalance check)")
    s_logits_g = torch.zeros(B, 7, device=device, requires_grad=True)
    tgt_prod   = torch.zeros(B, 7)
    tgt_prod[:, 4] = 1.0  # chỉ prod positive
    l = loss_struct(s_logits_g, tgt_prod.to(device))
    l.backward()
    grad_prod = s_logits_g.grad[:, 4].abs().mean().item()
    grad_frac = s_logits_g.grad[:, 0].abs().mean().item()
    print(f"  grad prod (idx4): {grad_prod:.4f}")
    print(f"  grad frac (idx0): {grad_frac:.4f}")
    assert grad_prod > grad_frac, "prod gradient phải > frac"
    print("  ✓ Test 3 PASSED — prod gradient > frac gradient")

    # ── Test 4: compute_loss — không có pos_weight (fallback) ────────────
    print("\n[Test 4] compute_loss — struct_pos_weight=None (dùng fallback)")
    logits   = torch.randn(B, T, V, device=device)
    tgt_ce   = torch.randint(0, V, (B, T), device=device)
    tgt_ce[:, 15:] = 0
    s_l = torch.randn(B, 7, device=device)
    s_t = torch.randint(0, 2, (B, 7)).float().to(device)
    t1l = torch.randn(B, V, device=device)
    t1t = torch.randint(1, V, (B,), device=device)
    t2l = torch.randn(B, V, device=device)
    t2t = torch.randint(1, V, (B,), device=device)

    out = compute_loss(
        logits, tgt_ce, s_l, s_t, t1l, t1t, t2l, t2t,
        struct_pos_weight=None,
        weights=LossWeights.phase1(),
    )
    print(f"  {out.log_dict()}")
    assert out.total.item() > 0
    print("  ✓ Test 4 PASSED")

    # ── Test 5: compute_loss — truyền custom pos_weight từ config ─────────
    print("\n[Test 5] compute_loss — struct_pos_weight từ config")
    pw_from_cfg = torch.tensor([1.04, 3.27, 3.16, 2.59, 8.06, 1.0, 1.0])
    out2 = compute_loss(
        logits, tgt_ce, s_l, s_t, t1l, t1t, t2l, t2t,
        struct_pos_weight=pw_from_cfg,
        weights=LossWeights.phase1(),
    )
    print(f"  {out2.log_dict()}")
    # loss_struct phải giống nhau vì pw_from_cfg == STRUCT_POS_WEIGHT
    diff = abs(out.struct.item() - out2.struct.item())
    print(f"  diff fallback vs config pw: {diff:.6f}  (phải ≈ 0)")
    assert diff < 1e-4
    print("  ✓ Test 5 PASSED")

    # ── Test 6: compute_loss với coverage + contrast ───────────────────────
    print("\n[Test 6] compute_loss — coverage + contrast")
    cov_sum  = torch.rand(B, N, device=device)
    attn_t   = torch.softmax(torch.randn(B, T, N, device=device), dim=-1)
    out3 = compute_loss(
        logits, tgt_ce, s_l, s_t, t1l, t1t, t2l, t2t,
        coverage_sum=cov_sum,
        all_attn=attn_t,
        weights=LossWeights(coverage=0.10, contrast=0.05),
        flags=LossFlags(use_coverage=True, use_contrast=True),
    )
    print(f"  {out3.log_dict()}")
    assert out3.coverage is not None
    assert out3.contrast is not None
    assert out3.total.item() > out.total.item(), \
        "total với coverage+contrast phải > không có"
    print("  ✓ Test 6 PASSED")

    # ── Test 7: LossWeights phase classmethod ─────────────────────────────
    print("\n[Test 7] LossWeights phase classmethods")
    w1 = LossWeights.phase1()
    w2 = LossWeights.phase2()
    assert w1.struct > w1.ce,     "Phase 1: struct > ce"
    assert w1.struct > w1.token1, "Phase 1: struct > token1"
    assert w2.ce > w1.ce,        "Phase 2: ce lớn hơn Phase 1"
    print(f"  Phase 1: ce={w1.ce}, struct={w1.struct}, "
          f"token1={w1.token1}, token2={w1.token2}")
    print(f"  Phase 2: ce={w2.ce}, struct={w2.struct}, "
          f"token1={w2.token1}, token2={w2.token2}")
    print("  ✓ Test 7 PASSED")

    # ── Test 8: gradient flow qua compute_loss ────────────────────────────
    print("\n[Test 8] Gradient flow end-to-end")
    s_logits_g2 = torch.randn(B, 7,    device=device, requires_grad=True)
    t1_logits_g = torch.randn(B, V,    device=device, requires_grad=True)
    logits_g    = torch.randn(B, T, V, device=device, requires_grad=True)

    out4 = compute_loss(
        logits_g, tgt_ce,
        s_logits_g2, s_t,
        t1_logits_g, t1t,
        t2l, t2t,
        weights=LossWeights.phase1(),
    )
    out4.total.backward()
    assert logits_g.grad    is not None, "logits không có grad"
    assert s_logits_g2.grad is not None, "struct logits không có grad"
    assert t1_logits_g.grad is not None, "token1 logits không có grad"
    print(f"  logits grad norm    : {logits_g.grad.norm():.4f}")
    print(f"  struct grad norm    : {s_logits_g2.grad.norm():.4f}")
    print(f"  token1 grad norm    : {t1_logits_g.grad.norm():.4f}")
    print("  ✓ Test 8 PASSED")

    print(f"\n{'='*60}")
    print("  ✅  src/loss.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")