# src/metrics.py
"""
Metrics — dùng chung cho Phase 1, 2, 3.

Phase 1 — Encoder metrics:
  struct_F1   : macro F1 trên 7 binary flags   — target > 0.92
  token1_acc  : Top-1 accuracy                 — target > 0.75
  token2_acc  : Top-1 accuracy                 — target > 0.65
  retrieval_r1: R@1 dùng struct_flags proxy    — sanity check

Phase 2+ — Decoder metrics:
  tf_token_acc : Teacher forcing accuracy per token  — target > 0.70 / 0.80
  eos_rate     : % sequences sinh ra EOS             — target > 0.80 / 0.95
  repeat_rate  : % sequences có token lặp > 3 lần   — target < 0.15 / 0.05
  exact_match  : greedy output khớp hoàn toàn GT     — target > 0.30 / 0.50
  bleu4        : BLEU-4                              — target > 65 / 88

FIX v4:
  update_tf() — không cat raw logits nữa, tính tf_token_acc ngay per batch
  compute()   — tf_token_acc lấy từ running average, không cat tensor
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn.functional as F
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

# ── Flag names — thứ tự cố định theo workspace ───────────────────────────────
FLAG_NAMES = ["frac", "sqrt", "sum", "int", "prod", "sup", "sub"]

# ── Special token IDs ─────────────────────────────────────────────────────────
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

# ── Phase targets ─────────────────────────────────────────────────────────────
PHASE_TARGETS = {
    1: {
        "struct_F1":  (0.92, "ge"),
        "token1_acc": (0.75, "ge"),
        "token2_acc": (0.65, "ge"),
        "val_loss":   (0.35, "le"),
    },
    2: {
        "tf_token_acc": (0.70, "ge"),
        "eos_rate":     (0.80, "ge"),
        "repeat_rate":  (0.15, "le"),
        "exact_match":  (0.30, "ge"),
        "bleu4":        (65.0, "ge"),
    },
    3: {
        "tf_token_acc": (0.80, "ge"),
        "eos_rate":     (0.95, "ge"),
        "repeat_rate":  (0.05, "le"),
        "exact_match":  (0.50, "ge"),
        "bleu4":        (88.0, "ge"),
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# Per-flag F1
# ══════════════════════════════════════════════════════════════════════════════

def per_flag_f1(
    logits:    torch.Tensor,
    targets:   torch.Tensor,
    threshold: float = 0.5,
) -> dict:
    preds = (torch.sigmoid(logits) > threshold).float()
    tgts  = targets.float()

    results = {}
    for i, name in enumerate(FLAG_NAMES):
        tp = (preds[:, i] * tgts[:, i]).sum().item()
        fp = (preds[:, i] * (1 - tgts[:, i])).sum().item()
        fn = ((1 - preds[:, i]) * tgts[:, i]).sum().item()

        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)

        results[name] = {
            "precision": round(precision, 4),
            "recall":    round(recall,    4),
            "f1":        round(f1,        4),
            "tp": int(tp), "fp": int(fp), "fn": int(fn),
        }

    macro_f1 = sum(v["f1"] for v in results.values()) / len(FLAG_NAMES)
    results["macro_f1"] = round(macro_f1, 4)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Phase 1 — Encoder metrics
# ══════════════════════════════════════════════════════════════════════════════

def struct_f1_score(
    logits:    torch.Tensor,
    targets:   torch.Tensor,
    threshold: float = 0.5,
) -> float:
    return per_flag_f1(logits, targets, threshold)["macro_f1"]


def token_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()


def retrieval_r1(
    h_cls:        torch.Tensor,
    struct_flags: torch.Tensor,
) -> float:
    if struct_flags.dtype == torch.float32 and struct_flags.max() > 1.0:
        flags_bin = (torch.sigmoid(struct_flags) > 0.5).float()
    else:
        flags_bin = struct_flags.float()

    h   = F.normalize(h_cls.float(), dim=-1)
    sim = h @ h.T
    sim.fill_diagonal_(-1e9)

    flags_match = (
        flags_bin.unsqueeze(0) == flags_bin.unsqueeze(1)
    ).all(dim=-1)
    flags_match.fill_diagonal_(False)

    correct = 0
    total   = 0
    for i in range(h.size(0)):
        if not flags_match[i].any():
            continue
        total  += 1
        nn_idx  = sim[i].argmax().item()
        if flags_match[i, nn_idx]:
            correct += 1

    return correct / (total + 1e-8)


# ══════════════════════════════════════════════════════════════════════════════
# Phase 2+ — Decoder metrics
# ══════════════════════════════════════════════════════════════════════════════

def strip_special(ids: list[int]) -> list[int]:
    out = []
    for i in ids:
        if i == EOS_ID:
            break
        if i in (PAD_ID, BOS_ID):
            continue
        out.append(i)
    return out


def bleu4(hypotheses: list[list[int]], references: list[list[int]]) -> float:
    if not hypotheses:
        return 0.0
    refs  = [[r] for r in references]
    score = corpus_bleu(
        refs, hypotheses,
        smoothing_function=SmoothingFunction().method1,
    )
    return score * 100.0


def eos_rate(raw_sequences: list[list[int]]) -> float:
    if not raw_sequences:
        return 0.0
    count = sum(1 for s in raw_sequences if EOS_ID in s)
    return count / len(raw_sequences)


def repeat_rate(sequences: list[list[int]], n: int = 3) -> float:
    if not sequences:
        return 0.0
    bad = 0
    for seq in sequences:
        for i in range(len(seq) - n):
            if len(set(seq[i: i + n + 1])) == 1:
                bad += 1
                break
    return bad / len(sequences)


def exact_match(
    hypotheses: list[list[int]],
    references: list[list[int]],
) -> float:
    if not hypotheses:
        return 0.0
    return sum(h == r for h, r in zip(hypotheses, references)) / len(hypotheses)


def tf_token_accuracy(
    logits:  torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """
    Teacher forcing accuracy — per token, ignore PAD.
    logits : [B, T, vocab]
    targets: [B, T]
    """
    preds   = logits.argmax(dim=-1)
    mask    = targets != PAD_ID
    correct = ((preds == targets) & mask).sum().item()
    total   = mask.sum().item()
    return correct / (total + 1e-8)


# ══════════════════════════════════════════════════════════════════════════════
# Greedy decode
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def greedy_decode(
    enc_out,
    decoder,
    batch_info: dict,
    device:     torch.device,
    max_len:    int = 200,
) -> list[list[int]]:
    B         = enc_out.A.size(0)
    input_ids = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
    finished  = torch.zeros(B, dtype=torch.bool, device=device)
    sequences = [[] for _ in range(B)]

    for _ in range(max_len):
        dec_out  = decoder(input_ids, enc_out.A, enc_out.h_cls, batch_info)
        next_tok = dec_out.logits[:, -1, :].argmax(dim=-1)

        for i in range(B):
            if not finished[i]:
                tok = next_tok[i].item()
                sequences[i].append(tok)
                if tok == EOS_ID:
                    finished[i] = True

        if finished.all():
            break

        input_ids = torch.cat(
            [input_ids, next_tok.unsqueeze(1)], dim=1
        )

    return sequences


# ══════════════════════════════════════════════════════════════════════════════
# MetricAccumulator
# ══════════════════════════════════════════════════════════════════════════════

class MetricAccumulator:
    """
    Accumulate metrics across batches, compute summary at end of epoch.

    FIX v4 — update_tf():
      Không lưu raw logits/targets để cat sau (gây lỗi khi T khác nhau giữa batch).
      Thay bằng tính tf_token_acc ngay per batch, accumulate (correct, total).
    """

    def __init__(self):
        # Encoder
        self._struct_logits: list[torch.Tensor] = []
        self._struct_tgts:   list[torch.Tensor] = []
        self._token1_logits: list[torch.Tensor] = []
        self._token1_tgts:   list[torch.Tensor] = []
        self._token2_logits: list[torch.Tensor] = []
        self._token2_tgts:   list[torch.Tensor] = []
        self._h_cls:         list[torch.Tensor] = []

        # FIX: TF accuracy — accumulate (correct, total) thay vì raw tensors
        self._tf_correct: int = 0
        self._tf_total:   int = 0

        # Decoder — greedy
        self._raw_hyps: list[list[int]] = []
        self._hyps:     list[list[int]] = []
        self._refs:     list[list[int]] = []

        # Loss
        self._losses: list[float] = []

    def update_loss(self, loss: float):
        self._losses.append(loss)

    def update_encoder(
        self,
        struct_logits: torch.Tensor,
        struct_tgt:    torch.Tensor,
        token1_logits: torch.Tensor,
        token1_tgt:    torch.Tensor,
        token2_logits: torch.Tensor,
        token2_tgt:    torch.Tensor,
        h_cls:         torch.Tensor,
    ):
        self._struct_logits.append(struct_logits.detach().cpu())
        self._struct_tgts.append(struct_tgt.detach().cpu())
        self._token1_logits.append(token1_logits.detach().cpu())
        self._token1_tgts.append(token1_tgt.detach().cpu())
        self._token2_logits.append(token2_logits.detach().cpu())
        self._token2_tgts.append(token2_tgt.detach().cpu())
        self._h_cls.append(h_cls.detach().cpu())

    def update_tf(
        self,
        logits:  torch.Tensor,  # [B, T, vocab]
        targets: torch.Tensor,  # [B, T]
    ):
        """
        FIX: tính tf_token_acc ngay per batch, không lưu tensor.
        Tránh RuntimeError khi cat tensors có T khác nhau giữa các batch.
        """
        with torch.no_grad():
            preds   = logits.detach().argmax(dim=-1)   # [B, T]
            tgts    = targets.detach()
            mask    = tgts != PAD_ID
            correct = ((preds == tgts) & mask).sum().item()
            total   = mask.sum().item()
        self._tf_correct += int(correct)
        self._tf_total   += int(total)

    def update_greedy(
        self,
        sequences: list[list[int]],
        tgt_ids:   torch.Tensor,     # [B, T]
    ):
        refs = [strip_special(row.tolist()) for row in tgt_ids.cpu()]
        self._raw_hyps.extend(sequences)
        self._hyps.extend([strip_special(s) for s in sequences])
        self._refs.extend(refs)

    def compute(self) -> dict:
        metrics = {}

        # ── Encoder ───────────────────────────────────────────────────────
        if self._struct_logits:
            all_sl  = torch.cat(self._struct_logits, dim=0)
            all_st  = torch.cat(self._struct_tgts,   dim=0)
            all_t1l = torch.cat(self._token1_logits, dim=0)
            all_t1t = torch.cat(self._token1_tgts,   dim=0)
            all_t2l = torch.cat(self._token2_logits, dim=0)
            all_t2t = torch.cat(self._token2_tgts,   dim=0)
            all_h   = torch.cat(self._h_cls,          dim=0)

            metrics["struct_F1"]    = struct_f1_score(all_sl, all_st)
            metrics["token1_acc"]   = token_accuracy(all_t1l, all_t1t)
            metrics["token2_acc"]   = token_accuracy(all_t2l, all_t2t)
            metrics["retrieval_r1"] = retrieval_r1(all_h, all_st)

            flag_detail = per_flag_f1(all_sl, all_st)
            for name in FLAG_NAMES:
                metrics[f"f1_{name}"] = flag_detail[name]["f1"]

        # ── TF accuracy — từ running (correct, total) ─────────────────────
        if self._tf_total > 0:
            metrics["tf_token_acc"] = self._tf_correct / self._tf_total

        # ── Greedy metrics ────────────────────────────────────────────────
        if self._raw_hyps:
            metrics["eos_rate"]    = eos_rate(self._raw_hyps)
            metrics["repeat_rate"] = repeat_rate(self._hyps)
            metrics["exact_match"] = exact_match(self._hyps, self._refs)
            metrics["bleu4"]       = bleu4(self._hyps, self._refs)

        # ── Loss ──────────────────────────────────────────────────────────
        if self._losses:
            metrics["avg_loss"] = sum(self._losses) / len(self._losses)

        return metrics


# ══════════════════════════════════════════════════════════════════════════════
# Phase check helpers
# ══════════════════════════════════════════════════════════════════════════════

def check_phase_targets(metrics: dict, phase: int) -> tuple[bool, dict]:
    targets = PHASE_TARGETS.get(phase, {})
    report  = {}
    all_ok  = True

    for metric, (threshold, mode) in targets.items():
        val = metrics.get(metric, None)
        if val is None:
            ok = False
        elif mode == "ge":
            ok = val >= threshold
        else:
            ok = val <= threshold
        report[metric] = (val, threshold, ok)
        if not ok:
            all_ok = False

    return all_ok, report


def check_scheduled_sampling_conditions(metrics: dict, cfg: dict) -> bool:
    ss_cfg = cfg.get("scheduled_sampling", {})
    if not ss_cfg.get("enabled", False):
        return False
    cond = ss_cfg.get("condition", ss_cfg.get("conditions", {}))

    eos_ok  = metrics.get("eos_rate",    0) >= cond.get("eos_rate_min",    0.80)
    rep_ok  = metrics.get("repeat_rate", 1) <= cond.get("repeat_rate_max", 0.15)
    bleu_ok = metrics.get("bleu4",       0) >= cond.get("bleu_min",        65.0)

    return eos_ok and rep_ok and bleu_ok


# ══════════════════════════════════════════════════════════════════════════════
# Smoke test
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  src/metrics.py — Smoke Test")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    B, T, V, D = 8, 30, 282, 256

    # ── Test 1: per_flag_f1 ───────────────────────────────────────────────
    print("\n[Test 1] per_flag_f1")
    logits_s = torch.randn(B, 7)
    tgts_s   = torch.randint(0, 2, (B, 7)).float()
    result   = per_flag_f1(logits_s, tgts_s)
    for name in FLAG_NAMES:
        v = result[name]
        print(f"  {name:<8}: P={v['precision']:.3f}  R={v['recall']:.3f}  "
              f"F1={v['f1']:.3f}  tp={v['tp']} fp={v['fp']} fn={v['fn']}")
    print(f"  macro_f1 : {result['macro_f1']:.4f}")
    assert "macro_f1" in result
    assert all(k in result for k in FLAG_NAMES)
    print("  ✓ Test 1 PASSED")

    # ── Test 2: struct_f1_score ───────────────────────────────────────────
    print("\n[Test 2] struct_f1_score")
    perfect_targets = torch.ones(B, 7)
    perfect_logits  = torch.full((B, 7), 5.0)
    f1_perfect = struct_f1_score(perfect_logits, perfect_targets)
    print(f"  Perfect prediction F1 : {f1_perfect:.4f}  (phải = 1.0)")
    assert abs(f1_perfect - 1.0) < 1e-4
    wrong_logits = torch.full((B, 7), -5.0)
    f1_wrong = struct_f1_score(wrong_logits, perfect_targets)
    print(f"  All wrong F1          : {f1_wrong:.4f}  (phải = 0.0)")
    assert abs(f1_wrong - 0.0) < 1e-4
    f1_rand = struct_f1_score(torch.randn(B, 7), torch.randint(0, 2, (B, 7)).float())
    print(f"  Random prediction F1  : {f1_rand:.4f}")
    print("  ✓ Test 2 PASSED")

    # ── Test 3: token_accuracy ────────────────────────────────────────────
    print("\n[Test 3] token_accuracy")
    logits_t = torch.zeros(B, V)
    logits_t[:, 5] = 10.0
    tgts_t = torch.full((B,), 5)
    assert abs(token_accuracy(logits_t, tgts_t) - 1.0) < 1e-4
    assert abs(token_accuracy(logits_t, torch.full((B,), 6)) - 0.0) < 1e-4
    print(f"  Perfect accuracy: 1.0000  ✓")
    print(f"  Wrong accuracy  : 0.0000  ✓")
    print("  ✓ Test 3 PASSED")

    # ── Test 4: retrieval_r1 ──────────────────────────────────────────────
    print("\n[Test 4] retrieval_r1")
    h_perfect = torch.cat([
        torch.ones(4, D) / D**0.5,
        -torch.ones(4, D) / D**0.5,
    ], dim=0)
    flags = torch.cat([
        torch.tensor([[1,0,0,0,0,0,0]] * 4).float(),
        torch.tensor([[0,1,0,0,0,0,0]] * 4).float(),
    ], dim=0)
    r1_perfect = retrieval_r1(h_perfect, flags)
    r1_rand    = retrieval_r1(torch.randn(8, D), flags)
    print(f"  Perfect embed R@1 : {r1_perfect:.4f}  (phải = 1.0)")
    print(f"  Random  embed R@1 : {r1_rand:.4f}")
    assert abs(r1_perfect - 1.0) < 1e-4
    print("  ✓ Test 4 PASSED")

    # ── Test 5: tf_token_accuracy ─────────────────────────────────────────
    print("\n[Test 5] tf_token_accuracy")
    logits_tf = torch.zeros(B, T, V)
    logits_tf[:, :, 5] = 10.0
    tgts_tf = torch.full((B, T), 5)
    tgts_tf[:, 20:] = PAD_ID
    assert abs(tf_token_accuracy(logits_tf, tgts_tf) - 1.0) < 1e-4
    print(f"  Perfect TF acc (ignore PAD): 1.0000  ✓")
    print("  ✓ Test 5 PASSED")

    # ── Test 6: sequence metrics ──────────────────────────────────────────
    print("\n[Test 6] Sequence metrics")
    raw_with_eos  = [[10, 11, 12, EOS_ID]] * B
    raw_no_eos    = [[10, 11, 12, 13]]     * B
    raw_repeat    = [[10, 10, 10, 10, 10]] * B

    er1 = eos_rate(raw_with_eos)
    er2 = eos_rate(raw_no_eos)
    print(f"  eos_rate (raw with EOS)   : {er1:.3f}  (phải = 1.0)")
    print(f"  eos_rate (raw without EOS): {er2:.3f}  (phải = 0.0)")
    assert abs(er1 - 1.0) < 1e-4
    assert abs(er2 - 0.0) < 1e-4

    rr = repeat_rate(raw_repeat)
    print(f"  repeat_rate (all repeat)  : {rr:.3f}  (phải = 1.0)")
    assert abs(rr - 1.0) < 1e-4

    stripped = [strip_special(s) for s in raw_with_eos]
    refs     = stripped
    em = exact_match(stripped, refs)
    print(f"  exact_match (perfect)     : {em:.3f}  (phải = 1.0)")
    assert abs(em - 1.0) < 1e-4

    b4 = bleu4(stripped, refs)
    print(f"  bleu4 (perfect, short)    : {b4:.2f}  (> 0)")
    assert b4 > 0.0
    print("  ✓ Test 6 PASSED")

    # ── Test 7: MetricAccumulator Phase 1 ────────────────────────────────
    print("\n[Test 7] MetricAccumulator — Phase 1")
    acc = MetricAccumulator()
    for _ in range(3):
        acc.update_loss(0.5)
        acc.update_encoder(
            torch.randn(B, 7), torch.randint(0, 2, (B, 7)).float(),
            torch.randn(B, V), torch.randint(1, V, (B,)),
            torch.randn(B, V), torch.randint(1, V, (B,)),
            torch.randn(B, D),
        )
    m = acc.compute()
    print(f"  struct_F1    : {m['struct_F1']:.4f}")
    print(f"  token1_acc   : {m['token1_acc']:.4f}")
    print(f"  token2_acc   : {m['token2_acc']:.4f}")
    print(f"  retrieval_r1 : {m['retrieval_r1']:.4f}")
    print(f"  avg_loss     : {m['avg_loss']:.4f}")
    print(f"  per-flag F1  : " +
          ", ".join(f"{n}={m[f'f1_{n}']:.3f}" for n in FLAG_NAMES))
    assert all(k in m for k in ["struct_F1", "token1_acc", "token2_acc"])
    assert all(f"f1_{n}" in m for n in FLAG_NAMES)
    print("  ✓ Test 7 PASSED")

    # ── Test 8: MetricAccumulator Phase 2 — eos_rate đúng ────────────────
    print("\n[Test 8] MetricAccumulator — Phase 2 (eos_rate fix)")
    acc2 = MetricAccumulator()
    raw_seqs_eos   = [[10, 11, 12, EOS_ID]] * B
    raw_seqs_noeos = [[10, 11, 12, 13]]     * B
    tgt_ids = torch.zeros(B, T, dtype=torch.long)
    tgt_ids[:, 0] = BOS_ID
    tgt_ids[:, 1] = 10; tgt_ids[:, 2] = 11
    tgt_ids[:, 3] = 12; tgt_ids[:, 4] = EOS_ID
    acc2.update_tf(torch.randn(B, T, V), torch.randint(0, V, (B, T)))
    acc2.update_greedy(raw_seqs_eos,   tgt_ids)
    acc2.update_greedy(raw_seqs_noeos, tgt_ids)
    m2 = acc2.compute()
    print(f"  eos_rate     : {m2['eos_rate']:.4f}  (phải = 0.5)")
    print(f"  repeat_rate  : {m2['repeat_rate']:.4f}")
    print(f"  exact_match  : {m2['exact_match']:.4f}")
    print(f"  bleu4        : {m2['bleu4']:.2f}")
    print(f"  tf_token_acc : {m2['tf_token_acc']:.4f}")
    assert abs(m2["eos_rate"] - 0.5) < 1e-4
    assert "repeat_rate" in m2
    assert "exact_match" in m2
    print("  ✓ Test 8 PASSED")

    # ── Test 9: FIX — update_tf với T khác nhau giữa các batch ──────────
    print("\n[Test 9] FIX — update_tf với T khác nhau (không crash)")
    acc3 = MetricAccumulator()
    # Batch 1: T=30
    acc3.update_tf(torch.randn(B, 30, V), torch.randint(0, V, (B, 30)))
    # Batch 2: T=45 — khác T, sẽ crash nếu dùng cat
    acc3.update_tf(torch.randn(B, 45, V), torch.randint(0, V, (B, 45)))
    # Batch 3: T=20
    acc3.update_tf(torch.randn(B, 20, V), torch.randint(0, V, (B, 20)))
    m3 = acc3.compute()
    print(f"  tf_token_acc với T=[30,45,20]: {m3['tf_token_acc']:.4f}  (không crash)")
    assert "tf_token_acc" in m3
    assert 0.0 <= m3["tf_token_acc"] <= 1.0
    print("  ✓ Test 9 PASSED — FIX hoạt động, T khác nhau không crash")

    # ── Test 10: check_phase_targets ─────────────────────────────────────
    print("\n[Test 10] check_phase_targets")
    ok, report = check_phase_targets(
        {"struct_F1": 0.93, "token1_acc": 0.80,
         "token2_acc": 0.70, "val_loss": 0.25},   # thêm val_loss
        phase=1
    )
    fail, _ = check_phase_targets(
        {"struct_F1": 0.88, "token1_acc": 0.80,
         "token2_acc": 0.70, "val_loss": 0.25},   # struct_F1 < 0.92 → fail
        phase=1
    )
    for k, (v, thr, passed) in report.items():
        print(f"  {k:<15}: {str(v):<6} {'≥' if passed else '≤'} {thr}  "
              f"{'✓' if passed else '✗'}")
    assert ok   == True
    assert fail == False
    print("  ✓ Test 10 PASSED")

    print(f"\n{'='*60}")
    print("  ✅  src/metrics.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")