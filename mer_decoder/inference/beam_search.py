# mer_decoder/inference/beam_search.py
"""
Grammar-Constrained Beam Search — inference only, không train.

Beam search với grammar constraints để fix HVT limitation
(generate đúng symbols nhưng LaTeX không compile).

Grammar rules:
  { → depth +1
  } → depth -1, filter nếu depth < 0
  REQUIRES_ARG tokens → token tiếp theo BẮT BUỘC là {
  ^ _ → nếu tiếp không phải { thì chỉ 1 token đơn (không REQUIRES_ARG)
  Sau BOS (t=0) → không cho } và EOS
  Trước EOS → phải depth=0

Config:
  beam_size = 5
  max_len   = length_bucket_upper_bound + 20

Test: python -m mer_decoder.inference.beam_search
"""

import torch
import torch.nn.functional as F
from typing import Callable, Optional
from src.dataset import BOS_ID, EOS_ID, PAD_ID, BUCKET_UPPER


# ─── Grammar Vocab Sets ───────────────────────────────────────────────────────
# Token strings → IDs được map khi init BeamSearch (cần vocab)
REQUIRES_ARG_TOKENS = {
    "\\frac", "\\sqrt", "\\hat", "\\bar", "\\vec",
    "\\dot", "\\ddot", "\\tilde", "\\text",
    "\\mathbf", "\\mathrm",
}
SCRIPT_TOKENS = {"^", "_"}
OPEN_BRACE    = "{"
CLOSE_BRACE   = "}"


class GrammarConstraint:
    """
    Stateless grammar rule checker.
    Nhận vocab dict để map token string → id.
    """

    def __init__(self, vocab: dict[str, int]):
        """
        vocab : {token_str: token_id}
        """
        self.open_id    = vocab.get(OPEN_BRACE,  -1)
        self.close_id   = vocab.get(CLOSE_BRACE, -1)
        self.eos_id     = EOS_ID
        self.bos_id     = BOS_ID

        self.requires_arg_ids = {
            vocab[t] for t in REQUIRES_ARG_TOKENS if t in vocab
        }
        self.script_ids = {
            vocab[t] for t in SCRIPT_TOKENS if t in vocab
        }

    def get_invalid_ids(self,
                        depth       : int,
                        prev_token  : int,
                        timestep    : int,
                        vocab_size  : int,
                        ) -> set[int]:
        """
        Trả về set token ids KHÔNG được phép ở bước này.

        depth      : bracket depth hiện tại
        prev_token : token vừa generate (timestep-1)
        timestep   : bước hiện tại (0 = sau BOS)
        """
        invalid = set()

        # Bước 0 (sau BOS): không cho } và EOS
        if timestep == 0:
            if self.close_id >= 0:
                invalid.add(self.close_id)
            invalid.add(self.eos_id)
            return invalid

        # } chỉ cho phép khi depth > 0
        if depth <= 0 and self.close_id >= 0:
            invalid.add(self.close_id)

        # REQUIRES_ARG: token tiếp theo BẮT BUỘC là {
        if prev_token in self.requires_arg_ids:
            # Chỉ cho phép open_brace
            if self.open_id >= 0:
                allowed = {self.open_id}
                invalid |= set(range(vocab_size)) - allowed
            return invalid

        # Script ^ _ : token tiếp theo không được là REQUIRES_ARG
        if prev_token in self.script_ids:
            invalid |= self.requires_arg_ids

        # EOS chỉ cho phép khi depth = 0
        if depth != 0:
            invalid.add(self.eos_id)

        return invalid


class BeamSearch:
    """
    Grammar-Constrained Beam Search.

    Args:
        decoder_fn  : Callable nhận (token_ids [B,T], A, h_cls, batch_info)
                      → logits [B,T,V], coverage_sum, all_attn
        vocab       : dict {token_str: token_id}
        beam_size   : int = 5
        max_len     : int = None  — tính từ length_bucket_id nếu None
    """

    def __init__(self,
                 decoder_fn  : Callable,
                 vocab       : dict[str, int],
                 beam_size   : int = 5):
        self.decoder_fn  = decoder_fn
        self.beam_size   = beam_size
        self.grammar     = GrammarConstraint(vocab)
        self.vocab_size  = len(vocab)  # +3 cho PAD/BOS/EOS

    def _get_max_len(self, length_bucket_id: int) -> int:
        return BUCKET_UPPER.get(length_bucket_id, 128) + 20

    @torch.no_grad()
    def search(self,
               A               : torch.Tensor,   # [1, N, 256]
               h_cls           : torch.Tensor,   # [1, 256]
               batch_info      : dict,
               length_bucket_id: int = 2,
               ) -> list[int]:
        """
        Beam search cho 1 sample (B=1).
        Returns: best sequence as list[int] (không có BOS, có EOS nếu found)
        """
        device  = A.device
        max_len = self._get_max_len(length_bucket_id)
        V       = self.vocab_size
        K       = self.beam_size

        # Beam state: list of (score, token_ids, bracket_depth, prev_token)
        # Khởi tạo với BOS
        beams = [(0.0, [BOS_ID], 0, BOS_ID)]   # (log_prob, ids, depth, prev)
        completed = []

        for step in range(max_len):
            if not beams:
                break

            # ── Expand tất cả beams ────────────────────────────────────────
            all_candidates = []

            for score, ids, depth, prev_tok in beams:
                # Nếu beam đã EOS → giữ nguyên
                if ids[-1] == EOS_ID:
                    completed.append((score, ids, depth, prev_tok))
                    continue

                # Forward decoder
                tgt = torch.tensor([ids], dtype=torch.long, device=device)
                logits, _, _ = self.decoder_fn(tgt, A, h_cls, batch_info)
                # Lấy logits tại bước cuối
                logit_t = logits[0, -1, :]   # [V]

                # Apply grammar constraints
                invalid = self.grammar.get_invalid_ids(
                    depth, prev_tok, step, V
                )
                if invalid:
                    mask = torch.zeros(V, device=device)
                    valid_ids = [i for i in range(V) if i not in invalid]
                    if not valid_ids:
                        valid_ids = [EOS_ID]
                    # Set invalid logits to -inf
                    invalid_tensor = torch.tensor(
                        list(invalid), dtype=torch.long, device=device
                    )
                    # Clamp invalid_tensor to valid range
                    invalid_tensor = invalid_tensor[invalid_tensor < V]
                    if len(invalid_tensor) > 0:
                        logit_t = logit_t.clone()
                        logit_t[invalid_tensor] = float("-inf")

                log_probs = F.log_softmax(logit_t, dim=-1)   # [V]

                # Top-K candidates
                topk_lp, topk_ids = log_probs.topk(
                    min(K, V), dim=-1
                )

                for lp, tok_id in zip(topk_lp.tolist(), topk_ids.tolist()):
                    if lp == float("-inf"):
                        continue
                    new_score = score + lp
                    new_ids   = ids + [tok_id]
                    # Update bracket depth
                    new_depth = depth
                    if tok_id == self.grammar.open_id:
                        new_depth += 1
                    elif tok_id == self.grammar.close_id and new_depth > 0:
                        new_depth -= 1

                    all_candidates.append(
                        (new_score, new_ids, new_depth, tok_id)
                    )

            # ── Prune → top K beams ────────────────────────────────────────
            all_candidates.sort(key=lambda x: x[0], reverse=True)
            beams = all_candidates[:K]

            # Move completed beams out
            still_running = []
            for b in beams:
                if b[1][-1] == EOS_ID:
                    completed.append(b)
                else:
                    still_running.append(b)
            beams = still_running

            if len(completed) >= K:
                break

        # ── Chọn best beam ─────────────────────────────────────────────────
        all_final = completed + beams
        if not all_final:
            return [EOS_ID]

        # Ưu tiên beam có bracket depth=0
        depth0 = [b for b in all_final if b[2] == 0]
        pool   = depth0 if depth0 else all_final
        best   = max(pool, key=lambda x: x[0])

        # Trả về sequence bỏ BOS
        result = best[1][1:]
        return result


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os, sys, pathlib
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Device: {device}")

    # Fake vocab cho test
    vocab = {
        "{": 3, "}": 4, "^": 5, "_": 6,
        "\\frac": 7, "\\sqrt": 8,
        "a": 10, "b": 11, "c": 12,
        "1": 13, "2": 14,
    }
    V = 20

    grammar = GrammarConstraint(vocab)

    # ── Test 1: Grammar rules ──────────────────────────────────────────────
    print("\n[Test 1] Grammar constraint rules")

    # t=0 (sau BOS): không cho } và EOS
    inv_t0 = grammar.get_invalid_ids(depth=0, prev_token=BOS_ID,
                                      timestep=0, vocab_size=V)
    assert vocab["}"] in inv_t0, "} phải invalid tại t=0"
    assert EOS_ID     in inv_t0, "EOS phải invalid tại t=0"
    print(f"  t=0: invalid ids = {inv_t0}  ✓")

    # depth=0: } phải invalid
    inv_d0 = grammar.get_invalid_ids(depth=0, prev_token=vocab["a"],
                                      timestep=5, vocab_size=V)
    assert vocab["}"] in inv_d0, "} phải invalid khi depth=0"
    print(f"  depth=0: }} invalid ✓")

    # depth=1: } valid
    inv_d1 = grammar.get_invalid_ids(depth=1, prev_token=vocab["a"],
                                      timestep=5, vocab_size=V)
    assert vocab["}"] not in inv_d1, "} phải valid khi depth=1"
    print(f"  depth=1: }} valid ✓")

    # REQUIRES_ARG (\\frac): tiếp theo BẮT BUỘC là {
    inv_req = grammar.get_invalid_ids(depth=0, prev_token=vocab["\\frac"],
                                       timestep=3, vocab_size=V)
    assert vocab["{"] not in inv_req, "{ phải valid sau \\frac"
    assert vocab["a"] in inv_req,     "a phải invalid sau \\frac"
    print(f"  REQUIRES_ARG: chỉ {{ allowed sau \\frac ✓")

    # depth != 0: EOS invalid
    inv_eos = grammar.get_invalid_ids(depth=2, prev_token=vocab["a"],
                                       timestep=5, vocab_size=V)
    assert EOS_ID in inv_eos, "EOS phải invalid khi depth != 0"
    print(f"  depth=2: EOS invalid ✓")

    print("  ✓ Test 1 PASSED — tất cả grammar rules đúng")

    # ── Test 2: Beam search với mock decoder ──────────────────────────────
    print("\n[Test 2] Beam search với mock decoder")

    call_count = [0]
    def mock_decoder(tgt, A, h_cls, batch_info):
        """Mock decoder luôn predict token 'a'=10 với xác suất cao."""
        call_count[0] += 1
        B, T = tgt.shape
        logits = torch.full((B, T, V), -10.0, device=tgt.device)
        # Ưu tiên 'a'=10, sau đó EOS=2
        logits[:, :, 10] = 5.0
        logits[:, :,  2] = 3.0   # EOS
        return logits, None, None

    bs = BeamSearch(decoder_fn=mock_decoder, vocab=vocab, beam_size=3)
    A     = torch.randn(1, 480, 256, device=device)
    h_cls = torch.randn(1, 256,      device=device)
    batch_info = {}

    result = bs.search(A, h_cls, batch_info, length_bucket_id=0)
    print(f"  Decoded sequence : {result}")
    print(f"  Decoder calls    : {call_count[0]}")
    assert len(result) > 0, "Kết quả không được rỗng!"
    print("  ✓ Test 2 PASSED — beam search hoàn thành")

    # ── Test 3: Bracket depth tracking ────────────────────────────────────
    print("\n[Test 3] Bracket depth tracking")
    # Mock decoder: generate { a } EOS
    seq_plan = [vocab["{"], vocab["a"], vocab["}"], EOS_ID]
    step_idx = [0]
    def mock_bracket_decoder(tgt, A, h_cls, batch_info):
        B, T = tgt.shape
        logits = torch.full((B, T, V), -100.0, device=tgt.device)
        t = min(T - 1, len(seq_plan) - 1)
        logits[:, -1, seq_plan[t]] = 10.0
        step_idx[0] += 1
        return logits, None, None

    bs2    = BeamSearch(decoder_fn=mock_bracket_decoder, vocab=vocab, beam_size=1)
    result2 = bs2.search(A, h_cls, batch_info, length_bucket_id=0)
    print(f"  Decoded: {result2}")
    # Kết quả phải có depth=0 cuối cùng
    depth = 0
    for t in result2:
        if t == vocab.get("{"): depth += 1
        elif t == vocab.get("}"): depth -= 1
    print(f"  Final bracket depth: {depth}  (expect 0)")
    assert depth == 0, f"Bracket depth phải = 0, got {depth}"
    print("  ✓ Test 3 PASSED — bracket balanced")

    # ── Test 4: max_len từ bucket ──────────────────────────────────────────
    print("\n[Test 4] max_len theo length_bucket_id")
    bs_tmp = BeamSearch(decoder_fn=mock_decoder, vocab=vocab, beam_size=2)
    for bid, expected in [(0, 52), (1, 84), (2, 116), (3, 148), (4, 10020)]:
        ml = bs_tmp._get_max_len(bid)
        print(f"  bucket {bid}: max_len = {ml}  (upper={BUCKET_UPPER[bid]}+20)")
        assert ml == BUCKET_UPPER[bid] + 20
    print("  ✓ Test 4 PASSED")

    print(f"\n{'='*60}")
    print("✅  beam_search.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")