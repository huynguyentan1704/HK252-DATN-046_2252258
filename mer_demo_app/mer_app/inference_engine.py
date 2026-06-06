# mer_demo_app/mer_app/inference_engine.py
"""
Load model 1 lần, expose 3 predict methods.

Chú ý batch_info:
  Demo không có GT → dùng dummy values
  model.eval() → aux dropout TẮT → aux_cond được cộng vào
  Dummy = "neutral learned vector", chấp nhận được cho demo

Public API:
  InferenceEngine(config: dict)
    .predict_greedy(tensor)       -> list[int]
    .predict_beam(tensor)         -> list[int]
    .predict_beam_grammar(tensor) -> list[int]
"""

import json
import torch
from pathlib import Path

from mer_encoder.encoder import MEREncoder
from mer_decoder.decoder import MERDecoder
from mer_decoder.inference.beam_search import BeamSearch
from src.dataset import BOS_ID, EOS_ID


class InferenceEngine:

    def __init__(self, config: dict):
        # ── Device ────────────────────────────────────────────────────────
        device_str = config.get("device", "cpu")
        if device_str == "mps" and not torch.backends.mps.is_available():
            print("  [warn] MPS không available → fallback CPU")
            device_str = "cpu"
        if device_str == "cuda" and not torch.cuda.is_available():
            print("  [warn] CUDA không available → fallback CPU")
            device_str = "cpu"
        self.device = torch.device(device_str)
        print(f"  InferenceEngine device: {self.device}")

        # ── Vocab ─────────────────────────────────────────────────────────
        vocab_path = Path(config["vocab_path"])
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab: dict[str, int] = json.load(f)
        self.vocab_size = len(self.vocab)
        print(f"  Vocab size: {self.vocab_size}")

        # ── Decode config ─────────────────────────────────────────────────
        self.beam_size = config["decode"]["beam_size"]
        self.max_len   = config["decode"]["max_len"]

        # ── Build models ──────────────────────────────────────────────────
        self.encoder = MEREncoder().to(self.device)
        self.decoder = MERDecoder(vocab_size=self.vocab_size).to(self.device)

        # ── Load checkpoint ───────────────────────────────────────────────
        ckpt_path = Path(config["checkpoint"])
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint không tìm thấy: {ckpt_path}\n"
                f"Sửa 'checkpoint' trong configs/demo.yaml"
            )
        ckpt = torch.load(ckpt_path, map_location=self.device)

        # Hỗ trợ cả 2 format: raw state_dict hoặc wrapped dict
        enc_state = ckpt.get("encoder", ckpt.get("encoder_state_dict", None))
        dec_state = ckpt.get("decoder", ckpt.get("decoder_state_dict", None))
        if enc_state is None or dec_state is None:
            raise KeyError(
                "Checkpoint không có key 'encoder'/'decoder'. "
                f"Keys có trong file: {list(ckpt.keys())}"
            )

        self.encoder.load_state_dict(enc_state)
        self.decoder.load_state_dict(dec_state)

        self.encoder.eval()
        self.decoder.eval()
        print(f"  Checkpoint loaded: {ckpt_path.name}")

        # ── BeamSearch instances ──────────────────────────────────────────
        def _decoder_fn(tgt, A, h_cls, batch_info):
            out = self.decoder(tgt, A, h_cls, batch_info)
            return out.logits, out.coverage_sum, out.all_attn

        self._beam       = BeamSearch(_decoder_fn, self.vocab, self.beam_size)
        self._beam_grammar = BeamSearch(_decoder_fn, self.vocab, self.beam_size)
        # beam_grammar dùng GrammarConstraint đã có sẵn trong BeamSearch

    # ── Dummy batch_info ──────────────────────────────────────────────────────
    def _dummy_batch_info(self) -> dict:
        """
        Không có GT → dummy values.
        token1=0, token2=0, length_bucket=2 (mid), struct_flags=zeros
        model.eval() → aux dropout tắt → được cộng nhưng là neutral vector
        """
        return {
            "token1_ids":        torch.zeros(1, dtype=torch.long,    device=self.device),
            "token2_ids":        torch.zeros(1, dtype=torch.long,    device=self.device),
            "length_bucket_ids": torch.tensor([2], dtype=torch.long, device=self.device),
            "struct_flag_ids":   torch.zeros(1, 7, dtype=torch.float32, device=self.device),
        }

    # ── Shared encoder forward ────────────────────────────────────────────────
    @torch.no_grad()
    def _encode(self, tensor: torch.Tensor):
        """tensor: [1, 1, 96, 1280]"""
        tensor = tensor.to(self.device)
        return self.encoder(tensor)

    # ── Greedy decode ─────────────────────────────────────────────────────────
    @torch.no_grad()
    def predict_greedy(self, tensor: torch.Tensor) -> list[int]:
        """
        Input : Tensor [1, 1, 96, 1280]
        Output: list[int] — token ids (có EOS nếu model sinh ra)
        """
        enc_out    = self._encode(tensor)
        batch_info = self._dummy_batch_info()
        A     = enc_out.A      # [1, 480, 256]
        h_cls = enc_out.h_cls  # [1, 256]

        input_ids = torch.full((1, 1), BOS_ID, dtype=torch.long, device=self.device)
        result = []

        for _ in range(self.max_len):
            out      = self.decoder(input_ids, A, h_cls, batch_info)
            next_tok = out.logits[0, -1, :].argmax(dim=-1).item()
            result.append(next_tok)
            if next_tok == EOS_ID:
                break
            input_ids = torch.cat([
                input_ids,
                torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            ], dim=1)

        return result

    # ── Beam search (no grammar) ──────────────────────────────────────────────
    @torch.no_grad()
    def predict_beam(self, tensor: torch.Tensor) -> list[int]:
        """
        Input : Tensor [1, 1, 96, 1280]
        Output: list[int]
        """
        enc_out    = self._encode(tensor)
        batch_info = self._dummy_batch_info()

        # Tạm thời disable grammar constraint bằng cách
        # override GrammarConstraint.get_invalid_ids → trả về set rỗng
        original_fn = self._beam.grammar.get_invalid_ids
        self._beam.grammar.get_invalid_ids = lambda *a, **kw: set()

        result = self._beam.search(
            enc_out.A, enc_out.h_cls, batch_info,
            length_bucket_id=2
        )

        # Restore
        self._beam.grammar.get_invalid_ids = original_fn

        return result

    # ── Beam search + grammar constraint ─────────────────────────────────────
    @torch.no_grad()
    def predict_beam_grammar(self, tensor: torch.Tensor) -> list[int]:
        """
        Input : Tensor [1, 1, 96, 1280]
        Output: list[int]
        """
        enc_out    = self._encode(tensor)
        batch_info = self._dummy_batch_info()

        result = self._beam_grammar.search(
            enc_out.A, enc_out.h_cls, batch_info,
            length_bucket_id=2
        )

        return result