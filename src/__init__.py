# mer/src/__init__.py
from .dataset import (
    Im2LatexDataset,
    collate_fn,
    make_dataloader,
    IMG_H, IMG_W,
    PAD_ID, BOS_ID, EOS_ID,
    NUM_STRUCT_FLAGS,
    BUCKET_UPPER,
    STRUCT_FLAG_KEYS,
)
from .loss import (
    compute_loss,
    LossWeights,
    LossFlags,
    LossOutput,
    loss_ce,
    loss_struct,
    loss_token,
    loss_coverage,
    loss_contrast,
    STRUCT_POS_WEIGHT,
)
from .metrics import (
    # Constants
    FLAG_NAMES,
    PHASE_TARGETS,
    PAD_ID, BOS_ID, EOS_ID,         # re-export cho tiện
    # Phase 1 — encoder
    per_flag_f1,
    struct_f1_score,
    token_accuracy,
    retrieval_r1,
    # Phase 2+ — decoder
    tf_token_accuracy,
    eos_rate,
    repeat_rate,
    exact_match,
    bleu4,
    strip_special,
    greedy_decode,
    # Accumulator + helpers
    MetricAccumulator,
    check_phase_targets,
    check_scheduled_sampling_conditions,
)


from .augmentation import build_train_transform, build_val_transform
__all__ = [
    # ── dataset ──────────────────────────────────────────────────────────
    "Im2LatexDataset", "collate_fn", "make_dataloader",
    "IMG_H", "IMG_W", "PAD_ID", "BOS_ID", "EOS_ID",
    "NUM_STRUCT_FLAGS", "BUCKET_UPPER", "STRUCT_FLAG_KEYS",
    # ── loss ─────────────────────────────────────────────────────────────
    "compute_loss", "LossWeights", "LossFlags", "LossOutput",
    "loss_ce", "loss_struct", "loss_token", "loss_coverage", "loss_contrast",
    "STRUCT_POS_WEIGHT",
    # ── metrics — constants ───────────────────────────────────────────────
    "FLAG_NAMES", "PHASE_TARGETS",
    # ── metrics — phase 1 ────────────────────────────────────────────────
    "per_flag_f1", "struct_f1_score", "token_accuracy", "retrieval_r1",
    # ── metrics — phase 2+ ───────────────────────────────────────────────
    "tf_token_accuracy", "eos_rate", "repeat_rate",
    "exact_match", "bleu4", "strip_special", "greedy_decode",
    # ── metrics — helpers ────────────────────────────────────────────────
    "MetricAccumulator", "check_phase_targets",
    "check_scheduled_sampling_conditions",
]