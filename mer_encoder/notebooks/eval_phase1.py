# mer_encoder/notebooks/eval_phase1.py
"""
Phase 1 Evaluation — 3 kịch bản đánh giá encoder

Kịch bản 1 — Embedding Quality:
  - UMAP + t-SNE visualization
  - Silhouette score per flag
  - Confidence analysis per struct flag

Kịch bản 2 — Attention Quality:
  - CLS attention heatmap 10 samples
  - Attention entropy score (uniform check)
  - So sánh simple vs complex formula

Kịch bản 3 — Encoder Robustness:
  - Noise perturbation: h_cls stability under Gaussian noise
  - Blank image test: h_cls phải khác hẳn ảnh thật

Chạy:
    python -m mer_encoder.notebooks.eval_phase1 \
        --checkpoint mer_encoder/runs/phase1_best.pt \
        --config     mer_encoder/configs/phase1.yaml \
        --n_samples  500 \
        --n_heatmaps 10 \
        --out_dir    mer_encoder/artifacts

Output:
    artifacts/tsne_struct_overview.png
    artifacts/tsne_struct_per_flag.png
    artifacts/umap_struct_overview.png
    artifacts/umap_struct_per_flag.png
    artifacts/struct_confidence.png
    artifacts/attn_heatmap_samples.png
    artifacts/attn_entropy.png
    artifacts/attn_simple_vs_complex.png
    artifacts/robustness_noise.png
    artifacts/eval_phase1_summary.json
"""

import argparse
import json
import sys
import pathlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from src.dataset import make_dataloader
from mer_encoder import MEREncoder

# ── Constants ─────────────────────────────────────────────────────────────────
STRUCT_FLAGS = ["frac", "sqrt", "sum", "int", "prod", "sup", "sub"]
COLORS_7 = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
    "#ff7f00", "#a65628", "#f781bf",
]


# ══════════════════════════════════════════════════════════════════════════════
# Load model
# ══════════════════════════════════════════════════════════════════════════════

def load_model(checkpoint_path: str, cfg: dict,
               device: torch.device) -> MEREncoder:
    m = cfg["model"]
    encoder = MEREncoder(
        d_model    = m["d_model"],
        vocab_size = m["vocab_size"],
        n_layers   = m["n_layers"],
        n_heads    = m["n_heads"],
        ffn_dim    = m["ffn_dim"],
        patch_size = m["patch_size"],
        dropout    = 0.0,
        use_count  = m["use_count"],
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()

    print(f"  Loaded : {checkpoint_path}")
    print(f"  Epoch  : {ckpt.get('epoch', '?')}")
    if "metrics" in ckpt:
        m_ = ckpt["metrics"]
        print(f"  struct_f1  : {m_.get('val_struct_f1',  m_.get('struct_f1',  '?'))}")
        print(f"  token1_acc : {m_.get('val_token1_acc', m_.get('token1_acc', '?'))}")
        print(f"  token2_acc : {m_.get('val_token2_acc', m_.get('token2_acc', '?'))}")
        print(f"  val_loss   : {m_.get('val_loss', '?')}")
    return encoder


# ══════════════════════════════════════════════════════════════════════════════
# Collect embeddings + logits
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_data(encoder: MEREncoder, loader,
                 n_samples: int, device: torch.device):
    """
    Collect h_cls, struct logits, struct targets, raw images.
    """
    h_cls_list      = []
    struct_log_list = []
    struct_tgt_list = []
    images_list     = []
    seq_len_list    = []
    total = 0

    pbar = tqdm(loader, desc="  Collecting", leave=True)
    for batch in pbar:
        images = batch["images"].to(device, non_blocking=True)
        struct = batch["struct_flag_ids"].to(device, non_blocking=True)
        seq_len = batch.get("seq_lens", None)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device.type == "cuda")):
            out = encoder(images)

        h_cls_list.append(out.h_cls.float().cpu().numpy())
        struct_log_list.append(out.aux_out["struct"].float().cpu().numpy())
        struct_tgt_list.append(struct.float().cpu().numpy())
        images_list.append(images.float().cpu().numpy())
        if seq_len is not None:
            seq_len_list.append(seq_len.cpu().numpy())

        total += images.size(0)
        pbar.set_postfix({"n": total})
        if total >= n_samples:
            break

    h_cls_all      = np.concatenate(h_cls_list,      axis=0)[:n_samples]
    struct_log_all = np.concatenate(struct_log_list, axis=0)[:n_samples]
    struct_tgt_all = np.concatenate(struct_tgt_list, axis=0)[:n_samples]
    images_all     = np.concatenate(images_list,     axis=0)[:n_samples]
    seq_len_all    = (np.concatenate(seq_len_list, axis=0)[:n_samples]
                      if seq_len_list else None)

    print(f"  Collected {len(h_cls_all)} samples")
    return h_cls_all, struct_log_all, struct_tgt_all, images_all, seq_len_all


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 1 — Embedding Quality
# ══════════════════════════════════════════════════════════════════════════════

def run_tsne(embeddings: np.ndarray) -> np.ndarray:
    from sklearn.manifold import TSNE
    print("    Running t-SNE...")
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000,
                random_state=42, verbose=0)
    return tsne.fit_transform(embeddings)


def run_umap(embeddings: np.ndarray) -> np.ndarray:
    import umap
    print("    Running UMAP...")
    reducer = umap.UMAP(n_components=2, n_neighbors=15,
                        min_dist=0.1, random_state=42)
    return reducer.fit_transform(embeddings)


def compute_silhouette(h_cls: np.ndarray,
                       struct_all: np.ndarray) -> dict:
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import normalize
    h_norm = normalize(h_cls)
    scores = {}
    for i, flag in enumerate(STRUCT_FLAGS):
        labels = struct_all[:, i].astype(int)
        if labels.sum() < 2 or (1 - labels).sum() < 2:
            scores[flag] = None
            continue
        try:
            s = silhouette_score(h_norm, labels, metric="cosine",
                                 sample_size=min(2000, len(h_norm)),
                                 random_state=42)
            scores[flag] = round(float(s), 4)
        except Exception:
            scores[flag] = None
    return scores


def struct_confidence_analysis(
    logits: np.ndarray,   # (N, 7)
    targets: np.ndarray,  # (N, 7)
) -> dict:
    """
    Phân tích confidence per flag:
      conf_tp : mean sigmoid khi predict đúng positive (tự tin đúng)
      conf_tn : mean (1-sigmoid) khi predict đúng negative
      conf_fp : mean sigmoid khi false alarm (tự tin sai)
      conf_fn : mean sigmoid khi bỏ sót (sigmoid thấp dù có flag)
    """
    probs = 1 / (1 + np.exp(-logits))  # sigmoid
    results = {}

    for i, flag in enumerate(STRUCT_FLAGS):
        p = probs[:, i]
        t = targets[:, i]
        pred = (p >= 0.5).astype(float)

        tp = (pred == 1) & (t == 1)
        tn = (pred == 0) & (t == 0)
        fp = (pred == 1) & (t == 0)
        fn = (pred == 0) & (t == 1)

        denom = 2*tp.sum() + fp.sum() + fn.sum()
        f1 = float(2*tp.sum() / (denom + 1e-8))

        results[flag] = {
            "f1":      round(f1, 4),
            "conf_tp": round(float(p[tp].mean()) if tp.any() else 0, 4),
            "conf_tn": round(float(1 - p[tn].mean()) if tn.any() else 0, 4),
            "conf_fp": round(float(p[fp].mean()) if fp.any() else 0, 4),
            "conf_fn": round(float(p[fn].mean()) if fn.any() else 0, 4),
            "n_pos":   int(t.sum()),
            "n_neg":   int((1 - t).sum()),
            "precision": round(float(tp.sum() / (tp.sum() + fp.sum() + 1e-8)), 4),
            "recall":    round(float(tp.sum() / (tp.sum() + fn.sum() + 1e-8)), 4),
        }

    return results


def plot_overview(coords, struct_all, title, save_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    dominant = np.argmax(struct_all, axis=1)
    has_flag  = struct_all.sum(axis=1) > 0

    mask_none = ~has_flag
    if mask_none.any():
        ax.scatter(coords[mask_none, 0], coords[mask_none, 1],
                   c="lightgray", s=8, alpha=0.4, label="none", zorder=1)
    for i, (flag, color) in enumerate(zip(STRUCT_FLAGS, COLORS_7)):
        mask = has_flag & (dominant == i)
        if mask.any():
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       c=color, s=12, alpha=0.6, label=flag, zorder=2)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(markerscale=2, fontsize=9, loc="best",
              framealpha=0.7, ncol=2)
    ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {save_path}")


def plot_per_flag(coords, struct_all, title_prefix, save_path):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for i, (flag, color) in enumerate(zip(STRUCT_FLAGS, COLORS_7)):
        ax   = axes[i]
        has  = struct_all[:, i] == 1
        ax.scatter(coords[~has, 0], coords[~has, 1],
                   c="lightgray", s=6, alpha=0.3, zorder=1)
        ax.scatter(coords[has,  0], coords[has,  1],
                   c=color, s=10, alpha=0.7, zorder=2)
        pct = has.mean() * 100
        ax.set_title(f"{flag}  ({pct:.1f}%)", fontsize=11, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.02, 0.02, f"n={has.sum()}", transform=ax.transAxes,
                fontsize=8, color="gray")
    axes[7].set_visible(False)
    fig.suptitle(f"{title_prefix} — per struct flag", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {save_path}")


def plot_confidence(conf_results: dict, save_path: str):
    """
    Bar chart: per flag — f1, conf_tp, conf_tn, conf_fp, conf_fn
    """
    flags   = list(conf_results.keys())
    f1      = [conf_results[f]["f1"]      for f in flags]
    conf_tp = [conf_results[f]["conf_tp"] for f in flags]
    conf_fp = [conf_results[f]["conf_fp"] for f in flags]
    conf_fn = [conf_results[f]["conf_fn"] for f in flags]
    prec    = [conf_results[f]["precision"] for f in flags]
    rec     = [conf_results[f]["recall"]    for f in flags]

    x = np.arange(len(flags))
    w = 0.15

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # Plot 1: F1 / Precision / Recall
    ax = axes[0]
    ax.bar(x - w, f1,   width=w, label="F1",        color="#2196F3", alpha=0.85)
    ax.bar(x,     prec, width=w, label="Precision",  color="#4CAF50", alpha=0.85)
    ax.bar(x + w, rec,  width=w, label="Recall",     color="#FF9800", alpha=0.85)
    ax.axhline(0.92, color="red", linestyle="--", linewidth=1.5,
               label="target F1=0.92")
    ax.set_xticks(x); ax.set_xticklabels(flags, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("F1 / Precision / Recall per flag", fontsize=13,
                 fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    for xi, v in zip(x - w, f1):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)

    # Plot 2: Confidence analysis
    ax = axes[1]
    ax.bar(x - w,   conf_tp, width=w, label="conf_tp (đúng+tự tin)",
           color="#4CAF50", alpha=0.85)
    ax.bar(x,       conf_fp, width=w, label="conf_fp (false alarm tự tin)",
           color="#F44336", alpha=0.85)
    ax.bar(x + w,   conf_fn, width=w, label="conf_fn (bỏ sót sigmoid)",
           color="#FF9800", alpha=0.85)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1,
               label="threshold=0.5")
    ax.set_xticks(x); ax.set_xticklabels(flags, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("Confidence Analysis per flag", fontsize=13,
                 fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Struct Head — Per Flag Analysis", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 2 — Attention Quality
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_attention(encoder: MEREncoder, loader,
                      n_samples: int, device: torch.device):
    """Collect CLS attention weights từ last ViT layer."""
    encoder.vit.return_attn = True
    for block in encoder.vit.blocks:
        block.return_attn = True

    images_list = []
    attn_list   = []
    struct_list = []
    total = 0

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        struct = batch["struct_flag_ids"].cpu().numpy()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device.type == "cuda")):
            f_low, f_mid, f_high = encoder.cnn(images)
            fused    = encoder.fuse(f_low, f_mid, f_high)
            fused_pe = encoder.pe2d(fused)
            _, _, attn_maps = encoder.vit.forward_with_attn(fused_pe)

        last_attn = attn_maps[-1]
        if last_attn is None:
            print("  ⚠️  attn_maps None — cần return_attn=True")
            break

        cls_attn = last_attn[:, 0, 1:].float().cpu().numpy()  # (B, 480)

        images_list.append(images.float().cpu().numpy())
        attn_list.append(cls_attn)
        struct_list.append(struct)
        total += images.size(0)
        if total >= n_samples:
            break

    encoder.vit.return_attn = False
    for block in encoder.vit.blocks:
        block.return_attn = False

    images_all = np.concatenate(images_list, axis=0)[:n_samples]
    attn_all   = np.concatenate(attn_list,   axis=0)[:n_samples]
    struct_all = np.concatenate(struct_list, axis=0)[:n_samples]

    return images_all, attn_all, struct_all


def compute_attention_entropy(attn_all: np.ndarray) -> np.ndarray:
    """
    Entropy của attention distribution per sample.
    Entropy cao → attention uniform (bad)
    Entropy thấp → attention tập trung (good)
    Max entropy = log(480) ≈ 6.17
    """
    attn_norm = attn_all / (attn_all.sum(axis=1, keepdims=True) + 1e-8)
    entropy   = -(attn_norm * np.log(attn_norm + 1e-8)).sum(axis=1)
    return entropy


def plot_attention_heatmaps(images_all, attn_all, n_samples, save_path):
    fig, axes = plt.subplots(n_samples, 2,
                              figsize=(16, 2.5 * n_samples))
    if n_samples == 1:
        axes = axes[np.newaxis, :]

    for i in range(n_samples):
        img     = images_all[i, 0]
        attn    = attn_all[i].reshape(6, 80)
        attn_up = np.kron(attn, np.ones((16, 16)))

        axes[i, 0].imshow(img, cmap="gray", aspect="auto")
        axes[i, 0].set_title(f"Sample {i+1} — input", fontsize=9)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(img, cmap="gray", aspect="auto", alpha=0.5)
        axes[i, 1].imshow(attn_up, cmap="hot", aspect="auto",
                           alpha=0.6, vmin=0)
        entropy = compute_attention_entropy(attn_all[i:i+1])[0]
        axes[i, 1].set_title(
            f"Sample {i+1} — CLS attn  entropy={entropy:.2f}/6.17",
            fontsize=9)
        axes[i, 1].axis("off")

    fig.suptitle("CLS Token Attention — Phase 1 Encoder", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {save_path}")


def plot_attention_entropy(attn_all, struct_all, save_path):
    """
    Distribution của entropy — so sánh uniform vs focused.
    Cũng so sánh entropy theo struct complexity.
    """
    entropy    = compute_attention_entropy(attn_all)
    max_entropy = np.log(480)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Entropy distribution
    ax = axes[0]
    ax.hist(entropy, bins=30, color="#2196F3", alpha=0.7, edgecolor="white")
    ax.axvline(entropy.mean(), color="red", linestyle="--",
               linewidth=2, label=f"mean={entropy.mean():.2f}")
    ax.axvline(max_entropy, color="gray", linestyle=":",
               linewidth=1.5, label=f"max={max_entropy:.2f} (uniform)")
    ax.set_xlabel("Attention Entropy", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Attention Entropy Distribution\n"
                 "(thấp = tập trung = tốt)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Plot 2: Entropy theo n_flags (complexity)
    ax = axes[1]
    n_flags = struct_all.sum(axis=1).astype(int)
    for nf in sorted(set(n_flags)):
        mask = n_flags == nf
        if mask.sum() < 3:
            continue
        ax.scatter(
            np.full(mask.sum(), nf) + np.random.uniform(-0.15, 0.15, mask.sum()),
            entropy[mask],
            alpha=0.5, s=15,
            label=f"n_flags={nf} (n={mask.sum()})"
        )
    # Mean per n_flags
    for nf in sorted(set(n_flags)):
        mask = n_flags == nf
        if mask.sum() < 3:
            continue
        ax.plot(nf, entropy[mask].mean(), "r*", markersize=12, zorder=5)

    ax.set_xlabel("Số struct flags trong công thức", fontsize=11)
    ax.set_ylabel("Attention Entropy", fontsize=11)
    ax.set_title("Entropy vs Formula Complexity\n"
                 "(công thức phức tạp hơn → encoder attend rộng hơn?)",
                 fontsize=12)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Attention Quality Analysis", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {save_path}")


def plot_simple_vs_complex(images_all, attn_all, struct_all, save_path):
    """
    So sánh attention pattern:
    - Simple: 0-1 struct flags
    - Complex: 3+ struct flags
    """
    n_flags = struct_all.sum(axis=1).astype(int)
    simple_idx  = np.where(n_flags <= 1)[0]
    complex_idx = np.where(n_flags >= 3)[0]

    n_show = min(3, len(simple_idx), len(complex_idx))
    if n_show == 0:
        print("    ⚠️  Không đủ samples simple/complex để so sánh")
        return

    fig, axes = plt.subplots(n_show * 2, 2,
                              figsize=(16, 3 * n_show * 2))

    for row, (label, idxs) in enumerate([("Simple", simple_idx[:n_show]),
                                          ("Complex", complex_idx[:n_show])]):
        for col, idx in enumerate(idxs):
            r = row * n_show + col
            img     = images_all[idx, 0]
            attn    = attn_all[idx].reshape(6, 80)
            attn_up = np.kron(attn, np.ones((16, 16)))
            entropy = compute_attention_entropy(attn_all[idx:idx+1])[0]
            nf      = int(n_flags[idx])

            axes[r, 0].imshow(img, cmap="gray", aspect="auto")
            axes[r, 0].set_title(
                f"{label} (n_flags={nf}) — input", fontsize=9)
            axes[r, 0].axis("off")

            axes[r, 1].imshow(img, cmap="gray", aspect="auto", alpha=0.5)
            axes[r, 1].imshow(attn_up, cmap="hot", aspect="auto",
                               alpha=0.6, vmin=0)
            axes[r, 1].set_title(
                f"{label} — attn  entropy={entropy:.2f}", fontsize=9)
            axes[r, 1].axis("off")

    fig.suptitle("Attention: Simple vs Complex Formula", fontsize=13,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# KỊCH BẢN 3 — Encoder Robustness
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def robustness_noise_test(encoder: MEREncoder, loader,
                           n_samples: int, device: torch.device,
                           noise_levels: list = [0.1, 0.3, 0.5, 1.0]):
    """
    Test stability của h_cls khi thêm Gaussian noise vào ảnh.
    Đo cosine similarity giữa h_cls(real) và h_cls(noisy).
    Encoder tốt → similarity vẫn cao ở noise nhỏ, giảm dần ở noise lớn.
    """
    results = {lvl: [] for lvl in noise_levels}
    blank_sims = []
    total = 0

    for batch in tqdm(loader, desc="  Robustness test", leave=True):
        images = batch["images"].to(device, non_blocking=True)
        B = images.size(0)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device.type == "cuda")):
            out_real = encoder(images)
        h_real = F.normalize(out_real.h_cls.float(), dim=-1)  # (B, d)

        # Noise levels
        for lvl in noise_levels:
            noise   = torch.randn_like(images) * lvl
            noisy   = (images + noise).clamp(0, 1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
                out_noisy = encoder(noisy)
            h_noisy = F.normalize(out_noisy.h_cls.float(), dim=-1)
            cos_sim = (h_real * h_noisy).sum(dim=-1).cpu().numpy()
            results[lvl].extend(cos_sim.tolist())

        # Blank image test
        blank = torch.zeros_like(images)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=(device.type == "cuda")):
            out_blank = encoder(blank)
        h_blank = F.normalize(out_blank.h_cls.float(), dim=-1)
        cos_sim_blank = (h_real * h_blank).sum(dim=-1).cpu().numpy()
        blank_sims.extend(cos_sim_blank.tolist())

        total += B
        if total >= n_samples:
            break

    return results, blank_sims


def plot_robustness(noise_results: dict, blank_sims: list,
                    save_path: str):
    """
    Plot cosine similarity vs noise level.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Box plot per noise level
    ax = axes[0]
    labels = [f"noise={lvl}" for lvl in noise_results.keys()]
    data   = [noise_results[lvl] for lvl in noise_results.keys()]
    bp = ax.boxplot(data, labels=labels, patch_artist=True,
                    medianprops={"color": "red", "linewidth": 2})
    colors = ["#E3F2FD", "#BBDEFB", "#90CAF9", "#42A5F5"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    ax.axhline(np.mean(blank_sims), color="orange", linestyle="--",
               linewidth=2,
               label=f"blank image sim={np.mean(blank_sims):.3f}")
    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel("Cosine Similarity với h_cls(real)", fontsize=10)
    ax.set_title("h_cls Stability under Gaussian Noise\n"
                 "(cao = ổn định = tốt)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Plot 2: Mean sim vs noise level
    ax = axes[1]
    lvls  = list(noise_results.keys())
    means = [np.mean(noise_results[lvl]) for lvl in lvls]
    stds  = [np.std(noise_results[lvl])  for lvl in lvls]

    ax.errorbar(lvls, means, yerr=stds, fmt="o-", color="#2196F3",
                linewidth=2, markersize=8, capsize=5,
                label="mean ± std")
    ax.axhline(np.mean(blank_sims), color="orange", linestyle="--",
               linewidth=2,
               label=f"blank baseline={np.mean(blank_sims):.3f}")
    ax.axhline(0.9, color="green", linestyle=":", linewidth=1.5,
               label="good threshold=0.9")
    ax.set_xlabel("Noise Level (std)", fontsize=11)
    ax.set_ylabel("Mean Cosine Similarity", fontsize=11)
    ax.set_title("Degradation Curve\n"
                 "(nên >0.9 ở noise=0.1, >>blank ở mọi level)",
                 fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Annotate means
    for x, y in zip(lvls, means):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9)

    fig.suptitle("Encoder Robustness Test", fontsize=14,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config",     required=True)
    parser.add_argument("--n_samples",  type=int, default=500)
    parser.add_argument("--n_heatmaps", type=int, default=10)
    parser.add_argument("--out_dir",    default="mer_encoder/artifacts")
    parser.add_argument("--device",     default="cuda")
    args = parser.parse_args()

    device  = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Phase 1 Evaluation — 3 Kịch Bản")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Device     : {device}")
    print(f"  n_samples  : {args.n_samples}")
    print(f"  out_dir    : {out_dir}")
    print(f"{'='*60}\n")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print("[Setup] Loading model...")
    encoder = load_model(args.checkpoint, cfg, device)

    print("\n[Setup] Loading val data...")
    val_loader = make_dataloader(
        cfg["data"]["val_jsonl"],
        img_dir     = cfg["data"]["img_dir"],
        batch_size  = 32,
        shuffle     = False,
        num_workers = 4,
        pin_memory  = True,
    )

    # ── Collect data ──────────────────────────────────────────────────────
    print("\n[Setup] Collecting embeddings + logits...")
    h_cls_all, struct_log_all, struct_tgt_all, images_all, _ = collect_data(
        encoder, val_loader, args.n_samples, device
    )

    summary = {
        "checkpoint": args.checkpoint,
        "n_samples":  len(h_cls_all),
        "struct_distribution": {
            flag: int(struct_tgt_all[:, i].sum())
            for i, flag in enumerate(STRUCT_FLAGS)
        },
    }

    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print("  KỊCH BẢN 1 — Embedding Quality")
    print(f"{'─'*60}")

    # Silhouette
    print("\n  [1.1] Silhouette scores...")
    sil_scores = compute_silhouette(h_cls_all, struct_tgt_all)
    print("    Flag   | Score")
    for flag, score in sil_scores.items():
        bar = "█" * int(max(0, (score or 0) * 30))
        print(f"    {flag:<6} | {str(score):<8}  {bar}")
    summary["silhouette_scores"] = sil_scores

    # Confidence analysis
    print("\n  [1.2] Confidence analysis...")
    conf_results = struct_confidence_analysis(struct_log_all, struct_tgt_all)
    print(f"    {'Flag':<6} | {'F1':<6} | {'Prec':<6} | {'Rec':<6} | "
          f"{'conf_tp':<8} | {'conf_fp':<8} | {'conf_fn':<8} | n_pos")
    print(f"    {'-'*70}")
    for flag, r in conf_results.items():
        print(f"    {flag:<6} | {r['f1']:<6} | {r['precision']:<6} | "
              f"{r['recall']:<6} | {r['conf_tp']:<8} | "
              f"{r['conf_fp']:<8} | {r['conf_fn']:<8} | {r['n_pos']}")
    summary["confidence_analysis"] = conf_results

    plot_confidence(conf_results, str(out_dir / "struct_confidence.png"))

    # t-SNE + UMAP
    print("\n  [1.3] t-SNE...")
    tsne_coords = run_tsne(h_cls_all)
    plot_overview(tsne_coords, struct_tgt_all,
                  "t-SNE — h_cls embeddings (dominant struct)",
                  str(out_dir / "tsne_struct_overview.png"))
    plot_per_flag(tsne_coords, struct_tgt_all, "t-SNE",
                  str(out_dir / "tsne_struct_per_flag.png"))

    print("\n  [1.4] UMAP...")
    umap_coords = run_umap(h_cls_all)
    plot_overview(umap_coords, struct_tgt_all,
                  "UMAP — h_cls embeddings (dominant struct)",
                  str(out_dir / "umap_struct_overview.png"))
    plot_per_flag(umap_coords, struct_tgt_all, "UMAP",
                  str(out_dir / "umap_struct_per_flag.png"))

    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print("  KỊCH BẢN 2 — Attention Quality")
    print(f"{'─'*60}")

    print("\n  [2.1] Collecting attention maps...")
    images_attn, attn_all, struct_attn = collect_attention(
        encoder, val_loader, args.n_samples, device
    )

    entropy = compute_attention_entropy(attn_all)
    print(f"    Mean entropy : {entropy.mean():.3f} / {np.log(480):.2f} (max)")
    print(f"    Std entropy  : {entropy.std():.3f}")
    print(f"    Min entropy  : {entropy.min():.3f}")
    summary["attention_entropy"] = {
        "mean": round(float(entropy.mean()), 4),
        "std":  round(float(entropy.std()),  4),
        "min":  round(float(entropy.min()),  4),
        "max_possible": round(float(np.log(480)), 4),
    }

    print("\n  [2.2] Plotting heatmaps...")
    plot_attention_heatmaps(
        images_attn[:args.n_heatmaps],
        attn_all[:args.n_heatmaps],
        args.n_heatmaps,
        str(out_dir / "attn_heatmap_samples.png"),
    )

    print("\n  [2.3] Entropy analysis...")
    plot_attention_entropy(
        attn_all, struct_attn,
        str(out_dir / "attn_entropy.png"),
    )

    print("\n  [2.4] Simple vs Complex...")
    plot_simple_vs_complex(
        images_attn, attn_all, struct_attn,
        str(out_dir / "attn_simple_vs_complex.png"),
    )

    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'─'*60}")
    print("  KỊCH BẢN 3 — Encoder Robustness")
    print(f"{'─'*60}")

    print("\n  [3.1] Noise perturbation test...")
    noise_results, blank_sims = robustness_noise_test(
        encoder, val_loader,
        n_samples     = min(200, args.n_samples),
        device        = device,
        noise_levels  = [0.1, 0.3, 0.5, 1.0],
    )

    print(f"\n    Noise level | Mean sim | Blank baseline={np.mean(blank_sims):.3f}")
    print(f"    {'─'*40}")
    for lvl, sims in noise_results.items():
        mean = np.mean(sims)
        ok   = "✓" if mean > 0.9 else "✗" if mean < np.mean(blank_sims) + 0.1 else "~"
        print(f"    noise={lvl:<5} | {mean:.4f}   {ok}")
    print(f"    blank       | {np.mean(blank_sims):.4f}   (baseline)")

    summary["robustness"] = {
        "noise_mean_sim": {
            str(lvl): round(float(np.mean(sims)), 4)
            for lvl, sims in noise_results.items()
        },
        "blank_mean_sim": round(float(np.mean(blank_sims)), 4),
    }

    plot_robustness(noise_results, blank_sims,
                    str(out_dir / "robustness_noise.png"))

    # ── Save summary ──────────────────────────────────────────────────────
    summary_path = out_dir / "eval_phase1_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved summary: {summary_path}")

    # ── Final report ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Phase 1 Eval DONE — Output files:")
    for p in sorted(out_dir.glob("*.png")):
        print(f"    {p.name}")
    print(f"    {summary_path.name}")

    # Quick pass/fail
    print(f"\n  Quick Assessment:")
    avg_f1   = np.mean([v["f1"] for v in conf_results.values()])
    noise01  = np.mean(noise_results[0.1])
    ent_mean = entropy.mean()
    print(f"    Avg struct F1      : {avg_f1:.4f}  "
          f"{'✓' if avg_f1 > 0.88 else '✗'}")
    print(f"    Noise=0.1 stability: {noise01:.4f}  "
          f"{'✓' if noise01 > 0.90 else '✗'}")
    print(f"    Attn entropy mean  : {ent_mean:.3f}/{np.log(480):.2f}  "
          f"{'✓ focused' if ent_mean < 4.0 else '✗ too uniform'}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()