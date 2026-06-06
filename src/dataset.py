# mer/src/dataset.py
"""
Im2LatexDataset — đọc JSONL, collate_fn, loss alignment.
Format JSONL thực tế (im2latex-100K):
  image             : "7944775fc9.png"
  formula           : raw LaTeX string
  tokens            : list[str]
  token_ids         : list[int]  — BOS=1 đầu, EOS=2 cuối, PAD=0
  seq_len           : int
  length_bucket_id  : int 0-4
  length_bucket_label: str (bỏ qua)
  token1            : str (bỏ qua)
  token1_id         : int
  token2            : str (bỏ qua)
  token2_id         : int
  struct_flags      : dict {has_frac, has_sqrt, has_sum, has_int, has_prod, has_sup, has_sub}
  struct_flag_ids   : list[int] × 7

Test: python -m src.dataset --jsonl <path> --img_dir <path>
"""

import json
import gc
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF
from tqdm import tqdm
import psutil

from src.augmentation import build_train_transform, build_val_transform


# ─── Constants ────────────────────────────────────────────────────────────────
IMG_H, IMG_W       = 96, 1280
PAD_ID             = 0
BOS_ID             = 1
EOS_ID             = 2
NUM_STRUCT_FLAGS   = 7
NUM_LENGTH_BUCKETS = 5
BUCKET_UPPER       = {0: 32, 1: 64, 2: 96, 3: 128, 4: 10000}

STRUCT_FLAG_KEYS = ["has_frac", "has_sqrt", "has_sum",
                    "has_int",  "has_prod", "has_sup", "has_sub"]

# Global shared cache — train và val share cùng 1 dict, không load duplicate
_GLOBAL_IMAGE_CACHE: dict = {}


# ─── Resize helper ────────────────────────────────────────────────────────────
def _fit_image(img: Image.Image,
               target_h: int = IMG_H,
               target_w: int = IMG_W) -> Image.Image:
    """
    Resize giữ aspect ratio:
      1. Scale để H = target_h
      2. Nếu W > target_w → scale lại theo W
      3. Pad trắng bên phải + bên dưới (left-top align)
    """
    orig_w, orig_h = img.size
    scale = target_h / orig_h
    new_w = round(orig_w * scale)
    new_h = target_h
    if new_w > target_w:
        scale = target_w / orig_w
        new_w = target_w
        new_h = round(orig_h * scale)
    img    = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("L", (target_w, target_h), color=255)
    canvas.paste(img, (0, 0))
    return canvas


# ─── Dataset ──────────────────────────────────────────────────────────────────
class Im2LatexDataset(Dataset):
    def __init__(self, jsonl_path: str, img_dir: str,
                 cache_images: bool = True,
                 is_train:     bool = True):
        """
        is_train: True  → apply augmentation (RandomAffine, GaussianBlur, RandomErasing)
                  False → chỉ ToTensor, không augment
        """
        self.img_dir      = Path(img_dir)
        self.cache_images = cache_images
        self.is_train     = is_train
        # Transform: train augment vs val clean
        self.transform    = (build_train_transform()
                             if is_train else build_val_transform())
        # Dùng global cache — share giữa train/val, không load duplicate
        self._img_cache   = _GLOBAL_IMAGE_CACHE

        assert self.img_dir.exists(), f"img_dir không tồn tại: {img_dir}"

        self.samples = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))
        print(f"  Loaded {len(self.samples):,} samples từ {jsonl_path}")
        print(f"  Mode  : {'TRAIN (augment ON)' if is_train else 'VAL (augment OFF)'}")

        if cache_images:
            self._preload_images()

    def _preload_images(self):
        """
        Cache lưu PIL Image đã _fit_image — chưa apply transform.
        Transform apply tại __getitem__ để augmentation có tác dụng mỗi lần đọc.
        """
        missing = [s["image"] for s in self.samples
                   if s["image"] not in self._img_cache]

        if not missing:
            print(f"  ✅ Tất cả ảnh đã có trong cache "
                  f"({len(self._img_cache):,} imgs)")
            return

        est_gb   = len(missing) * (IMG_H * IMG_W) / 1024**3
        avail_gb = psutil.virtual_memory().available / 1024**3
        print(f"  Pre-loading {len(missing):,} ảnh mới vào RAM...")
        print(f"  Ước tính cần : {est_gb:.2f} GB  (PIL uint8)")
        print(f"  RAM available: {avail_gb:.1f} GB")

        if est_gb > avail_gb * 0.8:
            print("  ⚠️  Không đủ RAM — tắt cache, đọc từ disk")
            self.cache_images = False
            return

        for fname in tqdm(missing, desc="  Caching images",
                          ncols=70, unit="img", unit_scale=True):
            # Cache PIL Image (uint8) — nhỏ hơn Tensor float32 4x
            self._img_cache[fname] = self._load_pil_from_disk(fname)

        gc.collect()
        used_gb = psutil.virtual_memory().used / 1024**3
        print(f"  ✅ Cache xong! "
              f"Total: {len(self._img_cache):,} imgs  "
              f"RAM used: {used_gb:.1f} GB")

    def _load_pil_from_disk(self, filename: str) -> Image.Image:
        """Đọc ảnh từ disk → PIL Image grayscale đã fit."""
        path = self.img_dir / filename
        assert path.exists(), f"Không tìm thấy ảnh: {path}"
        img = Image.open(path).convert("L")
        return _fit_image(img)

    def _load_image(self, filename: str) -> torch.Tensor:
        """
        Load PIL Image (từ cache hoặc disk) → apply transform → Tensor [1,H,W].
        Transform apply tại đây để augmentation có effect mỗi lần đọc.
        """
        if self.cache_images and filename in self._img_cache:
            pil_img = self._img_cache[filename]
        else:
            pil_img = self._load_pil_from_disk(filename)
        return self.transform(pil_img)   # [1, H, W] float32

    def _parse_struct_flags(self, sample: dict) -> torch.Tensor:
        if "struct_flag_ids" in sample:
            return torch.tensor(sample["struct_flag_ids"], dtype=torch.float32)
        flags = sample["struct_flags"]
        return torch.tensor(
            [float(flags[k]) for k in STRUCT_FLAG_KEYS],
            dtype=torch.float32,
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        return {
            "image"            : self._load_image(s["image"]),
            "formula"          : s["formula"],
            "tokens"           : s["tokens"],
            "token_ids"        : torch.tensor(s["token_ids"],  dtype=torch.long),
            "seq_len"          : int(s["seq_len"]),
            "length_bucket_id" : int(s["length_bucket_id"]),
            "token1_id"        : int(s["token1_id"]),
            "token2_id"        : int(s["token2_id"]),
            "struct_flag_ids"  : self._parse_struct_flags(s),
        }


# ─── Collate ──────────────────────────────────────────────────────────────────
def collate_fn(batch: list[dict]) -> dict:
    """
    Pad token_ids đến max_len của batch.
    Loss alignment:
        tgt       = token_ids[:, 1:]   — bỏ BOS, giữ EOS
        input_ids = token_ids[:, :-1]  — bỏ EOS, feed vào decoder
    """
    max_T = max(len(s["token_ids"]) for s in batch)
    images, padded_ids = [], []
    seq_lens, length_buckets, tok1s, tok2s, structs = [], [], [], [], []

    for s in batch:
        images.append(s["image"])
        ids     = s["token_ids"]
        pad_len = max_T - len(ids)
        padded  = torch.cat([ids, torch.zeros(pad_len, dtype=torch.long)])
        padded_ids.append(padded)
        seq_lens.append(s["seq_len"])
        length_buckets.append(s["length_bucket_id"])
        tok1s.append(s["token1_id"])
        tok2s.append(s["token2_id"])
        structs.append(s["struct_flag_ids"])

    token_ids = torch.stack(padded_ids)

    return {
        "images"           : torch.stack(images),
        "token_ids"        : token_ids,
        "tgt"              : token_ids[:, 1:],
        "input_ids"        : token_ids[:, :-1],
        "seq_lens"         : torch.tensor(seq_lens,       dtype=torch.long),
        "length_bucket_ids": torch.tensor(length_buckets, dtype=torch.long),
        "token1_ids"       : torch.tensor(tok1s,          dtype=torch.long),
        "token2_ids"       : torch.tensor(tok2s,          dtype=torch.long),
        "struct_flag_ids"  : torch.stack(structs),
        "formulas"         : [s["formula"] for s in batch],
        "tokens"           : [s["tokens"]  for s in batch],
    }


def make_dataloader(
    jsonl_path     : str,
    img_dir        : str,
    batch_size     : int  = 16,
    shuffle        : bool = True,
    num_workers    : int  = 24,
    pin_memory     : bool = True,
    prefetch_factor: int  = 8,
    cache_images   : bool = False,
    is_train       : bool = True,    # ← thêm: True = augment ON
) -> DataLoader:
    """
    is_train=True  → train dataloader với augmentation
    is_train=False → val/test dataloader, không augment
    """
    ds = Im2LatexDataset(
        jsonl_path,
        img_dir      = img_dir,
        cache_images = cache_images,
        is_train     = is_train,
    )
    return DataLoader(
        ds,
        batch_size         = batch_size,
        shuffle            = shuffle,
        num_workers        = num_workers,
        collate_fn         = collate_fn,
        pin_memory         = pin_memory,
        persistent_workers = (num_workers > 0),
        prefetch_factor    = prefetch_factor if num_workers > 0 else None,
    )


# ─── Smoke Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    import sys, os, argparse, time

    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl",    default="datasets/im2latex/im2latex_train.jsonl")
    parser.add_argument("--img_dir",  default="datasets/im2latex/image")
    parser.add_argument("--no_cache", action="store_true")
    args = parser.parse_args()

    assert os.path.exists(args.jsonl),   f"Không tìm thấy: {args.jsonl}"
    assert os.path.exists(args.img_dir), f"Không tìm thấy: {args.img_dir}"

    use_cache = not args.no_cache

    # ── Test 1: load + cache — train mode ─────────────────────────────────
    print(f"\n{'='*60}")
    print(f"[Test 1] Load + cache train (cache={'ON' if use_cache else 'OFF'})")
    ds_train = Im2LatexDataset(
        args.jsonl, img_dir=args.img_dir,
        cache_images=use_cache, is_train=True,
    )
    s = ds_train[0]
    assert s["image"].shape == (1, IMG_H, IMG_W), f"Shape sai: {s['image'].shape}"
    assert s["image"].dtype == torch.float32
    assert s["image"].min() >= 0.0
    assert s["image"].max() <= 1.0
    assert s["struct_flag_ids"].shape == (NUM_STRUCT_FLAGS,)
    assert s["token_ids"][0].item()   == BOS_ID
    print("  ✓ Test 1 PASSED")

    # ── Test 2: val mode — deterministic ──────────────────────────────────
    print(f"\n[Test 2] Val mode — deterministic (no augment)")
    ds_val = Im2LatexDataset(
        args.jsonl, img_dir=args.img_dir,
        cache_images=use_cache, is_train=False,
    )
    s1 = ds_val[0]
    s2 = ds_val[0]
    assert torch.equal(s1["image"], s2["image"]), \
        "Val mode phải deterministic!"
    print("  ✓ Test 2 PASSED")

    # ── Test 3: train mode — augmentation có variation ────────────────────
    print(f"\n[Test 3] Train mode — augmentation variation")
    imgs = [ds_train[0]["image"] for _ in range(10)]
    diffs = sum(1 for im in imgs[1:] if not torch.equal(im, imgs[0]))
    print(f"  Khác nhau qua 10 reads: {diffs}/9  (expect > 0)")
    assert diffs > 0, "Train augmentation phải tạo variation!"
    print("  ✓ Test 3 PASSED")

    # ── Test 4: global cache — val không load lại ảnh đã cache ───────────
    print(f"\n[Test 4] Global cache — shared giữa train và val")
    cache_before = len(_GLOBAL_IMAGE_CACHE)
    ds_val2 = Im2LatexDataset(
        args.jsonl, img_dir=args.img_dir,
        cache_images=use_cache, is_train=False,
    )
    cache_after = len(_GLOBAL_IMAGE_CACHE)
    print(f"  Cache trước : {cache_before:,} imgs")
    print(f"  Cache sau   : {cache_after:,} imgs  (không tăng)")
    if use_cache:
        assert cache_after == cache_before, "Global cache không hoạt động!"
    print("  ✓ Test 4 PASSED")

    # ── Test 5: DataLoader train vs val ───────────────────────────────────
    print(f"\n[Test 5] DataLoader train vs val speed")
    train_loader = make_dataloader(
        args.jsonl, img_dir=args.img_dir,
        batch_size=16, shuffle=True,
        num_workers=4, pin_memory=False,
        prefetch_factor=2, cache_images=use_cache,
        is_train=True,
    )
    val_loader = make_dataloader(
        args.jsonl, img_dir=args.img_dir,
        batch_size=16, shuffle=False,
        num_workers=4, pin_memory=False,
        prefetch_factor=2, cache_images=use_cache,
        is_train=False,
    )
    # Warmup
    b_train = next(iter(train_loader))
    b_val   = next(iter(val_loader))
    assert b_train["images"].shape == (16, 1, IMG_H, IMG_W)
    assert b_val["images"].shape   == (16, 1, IMG_H, IMG_W)
    # Train batch vs val batch phải khác nhau (augment)
    # (có thể giống do random, nhưng rất unlikely)
    print(f"  Train batch shape: {tuple(b_train['images'].shape)}  ✓")
    print(f"  Val   batch shape: {tuple(b_val['images'].shape)}  ✓")
    print("  ✓ Test 5 PASSED")

    print(f"\n{'='*60}")
    print("✅  src/dataset.py — ALL TESTS PASSED")
    print(f"{'='*60}\n")