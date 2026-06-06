# mer_demo_app/mer_app/postprocess.py
"""
Postprocess: token ids → LaTeX string + image similarity

Public API:
  build_id2token(vocab)            -> dict[int, str]
  ids_to_latex(ids, id2token)      -> str
  compute_image_similarity(img_a, img_b) -> float   (SSIM, 0~1)
"""

import numpy as np
from PIL import Image
from src.dataset import BOS_ID, EOS_ID, PAD_ID


def build_id2token(vocab: dict[str, int]) -> dict[int, str]:
    return {v: k for k, v in vocab.items()}


def ids_to_latex(
    ids: list[int],
    id2token: dict[int, str],
) -> str:
    SPECIAL = {BOS_ID, EOS_ID, PAD_ID}
    tokens = []
    for tid in ids:
        if tid == EOS_ID:
            break
        if tid in SPECIAL:
            continue
        tok = id2token.get(tid)
        if tok is not None:
            tokens.append(tok)
    return " ".join(tokens).strip()


def compute_image_similarity(
    img_a: Image.Image,
    img_b: Image.Image,
) -> float:
    """
    So sánh 2 PIL.Image bằng SSIM.

    Input : 2 PIL.Image (bất kỳ size/mode)
    Output: float 0.0 ~ 1.0  (1.0 = giống hoàn toàn)

    Pipeline:
      → grayscale
      → resize img_b về cùng size img_a
      → SSIM
    """
    from skimage.metrics import structural_similarity as ssim

    # Grayscale
    a = np.array(img_a.convert("L"), dtype=np.float32) / 255.0
    b = np.array(img_b.convert("L").resize(img_a.size, Image.LANCZOS),
                 dtype=np.float32) / 255.0

    # data_range=1.0 vì đã normalize
    score = ssim(a, b, data_range=1.0)
    return float(round(score, 4))


# ─── Smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.dataset import BOS_ID, EOS_ID, PAD_ID

    vocab = {
        "\\frac": 10, "{": 3, "}": 4, "x": 20, "y": 21,
    }
    id2token = build_id2token(vocab)

    # ids_to_latex tests
    ids = [BOS_ID, 10, 3, 20, 4, 3, 21, 4, EOS_ID]
    result = ids_to_latex(ids, id2token)
    assert result == "\\frac { x } { y }", f"Sai: {result}"
    print(f"[ids_to_latex] ✓  '{result}'")

    ids2 = [BOS_ID, EOS_ID]
    assert ids_to_latex(ids2, id2token) == ""
    print("[ids_to_latex empty] ✓")

    # similarity tests
    white = Image.new("L", (200, 100), color=255)
    black = Image.new("L", (200, 100), color=0)
    same  = Image.new("L", (200, 100), color=255)

    s1 = compute_image_similarity(white, same)
    s2 = compute_image_similarity(white, black)
    print(f"[similarity same ] {s1:.4f}  (expect ~1.0)")
    print(f"[similarity diff ] {s2:.4f}  (expect ~0.0)")
    assert s1 > 0.99, f"Same images similarity sai: {s1}"
    assert s2 < 0.10, f"Diff images similarity sai: {s2}"
    print("\n✅ postprocess.py — ALL PASSED")