# mer_demo_app/mer_app/decode_runner.py
"""
Chạy 3 decode methods, đo timing, tính similarity vs ảnh gốc.

Public API:
  run_all_methods(
      pil_img    : PIL.Image,
      engine     : InferenceEngine,
      id2token   : dict[int, str],
      render_dpi : int  = 150,
      image_cfg  : dict = None,
  ) -> list[dict]

Output dict per method:
  {
    method       : str
    latex        : str
    rendered_img : PIL.Image | None
    decode_ms    : float
    compile_ms   : float
    total_ms     : float
    compile_ok   : bool
    compile_error: str | None
    similarity   : float | None
  }
"""

import time
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from mer_app.preprocess       import preprocess_image
from mer_app.postprocess      import ids_to_latex
from mer_app.latex_renderer   import render_latex_to_image
from mer_app.inference_engine import InferenceEngine


def run_all_methods(
    pil_img   : Image.Image,
    engine    : InferenceEngine,
    id2token  : dict[int, str],
    render_dpi: int  = 150,
    image_cfg : dict = None,
) -> list[dict]:
    cfg_h = image_cfg.get("height", 96)   if image_cfg else 96
    cfg_w = image_cfg.get("width",  1280) if image_cfg else 1280

    # Preprocess ảnh gốc 1 lần — dùng cho cả inference lẫn similarity
    tensor = preprocess_image(pil_img, target_h=cfg_h, target_w=cfg_w)

    # Numpy array của GT — [96, 1280] float32
    arr_gt = tensor[0, 0].numpy()

    methods = [
        ("Greedy",       engine.predict_greedy),
        ("Beam",         engine.predict_beam),
        ("Beam+Grammar", engine.predict_beam_grammar),
    ]

    results = []

    for method_name, predict_fn in methods:
        # ── Decode ────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        token_ids = predict_fn(tensor)
        decode_ms = (time.perf_counter() - t0) * 1000

        latex = ids_to_latex(token_ids, id2token)

        # ── Render ────────────────────────────────────────────────────────
        t1 = time.perf_counter()
        rendered_img, compile_ok, compile_error = render_latex_to_image(
            latex, dpi=render_dpi
        )
        compile_ms = (time.perf_counter() - t1) * 1000

        # ── Similarity ────────────────────────────────────────────────────
        # Preprocess ảnh render giống hệt ảnh GT → cùng 96×1280
        # → SSIM mới có ý nghĩa
        similarity = None
        if compile_ok and rendered_img is not None:
            try:
                t_render  = preprocess_image(
                    rendered_img, target_h=cfg_h, target_w=cfg_w
                )
                arr_render = t_render[0, 0].numpy()   # [96, 1280]
                similarity = float(round(
                    ssim(arr_gt, arr_render, data_range=1.0), 4
                ))
            except Exception as e:
                similarity = None
                print(f"  [warn] similarity failed: {e}")

        results.append({
            "method":        method_name,
            "latex":         latex,
            "rendered_img":  rendered_img,
            "decode_ms":     round(decode_ms,  1),
            "compile_ms":    round(compile_ms, 1),
            "total_ms":      round(decode_ms + compile_ms, 1),
            "compile_ok":    compile_ok,
            "compile_error": compile_error,
            "similarity":    similarity,
        })

        sim_str = f"{similarity:.4f}" if similarity is not None else "N/A"
        print(
            f"  [{method_name:15s}] "
            f"decode={decode_ms:7.1f}ms  "
            f"compile={compile_ms:7.1f}ms  "
            f"ok={compile_ok}  "
            f"sim={sim_str}"
        )

    return results