# mer_demo_app/app.py
"""
MER LaTeX OCR Demo — Streamlit UI

Run:
  conda activate mer_demo
  cd "/Users/University/Final capstone/week1112-setup"
  PYTHONPATH="." \
      streamlit run mer_demo_app/app.py
"""

import json
import pathlib
import yaml
import streamlit as st
from PIL import Image

from mer_app.inference_engine import InferenceEngine
from mer_app.postprocess      import build_id2token
from mer_app.decode_runner    import run_all_methods

# ─── Config ───────────────────────────────────────────────────────────────────
CONFIG_PATH = pathlib.Path(__file__).parent / "configs" / "demo.yaml"

with open(CONFIG_PATH, "r") as f:
    CONFIG = yaml.safe_load(f)

# ─── Load model once ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_engine():
    engine = InferenceEngine(CONFIG)
    with open(CONFIG["vocab_path"], "r") as f:
        vocab = json.load(f)
    id2token = build_id2token(vocab)
    return engine, id2token

# ─── Helper ───────────────────────────────────────────────────────────────────
def resize_to_height(img: Image.Image, h: int) -> Image.Image:
    """Resize while keeping aspect ratio to a fixed height."""
    ratio = h / img.height
    new_w = max(1, int(img.width * ratio))
    return img.resize((new_w, h), Image.LANCZOS)

# ─── UI ───────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MER LaTeX OCR Demo",
    layout="wide",
)

st.title("MER LaTeX OCR Demo")
st.caption("Upload a mathematical formula image to generate LaTeX using three decoding methods.")

# Upload
uploaded = st.file_uploader(
    "Upload a formula image (.png / .jpg / .jpeg)",
    type=["png", "jpg", "jpeg"],
)

if uploaded is not None:
    pil_img = Image.open(uploaded).convert("RGB")

    # Display input image
    st.subheader("Input Image")
    st.image(pil_img, width=600)

    if st.button("Run Inference", type="primary"):
        engine, id2token = load_engine()

        with st.spinner("Running 3 decoding methods..."):
            results = run_all_methods(
                pil_img   = pil_img,
                engine    = engine,
                id2token  = id2token,
                render_dpi= CONFIG["render"]["dpi"],
                image_cfg = CONFIG["image"],
            )

        # ── Timing + similarity table ──────────────────────────────────────
        st.subheader("Summary")

        table_data = {
            "Method":       [r["method"]     for r in results],
            "Decode (ms)":  [r["decode_ms"]  for r in results],
            "Compile (ms)": [r["compile_ms"] for r in results],
            "Total (ms)":   [r["total_ms"]   for r in results],
            "Status":       [
                "✅ OK" if r["compile_ok"] else "❌ FAIL"
                for r in results
            ],
            "Similarity":   [
                f"{r['similarity']:.4f}" if r["similarity"] is not None else "N/A"
                for r in results
            ],
        }
        st.table(table_data)

        # ── Result cards ──────────────────────────────────────────────────
        st.subheader("Results")

        DISPLAY_H = 120   # fixed height to keep the two images aligned

        cols = st.columns(3)
        for col, r in zip(cols, results):
            with col:
                st.markdown(f"### {r['method']}")

                # Similarity badge
                if r["similarity"] is not None:
                    sim_pct = r["similarity"] * 100
                    color = (
                        "green"  if sim_pct >= 80 else
                        "orange" if sim_pct >= 50 else
                        "red"
                    )
                    st.markdown(
                        f"**Similarity:** "
                        f"<span style='color:{color}; font-size:1.1em'>"
                        f"**{sim_pct:.1f}%**</span>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown("**Similarity:** N/A")

                # LaTeX string
                st.markdown("**LaTeX:**")
                st.code(r["latex"], language="latex")

                # Visual comparison — same height
                st.markdown("**Visual Comparison:**")
                img_col1, img_col2 = st.columns(2)

                gt_display = resize_to_height(pil_img, DISPLAY_H)

                with img_col1:
                    st.caption("Input")
                    st.image(gt_display, width=gt_display.width)

                with img_col2:
                    st.caption("Rendered")
                    if r["compile_ok"] and r["rendered_img"] is not None:
                        render_display = resize_to_height(
                            r["rendered_img"], DISPLAY_H
                        )
                        st.image(render_display, width=render_display.width)
                    else:
                        st.error(
                            f"Compilation failed\n\n"
                            f"{r['compile_error'][:120] if r['compile_error'] else 'unknown error'}"
                        )