# HK252-DATN-046 — Mathematical Expression Recognition to LaTeX

This repository contains the source code for the graduation thesis project:

**Automatic Extraction of Printed Mathematical Formulas in Document Images**

The system converts images of printed mathematical expressions into LaTeX strings using an Encoder–Decoder deep learning architecture.

---

## 1. Project Overview

Mathematical Expression Recognition (MER) is the task of converting a formula image into a structured LaTeX sequence.

This project focuses on printed mathematical formulas from the **im2latex-100K** dataset. The model receives a grayscale formula image and generates a LaTeX token sequence autoregressively.

Main objectives:

- Extract visual features from formula images.
- Preserve spatial structure of mathematical expressions.
- Generate valid LaTeX sequences.
- Improve visual correctness using Beam Search and Grammar Constraints.

---

## 2. Main Architecture

The final system follows an Encoder–Decoder pipeline.

```text
Input Image
   ↓
CNN Backbone
   ↓
Multi-Scale Fusion
   ↓
2D Positional Encoding
   ↓
ViT Encoder
   ↓
Transformer Decoder + ARM Coverage
   ↓
Greedy / Beam / Grammar-Constrained Beam Search
   ↓
LaTeX Output
```

### Encoder

The encoder extracts spatial and semantic features from the input image.

Main components:

- **CNN Backbone**: extracts low-level and high-level visual features.
- **Stride Trick**: keeps the feature height stable while downsampling width.
- **Multi-Scale Fusion**: combines features from multiple CNN levels.
- **2D Positional Encoding**: injects horizontal and vertical position information.
- **ViT Encoder**: produces global and patch-level image representations.
- **Auxiliary Heads**: predict formula structure, first token, and second token during training.

Encoder output:

```text
h_cls : [B, 256]
A     : [B, 480, 256]
```

### Decoder

The decoder generates LaTeX tokens autoregressively.

Main components:

- **Token Embedding**
- **Auxiliary Conditioning**
- **CLS Projection**
- **Transformer Decoder Stack**
- **ARM Fusion Coverage**
- **Output Projection**

The decoder uses cross-attention over encoder patch features and generates one token at a time.

---

## 3. Dataset

This project uses the **im2latex-100K** dataset.

Expected dataset structure:

```text
datasets/
└── im2latex/
    ├── im2latex_train.jsonl
    ├── im2latex_val.jsonl
    ├── im2latex_test.jsonl
    └── image/
```

Each JSONL sample contains:

- image path
- LaTeX formula
- token list
- token IDs
- sequence length
- length bucket
- first token ID
- second token ID
- structure flags

Structure flags:

```text
[frac, sqrt, sum, int, prod, sup, sub]
```

Dataset files and images are not included in this repository.

---

## 4. Project Structure

```text
mer/
├── datasets/
│   └── im2latex/
│
├── mer_encoder/
│   ├── backbone/
│   ├── fusion/
│   ├── vit/
│   ├── configs/
│   └── encoder.py
│
├── mer_decoder/
│   ├── attention/
│   ├── layers/
│   ├── inference/
│   ├── configs/
│   └── decoder.py
│
├── src/
│   ├── dataset.py
│   ├── loss.py
│   ├── metrics.py
│   └── logger.py
│
├── scripts/
├── train.py
├── requirements.txt
└── README.md
```

---

## 5. Installation

Create a Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 6. Training Pipeline

The system is trained in three phases.

### Phase 1 — Encoder Warmup

Train the encoder with auxiliary supervision.

```bash
python train.py --config mer_encoder/configs/phase1_v4.yaml
```

Main objective:

- learn strong visual features
- predict structure flags
- predict first and second tokens

### Phase 2 — Decoder Training

Train the decoder while keeping the encoder frozen.

```bash
python train.py --config mer_decoder/configs/phase2.yaml
```

Main objective:

- train autoregressive LaTeX generation
- use ARM coverage
- reduce repetition
- stabilize EOS prediction

### Phase 3 — Fine-tuning

Unfreeze the full model and fine-tune with scheduled sampling.

```bash
python train.py --config mer_decoder/configs/phase3.yaml
```

Main objective:

- improve token exact match
- improve visual correctness
- reduce train-test generation gap

---

## 7. Inference

The model supports three decoding modes:

```text
Greedy
Beam Search
Beam Search + Grammar Constraints
```

Recommended final mode:

```text
Beam Search + Grammar Constraints
```

This mode helps reduce invalid LaTeX outputs by checking bracket depth and simple grammar rules during decoding.

---

## 8. Final Results

Final evaluation was performed on 200 random samples from the im2latex test set.

| Method | BLEU-4 | Token EM | Visual EM | Avg ED | Compile Fail |
|---|---:|---:|---:|---:|---:|
| Greedy | 84.42 | 45.5% | 68.0% | 7.62 | 3.0% |
| Beam Search | 84.12 | 46.5% | 68.5% | 7.33 | 1.5% |
| Beam + Grammar | 84.23 | 47.0% | 69.5% | 7.30 | 1.0% |

Best final setting:

```text
Phase 3 + Beam Search + Grammar Constraints
```

---

## 9. Key Features

- Encoder–Decoder architecture for image-to-LaTeX recognition.
- CNN backbone with height-preserving stride trick.
- Multi-scale visual feature fusion.
- Additive 2D positional encoding.
- ViT-based visual encoder.
- Transformer decoder with ARM fusion coverage.
- Auxiliary structure prediction.
- Grammar-constrained beam search.
- Three-stage training pipeline.

---

## 10. Notes About Large Files

The following files should not be committed to GitHub:

```text
datasets/
*.pt
*.pth
*.ckpt
logs/
runs/
artifacts/
outputs/
```

Recommended `.gitignore` entries:

```gitignore
datasets/
*.pt
*.pth
*.ckpt
logs/
runs/
artifacts/
outputs/
__pycache__/
.ipynb_checkpoints/
.DS_Store
```

Checkpoints and datasets should be stored separately using cloud storage or release artifacts.

---

## 11. Author

**Nguyen Tan Huy**  
Student ID: **2252258**  
Thesis Code: **HK252-DATN-046**  
Thesis Title: **Automatic Extraction of Printed Mathematical Formulas in Document Images**

---

## 12. License

This repository is intended for academic and research purposes.
