# Viraasat-Brahmi (विरासत-ब्राह्मी) 🏛️📜

An end-to-end computer vision and epigraphy pipeline that digitises, deciphers, and contextualises ancient Indian **Brahmi script** inscriptions — from a raw photograph of weathered rock to readable Devanagari, IAST transliteration, and historical commentary.

---

## 🏗️ Architecture

```
+--------------------------------------------------------------+
|  PRESENTATION                                        app.py  |
|  Streamlit sidebar + 6 views, cached models, dark theme      |
+------------------------------+-------------------------------+
                               |  uploaded photograph
                               v
+--------------------------------------------------------------+
|  PREPROCESSING                         src/preprocessing.py  |
|                                                              |
|  greyscale --> CLAHE 3.0 / 8x8 --> bilateral filter          |
|            --> adaptive threshold binarisation               |
+------------------------------+-------------------------------+
                               |  binarised image
                               v
+--------------------------------------------------------------+
|  GLYPH DETECTION                                     YOLOv8  |
|  individual Brahmi glyphs located on the image               |
|  one region per glyph, crops resized to 224 x 224            |
+------------------------------+-------------------------------+
                               |  bounding boxes + crops
                               v
+--------------------------------------------------------------+
|  RECOGNITION                                    ViT-Base/16  |
|  fine-tuned over 348 Brahmi glyph classes,                   |
|  each class mapped to a Devanagari character                 |
+------------------------------+-------------------------------+
                               |  class labels
                               v
+--------------------------------------------------------------+
|  TRANSLITERATION                     src/transliteration.py  |
|  reading order from glyph geometry, then Brahmi -->          |
|  Devanagari --> IAST via indic-transliteration               |
+--------------+--------------------------------+--------------+
               |                                |
         IAST reading                     both readings
               v                                v
+-----------------------------+  +-----------------------------+
|  AI INSIGHT                 |  |  OUTPUT                     |
|  src/llm_context.py         |  |  app.py  -  Export Center   |
|  Mistral-7B over Ollama,    |  |  per-stage visualisation    |
|  period, dynasty, type,     |  |  of every pipeline stage,   |
|  vocabulary, translation    |  |  Devanagari + IAST          |
|  offline fallback           |  |  plain text downloads       |
+-----------------------------+  +-----------------------------+
```

The pipeline executes once per upload; the six dashboard views — Upload, Glyph Detection, Normalised Glyphs, Text Reconstruction, Historical Context, and Export Center — each read from that single pass.

### Module contracts

| Module | Entry point | Input | Output |
|--------|-------------|-------|--------|
| `preprocessing.py` | `BrahmiPreprocessor.process(image, min_area, max_area)` | RGB `ndarray` | `(mask, [(x, y, w, h), …])` |
| `transliteration.py` | `.reconstruct_text(predictions, bounding_boxes, word_gap_px, line_threshold_px)` | labels + boxes | `(devanagari_str, iast_str)` |
| `llm_context.py` | `.analyze_inscription(iast_text)` | IAST string | analysis string |
| `classifier.py` | `BrahmiClassifier.predict_batch(image_crops)` | list of crops | list of `{devanagari, iast}` |
| `postprocessing.py` | `EpigraphicalWordSegmenter.segment_iast(raw_iast)` | IAST string | space-segmented string |

### Design notes

- **Model loading is cached.** Both `load_pipeline_modules()` and `load_vit_model()` are decorated with `@st.cache_resource`, so weights are read from disk once per session rather than once per interaction.
- **Device selection is automatic.** CUDA is used when available, otherwise CPU; a missing `models/` directory degrades to an inactive-classifier badge instead of a crash.
- **Inference is sequential, not batched.** Each glyph crop makes its own forward pass, which keeps memory flat but scales linearly with glyph count — the dominant cost on dense inscriptions.
- **Failure is soft at every boundary.** A missing label map, an unavailable transliteration library, and an unreachable LLM each fall back to a degraded-but-working path rather than raising.

---

## 📄 Dataset

Download the Brahmi character dataset here:

**[Download from Google Drive](https://drive.google.com/file/d/1EzrEqOY-3eAFm6hDT_8NG5EzThKbpksb/view?usp=sharing)**

Extract the archive so the class folders sit at:

```
dataset/brahmi_dataset_dev_cleaned/
├── <class_0>/
├── <class_1>/
└── ...
```

> 🔑 The trained weights are **not** bundled with this repo — you must run the training script once to produce them. A future phase will host the weights on Hugging Face, at which point the load path will change; until then, train locally as described below.

---

## ⚙️ Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

On Debian/Ubuntu, OpenCV also needs the system libraries listed in `packages.txt`:

```bash
sudo xargs apt install -y < packages.txt
```

### 2. Train the models

This is the step that creates `models/vit_brahmi_classifier/`, which the app loads at startup:

```bash
python train_vit.py
```

Fine-tunes `google/vit-base-patch16-224` on an 80/20 split for 5 epochs and writes the model plus its image processor to `models/vit_brahmi_classifier/`.

Then train the YOLOv8 stage:

```bash
python train_yolo_cls.py
```

It trains `yolov8n-cls` for 15 epochs and saves `models/yolo_brahmi_cls_best.pt`.

### 3. Run the app

```bash
streamlit run app.py
```

Then open http://localhost:8501.

---

## 🚀 Quick Start (Docker)

```bash
docker-compose up --build
```

The compose file mounts `./dataset` and `./models` into the container and exposes port **8501**.

> ⚠️ `docker-compose.yml` reserves an NVIDIA GPU. On a machine without one (or without the NVIDIA Container Toolkit), remove the `deploy.resources` block or run the plain `Dockerfile` instead — the pipeline falls back to CPU automatically.

A `.devcontainer/` config is also provided for GitHub Codespaces / VS Code Dev Containers; it installs dependencies and launches Streamlit on attach.

---

## 🎛️ Tuning Parameters

Segmentation quality varies enormously with rock condition, so the sidebar exposes four live controls under **⚙️ Fine-Tune Parameters**:

| Control | Range | Default | Effect |
|---------|-------|---------|--------|
| Min Contour Area | 200–2000 | 400 | Raise to suppress surface-noise specks |
| Max Contour Area | 5000–40000 | 15000 | Lower to reject merged/blob regions |
| Word Gap Threshold | 10–100 | 30 | Horizontal pixel gap that starts a new word |
| Line Height Separation | 10–100 | 45 | Vertical tolerance for grouping glyphs into one line |

If a clean inscription yields too few boxes, lower the minimum area first; if cracks are being detected as glyphs, raise it.

---

## 🧠 Historical Context (Optional LLM)

`EpigraphicalLLMAnalyzer` posts the IAST reading to an **Ollama** server at `http://localhost:11434/api/generate` using the `mistral` model. To enable live analysis:

```bash
ollama pull mistral && ollama serve
```

Without a reachable server the module degrades gracefully and returns a structured static summary, so the rest of the pipeline keeps working offline.

---

## 🗂️ Repository Layout

```
├── app.py                  # Streamlit dashboard and inference pipeline
├── train_vit.py            # ViT fine-tuning → models/vit_brahmi_classifier/
├── train_yolo_cls.py       # YOLOv8-cls training → models/yolo_brahmi_cls_best.pt
├── src/
│   ├── preprocessing.py    # CLAHE, thresholding, contour segmentation, NMS
│   ├── transliteration.py  # Line/word reconstruction, Devanagari + IAST output
│   ├── llm_context.py      # Ollama-backed epigraphical analysis (with fallback)
│   ├── classifier.py       # Standalone batch ViT classifier wrapper
│   └── postprocessing.py   # IAST word segmentation by Prakrit case endings
├── data/
│   ├── labels_map.json     # 348 classes → {devanagari, iast, description}
│   └── raw_inscriptions/   # Sample inscription photographs
├── requirements.txt
├── packages.txt            # System libs required by OpenCV
├── Dockerfile
└── docker-compose.yml
```

### Label map format

`data/labels_map.json` maps 348 zero-indexed class IDs to their readings:

```json
{
  "0": { "devanagari": "अ", "iast": "a", "description": "Class अ" },
  "1": { "devanagari": "आ", "iast": "ā", "description": "Class आ" }
}
```

The lookup is tolerant of Hugging Face `LABEL_n` outputs and falls back to `indic_transliteration` for Devanagari→IAST conversion when a class has no explicit `iast` value.

---

## 🌟 Key Features

- **Raw rock preprocessing** — CLAHE and adaptive thresholding tuned for uncleaned, weathered surfaces
- **Crack-aware segmentation** — aggressive NMS (`overlap_thresh=0.15`) merges boxes fragmented by fissures
- **348-class ViT recognition** — Vision Transformer fine-tuned across the full Brahmi character inventory
- **Dual-script output** — simultaneous Devanagari and IAST reconstruction with line and word structure preserved
- **Offline-tolerant LLM layer** — local Mistral analysis when available, structured fallback when not
- **Export center** — download either reading as a `.txt` file
