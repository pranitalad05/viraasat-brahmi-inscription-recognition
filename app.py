import os
import cv2
import PIL.Image
import torch
import numpy as np
import streamlit as st
from transformers import ViTForImageClassification, ViTImageProcessor

from src.preprocessing import BrahmiPreprocessor
from src.transliteration import BrahmiTransliterationEngine
from src.llm_context import EpigraphicalLLMAnalyzer


st.set_page_config(
    page_title="Viraasat-Brahmi | Epigraphy Engine",
    page_icon="🏛️",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stToolbar"] {
        background-color: #0e1117 !important;
        color: #e2e8f0 !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d !important;
    }
    section[data-testid="stSidebar"] *,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }

    section[data-testid="stSidebar"] .stButton > button {
        background-color: #21262d !important;
        color: #c9d1d9 !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    section[data-testid="stSidebar"] .stButton > button * {
        color: #c9d1d9 !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #30363d !important;
        color: #ffffff !important;
    }

    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #ff6b6b !important;
        color: #ffffff !important;
        border: none !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] * {
        color: #ffffff !important;
    }

    section[data-testid="stSidebar"] [data-testid="stExpander"] {
        background-color: #1a1f2c !important;
        border-radius: 8px !important;
        border: 1px solid #30363d !important;
    }

    div[data-baseweb="file-uploader"],
    [data-testid="stFileUploader"],
    [data-testid="stFileUploadDropzone"] {
        background-color: #1a1f2c !important;
        border: 2px dashed #4ecdc4 !important;
        border-radius: 12px !important;
    }

    div[data-baseweb="file-uploader"] *,
    [data-testid="stFileUploadDropzone"] *,
    [data-testid="stFileUploadDropzone"] span,
    [data-testid="stFileUploadDropzone"] div,
    [data-testid="stFileUploadDropzone"] p,
    [data-testid="stFileUploadDropzone"] small {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }

    div[data-baseweb="file-uploader"] button,
    [data-testid="stFileUploadDropzone"] button {
        background-color: #ffffff !important;
        color: #0d1117 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 8px 20px !important;
        font-weight: 700 !important;
    }
    div[data-baseweb="file-uploader"] button *,
    [data-testid="stFileUploadDropzone"] button * {
        color: #0d1117 !important;
        font-weight: 700 !important;
    }

    .title-banner {
        background: linear-gradient(135deg, #FF6B6B 0%, #FFE66D 50%, #4ECDC4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0px;
    }
    .subtitle-text {
        color: #a0aab8 !important;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }

    .script-output-card {
        background-color: #131722 !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
        padding: 16px !important;
        color: #ffe66d !important;
        font-size: 1.1rem !important;
        font-family: monospace !important;
        min-height: 180px;
        white-space: pre-wrap;
        word-break: break-word;
    }

    .analysis-card {
        background-color: #1c2333 !important;
        border-radius: 12px;
        padding: 22px;
        border-left: 5px solid #ff6b6b;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        color: #e2e8f0 !important;
        font-size: 1.05rem;
        line-height: 1.6;
    }

    .status-badge-active {
        background-color: rgba(78, 205, 196, 0.15) !important;
        color: #4ecdc4 !important;
        border: 1px solid #4ecdc4 !important;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 700 !important;
        margin-bottom: 15px;
    }
    .status-badge-error {
        background-color: rgba(255, 107, 107, 0.15) !important;
        color: #ff6b6b !important;
        border: 1px solid #ff6b6b !important;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 700 !important;
        margin-bottom: 15px;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline_modules():
    preprocessor = BrahmiPreprocessor(clip_limit=3.0, tile_grid_size=(8, 8))
    engine = BrahmiTransliterationEngine(mapping_json_path="data/labels_map.json")
    analyzer = EpigraphicalLLMAnalyzer()
    return preprocessor, engine, analyzer

@st.cache_resource
def load_vit_model(model_dir="models/vit_brahmi_classifier"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(model_dir):
        return None, None, device

    try:
        processor = ViTImageProcessor.from_pretrained(model_dir)
        model = ViTForImageClassification.from_pretrained(model_dir)
        model.to(device)
        model.eval()
        return model, processor, device
    except Exception as e:
        st.error(f"Error loading ViT model from {model_dir}: {e}")
        return None, None, device

preprocessor, engine, analyzer = load_pipeline_modules()
vit_model, processor, device = load_vit_model()


if 'active_tab' not in st.session_state:
    st.session_state.active_tab = "Upload Image"

def set_tab(tab_name):
    st.session_state.active_tab = tab_name

with st.sidebar:
    st.markdown("### 🏛️ Viraasat-Brahmi")
    st.markdown("---")

    tabs = [
        ("📤 Upload Image", "Upload Image"),
        ("🔍 Glyph Detection", "Glyph Detection"),
        ("🌸 Normalised Glyphs", "Normalised Glyphs"),
        ("📖 Text Reconstruction", "Text Reconstruction"),
        ("📜 Historical Context", "Historical Context"),
        ("💾 Export Center", "Export Center")
    ]

    for label, name in tabs:
        btn_type = "primary" if st.session_state.active_tab == name else "secondary"
        st.button(label, key=f"nav_{name}", use_container_width=True, type=btn_type, on_click=set_tab, args=(name,))

    st.markdown("<br>", unsafe_allow_html=True)

    if vit_model is not None and processor is not None:
        st.markdown('<div class="status-badge-active">🟢 ViT Classifier Active</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-badge-error">🔴 ViT Classifier Inactive</div>', unsafe_allow_html=True)

    with st.expander("⚙️ Fine-Tune Parameters"):
        min_area = st.slider("Min Contour Area", 200, 2000, 400, step=50)
        max_area = st.slider("Max Contour Area", 5000, 40000, 15000, step=1000)
        word_gap = st.slider("Word Gap Threshold", 10, 100, 30, step=5)
        line_thresh = st.slider("Line Height Separation", 10, 100, 45, step=5)


st.markdown('<h1 class="title-banner">🏛️ Viraasat-Brahmi</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-text">AI-Powered End-to-End Stone Inscription Decoding & Heritage Preservation</p>', unsafe_allow_html=True)


uploaded_file = st.file_uploader("Upload Stone Inscription Image", type=["jpg", "jpeg", "png"], key="main_uploader")

if uploaded_file is not None:
    pil_image = PIL.Image.open(uploaded_file).convert("RGB")
    image_np = np.array(pil_image)

    cleaned_mask, boxes = preprocessor.process(image_np, min_area=min_area, max_area=max_area)

    annotated_img = image_np.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (78, 205, 196), 2)

    predictions = []
    if len(boxes) > 0 and vit_model is not None and processor is not None:
        for (x, y, w, h) in boxes:
            glyph_crop_np = image_np[y:y+h, x:x+w]
            crop_pil = PIL.Image.fromarray(glyph_crop_np)
            inputs = processor(images=crop_pil, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = vit_model(**inputs)
                predicted_class_id = torch.argmax(outputs.logits, dim=-1).item()
                label_str = vit_model.config.id2label.get(predicted_class_id, str(predicted_class_id))
                predictions.append(label_str)

    devanagari_text, iast_text = engine.reconstruct_text(
        predictions=predictions,
        bounding_boxes=boxes,
        word_gap_px=word_gap,
        line_threshold_px=line_thresh
    )

    active = st.session_state.active_tab

    if active == "Upload Image":
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🖼️ Original Artifact")
            st.image(image_np, use_container_width=True)
        with col2:
            st.subheader("🔍 Isolated Glyphs")
            st.image(annotated_img, caption=f"Extracted {len(boxes)} Character Regions", use_container_width=True)

    elif active == "Glyph Detection":
        st.subheader("🔍 Glyph Segmentation & Bounding Boxes")
        st.image(annotated_img, caption=f"Detected {len(boxes)} Glyphs", use_container_width=True)

    elif active == "Normalised Glyphs":
        st.subheader("🌸 Extracted Glyph Crops")
        if len(boxes) > 0:
            cols = st.columns(6)
            for idx, (x, y, w, h) in enumerate(boxes[:18]):
                crop = image_np[y:y+h, x:x+w]
                with cols[idx % 6]:
                    st.image(crop, caption=f"Glyph #{idx+1}", use_container_width=True)
        else:
            st.info("No glyphs detected.")

    elif active == "Text Reconstruction":
        st.subheader("📖 Reconstructed Epigraphical Scripts")
        txt_col1, txt_col2 = st.columns(2)

        dev_display = devanagari_text if devanagari_text.strip() else "No Devanagari text reconstructed."
        iast_display = iast_text if iast_text.strip() else "No IAST text reconstructed."

        with txt_col1:
            st.subheader("🕉️ Devanagari Reading")
            st.markdown(f'<div class="script-output-card">{dev_display}</div>', unsafe_allow_html=True)

        with txt_col2:
            st.subheader("🔤 IAST Phonetic Script")
            st.markdown(f'<div class="script-output-card">{iast_display}</div>', unsafe_allow_html=True)

    elif active == "Historical Context":
        st.subheader("📜 Historical & Cultural Significance")
        if iast_text.strip():
            historical_context = analyzer.analyze_inscription(iast_text)
            clean_historical_context = "\n".join([line for line in historical_context.split("\n") if "Note:" not in line and "LLM" not in line])
            st.markdown(f'<div class="analysis-card">{clean_historical_context}</div>', unsafe_allow_html=True)
        else:
            st.warning("No reconstructed text available to generate context.")

    elif active == "Export Center":
        st.subheader("💾 Export Inscription Analysis")
        st.download_button(
            label="📥 Download Devanagari Script (.txt)",
            data=devanagari_text,
            file_name="devanagari_reading.txt",
            mime="text/plain"
        )
        st.download_button(
            label="📥 Download IAST Transliteration (.txt)",
            data=iast_text,
            file_name="iast_reading.txt",
            mime="text/plain"
        )

else:
    st.info("👇 Please upload an inscription image above to begin decoding.")
