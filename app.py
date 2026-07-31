"""
Road Damage Detection — Streamlit Deployment App
Loads the best-performing YOLO model from the comparison notebook
and runs real-time image-based road damage detection.
"""

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# ---------- Page Config ----------
st.set_page_config(
    page_title="Road Damage Detector",
    page_icon="🛣️",
    layout="centered"
)

# ---------- Load Model (cached so it only loads once) ----------
@st.cache_resource
def load_model():
    return YOLO("models/best_road_damage_model.pt")  # update path if needed

model = load_model()

# ---------- Header ----------
st.title("🛣️ Road Damage Detector")
st.write(
    "Upload a road image and the model will detect and localize damage "
    "(cracks, potholes) with bounding boxes."
)

# ---------- Sidebar Controls ----------
st.sidebar.header("Settings")
confidence = st.sidebar.slider("Confidence threshold", 0.1, 1.0, 0.4, 0.05)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** Best YOLO variant from comparison study")
st.sidebar.markdown("**Classes:** Longitudinal Crack, Transverse Crack, Alligator Crack, Pothole")

# ---------- Upload & Inference ----------
uploaded_file = st.file_uploader("Upload road image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Original Image", use_container_width=True)

    with st.spinner("Detecting damage..."):
        results = model.predict(np.array(image), conf=confidence, verbose=False)

    annotated_img = results[0].plot()  # returns BGR numpy array with boxes drawn

    with col2:
        st.image(annotated_img, caption="Detected Damage", use_container_width=True, channels="BGR")

    # ---------- Detection Details ----------
    boxes = results[0].boxes
    if len(boxes) == 0:
        st.info("No damage detected above the current confidence threshold.")
    else:
        st.subheader(f"Detections ({len(boxes)})")
        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf = float(box.conf[0])
            st.write(f"**{i+1}. {cls_name}** — confidence: `{conf:.2f}`")

else:
    st.info("👆 Upload an image to get started.")

# ---------- Footer ----------
st.markdown("---")
st.caption("Built with Ultralytics YOLO + Streamlit | Road Damage Detection Project")
