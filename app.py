import streamlit as st
import cv2
import numpy as np
import tempfile
import time
import subprocess

# import your modules (adjust paths as per your repo structure)
from prepare_dataset import DatasetPreparer
from live_detection import LivePotholeDetector
from train_yolov8 import PotholeTrainer 
from valid import ModelValidator 

st.set_page_config(page_title="Pothole Detection Pipeline", page_icon="🚧", layout="wide")
st.title("🚧 Pothole Detection Pipeline Dashboard")

# Sidebar controls
st.sidebar.header("Detection Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)

detector = LivePotholeDetector()

# =========================================================
# 1. Data Preparation
# =========================================================
st.header("1️⃣ Data Preparation")
if st.button("Run Data Preparation"):
    with st.spinner("Preparing dataset..."):
        subprocess.run(["python", "prepare_dataset.py"])
    st.success("✅ Dataset prepared successfully!")

# =========================================================
# 2. Train Model
# =========================================================
st.header("2️⃣ Train Model")
if st.button("Start Training"):
    with st.spinner("Training YOLOv8 model..."):
        subprocess.run(["python", "train_yolov8.py"])
    st.success("✅ Training complete! Check models/trained_models/")

# =========================================================
# 3. Validate Model
# =========================================================
st.header("3️⃣ Validate Model")
if st.button("Run Validation"):
    with st.spinner("Validating model..."):
        subprocess.run(["python", "valid.py"])
    st.success("✅ Validation complete! Check results folder.")

# =========================================================
# 4. Detect Potholes in Image
# =========================================================
st.header("4️⃣ Detect Potholes in Image")
uploaded_img = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded_img:
    file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    detections = detector.detect(img, conf_threshold)
    result = detector.draw_detections(img, detections)

    st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), caption="Detection Result", use_column_width=True)
    st.write(f"✅ Detections: {len(detections)}")

# =========================================================
# 5. Detect Potholes in Video
# =========================================================
st.header("5️⃣ Detect Potholes in Video")
uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
if uploaded_video:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())

    cap = cv2.VideoCapture(tfile.name)

    stframe = st.empty()
    info_box = st.empty()

    frame_count, start_time = 0, time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        detections = detector.detect(frame, conf_threshold)
        result = detector.draw_detections(frame, detections)

        fps = frame_count / (time.time() - start_time)

        stframe.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), channels="RGB")
        info_box.markdown(
            f"**FPS:** {fps:.1f} | **Detections:** {len(detections)} | **Conf:** {conf_threshold:.2f} | **Device:** {'GPU' if detector.device == '0' else 'CPU'}"
        )

    cap.release()
    st.success("✅ Video processing finished")

# =========================================================
# 6. Detect Potholes from Live Camera
# =========================================================
st.header("6️⃣ Live Camera Detection (Webcam Stream)")

run_live = st.checkbox("Start Live Detection")

if run_live:
    cap = cv2.VideoCapture(0)
    stframe = st.empty()

    while run_live and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame, conf_threshold)
        result = detector.draw_detections(frame, detections)

        stframe.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), channels="RGB")

    cap.release()
