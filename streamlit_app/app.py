import sys
import io
import tempfile
from collections import deque
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ----------------------------------------
# Project paths & import model from src/
# ----------------------------------------
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root / "src"))

from model import CNN_LSTM_Anomaly  # noqa: E402


# ----------------------------------------
# Model loading (cached)
# ----------------------------------------
@st.cache_resource
def load_model():
    model_path = project_root / "models" / "cnn_lstm_avenue.pth"
    model = CNN_LSTM_Anomaly()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


# ----------------------------------------
# Preprocessing
# ----------------------------------------
def preprocess_frame(frame_bgr):
    frame = cv2.resize(frame_bgr, (224, 224))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32) / 255.0
    frame = np.transpose(frame, (2, 0, 1))  # CHW
    return frame


# ----------------------------------------
# Offline video analysis (uploaded CCTV clip)
# ----------------------------------------
def analyze_video(video_path, model, seq_len=16):
    cap = cv2.VideoCapture(video_path)
    frame_buffer = deque(maxlen=seq_len)

    anomaly_scores = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_buffer.append(preprocess_frame(frame))

        if len(frame_buffer) == seq_len:
            seq = np.stack(frame_buffer, axis=0)              # (T, C, H, W)
            seq_tensor = torch.from_numpy(seq).unsqueeze(0)   # (1, T, C, H, W)

            with torch.no_grad():
                logits = model(seq_tensor)
                prob = torch.sigmoid(logits).item()
        else:
            prob = 0.0  # not enough context yet

        anomaly_scores.append(prob)

    cap.release()
    return anomaly_scores


# ----------------------------------------
# Simple text incident report
# ----------------------------------------
def generate_report(scores, threshold):
    scores = np.array(scores)
    max_prob = float(scores.max())
    mean_prob = float(scores.mean())
    above = np.where(scores >= threshold)[0]

    if len(above) == 0:
        status = "No significant anomaly detected."
        incidents = "None."
    else:
        status = "Potential anomalous activity detected."
        first = int(above[0])
        last = int(above[-1])
        incidents = (
            f"Anomalous frames detected from frame {first} to {last} "
            f"(threshold = {threshold:.2f})."
        )

    lines = [
        "SMART CAMPUS SECURITY SYSTEM - INCIDENT REPORT",
        "==============================================",
        "",
        f"Total frames analyzed : {len(scores)}",
        f"Anomaly threshold     : {threshold:.2f}",
        f"Max anomaly score     : {max_prob:.3f}",
        f"Mean anomaly score    : {mean_prob:.3f}",
        "",
        f"Status: {status}",
        "",
        "Details:",
        incidents,
        "",
        "Note: This is an automated AI-based analysis. "
        "A human security officer should verify the event.",
    ]

    return "\n".join(lines)


# ----------------------------------------
# PDF report generator
# ----------------------------------------
def generate_pdf_report(text: str) -> bytes:
    """Create a simple PDF from the incident report text and return it as bytes."""
    from io import BytesIO

    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    x = 40
    y = height - 50

    for line in text.split("\n"):
        c.drawString(x, y, line)
        y -= 14
        if y < 40:
            c.showPage()
            y = height - 50

    c.save()
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


# ----------------------------------------
# Streamlit UI
# ----------------------------------------
st.title("🎥 Smart Campus Security – AI Anomaly Detection")

mode = st.sidebar.selectbox(
    "Select Mode",
    ["Upload CCTV Clip", "Live Monitoring (Webcam)"],
)

threshold = st.sidebar.slider("Anomaly threshold", 0.0, 1.0, 0.5, 0.01)

model = load_model()

# ============================
# MODE 1: Upload CCTV clip
# ============================
if mode == "Upload CCTV Clip":
    st.subheader("📁 Analyze Recorded CCTV Footage")

    uploaded_file = st.file_uploader("Upload CCTV Video", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_file is not None:
        st.video(uploaded_file)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp:
            temp.write(uploaded_file.read())
            temp_path = temp.name

        st.info("🔄 Processing video with Smart Campus Security AI model...")
        scores = analyze_video(temp_path, model, seq_len=16)
        scores_np = np.array(scores)

        st.success("✅ Analysis complete!")

        # ----- Graph -----
        st.subheader("📈 Anomaly Probability Over Time")
        fig, ax = plt.subplots()
        ax.plot(scores_np, color="red")
        ax.axhline(threshold, color="gray", linestyle="--", label="Threshold")
        ax.set_xlabel("Frame index")
        ax.set_ylabel("Anomaly probability")
        ax.set_title("Anomaly timeline")
        ax.legend()
        st.pyplot(fig)

        max_prob = float(scores_np.max())
        max_idx = int(scores_np.argmax())

        # ----- Summary -----
        st.subheader("🧾 Summary")
        if max_prob >= threshold:
            st.error(
                f"🚨 Potential incident detected at frame {max_idx} "
                f"(max anomaly score = {max_prob:.3f})."
            )
        else:
            st.success(
                f"✔ No major anomalies detected. (max anomaly score = {max_prob:.3f})"
            )

        # ----- Ask whether to generate report -----
        st.subheader("📄 Incident Report")
        generate_clicked = st.button("Generate Incident Report")

        if generate_clicked:
            report_text = generate_report(scores_np, threshold)

            st.text(report_text)

            # Download as TXT
            txt_buf = io.BytesIO(report_text.encode("utf-8"))
            st.download_button(
                label="⬇️ Download Incident Report (.txt)",
                data=txt_buf,
                file_name="campus_incident_report.txt",
                mime="text/plain",
            )

            # Download as PDF
            pdf_bytes = generate_pdf_report(report_text)
            st.download_button(
                label="⬇️ Download Incident Report (.pdf)",
                data=pdf_bytes,
                file_name="campus_incident_report.pdf",
                mime="application/pdf",
            )
        else:
            st.info("Click 'Generate Incident Report' if you want a detailed report for this clip.")
    else:
        st.info("Please upload a video file to start the analysis.")

# ============================
# MODE 2: Live Monitoring
# ============================
else:
    st.subheader("📡 Live Monitoring (Webcam Prototype)")

    st.write(
        "This mode uses your laptop webcam as a **proxy for a live campus camera**. "
        "In a real deployment, this would connect to an IP camera / CCTV stream."
    )

    duration_frames = st.slider(
        "Number of frames to monitor (for demo)",
        min_value=100,
        max_value=1000,
        value=300,
        step=50,
    )

    start_button = st.button("▶ Start Live Monitoring")

    if start_button:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Could not access webcam. Check camera permissions.")
        else:
            st.info("Monitoring started. It will stop automatically after the selected number of frames.")

            frame_placeholder = st.empty()
            status_placeholder = st.empty()

            buffer = deque(maxlen=16)
            history = deque(maxlen=20)

            frame_idx = 0

            while frame_idx < duration_frames:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                frame_idx += 1
                buffer.append(preprocess_frame(frame_bgr))

                prob = 0.0
                if len(buffer) == 16:
                    seq = np.stack(list(buffer), axis=0)
                    seq_tensor = torch.from_numpy(seq).unsqueeze(0)
                    with torch.no_grad():
                        logits = model(seq_tensor)
                        prob = torch.sigmoid(logits).item()

                history.append(prob)
                smoothed = sum(history) / len(history)

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                caption = f"Frame {frame_idx} | Smoothed anomaly prob: {smoothed:.3f}"
                frame_placeholder.image(frame_rgb, caption=caption)

                if smoothed >= threshold:
                    status_placeholder.error(f"🚨 Suspicious activity detected! (score = {smoothed:.3f})")
                else:
                    status_placeholder.success(f"✅ Normal activity (score = {smoothed:.3f})")

            cap.release()
            st.info("Live monitoring demo finished.")
