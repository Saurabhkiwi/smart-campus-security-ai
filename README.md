Smart Campus Security – AI Anomaly Detection System
CNN + LSTM Video Anomaly Detection for Surveillance Cameras

This project builds an AI-powered Smart Campus Security System that detects abnormal activities in CCTV footage using a hybrid CNN + LSTM deep learning model.
It supports:

 CCTV Video Upload & Analysis

 Real-Time Anomaly Alerts (Webcam Live Monitoring)

 Anomaly Probability Timeline Graphs

 On-demand Incident Report (TXT + PDF)

 Streamlit Web Interface

 Project Overview

Traditional CCTV monitoring depends on human operators watching multiple screens — inefficient and prone to missing critical incidents.
This system uses deep learning to automatically detect suspicious motion patterns:

Running

Throwing objects

Suddenly changing direction

Abnormal movement behavior

The model is trained on the CUHK Avenue Dataset, which resembles a campus walkway environment.

 System Architecture
                ┌─────────────────────┐
                │   CCTV / Webcam     │
                └───────┬─────────────┘
                        │ Frames
                        ▼
           ┌───────────────────────────────┐
           │    CNN (ResNet-18 Backbone)   │
           │ Extract spatial features (512)│
           └───────┬───────────────────────┘
                   │ Sequence of features
                   ▼
          ┌──────────────────────────────┐
          │         LSTM Network         │
          │ Learns temporal behavior     │
          └────────┬─────────────────────┘
                   │
                   ▼
          ┌──────────────────────────────┐
          │  Sigmoid Output Layer (0-1) │
          │  → Anomaly Probability       │
          └──────────────────────────────┘

 Key Features
✔ 1. CCTV Video Upload & AI Analysis

Upload MP4/AVI/MKV CCTV footage → system analyzes motion patterns.

✔ 2. Live Monitoring Mode (Webcam)

Simulates real-time surveillance with anomaly score updates.

✔ 3. Automated Incident Reporting (Optional)

Generate detailed incident reports in:

TXT format

PDF format

✔ 4. Interactive Streamlit Dashboard

User-friendly UI for security officers.

✔ 5. High Model Accuracy

From evaluation:

Accuracy: ~0.982

ROC–AUC: ~0.998
Exceptional performance on benchmark dataset.

 Project Structure
smart-campus-security-ai/
│
├── src/
│   ├── model.py                 # CNN + LSTM model
│   ├── train.py                 # Training script
│   ├── evaluate_sequences.py    # ROC-AUC + accuracy evaluation
│   ├── extract_frames.py        # Extract frames from videos
│   ├── labels_from_mat.py       # Convert dataset labels
│   ├── sequence_dataset.py      # Dataset builder
│   ├── webcam_demo.py           # Live anomaly detection demo
│   └── test_dataset.py
│
├── streamlit_app/
│   └── app.py                   # Full Streamlit web dashboard
│
├── models/                      # Trained .pth file (ignored in Git)
│
├── data/                        # Raw dataset & frames (ignored in Git)
│
├── requirements.txt
└── README.md

 How to Run the Project
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Run the Streamlit Web App
cd streamlit_app
streamlit run app.py

3️⃣ Modes in the Dashboard
▶ Mode 1: CCTV Upload

Upload any surveillance video

View anomaly timeline

Optionally generate PDF/TXT incident reports

▶ Mode 2: Live Monitoring

Uses your webcam

Shows real-time anomaly score

Alerts on suspicious behavior

 Dataset Used
CUHK Avenue Dataset

Captured in a campus walkway environment

Includes normal + abnormal behavior

Well-known benchmark for anomaly detection research

Preprocessing includes:

Frame extraction

Resizing to 224×224

Creating 16-frame sequences

Label conversion from .mat masks

 Model Details
CNN Backbone

ResNet-18 pretrained on ImageNet

Extracts deep spatial features

Temporal Modeling

1-layer LSTM capturing movement patterns across frames

Outputs sequence anomaly probability

Loss Function

Binary Cross-Entropy

Metrics

Accuracy

ROC–AUC

Sequence-level evaluation

 Incident Report Sample
SMART CAMPUS SECURITY SYSTEM - INCIDENT REPORT
==============================================

Total frames analyzed : 1421
Anomaly threshold     : 0.50
Max anomaly score     : 0.912
Mean anomaly score    : 0.108

Status: Potential anomalous activity detected.

Details:
Anomalous frames detected from frame 430 to 512.

Note: This is an automated AI-based analysis. 
A human security officer should verify the event.

 Future Enhancements

📌 Anomaly localization (bounding boxes / heatmaps)

📌 Multi-camera monitoring dashboard

📌 Real security alert integration (SMS/email)

📌 Fine-tuning on real campus CCTV data

📌 Using 3D CNNs (I3D, C3D) for improved accuracy

 Author

Saurabh Sharma
Anisha Kumari
