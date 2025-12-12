import collections
import cv2
import numpy as np
import torch
from pathlib import Path
import sys

# allow import from src/
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root / "src"))

from model import CNN_LSTM_Anomaly  # noqa: E402


def preprocess_frame(frame):
    frame = cv2.resize(frame, (224, 224))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32) / 255.0
    frame = np.transpose(frame, (2, 0, 1))
    return frame


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = CNN_LSTM_Anomaly()
    model_path = project_root / "models" / "cnn_lstm_avenue.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    cap = cv2.VideoCapture(0)  # 0 = default webcam
    if not cap.isOpened():
        print("[!] Could not open webcam.")
        return

    T = 16
    threshold = 0.5
    buffer = collections.deque(maxlen=T)
    frame_idx = 0

    print("Webcam anomaly demo started. Press 'q' to quit.")

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            proc = preprocess_frame(frame)
            buffer.append(proc)

            prob = 0.0
            if len(buffer) == T:
                seq = np.stack(list(buffer), axis=0)
                seq_tensor = torch.from_numpy(seq).unsqueeze(0).to(device)
                logits = model(seq_tensor)
                prob = torch.sigmoid(logits).item()

            # Overlay text
            display = frame.copy()
            cv2.putText(display,
                        f"Frame: {frame_idx}  Anomaly prob: {prob:.3f}",
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2)

            if prob >= threshold:
                cv2.putText(display,
                            "ANOMALY DETECTED!",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 0, 255),
                            3)

            cv2.imshow("Smart Campus Security - Webcam Demo", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam demo finished.")


if __name__ == "__main__":
    main()
