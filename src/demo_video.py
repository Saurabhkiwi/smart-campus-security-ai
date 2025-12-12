import collections
from pathlib import Path

import cv2
import numpy as np
import torch

from model import CNN_LSTM_Anomaly


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_frame(frame):
    """
    Input: frame in BGR (OpenCV)
    Output: numpy array (3, 224, 224) in [0,1], RGB
    """
    frame = cv2.resize(frame, (224, 224))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32) / 255.0
    frame = np.transpose(frame, (2, 0, 1))  # (H, W, C) -> (C, H, W)
    return frame


def main():
    # ---- Paths ----
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    # pick a test video (you can change this index)
    test_video_path = data_dir / "Avenue_raw" / "Avenue Dataset" / "testing_videos" / "01.avi"

    if not test_video_path.exists():
        print(f"[!] Test video not found at: {test_video_path}")
        return

    # ---- Load model ----
    device = get_device()
    print("Using device:", device)

    model = CNN_LSTM_Anomaly()
    model_path = project_root / "models" / "cnn_lstm_avenue.pth"
    if not model_path.exists():
        print(f"[!] Model weights not found at: {model_path}")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print("Model loaded.")

    # ---- Video capture ----
    cap = cv2.VideoCapture(str(test_video_path))
    if not cap.isOpened():
        print(f"[!] Could not open video: {test_video_path}")
        return

    # sliding window buffer of last T frames
    T = 16
    frame_buffer = collections.deque(maxlen=T)

    threshold = 0.5  # anomaly threshold

    print("Starting demo. Press 'q' to quit.")
    frame_idx = 0

    with torch.no_grad():
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break  # end of video

            frame_idx += 1

            # preprocess and add to buffer
            proc = preprocess_frame(frame_bgr)  # (3, 224, 224)
            frame_buffer.append(proc)

            anomaly_prob = None

            # only run model when we have T frames in the buffer
            if len(frame_buffer) == T:
                # prepare tensor: (1, T, 3, 224, 224)
                frames_np = np.stack(list(frame_buffer), axis=0)  # (T, C, H, W)
                frames_tensor = torch.from_numpy(frames_np).unsqueeze(0)  # (1, T, C, H, W)
                frames_tensor = frames_tensor.to(device)

                logits = model(frames_tensor)        # (1, 1)
                prob = torch.sigmoid(logits).item()  # scalar
                anomaly_prob = prob
            else:
                anomaly_prob = 0.0  # not enough context yet

            # ---- Overlay info on the original frame ----
            display_frame = frame_bgr.copy()

            text = f"Frame: {frame_idx}  Anomaly prob: {anomaly_prob:.3f}"
            cv2.putText(display_frame, text, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if anomaly_prob is not None and anomaly_prob >= threshold:
                cv2.putText(display_frame, "ANOMALY!",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            cv2.imshow("Anomaly Demo - Press 'q' to quit", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Demo finished.")


if __name__ == "__main__":
    main()
