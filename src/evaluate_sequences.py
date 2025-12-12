from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score, roc_auc_score

from sequence_dataset import AvenueSequenceDataset
from model import CNN_LSTM_Anomaly


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    # project root = this_file/../..
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    frames_test_root = data_dir / "frames" / "test"
    labels_test_root = data_dir / "labels" / "test"

    # Must match the training settings!
    seq_len = 16
    stride = 4
    batch_size = 8

    print("Building full test dataset...")
    dataset = AvenueSequenceDataset(
        frames_root=frames_test_root,
        labels_root=labels_test_root,
        seq_len=seq_len,
        stride=stride,
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = get_device()
    print("Using device:", device)

    # Load trained model
    model = CNN_LSTM_Anomaly()
    model_path = project_root / "models" / "cnn_lstm_avenue.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    all_labels = []
    all_probs = []

    print("\nRunning evaluation...")
    with torch.no_grad():
        for frames, labels in loader:
            frames = frames.to(device)                    # (B, T, 3, H, W)
            labels = labels.to(device).view(-1, 1)        # (B, 1)

            logits = model(frames)                        # (B, 1)
            probs = torch.sigmoid(logits)                 # (B, 1)

            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    # Combine results
    all_labels = np.concatenate(all_labels).reshape(-1)
    all_probs = np.concatenate(all_probs).reshape(-1)

    preds = (all_probs >= 0.5).astype(np.float32)

    # Compute metrics
    accuracy = accuracy_score(all_labels, preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = float("nan")  # happens if only one class exists

    print("\n===== Evaluation Results =====")
    print(f"Total sequences: {len(dataset)}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")


if __name__ == "__main__":
    main()
