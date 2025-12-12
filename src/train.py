from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from sequence_dataset import AvenueSequenceDataset
from model import CNN_LSTM_Anomaly


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    frames_test_root = data_dir / "frames" / "test"
    labels_test_root = data_dir / "labels" / "test"

    # Hyperparameters
    seq_len = 16
    stride = 4
    batch_size = 4
    num_epochs = 5
    lr = 1e-4

    print("Building dataset...")
    full_dataset = AvenueSequenceDataset(
        frames_root=frames_test_root,
        labels_root=labels_test_root,
        seq_len=seq_len,
        stride=stride,
    )

    # Split into train/val (e.g., 80/20) just for demo
    val_ratio = 0.2
    val_size = int(len(full_dataset) * val_ratio)
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    print(f"Train sequences: {len(train_dataset)}, Val sequences: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = get_device()
    print("Using device:", device)

    model = CNN_LSTM_Anomaly()
    model = model.to(device)

    # Loss & optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    for epoch in range(1, num_epochs + 1):
        print(f"\n===== Epoch {epoch}/{num_epochs} =====")
        # ---- TRAIN ----
        model.train()
        train_loss = 0.0

        for batch_idx, (frames, labels) in enumerate(train_loader):
            # frames: (B, T, C, H, W), labels: (B,)
            frames = frames.to(device)
            labels = labels.to(device).view(-1, 1)  # (B, 1)

            optimizer.zero_grad()

            logits = model(frames)                   # (B, 1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * frames.size(0)

            if (batch_idx + 1) % 10 == 0:
                print(f"  [Train] Batch {batch_idx+1}/{len(train_loader)}, loss={loss.item():.4f}")

        avg_train_loss = train_loss / len(train_loader.dataset)
        print(f"Epoch {epoch} - Train loss: {avg_train_loss:.4f}")

        # ---- VALIDATION ----
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for frames, labels in val_loader:
                frames = frames.to(device)
                labels = labels.to(device).view(-1, 1)

                logits = model(frames)
                loss = criterion(logits, labels)
                val_loss += loss.item() * frames.size(0)

                # compute accuracy (simple threshold at 0.5)
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                correct += (preds == labels).sum().item()
                total += labels.numel()

        avg_val_loss = val_loss / len(val_loader.dataset)
        val_acc = correct / total if total > 0 else 0.0
        print(f"Epoch {epoch} - Val loss: {avg_val_loss:.4f}, Val acc: {val_acc:.4f}")

    # Save model
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "cnn_lstm_avenue.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\nTraining complete. Model saved to {model_path}")


if __name__ == "__main__":
    main()
