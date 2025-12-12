from pathlib import Path
from sequence_dataset import AvenueSequenceDataset

def main():
    # project root = this_file/../..
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    frames_test_root = data_dir / "frames" / "test"
    labels_test_root = data_dir / "labels" / "test"

    dataset = AvenueSequenceDataset(
        frames_root=frames_test_root,
        labels_root=labels_test_root,
        seq_len=16,
        stride=4,
    )

    print("Number of sequences:", len(dataset))

    # Inspect first sample
    frames, label = dataset[0]
    print("Frames shape:", frames.shape)   # (T, C, H, W)
    print("Label:", label.item())

if __name__ == "__main__":
    main()
