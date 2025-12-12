import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class AvenueSequenceDataset(Dataset):
    """
    Dataset that returns sequences of frames and a binary label.

    - For test mode:
        frames_root: data/frames/test
        labels_root: data/labels/test
    - Each sample is:
        frames: (T, C, H, W) tensor
        label:  0 or 1  (sequence-level)
    """

    def __init__(self, frames_root, labels_root, seq_len=16, stride=4, transform=None):
        self.frames_root = Path(frames_root)
        self.labels_root = Path(labels_root)
        self.seq_len = seq_len
        self.stride = stride
        self.transform = transform

        # This will hold (frame_paths_list, seq_label)
        self.sequences = []

        self._build_index()

    def _build_index(self):
        """
        Build a list of all sequences across all videos.
        Each entry in self.sequences is (list_of_frame_paths, seq_label).
        """
        # Expect folders: vid01, vid02, ..., vid21
        vid_dirs = sorted(
            [d for d in self.frames_root.iterdir() if d.is_dir() and d.name.startswith("vid")]
        )

        print(f"Found {len(vid_dirs)} video folders in {self.frames_root}")

        for vid_dir in vid_dirs:
            vid_name = vid_dir.name  # e.g. 'vid01'
            label_path = self.labels_root / f"{vid_name}_labels.npy"

            if not label_path.exists():
                print(f"[!] Label file missing for {vid_name}, skipping this video.")
                continue

            # Load labels for this video
            frame_labels = np.load(label_path)  # shape (num_frames,)
            # Collect frame file paths sorted by name
            frame_files = sorted([f for f in vid_dir.iterdir() if f.suffix.lower() == ".png"])

            num_frames = len(frame_files)
            if num_frames != len(frame_labels):
                print(f"[!] Mismatch in {vid_name}: {num_frames} frames, {len(frame_labels)} labels")
                min_len = min(num_frames, len(frame_labels))
                frame_files = frame_files[:min_len]
                frame_labels = frame_labels[:min_len]
                num_frames = min_len

            print(f"{vid_name}: {num_frames} frames, seq_len={self.seq_len}, stride={self.stride}")

            # Slide a window over frames
            start = 0
            while start + self.seq_len <= num_frames:
                end = start + self.seq_len  # exclusive
                seq_frame_paths = frame_files[start:end]
                seq_frame_labels = frame_labels[start:end]

                # Sequence label: 1 if any frame in window is anomalous
                seq_label = int(np.any(seq_frame_labels != 0))

                self.sequences.append((seq_frame_paths, seq_label))

                start += self.stride

        print(f"Total sequences created: {len(self.sequences)}")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        frame_paths, seq_label = self.sequences[idx]

        frames = []
        for fp in frame_paths:
            img = cv2.imread(str(fp), cv2.IMREAD_COLOR)  # BGR
            if img is None:
                raise RuntimeError(f"Failed to read image: {fp}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # to RGB
            img = img.astype(np.float32) / 255.0        # scale to [0,1]

            # shape: (H, W, C) -> (C, H, W)
            img = np.transpose(img, (2, 0, 1))
            frames.append(img)

        # (T, C, H, W)
        frames = np.stack(frames, axis=0)
        frames = torch.from_numpy(frames)  # float32 tensor

        label = torch.tensor(seq_label, dtype=torch.float32)

        if self.transform is not None:
            frames = self.transform(frames)

        return frames, label
