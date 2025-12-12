import numpy as np
from pathlib import Path
from scipy.io import loadmat


def create_test_frame_labels(frames_root, gt_root, out_root):
    """
    frames_root: data/frames/test (contains vid01, vid02, ...)
    gt_root: folder with *.mat (e.g., 1_label.mat, 2_label.mat, ...)
    out_root: where to save label .npy files

    This converts per-frame labels from the Avenue ground truth into
    0/1 labels per frame for each test video.
    """
    frames_root = Path(frames_root)
    gt_root = Path(gt_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # For Avenue, test videos are 1..21
    for vid_idx in range(1, 22):
        vid_name = f"vid{vid_idx:02d}"
        frames_dir = frames_root / vid_name

        if not frames_dir.exists():
            print(f"[!] Frames folder not found for {vid_name}, skipping.")
            continue

        # Count frames
        frame_files = sorted([f for f in frames_dir.iterdir() if f.suffix.lower() == ".png"])
        num_frames = len(frame_files)
        print(f"\nVideo {vid_name}: found {num_frames} frames.")

        # Default: all frames normal
        labels = np.zeros(num_frames, dtype=np.uint8)

        # Load corresponding .mat file (1_label.mat, 2_label.mat, ...)
        mat_path = gt_root / f"{vid_idx}_label.mat"
        if not mat_path.exists():
            print(f"  [!] Ground truth file not found: {mat_path}, keeping all zeros.")
        else:
            mat = loadmat(mat_path)

            # Find the volume/label variable (often 'volLabel')
            vol = None
            for key in mat.keys():
                if key.lower().startswith("vol"):
                    vol = mat[key]
                    print(f"  Using variable '{key}' from {mat_path.name}")
                    break

            if vol is None:
                print(f"  [!] Could not find a 'vol*' variable in {mat_path.name}, skipping GT.")
            else:
                # Case 1: per-frame labels (1, T) or (T, 1)
                if vol.ndim == 2 and (vol.shape[0] == 1 or vol.shape[1] == 1):
                    vol_flat = vol.flatten()  # shape (T,)
                    T = len(vol_flat)
                    print(f"  Detected per-frame labels, length {T}")
                    max_t = min(T, num_frames)

                    for t in range(max_t):
                        val = vol_flat[t]

                        # Safely handle cases where val is an array (e.g. array([0]) or array([1]))
                        if isinstance(val, np.ndarray):
                            is_anom = np.any(val != 0)
                        else:
                            is_anom = (val != 0)

                        if is_anom:
                            labels[t] = 1

                # Case 2: pixel-wise masks (H, W, T) – not your case but kept for completeness
                elif vol.ndim == 3:
                    H, W, T = vol.shape
                    print(f"  Detected mask volume shape {vol.shape}")
                    max_t = min(T, num_frames)
                    for t in range(max_t):
                        frame_mask = vol[:, :, t]
                        if np.any(frame_mask):
                            labels[t] = 1
                else:
                    print(f"  [!] Unexpected vol shape {vol.shape}, cannot interpret GT.")

        # Save labels for this video
        out_path = out_root / f"{vid_name}_labels.npy"
        np.save(out_path, labels)
        print(f"  Saved labels to {out_path}")


def main():
    # project root = this_file/../..
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    # Frames for test videos
    frames_test_root = data_dir / "frames" / "test"

    # Your GT folder: data/Avenue_gt/ground_truth_demo/testing_label_mask
    gt_root = data_dir / "Avenue_gt" / "ground_truth_demo" / "testing_label_mask"

    # Where to save labels
    labels_root = data_dir / "labels"
    test_labels_root = labels_root / "test"

    print("Creating frame-level labels for TEST videos...")
    print(f"Frames root: {frames_test_root}")
    print(f"GT root:     {gt_root}")
    create_test_frame_labels(frames_test_root, gt_root, test_labels_root)
    print("\nAll done!")


if __name__ == "__main__":
    main()
