import os
import cv2
from pathlib import Path


def extract_frames_from_videos(video_dir, out_root):
    """
    video_dir: folder with .avi files (e.g. training_videos)
    out_root: where to create vid01/, vid02/, ...
    """
    video_dir = Path(video_dir)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # get all video files sorted (01.avi, 02.avi, ...)
    video_files = sorted([f for f in video_dir.iterdir() if f.suffix.lower() in [".avi", ".mp4"]])

    print(f"Found {len(video_files)} videos in {video_dir}")

    for idx, video_path in enumerate(video_files, start=1):
        # create folder name like vid01, vid02, ...
        vid_name = f"vid{idx:02d}"
        out_dir = out_root / vid_name
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing {video_path.name}  -->  {out_dir}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"  [!] Could not open video {video_path}")
            continue

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break  # no more frames

            # resize to 224x224 (can change later if needed)
            frame = cv2.resize(frame, (224, 224))

            # file name: 00001.png, 00002.png, ...
            frame_filename = f"{frame_idx + 1:05d}.png"
            frame_path = out_dir / frame_filename

            cv2.imwrite(str(frame_path), frame)
            frame_idx += 1

            if frame_idx % 50 == 0:
                print(f"  Saved {frame_idx} frames...", end="\r")

        cap.release()
        print(f"  Done. Total frames: {frame_idx}")


def main():
    # base directory = project root / this_file/../..
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    # your folders based on screenshots
    avenue_raw = data_dir / "C:/Users/saura/video_anomaly_avenue/data/Avenue_raw"
    train_videos_dir = avenue_raw / "C:/Users/saura/video_anomaly_avenue/data/Avenue_raw/Avenue Dataset/training_videos"
    test_videos_dir = avenue_raw / "C:/Users/saura/video_anomaly_avenue/data/Avenue_raw/Avenue Dataset/testing_videos"

    # where we will store frames (Option A structure)
    frames_root = data_dir / "C:/Users/saura/video_anomaly_avenue/data/frames"
    train_frames_dir = frames_root / "C:/Users/saura/video_anomaly_avenue/data/frames/train"
    test_frames_dir = frames_root / "C:/Users/saura/video_anomaly_avenue/data/frames/test"

    print("=== Extracting TRAINING videos ===")
    extract_frames_from_videos(train_videos_dir, train_frames_dir)

    print("\n=== Extracting TESTING videos ===")
    extract_frames_from_videos(test_videos_dir, test_frames_dir)

    print("\nAll done!")


if __name__ == "__main__":
    main()
