import argparse  # Command-line options
import math  # Angle maths
from pathlib import Path  # Folder paths
import re  # Clean folder names

import cv2  # Read images
import mediapipe as mp
import numpy as np
import pandas as pd

# MediaPipe landmark names
LM = mp.solutions.pose.PoseLandmark

# Make posture features from upper-body landmarks
# Keep these 14 features in the same order as features.py
FEATURES = [
    "neck_ratio", "nose_drop", "shoulder_tilt", "head_tilt", "fwd_z",
    "eye_tilt", "head_offset_x", "head_pitch", "mouth_drop", "nose_z",
    "ear_width", "shoulder_width", "elbow_drop_l", "elbow_drop_r",
]
# Use this if an elbow is off-screen
ELBOW_DEFAULT = 1.5

# Accepted image file types
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Map Roboflow folders to our posture labels
DEFAULT_LABEL_MAP = {
    "looks_good": "good",
    "sit_up_straight": "slouching",
    "straighten_head": "forward_head",
}


# Turn a folder name into a clean label
def normalize_label_name(raw_label: str, keep_raw: bool = False) -> str:
    # Replace punctuation and spaces with underscores
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw_label.strip().lower()).strip("_")
    # Keep the cleaned label if raw labels are requested
    if keep_raw:
        return cleaned
    # Map known folders and keep unknown names cleaned
    return DEFAULT_LABEL_MAP.get(cleaned, cleaned)


# Use the same angle code as features.py
def _angle(a, b):
    d = math.degrees(math.atan2(a[1] - b[1], a[0] - b[0]))
    return (d + 90) % 180 - 90


# Extract features like features.py
def extract_features(lm, w, h, min_vis=0.5):
    # Turn visible landmarks into feature numbers
    g = lambda n: lm[n.value]
    ls, rs, le, re, no = (
        g(n) for n in (LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_EAR, LM.RIGHT_EAR, LM.NOSE)
    )
    if min(p.visibility for p in (ls, rs, le, re, no)) < min_vis:
        return None
    xy = lambda p: np.array([p.x * w, p.y * h])
    sw = np.linalg.norm(xy(ls) - xy(rs))  # Shoulder width is our scale
    # Skip if the shoulders are too close together
    if sw < 1:
        return None
    sm, em = (xy(ls) + xy(rs)) / 2, (xy(le) + xy(re)) / 2
    mouth = (xy(g(LM.MOUTH_LEFT)) + xy(g(LM.MOUTH_RIGHT))) / 2
    zs = (ls.z + rs.z) / 2

    def elbow_drop(el, sh):
        return (xy(el)[1] - xy(sh)[1]) / sw if el.visibility >= 0.4 else ELBOW_DEFAULT

    # Return 14 features in the FEATURES order
    return np.array([
        (sm[1] - em[1]) / sw,
        (sm[1] - xy(no)[1]) / sw,
        _angle(xy(ls), xy(rs)),
        _angle(xy(le), xy(re)),
        (zs - (le.z + re.z) / 2) * w / sw,
        _angle(xy(g(LM.LEFT_EYE)), xy(g(LM.RIGHT_EYE))),
        (xy(no)[0] - sm[0]) / sw,
        (xy(no)[1] - em[1]) / sw,
        (sm[1] - mouth[1]) / sw,
        (zs - no.z) * w / sw,
        np.linalg.norm(xy(le) - xy(re)) / sw,
        sw / w,
        elbow_drop(g(LM.LEFT_ELBOW), ls),
        elbow_drop(g(LM.RIGHT_ELBOW), rs),
    ], dtype=np.float32)


def collect_samples(dataset_dir: Path, keep_raw_labels: bool = False) -> list[tuple[str, str, str, Path]]:
    """
    Walks <dataset_dir>/<split>/<class_folder>/<image> across train, valid, and test.
    Returns list of (split, label, raw_class_name, image_path).
    """
    # Store split, label, folder name, and image path
    samples = []
    # Use normal Roboflow split names
    splits = ["train", "valid", "val", "test"]
    # Find split folders inside the dataset
    split_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name.lower() in splits]

    # Go through each split
    for sdir in sorted(split_dirs):
        split_name = sdir.name.lower()
        # Go through each posture folder
        for cdir in sorted(d for d in sdir.iterdir() if d.is_dir()):
            # Keep the original folder name
            raw_name = cdir.name
            label = normalize_label_name(raw_name, keep_raw=keep_raw_labels)
            # Check every file in the folder
            for img_path in sorted(cdir.rglob("*")):
                # Skip files that are not images
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    samples.append((split_name, label, raw_name, img_path))

    return samples


# Process all images and return a table
def process_dataset(
    dataset_dir: Path,
    min_vis: float = 0.5,
    keep_raw_labels: bool = False,
) -> pd.DataFrame:
    # Find every image
    samples = collect_samples(dataset_dir, keep_raw_labels=keep_raw_labels)
    rows = []
    # Count skipped images
    skipped_no_pose = 0
    skipped_vis = 0

    mp_pose = mp.solutions.pose
    # Treat each image on its own using the medium model
    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
    ) as pose:
        for split_name, label, raw_name, img_path in samples:
            # Print the image being processed
            print(split_name, label, raw_name, img_path)
            # OpenCV uses BGR colours
            bgr = cv2.imread(str(img_path))
            # Skip broken or unreadable images
            if bgr is None:
                continue

            # Get the image size
            h, w = bgr.shape[:2]
            # Convert BGR to RGB
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Find pose landmarks
            results = pose.process(rgb)

            # Skip if no person is found
            if not results.pose_landmarks:
                skipped_no_pose += 1
                continue

            # Get the 14 posture features
            feats = extract_features(results.pose_landmarks.landmark, w=w, h=h, min_vis=min_vis)
            # Skip if key landmarks are not visible
            if feats is None:
                skipped_vis += 1
                continue
            # Skip rows with bad numbers
            if not np.all(np.isfinite(feats)):
                continue

            # Build a CSV row
            rec = dict(zip(FEATURES, feats))
            rec["label"] = label
            rec["raw_label"] = raw_name
            rec["split"] = split_name
            # The train, valid, and test folders act as session groups
            rec["session"] = f"roboflow_v4_{split_name}"
            rec["image_path"] = str(img_path)
            rows.append(rec)

    print(
        # Print a quick summary
        f"Scanned {len(samples)} images | Saved {len(rows)} | "
        f"No pose: {skipped_no_pose} | Low visibility/scale: {skipped_vis}"
    )
    return pd.DataFrame(rows)


def main():
    # Read command-line options
    parser = argparse.ArgumentParser(description="Preprocess posture_correction_v4.v1i.folder with MediaPipe.")
    # Set the main dataset folder
    parser.add_argument("--data-dir", type=str, default="data/posture_correction_v4.v1i.folder")
    # Set the output CSV path
    parser.add_argument("--output", type=str, default="posture_correction_v4_processed.csv")
    parser.add_argument("--min-vis", type=float, default=0.5)  # Minimum visibility
    parser.add_argument(
        "--keep-raw-labels",
        action="store_true",
        help="Keep 'looks_good', 'sit_up_straight', and 'straighten_head' instead of mapping them to posture labels.",
    )
    args = parser.parse_args()

    # Run the preprocessing
    df = process_dataset(
        Path(args.data_dir),
        min_vis=args.min_vis,
        keep_raw_labels=args.keep_raw_labels,
    )
    df.to_csv(args.output, index=False)  # Save the CSV
    # Show counts for each label and split
    if not df.empty:
        print("\nCounts by split and label:")
        print(pd.crosstab(df["split"], df["label"]))


if __name__ == "__main__":
    main()
