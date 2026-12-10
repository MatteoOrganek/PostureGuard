import argparse  # cli args
import math  # for the angle maths
from pathlib import Path  # folder walking
import re  # regex to clean up the folder names

import cv2  # cv2 reads the image files
import mediapipe as mp
import numpy as np
import pandas as pd

# pose landmark enum
LM = mp.solutions.pose.PoseLandmark

# MediaPipe upper-body landmarks -> scale-invariant posture features (no hips needed).
# same 14 feats as features.py. its copy pasted so keep them in sync!!
FEATURES = [
    "neck_ratio", "nose_drop", "shoulder_tilt", "head_tilt", "fwd_z",
    "eye_tilt", "head_offset_x", "head_pitch", "mouth_drop", "nose_z",
    "ear_width", "shoulder_width", "elbow_drop_l", "elbow_drop_r",
]
# used when an elbow is out of frame
ELBOW_DEFAULT = 1.5

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}  # only these file types count as imgs

# Matches the exact folders inside train / valid / test:
#   "looks good"      -> "looks_good"
#   "sit up straight" -> "sit_up_straight"
#   "straighten head" -> "straighten_head"
# folder name (after cleaning) -> canonical posture label. skipped if --keep-raw-labels
DEFAULT_LABEL_MAP = {
    "looks_good": "good",
    "sit_up_straight": "slouching",
    "straighten_head": "forward_head",
}


# folder name -> clean snake_case label
def normalize_label_name(raw_label: str, keep_raw: bool = False) -> str:
    # lowercase, any run of non-alnum chars -> '_', strip the edges (looks good -> looks_good)
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw_label.strip().lower()).strip("_")
    # keep_raw = skip the merge map
    if keep_raw:
        return cleaned
    # mapped name, or the cleaned name if its not in the map
    return DEFAULT_LABEL_MAP.get(cleaned, cleaned)


# same as in features.py
def _angle(a, b):
    d = math.degrees(math.atan2(a[1] - b[1], a[0] - b[0]))
    return (d + 90) % 180 - 90


# dup of the features.py version (only diff is the sw thresh). better to just import it from there
def extract_features(lm, w, h, min_vis=0.5):
    # Landmarks -> feature vector, or None if nose/ears/shoulders aren't visible.
    g = lambda n: lm[n.value]
    ls, rs, le, re, no = (
        g(n) for n in (LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_EAR, LM.RIGHT_EAR, LM.NOSE)
    )
    if min(p.visibility for p in (ls, rs, le, re, no)) < min_vis:
        return None
    xy = lambda p: np.array([p.x * w, p.y * h])
    sw = np.linalg.norm(xy(ls) - xy(rs))  # shoulder width (px) = scale reference
    # less than 1 px = bad. (features.py uses 1e-6, prob because zenodo coords are 0-1)
    if sw < 1:
        return None
    sm, em = (xy(ls) + xy(rs)) / 2, (xy(le) + xy(re)) / 2
    mouth = (xy(g(LM.MOUTH_LEFT)) + xy(g(LM.MOUTH_RIGHT))) / 2
    zs = (ls.z + rs.z) / 2

    def elbow_drop(el, sh):
        return (xy(el)[1] - xy(sh)[1]) / sw if el.visibility >= 0.4 else ELBOW_DEFAULT

    # same 14 feats, same order as FEATURES
    return np.array([
        (sm[1] - em[1]) / sw,                                   # neck_ratio
        (sm[1] - xy(no)[1]) / sw,                               # nose_drop
        _angle(xy(ls), xy(rs)),                                 # shoulder_tilt
        _angle(xy(le), xy(re)),                                 # head_tilt
        (zs - (le.z + re.z) / 2) * w / sw,                      # fwd_z
        _angle(xy(g(LM.LEFT_EYE)), xy(g(LM.RIGHT_EYE))),        # eye_tilt
        (xy(no)[0] - sm[0]) / sw,                               # head_offset_x (sideways shift)
        (xy(no)[1] - em[1]) / sw,                               # head_pitch (looking down/up)
        (sm[1] - mouth[1]) / sw,                                # mouth_drop
        (zs - no.z) * w / sw,                                   # nose_z
        np.linalg.norm(xy(le) - xy(re)) / sw,                   # ear_width
        sw / w,                                                 # shoulder_width (leaning toward camera)
        elbow_drop(g(LM.LEFT_ELBOW), ls),                       # elbow_drop_l
        elbow_drop(g(LM.RIGHT_ELBOW), rs),                      # elbow_drop_r
    ], dtype=np.float32)


def collect_samples(dataset_dir: Path, keep_raw_labels: bool = False) -> list[tuple[str, str, str, Path]]:
    """
    Walks <dataset_dir>/<split>/<class_folder>/<image> across train, valid, and test.
    Returns list of (split, label, raw_class_name, image_path).
    """
    # will hold (split, label, raw folder name, path) tuples
    samples = []
    # split folder names we accept (roboflow calls it valid or val)
    splits = ["train", "valid", "val", "test"]
    # only look inside those split folders
    split_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name.lower() in splits]

    # each split folder
    for sdir in sorted(split_dirs):
        split_name = sdir.name.lower()
        # each class folder inside it (looks good / sit up straight / ...)
        for cdir in sorted(d for d in sdir.iterdir() if d.is_dir()):
            # keep the original folder name too (train_model.py uses it as raw_label)
            raw_name = cdir.name
            label = normalize_label_name(raw_name, keep_raw=keep_raw_labels)
            # every file under the class folder (rglob = recursive)
            for img_path in sorted(cdir.rglob("*")):
                # imgs only
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    samples.append((split_name, label, raw_name, img_path))

    return samples


# main worker: walks the dataset, runs mediapipe on every img, returns a dataframe
def process_dataset(
    dataset_dir: Path,
    min_vis: float = 0.5,
    keep_raw_labels: bool = False,
) -> pd.DataFrame:
    # list every image 1st
    samples = collect_samples(dataset_dir, keep_raw_labels=keep_raw_labels)
    rows = []
    # counters for the summary print at the end
    skipped_no_pose = 0
    skipped_vis = 0

    mp_pose = mp.solutions.pose
    # static_image_mode = every img is treated on its own (not video). complexity 1 = mid size model
    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
    ) as pose:
        for split_name, label, raw_name, img_path in samples:
            # progress print (spammy for 4k+ imgs lol)
            print(split_name, label, raw_name, img_path)
            # opencv loads as BGR
            bgr = cv2.imread(str(img_path))
            # unreadable / corrupt img -> skip
            if bgr is None:
                continue

            # img size, needed for the pixel maths
            h, w = bgr.shape[:2]
            # mediapipe wants RGB
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # run the pose detection
            results = pose.process(rgb)

            # no person found
            if not results.pose_landmarks:
                skipped_no_pose += 1
                continue

            # landmarks -> the 14 feats
            feats = extract_features(results.pose_landmarks.landmark, w=w, h=h, min_vis=min_vis)
            # found a person but shoulders / ears / nose arent visible enough
            if feats is None:
                skipped_vis += 1
                continue
            # NaN / inf guard
            if not np.all(np.isfinite(feats)):
                continue

            # build the csv row: feats + label info + split + img path
            rec = dict(zip(FEATURES, feats))
            rec["label"] = label
            rec["raw_label"] = raw_name
            rec["split"] = split_name
            # !! only 3 distinct 'sessions' (train / valid / test), so the group CV in the train scripts
            # never kicks in (needs >= 5) -> random row split, and neighbour video frames leak into the test folds.
            # better: group by frame-number block, e.g. extract0876 -> 'extract_8'
            rec["session"] = f"roboflow_v4_{split_name}"
            rec["image_path"] = str(img_path)
            rows.append(rec)

    print(
        # summary of how many imgs made it through each filter
        f"Scanned {len(samples)} images | Saved {len(rows)} | "
        f"No pose: {skipped_no_pose} | Low visibility/scale: {skipped_vis}"
    )
    return pd.DataFrame(rows)


def main():
    # cli options
    parser = argparse.ArgumentParser(description="Preprocess posture_correction_v4.v1i.folder with MediaPipe.")
    # root folder that has the train / valid / test subfolders
    parser.add_argument("--data-dir", type=str, default="data/posture_correction_v4.v1i.folder")
    # output csv. train_model.py looks for it in data/, so move it there (or change the path)
    parser.add_argument("--output", type=str, default="posture_correction_v4_processed.csv")
    parser.add_argument("--min-vis", type=float, default=0.5)  # min landmark visibility to count as 'seen'
    parser.add_argument(
        "--keep-raw-labels",
        action="store_true",
        help="Keep 'looks_good', 'sit_up_straight', and 'straighten_head' instead of mapping them to posture labels.",
    )
    args = parser.parse_args()

    # do the heavy lifting (slow, runs mediapipe on every img)
    df = process_dataset(
        Path(args.data_dir),
        min_vis=args.min_vis,
        keep_raw_labels=args.keep_raw_labels,
    )
    df.to_csv(args.output, index=False)  # save it
    # quick sanity table: how many of each label in each split
    if not df.empty:
        print("\nCounts by split and label:")
        print(pd.crosstab(df["split"], df["label"]))


if __name__ == "__main__":
    main()