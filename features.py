import math  # math = degrees / atan2 for the angles
from types import SimpleNamespace  # fake landmark objs (x, y, z, visibility) for csv rows
import numpy as np
import pandas as pd
import mediapipe as mp  # only needed for the landmark enum below

# enum of the 33 pose pts (LM.NOSE etc)
LM = mp.solutions.pose.PoseLandmark

# MediaPipe upper-body landmarks -> scale-invariant posture features (no hips needed).
# the 14 feature names. ORDER MATTERS - scaler, models & app all rely on it
FEATURES = [
    "neck_ratio", "nose_drop", "shoulder_tilt", "head_tilt", "fwd_z",
    "eye_tilt", "head_offset_x", "head_pitch", "mouth_drop", "nose_z",
    "ear_width", "shoulder_width", "elbow_drop_l", "elbow_drop_r",
]
POSTURE_CLASSES = ("good", "slouching", "forward_head", "uneven_shoulders")
# used when an elbow is out of frame
ELBOW_DEFAULT = 1.5  # fake value for when an elbow isnt visible (avoids NaN)

# for the zenodo data: raw code -> our label (any other code gets dropped)
DEFAULT_LABEL_MAP = {
    "TUP": "upright",
    "TLF": "slouching",
}


# return the horizontal angle between a and b, level line = 0 deg
# angle of the line a->b vs horizontal, level = 0 deg
def _angle(a, b):
    # raw angle in deg
    d = math.degrees(math.atan2(a[1] - b[1], a[0] - b[0]))
    # wrap to -90..90 so left/right point order doesnt flip the sign by 180
    return (d + 90) % 180 - 90


def extract_features(lm, w, h, min_vis=0.5):
    # Landmarks -> feature vector, or None if nose/ears/shoulders aren't visible.
    # shortcut: landmark by enum name
    g = lambda n: lm[n.value]
    # left/right shoulder, left/right ear, nose
    ls, rs, le, re, no = (
        g(n) for n in (LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_EAR, LM.RIGHT_EAR, LM.NOSE)
    )
    # any of those not visible enough -> give up on this frame
    if min(p.visibility for p in (ls, rs, le, re, no)) < min_vis:
        return None
    # normalised coords -> pixels
    xy = lambda p: np.array([p.x * w, p.y * h])
    sw = np.linalg.norm(xy(ls) - xy(rs))  # shoulder width (px) = scale reference
    # shoulders basically on top of each other -> cant scale, skip
    # (preprocess.py uses `sw < 1` here, careful w/ that diff)
    if sw < 1e-6:
        return None
    # sm = shoulder midpoint, em = ear midpoint
    sm, em = (xy(ls) + xy(rs)) / 2, (xy(le) + xy(re)) / 2
    # mouth centre
    mouth = (xy(g(LM.MOUTH_LEFT)) + xy(g(LM.MOUTH_RIGHT))) / 2
    # avg shoulder depth (z)
    zs = (ls.z + rs.z) / 2

    # how far the elbow is below the shoulder (in shoulder widths), default if cant see it
    def elbow_drop(el, sh):
        return (xy(el)[1] - xy(sh)[1]) / sw if el.visibility >= 0.4 else ELBOW_DEFAULT

    # the 14 feats, same order as FEATURES. all divided by shoulder width so
    # distance from the cam doesnt matter much
    # neck_ratio / nose_drop: smaller = head sunk toward shoulders (slouch)
    # tilts: angles in deg | fwd_z / nose_z: depth diffs, bigger = head closer to cam than shoulders
    # rest: sideways shift, pitch, mouth, ear / shoulder width, elbows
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


# turns a csv row (zenodo) into fake landmark objs so extract_features can reuse the same code
def row_to_landmarks(row):
    """Convert a flat landmark CSV row into a list of SimpleNamespace landmarks."""
    # 33 landmarks, in LM enum order
    lms = []
    for joint in LM:
        # csv columns look like left_shoulder_x
        name = joint.name.lower()
        # NaN if the col is missing
        x = row.get(f"{name}_x", np.nan)
        y = row.get(f"{name}_y", np.nan)
        z = row.get(f"{name}_z", 0.0)
        vis_col = f"{name}_visibility"
        # use real visibility if the csv has it, else guess: visible if x + y exist
        if vis_col in row and pd.notna(row[vis_col]):
            vis = float(row[vis_col])
        else:
            vis = 1.0 if (pd.notna(x) and pd.notna(y)) else 0.0
        # NaN -> 0.0 so nothing crashes (vis = 0 means extract_features skips it anyway)
        lms.append(SimpleNamespace(
            x=float(x) if pd.notna(x) else 0.0,
            y=float(y) if pd.notna(y) else 0.0,
            z=float(z) if pd.notna(z) else 0.0,
            visibility=vis,
        ))
    return lms


def preprocess_dataframe(
        df: pd.DataFrame,
        w: float = 1.0,
        h: float = 1.0,
        min_vis: float = 0.5,
        label_map: dict[str, str] | None = DEFAULT_LABEL_MAP,
        source_label_col: str = "upperbody_label",
        subject_col: str = "subject",
    ) -> pd.DataFrame:
    """Transform a MultiPosture-style DataFrame into your feature table + label + session."""
    # collects the finished rows
    rows_out = []
    # 1 csv row at a time (slow-ish but fine for ~5k rows)
    for _, row in df.iterrows():
        # original label code, e.g. TUP / TLF
        raw_label = row.get(source_label_col)
        # if a map is given, only keep the classes in it
        if label_map is not None:
            if raw_label not in label_map:
                continue  # drops unmapped classes like TLL, TLR, TLB unless included in label_map
            target_label = label_map[raw_label]
        else:
            target_label = raw_label

        # w = h = 1 because zenodo coords are already 0-1 normalised. angles/ratios might be a bit
        # off vs webcam pixels (aspect ratio isnt 1:1) = possible domain gap
        feats = extract_features(row_to_landmarks(row), w=w, h=h, min_vis=min_vis)
        # skip bad rows (not visible / NaN / inf)
        if feats is None or not np.all(np.isfinite(feats)):
            continue

        # feats + label + subject id (saved as 'session' so youcan group by person later)
        record = dict(zip(FEATURES, feats))
        record["label"] = target_label
        record["session"] = row.get(subject_col, "unknown")
        rows_out.append(record)

    return pd.DataFrame(rows_out)


# quick run: raw zenodo csv -> processed csv
if __name__ == "__main__":
    raw_df = pd.read_csv("data/10.5281.zenodo.14230871.csv")
    processed_df = preprocess_dataframe(raw_df)
    print(processed_df.shape)
    print(processed_df.head())
    output_path = "data/10.5281.zenodo.14230871_processed.csv"
    processed_df.to_csv(output_path, index=False)
    print(f"Saved {len(processed_df)} rows to {output_path}")