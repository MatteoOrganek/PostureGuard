import math  # For angle calculations
import numpy as np
import mediapipe as mp  # Used for the landmark names

# Names for all 33 pose points
LM = mp.solutions.pose.PoseLandmark

# Use upper-body landmarks to make the 14 posture features
# Keep this order the same in the app and training code
FEATURES = [
    "neck_ratio", "nose_drop", "shoulder_tilt", "head_tilt", "fwd_z",
    "eye_tilt", "head_offset_x", "head_pitch", "mouth_drop", "nose_z",
    "ear_width", "shoulder_width", "elbow_drop_l", "elbow_drop_r",
]
POSTURE_CLASSES = ("good", "slouching", "forward_head", "uneven_shoulders")
# Use this when an elbow is not visible
ELBOW_DEFAULT = 1.5

# Find the angle between two points and the horizontal
def _angle(a, b):
    # Convert to degrees
    d = math.degrees(math.atan2(a[1] - b[1], a[0] - b[0]))
    # Keep the angle between -90 and 90
    return (d + 90) % 180 - 90


def extract_features(lm, w, h, min_vis=0.5):
    # Turn the visible landmarks into numbers, or return None
    # Short helper for getting a landmark
    g = lambda n: lm[n.value]
    # Get the shoulders, ears, and nose
    ls, rs, le, re, no = (
        g(n) for n in (LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_EAR, LM.RIGHT_EAR, LM.NOSE)
    )
    # Skip if a needed landmark is too faint
    if min(p.visibility for p in (ls, rs, le, re, no)) < min_vis:
        return None
    # Change normalised coordinates to pixels
    xy = lambda p: np.array([p.x * w, p.y * h])
    sw = np.linalg.norm(xy(ls) - xy(rs))  # Use shoulder width as a scale
    # Skip if shoulders are basically on top of each other
    if sw < 1e-6:
        return None
    # Midpoints for the shoulders and ears
    sm, em = (xy(ls) + xy(rs)) / 2, (xy(le) + xy(re)) / 2
    # Midpoint of the mouth
    mouth = (xy(g(LM.MOUTH_LEFT)) + xy(g(LM.MOUTH_RIGHT))) / 2
    # Average shoulder depth
    zs = (ls.z + rs.z) / 2

    # How far each elbow is below its shoulder
    def elbow_drop(el, sh):
        return (xy(el)[1] - xy(sh)[1]) / sw if el.visibility >= 0.4 else ELBOW_DEFAULT

    # Return the 14 features in the same order as FEATURES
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
