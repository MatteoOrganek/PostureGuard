"""PostureGuard bulk data collector.

Saves as many labelled feature rows as possible and writes ONE csv per session
(data/sessions/posture_<timestamp>.csv).

Usage:  python collect_data.py [--camera 0] [--interval 0] [--settle 2] [--complexity 0]
Keys:   g good | s slouching | f forward_head | u uneven_shoulders
        press a label key to start recording, press it again (or space) to stop, q quits
"""
import argparse
import csv
import os
import time
import warnings
from collections import Counter

# silence the noisy mediapipe/tf logs. this HAS to run before mediapipe is imported,
# and features.py imports it, so keep this block above the features import
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore", message=r".*GetPrototype.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"google\.protobuf.*")
try:
    import absl.logging as _absl
    _absl.set_verbosity(_absl.ERROR)
    _absl._warn_preinit_stderr = 0
except Exception:
    pass

import cv2
import mediapipe as mp
from features import FEATURES, LM, extract_features  # same 14 features the app / trainers use

WIN = "PostureGuard - data collection"
# session id = start time, also used in the csv filename
SESSION = time.strftime("%Y%m%d-%H%M%S")
# same keys as app.py's collect mode
LABEL_KEYS = {ord("g"): "good", ord("s"): "slouching", ord("f"): "forward_head",
              ord("u"): "uneven_shoulders"}
# landmarks that extract_features needs to see, used for the min_vis column
KEY_LMS = (LM.NOSE, LM.LEFT_EAR, LM.RIGHT_EAR, LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER)
COLUMNS = FEATURES + ["label", "session", "segment", "frame", "t", "min_vis"]
# landmark ids to draw + skeleton lines (copied from app.py)
UPPER = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (7, 8), (2, 5), (9, 10), (7, 11), (8, 12)]


class SessionWriter:
    """One csv per session. Created on the first row (no empty files if you quit without recording),
    kept open for speed, flushed every `flush_every` rows so a crash loses at most ~1s of data."""

    def __init__(self, path, flush_every=30):
        self.path, self.flush_every = path, flush_every
        self.f = self.w = None
        self.n = 0

    def write(self, row):
        if self.f is None:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            self.f = open(self.path, "x", newline="")  # 'x' = never overwrite an existing session
            self.w = csv.writer(self.f)
            self.w.writerow(COLUMNS)
        self.w.writerow(row)
        self.n += 1
        if self.n % self.flush_every == 0:
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


# tiny helper to write text on the frame
def put(img, text, org, scale=0.6, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2 if scale > 0.7 else 1, cv2.LINE_AA)


# skeleton on the preview (lines first so the dots end up on top)
def draw_upper(frame, lm, w, h):
    pt = lambda i: (int(lm[i].x * w), int(lm[i].y * h))
    ok = lambda i: lm[i].visibility > 0.5
    for a, b in LINKS:
        if ok(a) and ok(b):
            cv2.line(frame, pt(a), pt(b), (255, 200, 0), 2)
    for i in UPPER:
        if ok(i):
            cv2.circle(frame, pt(i), 4, (0, 255, 0), -1)


def main():
    ap = argparse.ArgumentParser(description="Bulk posture data collector (one csv per session).")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out-dir", default="data/sessions", help="folder for the per-session csv files")
    ap.add_argument("--interval", type=float, default=0.0,
                    help="min seconds between saved rows (0 = save every frame = max data)")
    ap.add_argument("--settle", type=float, default=2.0,
                    help="seconds to get back into position after a label key press before saving starts")
    # default 0 matches app.py, so the training data comes from the same pose model the app runs live
    ap.add_argument("--complexity", type=int, default=0, choices=[0, 1, 2], help="MediaPipe model size")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam")
    pose = mp.solutions.pose.Pose(model_complexity=a.complexity,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)

    path = os.path.join(a.out_dir, f"posture_{SESSION}.csv")
    writer = SessionWriter(path)
    counts = Counter()  # rows saved per label this session

    start = prev = time.time()
    frame_i, fps = 0, 0.0
    rec_label, rec_start, rec_n = None, 0.0, 0  # current recording: label, when it began, rows in it
    seg_n, segment, last_save = 0, "", 0.0

    print("COLLECT MODE: g/s/f/u start recording that label (press again or space to stop), q quits.")
    print(f"Saving to {path}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            lms = res.pose_landmarks.landmark if res.pose_landmarks else None
            feats = extract_features(lms, w, h) if lms is not None else None
            now = time.time()
            frame_i += 1
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)  # smoothed fps for the overlay
            prev = now

            # after a key press there's a short settle window so the reach-for-the-keyboard
            # frames don't end up labelled as the posture you're about to hold
            settling = rec_label is not None and now - rec_start < a.settle

            if rec_label and not settling and feats is not None and now - last_save >= a.interval:
                min_vis = min(lms[p.value].visibility for p in KEY_LMS)
                writer.write([*(round(float(v), 6) for v in feats), rec_label, SESSION, segment,
                              frame_i, round(now - start, 3), round(min_vis, 3)])
                counts[rec_label] += 1
                rec_n += 1
                last_save = now

            # ---- preview ----
            if lms is not None:
                draw_upper(frame, lms, w, h)
            if rec_label is None:
                status, color = "IDLE - press g/s/f/u to record", (0, 200, 255)
            elif settling:
                status, color = f"GET READY: {rec_label} in {a.settle - (now - rec_start):.1f}s", (0, 200, 255)
            elif feats is None:
                status, color = f"PAUSED (can't see head/shoulders): {rec_label}", (0, 165, 255)
            else:
                status, color = f"REC {rec_label} ({rec_n})", (0, 0, 255)
            put(frame, status, (10, 30), 0.7, color)
            put(frame, f"{fps:.0f} fps | session total: {writer.n}", (10, 55), 0.5)
            for i, (lbl, n) in enumerate(sorted(counts.items())):
                put(frame, f"{lbl}: {n}", (10, 80 + 18 * i), 0.5, (0, 200, 0))
            put(frame, "q quit | g/s/f/u record (again = stop) | space stop", (10, h - 12), 0.45)
            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:  # space = stop recording
                rec_label = None
            elif key in LABEL_KEYS:
                new = LABEL_KEYS[key]
                if rec_label == new:
                    rec_label = None  # same key again = stop
                else:
                    # new label (or switching label) = new segment
                    seg_n += 1
                    segment = f"{SESSION}_{seg_n:03d}"
                    rec_label, rec_start, rec_n = new, time.time(), 0
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()
        writer.close()

    if writer.n:
        print(f"\nSaved {writer.n} rows -> {path}")
        for lbl, n in sorted(counts.items()):
            print(f"  {lbl}: {n}")
    else:
        print("\nNo rows recorded, so no file was written.")


if __name__ == "__main__":
    main()
