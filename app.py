# std libs: cli args, csv logging, os stuff, popups, threads, timing
import argparse
import csv
import os
import platform
import subprocess
import threading
import time
import warnings

import cv2  # opencv = webcam + drawing on the frame
import numpy as np  # np for the smoothing + calib avg
from classifier import RuleClassifier, load_trained_classifier, select_best_deep_model  # classifier helpers
from features import FEATURES, extract_features  # feat names + fn that makes the 14 numbers

# Silence MediaPipe / TFLite / protobuf error logging.
# silence the noisy mediapipe/tf logs (setdefault = dont override if already set)
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# hide the protobuf GetPrototype warning spam
warnings.filterwarnings("ignore", message=r".*GetPrototype.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"google\.protobuf.*")
try:
    # mute absl logs too. try/except because absl might not be installed
    import absl.logging as _absl
    _absl.set_verbosity(_absl.ERROR)
    _absl._warn_preinit_stderr = 0
except Exception:
    pass

# imported AFTER the log stuff on purpose, else the env vars dont work
import mediapipe as mp

# window title (also used later to chk if the user closed the window)
WIN = "PostureGuard"
# session id = start time. saved w/ every row so you can group by session later
SESSION = time.strftime("%Y%m%d-%H%M%S")
# keyboard key -> label for collect mode
LABEL_KEYS = {ord("g"): "good", ord("s"): "slouching", ord("f"): "forward_head", ord("u"): "uneven_shoulders"}
# popup text for each bad posture type
MESSAGES = {
    "slouching": "You're slouching. Sit back and lift your chest.",
    "forward_head": "Your head is drifting forward. Tuck your chin gently.",
    "uneven_shoulders": "You're leaning or your shoulders are uneven. Sit level.",
}
# labels that count as fine -> no alert timer
NEUTRAL = ("good", "upright", "no_person", "calibrating", "collecting")
# landmark ids to draw (face + shoulders + arms, no legs)
UPPER = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
# pairs of landmark ids that get a line between them (skeleton)
LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (7, 8), (2, 5), (9, 10), (7, 11), (8, 12)]


# does the actual popup. 1st try plyer, else fallbacks below
def _notify(title, msg, icon):
    try:
        # imported in here so the app still runs if plyer isnt installed
        from plyer import notification
        # args for plyer
        kw = dict(title=title, message=msg, app_name="PostureGuard", timeout=8)
        if icon:
            # only add the icon if we found the file
            kw["app_icon"] = icon
        notification.notify(**kw)
    # plyer broke / missing -> fallback
    except Exception:
        # mac -> osascript popup
        if platform.system() == "Darwin":
            subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "{title}"'])
        else:
            # anything else just prints to the console
            print(f"[NOTIFY] {title}: {msg}")


# wrapper: print + send popup on a bg thread so the cam loop doesnt freeze
def notify(title, msg, icon=None):
    print(f"[ALERT] {msg}")
    # daemon=True so it wont block exit
    threading.Thread(target=_notify, args=(title, msg, icon), daemon=True).start()


# append 1 row (14 feats + label + session) to the csv
def log_sample(path, feats, label):
    # make the folder if missing ('or .' covers a bare filename)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # header only needed if the file is brand new
    new = not os.path.exists(path)
    # 'a' = append, dont wipe old data
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            # header row
            w.writerow(FEATURES + ["label", "session"])
        # data row (floats so no numpy types in the csv)
        w.writerow([*map(float, feats), label, SESSION])


# draws the skeleton on the preview
def draw_upper(frame, lm, w, h):
    # landmark (0-1 normalised) -> pixel coords
    pt = lambda i: (int(lm[i].x * w), int(lm[i].y * h))
    # only draw pts mediapipe is >50% sure about
    ok = lambda i: lm[i].visibility > 0.5
    # lines 1st so the dots end up on top
    for a, b in LINKS:
        if ok(a) and ok(b):
            cv2.line(frame, pt(a), pt(b), (180, 190, 86), 2, cv2.LINE_AA)
    # then the teal dots
    for i in UPPER:
        if ok(i):
            cv2.circle(frame, pt(i), 4, (112, 213, 165), -1, cv2.LINE_AA)


# draws a translucent rounded card on the camera preview
def draw_panel(frame, box, color=(19, 34, 31), alpha=0.82, radius=12):
    x1, y1, x2, y2 = box
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for x, y in ((x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                 (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)):
        cv2.circle(overlay, (x, y), radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# draws the status cards and controls over the live camera preview
def draw_hud(frame, canvas, label, bad_since, now, model_name, votes, rec_label, rec_n):
    h, w = frame.shape[:2]
    green = (112, 213, 165)
    amber = (86, 190, 239)
    red = (104, 119, 239)
    canvas.delete("hud")

    def text(value, x, y, color, size=11, bold=False, anchor="w"):
        weight = "bold" if bold else "normal"
        canvas.create_text(
            x, y, text=value, anchor=anchor, fill=color,
            font=("Segoe UI", size, weight), tags="hud",
        )

    # top bar: app name on the left, processing mode on the right
    draw_panel(frame, (12, 12, w - 12, 68), alpha=0.84, radius=13)
    cv2.circle(frame, (34, 39), 7, green, -1, cv2.LINE_AA)
    cv2.circle(frame, (34, 39), 11, (73, 100, 91), 1, cv2.LINE_AA)
    text("POSTUREGUARD", 54, 31, "#f4f7f1", 16, True)
    text("LIVE POSTURE MONITOR", 54, 51, "#babfb1", 10)
    mode = "DATA COLLECTION" if model_name == "COLLECT MODE" else (
        "RULE BASED" if model_name == "RULE BASED" else "ON-DEVICE MODEL"
    )
    mode_width = 170 if w >= 560 else 132
    if w < 450:
        mode, mode_width = "LOCAL", 78
    mode_x = max(220, w - mode_width - 26)
    draw_panel(frame, (mode_x, 27, w - 26, 53), color=(39, 61, 54), alpha=0.95, radius=9)
    text(mode, mode_x + 10, 40, "#a5d570", 10, True)

    # status card: show a clear, calm summary instead of large warning text
    status_text = {
        "good": "LOOKING GOOD",
        "no_person": "STEP INTO VIEW",
        "calibrating": "CALIBRATING",
        "collecting": "DATA COLLECTION",
    }.get(label, "POSTURE CHECK")
    accent = green if label == "good" else amber if label in NEUTRAL else red
    detail = MESSAGES.get(label, "Keep your head and shoulders in view.")
    if label == "calibrating":
        detail = "Sit comfortably upright for a few seconds."
    elif label == "collecting":
        detail = "Choose a posture label to start recording."
    elif bad_since:
        detail = f"Check in with your posture - {now - bad_since:.0f}s"

    draw_panel(frame, (12, 82, 300, 174), alpha=0.88, radius=13)
    cv2.rectangle(frame, (12, 99), (15, 157), accent, -1)
    cv2.circle(frame, (32, 107), 4, accent, -1, cv2.LINE_AA)
    accent_hex = "#a5d570" if accent == green else "#efbe56" if accent == amber else "#ef7768"
    text(status_text, 44, 107, "#f4f7f1", 13, True)
    text(detail[:35], 28, 139, "#babfb1", 10)
    if bad_since:
        text(f"{now - bad_since:.0f}s", 253, 107, accent_hex, 11, True)

    # model votes stay visible, but are grouped into a compact card
    if votes and w >= 520:
        visible_votes = list(votes.items())[:4]
        card_height = 30 + 18 * len(visible_votes)
        draw_panel(frame, (w - 190, 82, w - 12, 82 + card_height), alpha=0.82, radius=11)
        text("MODEL SIGNALS", w - 176, 98, "#babfb1", 9, True)
        for i, (name, vote) in enumerate(visible_votes):
            text(f"{str(name)[:13]}  {str(vote)[:8]}", w - 176, 119 + 18 * i, "#f4f7f1", 10)

    # footer: recording state and the original keyboard shortcuts
    draw_panel(frame, (12, h - 54, w - 12, h - 12), alpha=0.84, radius=11)
    if rec_label:
        # red REC indicator while recording
        cv2.circle(frame, (31, h - 33), 4, red, -1, cv2.LINE_AA)
        text(f"REC  {rec_label.upper()}  ({rec_n})", 44, h - 33, "#f4f7f1", 10, True)
        if w >= 520:
            text("Q  QUIT   C  RECALIBRATE   SPACE  STOP", 220, h - 33, "#babfb1", 10)
    else:
        controls = "Q  QUIT     C  RECALIBRATE     G/S/F/U  LABEL     SPACE  STOP"
        if w < 500:
            controls = "Q QUIT   C RESET   G/S/F/U   SPACE"
        text(controls, 32, h - 33, "#babfb1", 10)


# maps roboflow style names (what the sklearn model was trained on) to the app's names
def normalize_raw_label(label: str) -> str:
    normalized = label.strip().lower().replace("_", " ")
    if normalized in ("looks good", "upright", "good"):
        return "good"
    if normalized in ("sit up straight", "slouching"):
        return "slouching"
    if normalized in ("straighten head", "forward head"):
        return "forward_head"
    return label


def main():
    # cli options
    ap = argparse.ArgumentParser()
    # which webcam (0 = default)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--hold", type=float, default=10, help="seconds of bad posture before the first alert")
    ap.add_argument("--repeat", type=float, default=45, help="seconds between repeat alerts while posture stays bad")
    # auto selects the deep model with the highest saved validation accuracy
    ap.add_argument("--model", default="auto", help="path, 'auto' for the best deep model, or 'rules'")
    ap.add_argument("--data", default="data/posture_samples.csv")
    ap.add_argument("--icon", default="assets/icon.ico", help="notification icon (.ico on Windows)")
    ap.add_argument("--complexity", type=int, default=0, choices=[0, 1, 2], help="MediaPipe model size")
    ap.add_argument("--collect", action="store_true", help="data-collection mode: no model, no alerts")
    # headless mode, no window
    ap.add_argument("--no-preview", action="store_true")
    a = ap.parse_args()

    model_path, auto_score = a.model, None
    rule_mode = a.model.lower() == "rules"
    if not a.collect and not rule_mode:
        if a.model.lower() == "auto":
            try:
                model_path, auto_score = select_best_deep_model()
            except (FileNotFoundError, RuntimeError, ValueError) as exc:
                ap.error(str(exc))
        elif not os.path.isfile(model_path):
            ap.error(f"Model file not found: {model_path}")

    # only use the icon if the file is really there
    icon = os.path.abspath(a.icon) if os.path.exists(a.icon) else None
    # open the webcam
    cap = cv2.VideoCapture(a.camera)
    # no cam -> bail early
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam")
    # ask for a sharper camera mode when the webcam supports it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    # mediapipe pose model. 0.5 = min confidence for detect + tracking
    pose = mp.solutions.pose.Pose(
        model_complexity=a.complexity,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    # collect mode skips classification; otherwise use the selected trained model
    use_ml = not a.collect and not rule_mode
    clf = None if a.collect else RuleClassifier() if rule_mode else load_trained_classifier(model_path)
    # just tells you which mode ur in
    if a.collect:
        print("COLLECT MODE: g/s/f/u toggle recording good/slouching/forward_head/uneven_shoulders, space stops.")
    elif auto_score is not None:
        print(f"Auto-selected deep model: {model_path} (validation accuracy: {auto_score:.2%})")
    elif rule_mode:
        print("Using rule-based classifier")
    else:
        print(f"Using trained model: {model_path}")

    # state vars: smoothed feats, when bad posture started, last alert time, current label
    smooth, bad_since, last_alert, label = None, None, 0.0, "no_person"
    # recording state: which label, rows saved, time of last save
    rec_label, rec_n, last_rec = None, 0, 0.0
    # rule based needs 5s calibration at the start (sit upright). ML mode skips it
    calib, calib_end = [], (time.time() + 5 if clf is not None and not use_ml else 0)
    root = canvas = video_item = None
    photo = None
    window_open, pending_key = True, 255

    def on_key(event):
        nonlocal pending_key
        key = event.keysym.lower()
        if key == "space":
            pending_key = 32
        elif len(key) == 1:
            pending_key = ord(key)

    def close_window():
        nonlocal window_open
        window_open = False

    try:
        # main loop, 1 iteration = 1 cam frame
        while True:
            # grab a frame
            ok, frame = cap.read()
            # cam died -> stop
            if not ok:
                break
            # frame size, features need it for the pixel maths
            h, w = frame.shape[:2]
            if not a.no_preview and root is None:
                import tkinter as tk
                from PIL import Image, ImageTk

                scale = min(1.0, 1280 / w, 900 / h)
                display_w, display_h = int(w * scale), int(h * scale)
                root = tk.Tk()
                root.title(WIN)
                root.configure(bg="#10120b")
                root.geometry(f"{display_w}x{display_h}")
                if icon:
                    icon_photo = ImageTk.PhotoImage(Image.open(icon).convert("RGBA"))
                    root.iconphoto(True, icon_photo)
                    root.icon_image = icon_photo
                canvas = tk.Canvas(root, bg="#08090d", highlightthickness=0)
                canvas.pack(fill=tk.BOTH, expand=True)
                video_item = canvas.create_image(0, 0, anchor="nw", tags="video")
                root.bind("<KeyPress>", on_key)
                root.protocol("WM_DELETE_WINDOW", close_window)
                root.update_idletasks()
                print(f"Camera resolution: {w}x{h}")
            # mediapipe wants RGB, opencv gives BGR -> convert 1st
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            # landmarks, or None if no1 is in frame
            lms = res.pose_landmarks.landmark if res.pose_landmarks else None
            # the 14 numbers (None if the key pts arent visible)
            feats = extract_features(lms, w, h) if lms is not None else None
            now = time.time()

            # nobody there -> reset the smoothing too
            if feats is None:
                label, smooth = "no_person", None
            else:
                # moving avg (70% old + 30% new) so the label doesnt flicker every frame
                smooth = feats if smooth is None else 0.7 * smooth + 0.3 * feats
                # collect mode: nothing to predict
                if clf is None:
                    label = "collecting"
                # still calibrating -> just stash the frames
                elif now < calib_end:
                    calib.append(smooth)
                    label = "calibrating"
                else:
                    # calib window just ended -> avg the stashed frames = ur personal 'good' baseline
                    if calib:
                        clf.calibrate(np.mean(calib, axis=0))
                        calib = []
                    # the actual prediction
                    label = clf.predict(smooth)

            # unify names (sklearn model spits out raw folder names)
            label = normalize_raw_label(label)

            # fine posture OR recording -> reset all the alert timers
            if label in NEUTRAL or rec_label:
                bad_since, last_alert = None, 0.0
            else:
                # start the bad timer if its not running yet
                bad_since = bad_since or now
                # alert only if bad for long enough AND not nagged recently
                if now - bad_since >= a.hold and now - last_alert >= a.repeat:
                    # popup w/ the msg + how long its been bad
                    notify("Posture check", f"{MESSAGES.get(label, 'Check your posture.')} ({now - bad_since:.0f}s)",
                           icon)
                    # remember when we nagged
                    last_alert = now

            # recording: save a row ~every 0.3s (every frame = too samey)
            if rec_label and smooth is not None and now - last_rec >= 0.3:
                log_sample(a.data, smooth, rec_label)
                rec_n += 1
                last_rec = now

            # 255 = 'no key' default (headless mode never reads keys)
            key = 255
            # all of this is just drawing the preview window
            if not a.no_preview:
                if lms is not None:
                    draw_upper(frame, lms, w, h)
                display_w = max(1, canvas.winfo_width())
                display_h = max(1, canvas.winfo_height())
                if (display_w, display_h) != (w, h):
                    interpolation = cv2.INTER_AREA if display_w < w or display_h < h else cv2.INTER_LINEAR
                    frame = cv2.resize(frame, (display_w, display_h), interpolation=interpolation)
                # status text and panels are drawn over the video in the Tk canvas
                mode = "COLLECT MODE" if a.collect else "TRAINED MODEL" if use_ml else "RULE BASED"
                draw_hud(frame, canvas, label, bad_since, now, mode,
                         getattr(clf, "last_votes", {}), rec_label, rec_n)
                # key hints are shown in the footer bar
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                canvas.itemconfigure(video_item, image=photo)
                canvas.image = photo
                root.update_idletasks()
                root.update()
                key, pending_key = pending_key, 255
                # user clicked the X -> quit
                if not window_open:
                    break

            # q = quit
            if key == ord("q"):
                break
            # c = redo calibration (rule based only)
            if key == ord("c") and clf is not None and not use_ml:
                calib, calib_end = [], now + 5
                print("Recalibrating - sit upright...")
            # space = stop recording
            if key == 32:
                rec_label = None
            # g/s/f/u = start recording that label, press it again to stop
            elif key in LABEL_KEYS:
                new = LABEL_KEYS[key]
                rec_label, rec_n = (None, 0) if rec_label == new else (new, 0)
    # ctrl+c = quit quietly
    except KeyboardInterrupt:
        pass
    # always free the cam + close windows, even after a crash
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if root is not None:
            root.destroy()


if __name__ == "__main__":
    main()