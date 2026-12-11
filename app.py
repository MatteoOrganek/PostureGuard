# Basic Python imports for options, files, popups, and timing
import argparse
import csv
import json
import os
import platform
import random
import subprocess
import threading
import time
import warnings

import cv2  # Webcam and drawing
import numpy as np  # Smoothing and numbers
from classifier import RuleClassifier, load_trained_classifier, select_best_deep_model
from features import FEATURES, extract_features

# Try to keep MediaPipe and TensorFlow logs quiet
# Hide noisy MediaPipe and TensorFlow messages
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# Hide repeated Protocol Buffers warnings
warnings.filterwarnings("ignore", message=r".*GetPrototype.*")
warnings.filterwarnings("ignore", category=UserWarning, module=r"google\.protobuf.*")
try:
    # Lower Abseil logs if it is installed
    import absl.logging as _absl
    _absl.set_verbosity(_absl.ERROR)
    _absl._warn_preinit_stderr = 0
except Exception:
    pass

# Import MediaPipe after setting up the logs
import mediapipe as mp

# Window title used when checking if the app was closed
WIN = "PostureGuard"
# Session ID based on the start time
SESSION = time.strftime("%Y%m%d-%H%M%S")
# Map keys to labels for collection mode
LABEL_KEYS = {ord("g"): "good", ord("s"): "slouching", ord("f"): "forward_head", ord("u"): "uneven_shoulders"}
# Popup text for bad postures
MESSAGES = {
    "slouching": "You're slouching. Sit back and lift your chest.",
    "forward_head": "Your head is drifting forward. Tuck your chin gently.",
    "uneven_shoulders": "You're leaning or your shoulders are uneven. Sit level.",
}
# Labels that are fine, so no alert timer
NEUTRAL = ("good", "upright", "no_person", "calibrating", "collecting")
# Landmarks for the face, shoulders, and arms
UPPER = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
# Pairs of landmarks used for skeleton lines
LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (7, 8), (2, 5), (9, 10), (7, 11), (8, 12)]


ALERT_DIR = os.path.join("assets", "alerts")
_last_pick = {}  # Track the last alert used for each label


def pick_alert(label):
    """Random spoken variation for this label -> (text, wav_path), or (None, None)."""
    try:
        with open(os.path.join(ALERT_DIR, "alerts.json"), encoding="utf-8") as f:
            options = json.load(f).get(label, [])
    except (OSError, ValueError):
        return None, None
    if not options:
        return None, None
    fresh = [o for o in options if o["file"] != _last_pick.get(label)] or options
    pick = random.choice(fresh)
    _last_pick[label] = pick["file"]
    return pick["text"], os.path.abspath(os.path.join(ALERT_DIR, pick["file"]))


def play_alert_sound(path):
    if not path or not os.path.isfile(path):
        return  # No sound file, so stay silent
    system = platform.system()
    if system == "Windows":
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME)  # Only block the alert thread
    elif system == "Darwin":
        subprocess.run(["afplay", path])
    else:
        subprocess.run(["aplay", "-q", path])


# Show a desktop notification
def _notify(title, msg, icon):
    try:
        # Import here so missing Plyer does not break the app
        from plyer import notification
        # Set up notification arguments
        kw = dict(title=title, message=msg, app_name="PostureGuard", timeout=8)
        if icon:
            # Add an icon if the file exists
            kw["app_icon"] = icon
        notification.notify(**kw)
    # Fall back if Plyer is missing or fails
    except Exception:
        # Use AppleScript on Mac
        if platform.system() == "Darwin":
            subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "{title}"'])
        else:
            # Print on systems without a popup fallback
            print(f"[NOTIFY] {title}: {msg}")

# Print and send alerts on background threads
def notify(title, msg, icon=None, wav=None):
    print(f"[ALERT] {msg}")
    threading.Thread(target=_notify, args=(title, msg, icon), daemon=True).start()
    if wav:
        threading.Thread(target=play_alert_sound, args=(wav,), daemon=True).start()


# Add one data row to the CSV
def log_sample(path, feats, label):
    # Make the folder if needed
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # Add a header only for a new file
    new = not os.path.exists(path)
    # Append, do not overwrite old data
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            # Write the header
            w.writerow(FEATURES + ["label", "session"])
        # Write the numbers and label
        w.writerow([*map(float, feats), label, SESSION])


# Draw the skeleton
def draw_upper(frame, lm, w, h):
    # Convert landmark positions to pixels
    pt = lambda i: (int(lm[i].x * w), int(lm[i].y * h))
    # Draw landmarks with over 50 percent visibility
    ok = lambda i: lm[i].visibility > 0.5
    # Draw lines first, then dots
    for a, b in LINKS:
        if ok(a) and ok(b):
            cv2.line(frame, pt(a), pt(b), (180, 190, 86), 2, cv2.LINE_AA)
    # Draw the dots
    for i in UPPER:
        if ok(i):
            cv2.circle(frame, pt(i), 4, (112, 213, 165), -1, cv2.LINE_AA)


# Draw a see-through rounded card
def draw_panel(frame, box, color=(19, 34, 31), alpha=0.82, radius=12):
    x1, y1, x2, y2 = box
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for x, y in ((x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                 (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)):
        cv2.circle(overlay, (x, y), radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# Draw the status cards over the camera preview
def draw_hud(frame, canvas, label, bad_since, now, model_name, votes, rec_label, rec_n, show_ml_label=False):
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

    # Draw the app name and mode at the top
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

    # Show the posture status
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
    if show_ml_label and label not in ("no_person", "calibrating"):
        text(f"{label.upper().replace('_', ' ')}", 28, 158, accent_hex, 9, True)
    if bad_since:
        text(f"{now - bad_since:.0f}s", 253, 107, accent_hex, 11, True)

    # Display model votes
    if votes and w >= 520:
        visible_votes = list(votes.items())[:4]
        card_height = 30 + 18 * len(visible_votes)
        draw_panel(frame, (w - 190, 82, w - 12, 82 + card_height), alpha=0.82, radius=11)
        text("MODEL SIGNALS", w - 176, 98, "#babfb1", 9, True)
        for i, (name, vote) in enumerate(visible_votes):
            text(f"{str(name)[:13]}  {str(vote)[:8]}", w - 176, 119 + 18 * i, "#f4f7f1", 10)

    # Show recording state and shortcuts
    draw_panel(frame, (12, h - 54, w - 12, h - 12), alpha=0.84, radius=11)
    if rec_label:
        # Red recording indicator
        cv2.circle(frame, (31, h - 33), 4, red, -1, cv2.LINE_AA)
        text(f"REC  {rec_label.upper()}  ({rec_n})", 44, h - 33, "#f4f7f1", 10, True)
        if w >= 520:
            text("Q  QUIT   C  RECALIBRATE   SPACE  STOP", 220, h - 33, "#babfb1", 10)
    else:
        controls = "Q  QUIT     C  RECALIBRATE     G/S/F/U  LABEL     SPACE  STOP"
        if w < 500:
            controls = "Q QUIT   C RESET   G/S/F/U   SPACE"
        text(controls, 32, h - 33, "#babfb1", 10)


# Map Roboflow labels to app labels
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
    # Read command-line options
    ap = argparse.ArgumentParser()
    # Pick the webcam. Zero is the default
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--hold", type=float, default=10, help="seconds of bad posture before the first alert")
    ap.add_argument("--repeat", type=float, default=45, help="seconds between repeat alerts while posture stays bad")
    # Auto mode picks the best saved deep model
    ap.add_argument("--model", default="auto", help="path, 'auto' for the best deep model, or 'rules'")
    ap.add_argument("--data", default="data/posture_samples.csv")
    ap.add_argument("--icon", default="assets/icon.ico", help="notification icon (.ico on Windows)")
    ap.add_argument("--complexity", type=int, default=0, choices=[0, 1, 2], help="MediaPipe model size")
    ap.add_argument("--collect", action="store_true", help="data-collection mode: no model, no alerts")
    # Skip the preview window if requested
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

    # Use the icon only if it exists
    icon = os.path.abspath(a.icon) if os.path.exists(a.icon) else None
    # Open the webcam
    cap = cv2.VideoCapture(a.camera)
    # Stop if the camera does not open
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam")
    # Ask for a sharper camera mode
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    # Set MediaPipe confidence to 50 percent
    pose = mp.solutions.pose.Pose(
        model_complexity=a.complexity,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    # Skip classification in collection mode
    use_ml = not a.collect and not rule_mode
    clf = None if a.collect else RuleClassifier() if rule_mode else load_trained_classifier(model_path)
    # Print the selected mode
    if a.collect:
        print("COLLECT MODE: g/s/f/u toggle recording good/slouching/forward_head/uneven_shoulders, space stops.")
    elif auto_score is not None:
        print(f"Auto-selected deep model: {model_path} (validation accuracy: {auto_score:.2%})")
    elif rule_mode:
        print("Using rule-based classifier")
    else:
        print(f"Using trained model: {model_path}")

    # Track features, bad-posture time, alerts, and labels
    smooth, bad_since, last_alert, label = None, None, 0.0, "no_person"
    last_ml_label = None
    # Track recording label, rows, and save time
    rec_label, rec_n, last_rec = None, 0, 0.0
    # Give rule mode 5 seconds to calibrate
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
        # Process one camera frame each time
        while True:
            # Get a frame
            ok, frame = cap.read()
            # Stop if the camera fails
            if not ok:
                break
            # Get the frame size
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
            # Convert OpenCV's BGR frame to RGB
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            # Get pose points, or none if nobody is seen
            lms = res.pose_landmarks.landmark if res.pose_landmarks else None
            # Make 14 features if the needed points are visible
            feats = extract_features(lms, w, h) if lms is not None else None
            now = time.time()

            # Reset smoothing if nobody is visible
            if feats is None:
                label, smooth = "no_person", None
            else:
                # Smooth values so labels do not flicker
                smooth = feats if smooth is None else 0.7 * smooth + 0.3 * feats
                # Collection mode does not predict posture
                if clf is None:
                    label = "collecting"
                # Save frames while calibrating
                elif now < calib_end:
                    calib.append(smooth)
                    label = "calibrating"
                else:
                    # Average frames to make a personal good-posture baseline
                    if calib:
                        clf.calibrate(np.mean(calib, axis=0))
                        calib = []
                    # Predict the posture
                    label = clf.predict(smooth)

            # Change model labels to app labels
            label = normalize_raw_label(label)
            # Print changed ML predictions so they are easy to see
            if use_ml and label not in ("no_person", "calibrating") and label != last_ml_label:
                print(f"ML prediction: {label}")
                last_ml_label = label

            # Reset timers for good posture or recording
            if label in NEUTRAL or rec_label:
                bad_since, last_alert = None, 0.0
            else:
                # Start the bad-posture timer
                bad_since = bad_since or now
                # Alert after bad posture lasts long enough
                if now - bad_since >= a.hold and now - last_alert >= a.repeat:
                    # Show a popup and spoken alert
                    spoken, wav = pick_alert(label)
                    notify("Posture check",
                           f"{spoken or MESSAGES.get(label, 'Check your posture.')} ({now - bad_since:.0f}s)",
                           icon, wav=wav)
                    # Save the alert time
                    last_alert = now

            # Save samples roughly every 0.3 seconds
            if rec_label and smooth is not None and now - last_rec >= 0.3:
                log_sample(a.data, smooth, rec_label)
                rec_n += 1
                last_rec = now

            # Use 255 for no key press
            key = 255
            # Update the preview
            if not a.no_preview:
                if lms is not None:
                    draw_upper(frame, lms, w, h)
                display_w = max(1, canvas.winfo_width())
                display_h = max(1, canvas.winfo_height())
                if (display_w, display_h) != (w, h):
                    interpolation = cv2.INTER_AREA if display_w < w or display_h < h else cv2.INTER_LINEAR
                    frame = cv2.resize(frame, (display_w, display_h), interpolation=interpolation)
                # Draw text and panels over the video
                mode = "COLLECT MODE" if a.collect else "TRAINED MODEL" if use_ml else "RULE BASED"
                draw_hud(frame, canvas, label, bad_since, now, mode,
                         getattr(clf, "last_votes", {}), rec_label, rec_n, show_ml_label=use_ml)
                # Show key hints in the footer
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                canvas.itemconfigure(video_item, image=photo)
                canvas.image = photo
                root.update_idletasks()
                root.update()
                key, pending_key = pending_key, 255
                # Stop when the close button is clicked
                if not window_open:
                    break

            # Q quits
            if key == ord("q"):
                break
            # C recalibrates rule mode
            if key == ord("c") and clf is not None and not use_ml:
                calib, calib_end = [], now + 5
                print("Recalibrating - sit upright...")
            # Space stops recording
            if key == 32:
                rec_label = None
            # G, S, F, or U starts/stops that label
            elif key in LABEL_KEYS:
                new = LABEL_KEYS[key]
                rec_label, rec_n = (None, 0) if rec_label == new else (new, 0)
    # Ctrl+C stops the app quietly
    except KeyboardInterrupt:
        pass
    # Free the camera and close windows
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if root is not None:
            root.destroy()


if __name__ == "__main__":
    main()
