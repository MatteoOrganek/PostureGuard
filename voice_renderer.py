#!/usr/bin/env python3
"""Generate spoken-alert WAVs (5 variations per posture) with Kokoro.

It reads MESSAGES = {...} from your PostureGuard script (without importing it,
so OpenCV / MediaPipe are not needed). The line in MESSAGES becomes variation 1
and EXTRA_PHRASES below adds the rest, so each posture gets 5 spoken alerts.
"good" has no entry in MESSAGES, so it is skipped automatically.

Output (in --out):
    slouching_1.wav ... slouching_5.wav, forward_head_1.wav ..., and so on
    alerts.json     (which wav says what, so the app can show matching popup text)

Examples:
    python voice_renderer.py app.py --dry-run          # Preview without loading voice models
    python voice_renderer.py app.py                    # Use one voice for each posture label
    python voice_renderer.py app.py --voice bm_george  # Use the same voice for every label
    python voice_renderer.py app.py --out assets/alerts --speed 0.95

Setup (can live in a separate venv, the app only needs the finished WAVs):
    pip install kokoro soundfile numpy
"""
import argparse
import ast
import json
from pathlib import Path

SAMPLE_RATE = 24000

# Map each posture label to a voice and speed
# The first voice letter is the language code
VOICE_MAP = {
    "slouching": ("af_heart", 1.0),
    "forward_head": ("am_michael", 1.0),
    "uneven_shoulders": ("bf_emma", 1.0),
}
DEFAULT_VOICE = ("af_heart", 1.0)

# Give each posture four extra phrases
# MESSAGES is the first variation
EXTRA_PHRASES = {
    "slouching": [
        "Heads up, your back is rounding. Sit tall.",
        "Time for a posture reset. Roll your shoulders back and lift your chest.",
        "You're starting to slump. Sit back in your chair and straighten up.",
        "Gentle reminder: open your chest and lengthen your spine.",
    ],
    "forward_head": [
        "Your head is creeping forward. Draw your chin back.",
        "Easy on the neck. Bring your head back over your shoulders.",
        "Looks like you're leaning toward the screen. Tuck your chin and sit back.",
        "Neck check. Slide your head back until your ears line up with your shoulders.",
    ],
    "uneven_shoulders": [
        "Your shoulders are uneven. Level them out.",
        "You're tilting to one side. Sit evenly on both hips.",
        "One shoulder is higher than the other. Relax both down and back.",
        "Looks like you're leaning. Center yourself and sit level.",
    ],
}


def load_messages(source, var):
    """Pull a dict literal such as MESSAGES = {...} out of a .py file."""
    tree = ast.parse(Path(source).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == var for t in node.targets
        ):
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                raise SystemExit(f"{var} in {source} is not a plain dict of strings")
    raise SystemExit(f"Could not find {var} = {{...}} in {source}")


def synth(text, voice, speed, pipelines):
    """Render text with Kokoro and return one float32 array."""
    import numpy as np

    lang = voice[0]
    if lang not in pipelines:
        from kokoro import KPipeline  # Only load this when needed

        pipelines[lang] = KPipeline(lang_code=lang)

    chunks = []
    for _graphemes, _phonemes, audio in pipelines[lang](text, voice=voice, speed=speed):
        if hasattr(audio, "detach"):  # Turn the PyTorch result into a NumPy array
            audio = audio.detach().cpu().numpy()
        chunks.append(np.asarray(audio, dtype=np.float32))

    # Add some silence so the first and last words do not clip
    lead = np.zeros(int(SAMPLE_RATE * 0.15), dtype=np.float32)
    tail = np.zeros(int(SAMPLE_RATE * 0.10), dtype=np.float32)
    return np.concatenate([lead, *chunks, tail])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default="app.py", help="the .py file containing the dict")
    ap.add_argument("--var", default="MESSAGES", help="name of the dict to read")
    ap.add_argument("--out", default="assets/alerts", help="output folder")
    ap.add_argument("--voice", help="use one Kokoro voice for every label")
    ap.add_argument("--speed", type=float, help="override speed for every label (0.8 to 1.2)")
    ap.add_argument("--dry-run", action="store_true", help="show what would be made, load no models")
    a = ap.parse_args()

    messages = load_messages(a.source, a.var)
    out = Path(a.out)
    pipelines = {}
    manifest = {}
    total = 0

    if not a.dry_run:
        import soundfile as sf

        out.mkdir(parents=True, exist_ok=True)

    for label, base_text in messages.items():
        voice, speed = (a.voice, 1.0) if a.voice else VOICE_MAP.get(label, DEFAULT_VOICE)
        speed = a.speed or speed
        manifest[label] = []

        for n, text in enumerate([base_text, *EXTRA_PHRASES.get(label, [])], start=1):
            name = f"{label}_{n}.wav"
            print(f"{out / name}  [{voice} x{speed}]  {text}")
            manifest[label].append({"file": name, "text": text})
            total += 1
            if not a.dry_run:
                sf.write(out / name, synth(text, voice, speed, pipelines), SAMPLE_RATE)

    if a.dry_run:
        print(f"Dry run only, {total} file(s) would be written.")
        return

    (out / "alerts.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done. {total} file(s) + alerts.json in {out}/")


if __name__ == "__main__":
    main()
