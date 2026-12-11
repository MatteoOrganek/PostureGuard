"""Posture classifiers using a rule-based baseline and a trained ensemble."""
from pathlib import Path

import joblib
import numpy as np
from features import FEATURES


def select_best_deep_model(model_dir: str = "models") -> tuple[str, float]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Automatic model selection requires PyTorch. Install it with "
            r"'.\.venv\Scripts\python.exe -m pip install torch torchvision'."
        ) from exc

    candidates = sorted(Path(model_dir).glob("posture_*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No deep-learning checkpoints found in {model_dir}")

    scored = []
    for path in candidates:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or "val_accuracy" not in checkpoint:
            raise ValueError(f"{path} has no saved validation accuracy; retrain that checkpoint.")
        try:
            score = float(checkpoint["val_accuracy"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path} has an invalid validation accuracy.") from exc
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{path} has an invalid validation accuracy: {score}")
        scored.append((path, score))

    best_path, best_score = max(scored, key=lambda item: (item[1], item[0].name))
    return str(best_path), best_score


# Wrapper so PyTorch models fit in with the other classifiers
class PyTorchPostureClassifier:
    def __init__(self, checkpoint_path: str, device: str | None = None):
        import torch
        from train_deep_model import build_model

        self._torch = torch
        # Use the GPU if it is available, otherwise use the CPU
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Load the checkpoint with weights and settings
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        # Keep class names in the model's output order
        self.classes = list(ckpt["classes"])
        # Use the scaling values from training
        self.mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        # Replace zero scales so we do not divide by zero
        scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
        self.scale = np.where(scale == 0, 1.0, scale)
        # Rebuild the network with the saved sizes
        self.model = build_model(ckpt["arch"], len(FEATURES), len(self.classes)).to(self.device)
        # Fill in the trained weights
        self.model.load_state_dict(ckpt["state_dict"])
        # Turn off training stuff like dropout
        self.model.eval()
        # The app reads this to show results
        self.last_votes = {}

    # No calibration needed for this model
    def calibrate(self, neutral_feats):
        pass

    def predict(self, feats) -> str:
        x = np.asarray(feats, dtype=np.float32)
        # Scale the features like we did in training
        x_scaled = (x - self.mean) / self.scale
        # Put the 14 features into a batch of one
        tensor = self._torch.tensor(x_scaled, dtype=self._torch.float32, device=self.device).unsqueeze(0)
        # No need to calculate gradients for this
        with self._torch.no_grad():
            # Turn scores into probabilities
            probs = self._torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()
        # Pick the most likely class
        idx = int(np.argmax(probs))
        # Save probabilities for the overlay
        self.last_votes = {cls: f"{p:.2f}" for cls, p in zip(self.classes, probs)}
        return self.classes[idx]


# Pick the loader based on the file type
def load_trained_classifier(model_path: str):
    if str(model_path).lower().endswith(".pt"):
        return PyTorchPostureClassifier(model_path)
    return MLClassifier(model_path)

# Fallback that compares you with your calibrated upright posture
class RuleClassifier:
    # Starting thresholds, not properly tuned yet
    T = {"drop": 0.85, "fwd": 0.30, "tilt": 8.0}  # Starting thresholds
    # Keep this empty so the app can safely check it
    last_votes = {}

    def __init__(self):
        self.base = None

    def calibrate(self, mean_feats):
        # Save upright frames as the baseline
        self.base = np.asarray(mean_feats)

    def predict(self, f):
        # Wait until calibration is done
        if self.base is None:
            return "calibrating"
        # Match feature names to current and baseline values
        d, b = dict(zip(FEATURES, f)), dict(zip(FEATURES, self.base))
        # Smaller neck or nose values may mean slouching
        if d["neck_ratio"] < b["neck_ratio"] * self.T["drop"] or d["nose_drop"] < b["nose_drop"] * self.T["drop"]:
            return "slouching"
        # A big forward difference means the head is too far forward
        if d["fwd_z"] - b["fwd_z"] > self.T["fwd"]:
            return "forward_head"
        # A tilt over 8 degrees means uneven shoulders
        if abs(d["shoulder_tilt"] - b["shoulder_tilt"]) > self.T["tilt"]:
            return "uneven_shoulders"
        # Nothing bad detected
        return "good"


class MLClassifier:

    def __init__(self, path):
        # Load the scikit-learn model and its features
        bundle = joblib.load(path)
        self.model = bundle["model"]
        # Stop with a clear message if features are missing
        missing = [n for n in bundle["features"] if n not in FEATURES]
        if missing:
            raise SystemExit(f"Model needs features that no longer exist: {missing}. ")
        # Keep feature order the same as training
        self.idx = [FEATURES.index(n) for n in bundle["features"]]
        # Store model names if this is an ensemble
        self.names = [n for n, _ in getattr(self.model, "estimators", [])]
        self.last_votes = {}

    def predict(self, f):
        # Put the features in the shape scikit-learn expects
        x = np.asarray(f)[self.idx].reshape(1, -1)
        m = self.model
        # Ask every model for probabilities
        if self.names and hasattr(m, "estimators_"):
            # One probability list per model
            probs = [e.predict_proba(x)[0] for e in m.estimators_]
            # Save each model's top guess for the overlay
            self.last_votes = {n: str(m.classes_[p.argmax()]) for n, p in zip(self.names, probs)}
            # Average votes and pick the biggest result
            return str(m.classes_[np.mean(probs, axis=0).argmax()])
        self.last_votes = {}
        # Normal model: use its prediction directly
        return str(m.predict(x)[0])
