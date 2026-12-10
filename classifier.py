"""Posture classifiers: rule-based baseline (per-user calibration) and the trained ensemble."""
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
            r"'.\.venv\Scripts\python.exe -m pip install -r requirements-torch.txt'."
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


# wrapper so the pytorch models act like the other clfs (calibrate / predict / last_votes)
class PyTorchPostureClassifier:
    def __init__(self, checkpoint_path: str, device: str | None = None):
        import torch
        from train_deep_model import build_model

        self._torch = torch
        # gpu if there is one, else cpu
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # load the checkpoint dict (weights_only=False because it has non-tensor stuff in it)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        # class names in the order the model outputs them
        self.classes = list(ckpt["classes"])
        # scaler stats saved at train time -> live feats must be scaled the same way
        self.mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        # swap 0 scale for 1 so no divide by zero
        scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
        self.scale = np.where(scale == 0, 1.0, scale)
        # rebuild an empty net w/ the same arch + sizes
        self.model = build_model(ckpt["arch"], len(FEATURES), len(self.classes)).to(self.device)
        # fill in the trained weights
        self.model.load_state_dict(ckpt["state_dict"])
        # eval mode = dropout off, batchnorm frozen (important!!)
        self.model.eval()
        # app reads this to show stuff on screen
        self.last_votes = {}

    # no-op, only here so the app can call calibrate() on any clf
    def calibrate(self, neutral_feats):
        pass

    def predict(self, feats) -> str:
        x = np.asarray(feats, dtype=np.float32)
        # standardise same as training
        x_scaled = (x - self.mean) / self.scale
        # shape (14,) -> (1, 14) = a batch of 1
        tensor = self._torch.tensor(x_scaled, dtype=self._torch.float32, device=self.device).unsqueeze(0)
        # no grads needed for inference
        with self._torch.no_grad():
            # raw scores -> probabilities
            probs = self._torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()
        # most likely class
        idx = int(np.argmax(probs))
        # save the probs for the overlay
        self.last_votes = {cls: f"{p:.2f}" for cls, p in zip(self.classes, probs)}
        return self.classes[idx]


# picks loader by file ext: .pt -> pytorch, anything else -> sklearn joblib
def load_trained_classifier(model_path: str):
    if str(model_path).lower().endswith(".pt"):
        return PyTorchPostureClassifier(model_path)
    return MLClassifier(model_path)

# no-training fallback: comparesyouto ur own calibrated 'good' posture
class RuleClassifier:
    # thresholds (untuned!): drop = 15% shrink in neck/nose ratio, fwd = z diff, tilt = degrees
    T = {"drop": 0.85, "fwd": 0.30, "tilt": 8.0}  # untuned starting thresholds
    # class level + empty so the app's getattr works
    last_votes = {}

    def __init__(self):
        self.base = None

    def calibrate(self, mean_feats):
        # save the avg of the 5s upright frames as the baseline
        self.base = np.asarray(mean_feats)

    def predict(self, f):
        # not calibrated yet
        if self.base is None:
            return "calibrating"
        # current + baseline as name -> value dicts
        d, b = dict(zip(FEATURES, f)), dict(zip(FEATURES, self.base))
        # neck/nose ratio way smaller than baseline = head sunk down = slouching
        if d["neck_ratio"] < b["neck_ratio"] * self.T["drop"] or d["nose_drop"] < b["nose_drop"] * self.T["drop"]:
            return "slouching"
        # head moved closer to the cam vs baseline = forward head
        if d["fwd_z"] - b["fwd_z"] > self.T["fwd"]:
            return "forward_head"
        # shoulders tilted more than 8 deg off baseline
        if abs(d["shoulder_tilt"] - b["shoulder_tilt"]) > self.T["tilt"]:
            return "uneven_shoulders"
        # nothing tripped
        return "good"


class MLClassifier:

    def __init__(self, path):
        # bundle = dict w/ the sklearn model + list of feats it was trained on
        bundle = joblib.load(path)
        self.model = bundle["model"]
        # safety: if feats got renamed/removed since training, stop w/ a clear msg
        missing = [n for n in bundle["features"] if n not in FEATURES]
        if missing:
            raise SystemExit(f"Model needs features that no longer exist: {missing}. ")
        # column positions so feats get fed in the same order as training
        self.idx = [FEATURES.index(n) for n in bundle["features"]]
        # names of the voting members (LogReg, KNN...) if its an ensemble
        self.names = [n for n, _ in getattr(self.model, "estimators", [])]
        self.last_votes = {}

    def predict(self, f):
        # pick + reorder feats -> 2D (1 row) for sklearn
        x = np.asarray(f)[self.idx].reshape(1, -1)
        m = self.model
        # ensemble: ask each member for probs so we can show their votes
        if self.names and hasattr(m, "estimators_"):
            # 1 prob vector per member
            probs = [e.predict_proba(x)[0] for e in m.estimators_]
            # each member's top class for the overlay
            self.last_votes = {n: str(m.classes_[p.argmax()]) for n, p in zip(self.names, probs)}
            # soft vote = avg the probs, pick the biggest
            return str(m.classes_[np.mean(probs, axis=0).argmax()])
        self.last_votes = {}
        # not an ensemble -> plain predict
        return str(m.predict(x)[0])