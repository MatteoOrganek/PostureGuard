import argparse
from pathlib import Path
import random

import matplotlib
# Headless backend so matplotlib doesn't crash on servers/WSL without a display
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# Feature list and target classes come from our shared features module
from features import FEATURES, POSTURE_CLASSES

# Map raw / slightly messy label strings from data collection into canonical class names
LABEL_MAP = {
    "looks good": "good",
    "upright": "good",
    "sit up straight": "slouching",
    "straighten head": "forward_head",
    "good": "good",
    "slouching": "slouching",
    "forward_head": "forward_head",
    "uneven_shoulders": "uneven_shoulders",
}
# Also handle underscore versions just in case labels were saved with spaces vs underscores
NORMALIZED_LABEL_MAP = {key.replace(" ", "_"): value for key, value in LABEL_MAP.items()}


# Standard tabular MLP baseline with BatchNorm, GELU, and Dropout
class PostureMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden: int = 128, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# Residual block using LayerNorm so feature dimensions stay aligned for the skip connection
class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        # Skip connection helps gradients flow better when stacking blocks
        return x + self.block(x)


# Projects tabular features into `dim` space, runs residual blocks, then classifies
class TabularResNet(nn.Module):
    def __init__(self, in_features: int, num_classes: int, dim: int = 128, num_blocks: int = 2, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Linear(in_features, dim)
        self.blocks = nn.Sequential(*[ResBlock(dim, dropout=dropout) for _ in range(num_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, num_classes))

    def forward(self, x):
        return self.head(self.blocks(self.in_proj(x)))


# Turns each scalar feature into a `d_model`-dim token (inspired by FT-Transformer)
class FeatureTokenizer(nn.Module):
    def __init__(self, num_features: int, d_model: int):
        super().__init__()
        # Small random weights + zero bias so tokens start near zero before training
        self.weight = nn.Parameter(torch.randn(num_features, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(num_features, d_model))

    def forward(self, x):
        # x is (batch, num_features) -> output is (batch, num_features, d_model)
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


# Transformer encoder over per-feature tokens with a [CLS] token for classification
class PostureFTTransformer(nn.Module):
    def __init__(
        self,
        in_features: int,
        num_classes: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.tokenizer = FeatureTokenizer(in_features, d_model)
        # Learnable CLS token prepended to the sequence to aggregate info across features
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN is usually more stable to train
        )
        # enable_nested_tensor=False avoids PyTorch warnings/quirks with norm_first
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        tokens = self.tokenizer(x)
        # Expand CLS token across the current batch size
        cls = self.cls_token.expand(x.size(0), -1, -1)
        out = self.encoder(torch.cat([cls, tokens], dim=1))
        # Grab index 0 (the CLS token output) and pass it through the classification head
        return self.head(self.norm(out[:, 0, :]))


# Helper to pick the model architecture from the CLI string
def build_model(arch: str, in_features: int, num_classes: int) -> nn.Module:
    key = arch.lower()
    if key == "mlp":
        return PostureMLP(in_features, num_classes)
    if key == "resnet":
        return TabularResNet(in_features, num_classes)
    if key == "ft_transformer":
        return PostureFTTransformer(in_features, num_classes)
    raise ValueError(f"Unsupported architecture: {arch}")


# Seed Python, NumPy, and PyTorch so runs are as reproducible as possible
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Normalize raw label strings; returns None if blank/NaN so we can drop it later
def clean_label(value: object) -> str | None:
    if pd.isna(value):
        return None
    raw = str(value).strip()
    if not raw:
        return None
    # Collapse weird spacing and lowercase before looking up in the map
    key = "_".join(raw.lower().split())
    return NORMALIZED_LABEL_MAP.get(key, key)


# Load all session CSVs in `data_dir`, validate columns, and clean rows
def load_session_data(data_dir: Path) -> pd.DataFrame:
    csv_paths = sorted(data_dir.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No session CSV files found in {data_dir}")

    frames = []
    for path in csv_paths:
        frame = pd.read_csv(path)
        missing = [column for column in FEATURES + ["label"] if column not in frame.columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")

        # Keep session groups distinct per file so two CSVs don't accidentally share a session ID
        if "session" in frame.columns:
            session = frame["session"].fillna(path.stem).astype(str)
            frame["session_group"] = path.stem + ":" + session
        else:
            frame["session_group"] = path.stem
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    data["target_label"] = data["label"].map(clean_label)

    # Drop missing/unknown labels and filter down to the posture classes we care about
    data = data.dropna(subset=FEATURES + ["target_label"]).copy()
    data = data.loc[data["target_label"].isin(POSTURE_CLASSES)].copy()

    # Filter out NaNs or infinities in feature columns before scaling/training
    feature_values = data[FEATURES].to_numpy(dtype=np.float32)
    data = data.loc[np.isfinite(feature_values).all(axis=1)].reset_index(drop=True)

    if data.empty:
        raise ValueError(f"No valid labeled posture rows found in {data_dir}")
    return data


# Split by session group so frames from the same recording session don't leak across splits
def _group_holdout(
    indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    classes = set(np.unique(labels))
    splitter = GroupShuffleSplit(n_splits=100, test_size=fraction, random_state=seed)
    best_split = None
    best_size_error = float("inf")

    for train_relative, heldout_relative in splitter.split(
        indices,
        labels[indices],
        groups[indices],
    ):
        train_indices = indices[train_relative]
        heldout_indices = indices[heldout_relative]
        # Make sure every class still shows up on both sides of the split
        if set(labels[train_indices]) != classes or set(labels[heldout_indices]) != classes:
            continue
        size_error = abs(len(heldout_indices) / len(indices) - fraction)
        if size_error < best_size_error:
            best_split = train_indices, heldout_indices
            best_size_error = size_error

    if best_split is None:
        raise ValueError(
            "Could not make a session-separated split containing every class on both sides. "
            "Add sessions containing the missing classes or use more sessions."
        )
    return best_split


# Create train/val/test split indices, preferring session-level grouping when possible
def split_dataset(
    labels: np.ndarray,
    groups: np.ndarray,
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < test_size < 1:
        raise ValueError(f"--test-size must be between 0 and 1 (got {test_size})")
    if not 0 < val_size < 1 - test_size:
        raise ValueError(f"--val-size must be greater than 0 and less than 1 - test-size (got {val_size})")

    indices = np.arange(len(labels))
    if len(np.unique(groups)) >= 5:
        # Adjust val fraction since we're splitting from the remaining (1 - test_size) pool
        relative_val_size = val_size / (1 - test_size)
        last_error = None
        for attempt in range(100):
            split_seed = seed + attempt * 2
            try:
                train_val_indices, test_indices = _group_holdout(
                    indices, labels, groups, test_size, split_seed
                )
                train_indices, val_indices = _group_holdout(
                    train_val_indices, labels, groups, relative_val_size, split_seed + 1
                )
                return train_indices, val_indices, test_indices
            except ValueError as exc:
                last_error = exc
        raise ValueError(
            "Could not create session-separated train/validation/test splits with every "
            f"class represented in all splits after 100 attempts: {last_error}"
        ) from last_error
    else:
        # Fallback if we don't have enough sessions to separate cleanly without losing classes
        print("WARNING: fewer than five sessions; using stratified row splits, which may share session frames.")
        train_val_indices, test_indices = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            stratify=labels,
        )
        relative_val_size = val_size / (1 - test_size)
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=relative_val_size,
            random_state=seed + 1,
            stratify=labels[train_val_indices],
        )

    return train_indices, val_indices, test_indices


# Wrap arrays in a TensorDataset and DataLoader with a deterministic shuffle generator
def make_loader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(seed)
    # BatchNorm1d can complain if the final batch only has 1 sample, so drop it if that happens
    drop_last = shuffle and len(dataset) % batch_size == 1
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        drop_last=drop_last,
    )


# Run inference on a loader and return average loss, accuracy, targets, and predictions
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    targets, predictions = [], []
    # No gradients needed during evaluation (saves memory and speeds it up)
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            logits = model(features)
            # Multiply by batch size first so uneven last batches get weighted properly
            total_loss += criterion(logits, labels).item() * labels.size(0)
            predicted = logits.argmax(dim=1)
            total_correct += (predicted == labels).sum().item()
            total += labels.size(0)
            targets.append(labels.cpu().numpy())
            predictions.append(predicted.cpu().numpy())
    if total == 0:
        raise ValueError("Cannot evaluate an empty data split")
    return (
        total_loss / total,
        total_correct / total,
        np.concatenate(targets),
        np.concatenate(predictions),
    )


# Train one model architecture with early stopping based on validation accuracy
def train_arch(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    patience: int,
) -> tuple[nn.Module, dict[str, list[float]], int]:
    model = build_model(arch, len(FEATURES), num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {"accuracy": [], "val_accuracy": []}
    best_accuracy = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        train_correct, train_total = 0, 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()  # Clear old gradients before backward pass
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        _, val_accuracy, _, _ = evaluate_loader(model, val_loader, criterion, device)
        train_accuracy = train_correct / train_total
        history["accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"accuracy: {train_accuracy:.4f} - val_accuracy: {val_accuracy:.4f}"
        )

        # Save weights whenever validation accuracy improves
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Stop early if validation accuracy hasn't improved for `patience` epochs
        if epochs_without_improvement >= patience:
            print(
                f"Early stopping after epoch {epoch + 1}; "
                f"best val_accuracy: {best_accuracy:.4f} at epoch {best_epoch}"
            )
            break

    if best_state is None:
        raise RuntimeError("Training completed without producing a best model checkpoint")
    # Roll back to the best checkpoint rather than keeping the final (possibly overfit) epoch
    model.load_state_dict(best_state)
    print(f"Restored best model from epoch {best_epoch}")
    return model, history, best_epoch


# Plot train vs. validation accuracy across epochs and save to disk
def save_training_curve(history: dict[str, list[float]], path: Path, arch: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["accuracy"], label="Training Accuracy")
    ax.plot(history["val_accuracy"], label="Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{arch.upper()} Model Accuracy")
    ax.legend()
    ax.grid()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Parse CLI args, prep data/splits/scalers, train requested models, and save results
def main() -> None:
    parser = argparse.ArgumentParser(description="Train deep models from collected posture-session CSVs.")
    parser.add_argument("--data-dir", default="data/data_gatherer/")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--models", default="mlp,resnet,ft_transformer")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Basic sanity checks on CLI hyperparameters
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.patience < 1:
        parser.error("--patience must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.lr <= 0:
        parser.error("--lr must be greater than 0")

    set_seed(args.seed)
    data = load_session_data(Path(args.data_dir))
    encoder = LabelEncoder()
    labels = encoder.fit_transform(data["target_label"].astype(str))
    groups = data["session_group"].astype(str).to_numpy()
    train_indices, val_indices, test_indices = split_dataset(
        labels,
        groups,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
    )
    print(
        f"Split sizes -> train: {len(train_indices)}, "
        f"val: {len(val_indices)}, test: {len(test_indices)}"
    )
    print(f"Sessions: {len(np.unique(groups))}")
    print("Class counts:\n", data["target_label"].value_counts().to_string())

    # Fit scaler ONLY on training features to avoid data leakage from val/test
    scaler = StandardScaler()
    values = data[FEATURES].to_numpy(dtype=np.float32)
    train_features = scaler.fit_transform(values[train_indices])
    val_features = scaler.transform(values[val_indices])
    test_features = scaler.transform(values[test_indices])

    train_loader = make_loader(
        train_features, labels[train_indices], args.batch_size, True, args.seed
    )
    val_loader = make_loader(
        val_features, labels[val_indices], args.batch_size, False, args.seed
    )
    test_loader = make_loader(
        test_features, labels[test_indices], args.batch_size, False, args.seed
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for arch in [name.strip() for name in args.models.split(",") if name.strip()]:
        # Reset seed + loader generator per model so each architecture starts on an even footing
        set_seed(args.seed)
        train_loader.generator.manual_seed(args.seed)
        model, history, best_epoch = train_arch(
            arch,
            train_loader,
            val_loader,
            len(encoder.classes_),
            device,
            args.epochs,
            args.lr,
            args.patience,
        )
        criterion = nn.CrossEntropyLoss()
        test_loss, test_accuracy, test_targets, test_predictions = evaluate_loader(
            model, test_loader, criterion, device
        )
        val_loss, val_accuracy, _, _ = evaluate_loader(model, val_loader, criterion, device)
        print(f"\n{arch.upper()} Test loss: {test_loss:.4f}")
        print(f"{arch.upper()} Test accuracy: {test_accuracy * 100:.2f}%")
        print(
            classification_report(
                test_targets,
                test_predictions,
                labels=np.arange(len(encoder.classes_)),
                target_names=encoder.classes_,
                zero_division=0,
            )
        )

        # Save weights, scaler params, and metadata together so inference can reproduce preprocessing
        checkpoint_path = out_dir / f"posture_{arch}.pt"
        torch.save(
            {
                "arch": arch,
                "input_type": "features",
                "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                "scaler_mean": scaler.mean_.astype(np.float32),
                "scaler_scale": scaler.scale_.astype(np.float32),
                "classes": list(encoder.classes_),
                "features": FEATURES,
                "val_accuracy": float(val_accuracy),
                "test_accuracy": float(test_accuracy),
                "best_epoch": best_epoch,
                "seed": args.seed,
            },
            checkpoint_path,
        )

        # Save accuracy curve plot
        curve_path = out_dir / f"posture_{arch}_accuracy.png"
        save_training_curve(history, curve_path, arch)

        # Save confusion matrix plot on the test set
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay.from_predictions(
            test_targets,
            test_predictions,
            labels=np.arange(len(encoder.classes_)),
            display_labels=encoder.classes_,
            ax=ax,
            cmap="Blues",
            xticks_rotation=45,
        )
        ax.set_title(f"{arch.upper()} Test Confusion Matrix")
        fig.tight_layout()
        confusion_path = out_dir / f"posture_{arch}_confusion_matrix.png"
        fig.savefig(confusion_path, dpi=150)
        plt.close(fig)

        summary.append({
            "model": arch,
            "checkpoint": str(checkpoint_path),
            "val_accuracy": round(val_accuracy, 4),
            "test_accuracy": round(test_accuracy, 4),
            "best_epoch": best_epoch,
        })
        print(f"Saved model: {checkpoint_path}")
        print(f"Saved accuracy curve: {curve_path}")
        print(f"Saved confusion matrix: {confusion_path}")

    print("\nDeep Model Summary")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()