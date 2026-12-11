"""Compare five classifiers and a soft-voting ensemble, then save the ensemble.

Usage: python train_model.py [data/posture_samples.csv]
"""
import argparse
import os  # Makes the output folder
import joblib  # Saves the trained model
import matplotlib  # Makes the confusion matrix picture
matplotlib.use("Agg")  # Save plots without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone  # Makes a fresh model for each fold
from sklearn.calibration import CalibratedClassifierCV  # Lets SVM give probability scores
# Tree models and the voting ensemble
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
# Scoring functions and confusion matrix plotter
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)
# GridSearchCV tries settings. Grouped splits keep sessions together
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline  # Links scaling and the model
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import FEATURES, POSTURE_CLASSES  # The 14 features and labels

ENSEMBLE = "Ensemble (soft vote)"  # Name used in the table
# Macro scores give every class equal weight
METRICS = {
    "accuracy": accuracy_score,
    "precision": lambda a, b: precision_score(a, b, average="macro", zero_division=0),
    "recall": lambda a, b: recall_score(a, b, average="macro", zero_division=0),
    "f1": lambda a, b: f1_score(a, b, average="macro", zero_division=0),
}


# Build the five models and the ensemble
def build_models():
    # Inner CV for trying settings
    inner = StratifiedKFold(3, shuffle=True, random_state=1)
    # Scale values before fitting models that need it
    scaled = lambda c: make_pipeline(StandardScaler(), c)
    # Each entry has a model and settings to test
    specs = {
        # Linear baseline, with extra weight for smaller classes
        "LogReg": (scaled(LogisticRegression(max_iter=2000, class_weight="balanced")),
                   {"logisticregression__C": [0.1, 1, 10]}),
        # KNN model, trying three values of k
        "KNN": (scaled(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [5, 11, 21]}),
        # SVM with probability calibration
        "SVM": (scaled(CalibratedClassifierCV(SVC(class_weight="balanced", random_state=0), ensemble=False)),
                {"calibratedclassifiercv__estimator__C": [1, 10],
                 "calibratedclassifiercv__estimator__kernel": ["rbf", "linear"]}),
        # Random forest, no scaling needed
        "RandomForest": (RandomForestClassifier(class_weight="balanced", random_state=42),
                         {"n_estimators": [100, 300], "max_depth": [None, 8]}),
        # Gradient boosting
        "GradBoost": (GradientBoostingClassifier(random_state=42),
                      {"n_estimators": [100, 200], "max_depth": [2, 3]}),
    }
    # Search settings and use all CPU cores
    tuned = {n: GridSearchCV(e, g, cv=inner, scoring="f1_macro", n_jobs=-1) for n, (e, g) in specs.items()}
    # Copy models before adding the ensemble
    models = dict(tuned)
    # Soft voting averages all five models
    models[ENSEMBLE] = VotingClassifier([(n, clone(m)) for n, m in tuned.items()], voting="soft")
    return models


def main():

    parser = argparse.ArgumentParser(description="Train the scikit-learn posture ensemble.")
    parser.add_argument("data", nargs="?", default="data/posture_samples.csv", help="training CSV path")
    path = parser.parse_args().data
    # Read the CSV into a table
    df = pd.read_csv(path)
    # Remove rows with missing values
    df = df.dropna(subset=FEATURES + ["label"])
    df = df.loc[df["label"].isin(POSTURE_CLASSES)].copy()
    # Split features and labels
    # Use labels shared by the app and deep trainer
    X, y = df[FEATURES].values, df["label"].values
    # Track where each row came from
    groups = df["session"].values if "session" in df.columns else None
    print(df["label"].value_counts().to_string(), "\n")

    # Hold out whole sessions if we have enough
    if groups is not None and len(set(groups)) >= 5:
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=42)  # Hold out whole sessions
    else:
        # Too few sessions: random folds can leak similar frames
        print("WARNING: fewer than 5 recording sessions - folds share sessions, so scores will be optimistic.\n")
        # Use random folds since grouping is not possible
        outer = StratifiedKFold(5, shuffle=True, random_state=42)
    # Make folds once so all models get the same test
    folds = list(outer.split(X, y, groups))

    # Set up the results table and predictions
    models, rows, preds = build_models(), [], {}
    # Try every model
    for name, model in models.items():
        # Store predictions and fold scores
        p, sc = np.empty(len(y), dtype=object), {k: [] for k in METRICS}
        # Train on one part and test on the held-out part
        for tr, te in folds:
            # Fit a fresh model and predict the held-out rows
            p[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
            for k, fn in METRICS.items():
                # Score this fold
                sc[k].append(fn(y[te], p[te]))
        preds[name] = p
        # Save average score and variation
        rows.append({"model": name, **{k: f"{np.mean(v):.3f} +/- {np.std(v):.3f}" for k, v in sc.items()}})
        print(f"done: {name}")

    table = pd.DataFrame(rows).set_index("model")
    print("\n" + table.to_string())
    os.makedirs("models", exist_ok=True)
    # Save the results
    table.to_csv("models/cv_results.csv")
    # Print class results from cross-validation
    print("\n" + classification_report(y, preds[ENSEMBLE], zero_division=0))
    fig, ax = plt.subplots(figsize=(6, 5))
    # Draw the cross-validation confusion matrix
    ConfusionMatrixDisplay.from_predictions(y, preds[ENSEMBLE], ax=ax, cmap="Blues", xticks_rotation=30)
    ax.set_title("Ensemble - cross-validated confusion matrix")
    fig.tight_layout()
    fig.savefig("models/confusion_matrix_ensemble.png", dpi=150)

    # Fit the final model using all the data
    final = clone(models[ENSEMBLE]).fit(X, y)
    # Save the model and feature names together
    joblib.dump({"model": final, "features": FEATURES}, "models/posture.joblib")
    print("\nSaved ensemble -> models/posture.joblib (results: models/cv_results.csv)")


if __name__ == "__main__":
    main()
