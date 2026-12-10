"""Compare 5 classifiers + a soft-voting ensemble (nested, session-grouped CV); save the ensemble.
Usage: python train_model.py [data/posture_samples.csv]"""
import argparse
import os  # os for making the models folder

import joblib  # saves the final model to disk
import matplotlib  # for the confusion matrix pic
matplotlib.use("Agg")  # 'Agg' = draw straight to a file, no window needed (works on servers too)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone  # clone = fresh untrained copy of a model, so folds dont share fitted state
from sklearn.calibration import CalibratedClassifierCV  # lets the SVM output probs (soft voting needs them)
# tree models + the voting ensemble
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
# metric fns + the confusion matrix plotter
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)
# GridSearchCV = tune hyperparams. *Group* = keep whole sessions together in a fold
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline  # chains scaler + model into 1 obj
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import FEATURES, POSTURE_CLASSES  # the 14 feat names and supported labels

ENSEMBLE = "Ensemble (soft vote)"  # name used as dict key + in the results table
# macro = avg over classes equally, so small classes count as much as big ones
METRICS = {
    "accuracy": accuracy_score,
    "precision": lambda a, b: precision_score(a, b, average="macro", zero_division=0),
    "recall": lambda a, b: recall_score(a, b, average="macro", zero_division=0),
    "f1": lambda a, b: f1_score(a, b, average="macro", zero_division=0),
}


# builds all 5 models (each w/ a grid search) + the voting ensemble
def build_models():
    # inner cv for tuning. not group aware, so tuning can still see near-duplicate frames
    inner = StratifiedKFold(3, shuffle=True, random_state=1)
    # helper: scale feats then model (LogReg / KNN / SVM need scaling, trees dont)
    scaled = lambda c: make_pipeline(StandardScaler(), c)
    # each model = (estimator, param grid to try)
    specs = {
        # linear baseline. 'balanced' = reweight small classes
        "LogReg": (scaled(LogisticRegression(max_iter=2000, class_weight="balanced")),
                   {"logisticregression__C": [0.1, 1, 10]}),
        # k nearest neighbours, tries 3 values of k
        "KNN": (scaled(KNeighborsClassifier()), {"kneighborsclassifier__n_neighbors": [5, 11, 21]}),
        # SVM wrapped in a calibrator so it gives probs. tries C + kernel
        "SVM": (scaled(CalibratedClassifierCV(SVC(class_weight="balanced", random_state=0), ensemble=False)),
                {"calibratedclassifiercv__estimator__C": [1, 10],
                 "calibratedclassifiercv__estimator__kernel": ["rbf", "linear"]}),
        # forest of trees, no scaling needed
        "RandomForest": (RandomForestClassifier(class_weight="balanced", random_state=42),
                         {"n_estimators": [100, 300], "max_depth": [None, 8]}),
        # boosted trees
        "GradBoost": (GradientBoostingClassifier(random_state=42),
                      {"n_estimators": [100, 200], "max_depth": [2, 3]}),
    }
    # wrap each in a grid search (best params by macro f1, n_jobs=-1 = all cpu cores)
    tuned = {n: GridSearchCV(e, g, cv=inner, scoring="f1_macro", n_jobs=-1) for n, (e, g) in specs.items()}
    # copy so we can add the ensemble on top
    models = dict(tuned)
    # soft vote = avg the probs of all 5 (clones so they train separately)
    models[ENSEMBLE] = VotingClassifier([(n, clone(m)) for n, m in tuned.items()], voting="soft")
    return models


def main():

    parser = argparse.ArgumentParser(description="Train the scikit-learn posture ensemble.")
    parser.add_argument("data", nargs="?", default="data/posture_samples.csv", help="training CSV path")
    path = parser.parse_args().data
    # Read csv and translate it into a dataframe
    df = pd.read_csv(path)
    # Delete empty data points
    df = df.dropna(subset=FEATURES + ["label"])
    df = df.loc[df["label"].isin(POSTURE_CLASSES)].copy()
    # Define X and y
    # Use the canonical label column shared by the app and deep trainer.
    X, y = df[FEATURES].values, df["label"].values
    # groups = which session each row came from
    groups = df["session"].values if "session" in df.columns else None
    print(df["label"].value_counts().to_string(), "\n")

    # enough sessions -> hold out whole sessions per fold
    if groups is not None and len(set(groups)) >= 5:
        outer = StratifiedGroupKFold(5, shuffle=True, random_state=42)  # whole sessions held out
    else:
        # THIS is what happens w/ the roboflow csv (only 3 'sessions') -> random folds,
        # neighbour frames leak across folds, so the scores come out too high
        print("WARNING: fewer than 5 recording sessions - folds share sessions, so scores will be optimistic.\n")
        # random folds (ignores sessions)
        outer = StratifiedKFold(5, shuffle=True, random_state=42)
    # make the folds ONCE so every model gets the exact same splits (fair compare)
    folds = list(outer.split(X, y, groups))

    # rows = results table, preds = out-of-fold preds per model
    models, rows, preds = build_models(), [], {}
    # loop over every model
    for name, model in models.items():
        # p = out-of-fold preds, sc = per fold scores
        p, sc = np.empty(len(y), dtype=object), {k: [] for k in METRICS}
        # train on the tr idx, test on the te idx
        for tr, te in folds:
            # fresh model -> fit (grid search runs inside) -> predict the held out fold
            p[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
            for k, fn in METRICS.items():
                # score this fold
                sc[k].append(fn(y[te], p[te]))
        preds[name] = p
        # results table cell = mean +/- std over the folds
        rows.append({"model": name, **{k: f"{np.mean(v):.3f} +/- {np.std(v):.3f}" for k, v in sc.items()}})
        print(f"done: {name}")

    table = pd.DataFrame(rows).set_index("model")
    print("\n" + table.to_string())
    os.makedirs("models", exist_ok=True)
    # save the results table
    table.to_csv("models/cv_results.csv")
    # per class precision / recall for the ensemble (from the out-of-fold preds)
    print("\n" + classification_report(y, preds[ENSEMBLE], zero_division=0))
    fig, ax = plt.subplots(figsize=(6, 5))
    # confusion matrix from the out-of-fold preds (so its CV based, not train data)
    ConfusionMatrixDisplay.from_predictions(y, preds[ENSEMBLE], ax=ax, cmap="Blues", xticks_rotation=30)
    ax.set_title("Ensemble - cross-validated confusion matrix")
    fig.tight_layout()
    fig.savefig("models/confusion_matrix_ensemble.png", dpi=150)

    # final model = refit on ALL the data. the CV scores above are the estimate,
    # this is the one that actually gets saved / shipped
    final = clone(models[ENSEMBLE]).fit(X, y)
    # save model + feat names together so the app can chk they still match
    joblib.dump({"model": final, "features": FEATURES}, "models/posture.joblib")
    print("\nSaved ensemble -> models/posture.joblib (results: models/cv_results.csv)")


if __name__ == "__main__":
    main()