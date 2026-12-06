
import os
import sys
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.join(ROOT, "scripts"))

from landmark_utils import normalize_landmarks

CSV_PATH = os.path.join(
    ROOT, "datasets", "processed", "bdsl47_landmarks.csv"
)

N_SPLITS = 5
RANDOM_STATE = 42

print("\nLoading dataset...")

df = pd.read_csv(CSV_PATH)

alphabet = df[
    df["label"].astype(str).str.contains(
        "Sign Alphabets", case=False, na=False
    )
].copy()

if alphabet.empty:
    raise ValueError("Alphabet dataset not found.")

feature_columns = [
    col for col in alphabet.columns
    if col.startswith(("x", "y", "z"))
]

if len(feature_columns) != 63:
    raise ValueError(f"Expected 63 features, found {len(feature_columns)}")

alphabet[feature_columns] = alphabet[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)

alphabet = alphabet.dropna(
    subset=feature_columns + ["label", "signer"]
).reset_index(drop=True)

X_raw = alphabet[feature_columns].to_numpy(dtype=np.float32)
y = alphabet["label"].astype(str).to_numpy()
groups = alphabet["signer"].astype(str).to_numpy()

classes = np.unique(y)
signers = np.unique(groups)

print("Rows:", len(alphabet))
print("Classes:", len(classes))
print("Signers:", len(signers))

if len(signers) < N_SPLITS:
    raise ValueError("Not enough signers for 5-fold evaluation.")

if len(classes) != 37:
    raise ValueError(f"Expected 37 classes, found {len(classes)}")

print("\nNormalizing landmarks...")

X = np.array(
    [normalize_landmarks(row) for row in X_raw],
    dtype=np.float32
)

models = {
    "SVM_RBF": SVC(
        C=10,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=False,
        random_state=RANDOM_STATE
    ),

    "RandomForest": RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

cv = GroupKFold(n_splits=N_SPLITS)

folds = list(cv.split(X, y, groups))

# Verify every sample is in exactly one test fold.
test_counts = np.zeros(len(y), dtype=np.int32)

for fold_number, (train_idx, test_idx) in enumerate(folds, 1):
    test_counts[test_idx] += 1

    train_signers = set(groups[train_idx])
    test_signers = set(groups[test_idx])

    if train_signers.intersection(test_signers):
        raise RuntimeError("Signer leakage detected!")

    if set(y[train_idx]) != set(classes):
        raise RuntimeError(
            f"Fold {fold_number}: training data missing classes."
        )

if not np.all(test_counts == 1):
    raise RuntimeError("Some samples were not tested exactly once.")

print("\n5-Fold signer-independent split verified.")

for i, (_, test_idx) in enumerate(folds, 1):
    print(
        f"Fold {i}:",
        sorted(np.unique(groups[test_idx]))
    )

all_results = {}

for name, model_template in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", name)
    print("=" * 60)

    oof_predictions = np.empty(len(y), dtype=object)
    fold_accuracies = []
    fold_f1_scores = []
    total_training_time = 0.0

    for fold_number, (train_idx, test_idx) in enumerate(folds, 1):

        # Create a fresh model for every fold.
        model = model_template.__class__(
            **model_template.get_params()
        )

        start = time.time()

        model.fit(X[train_idx], y[train_idx])

        total_training_time += time.time() - start

        predictions = model.predict(X[test_idx])

        oof_predictions[test_idx] = predictions

        accuracy = accuracy_score(y[test_idx], predictions)

        macro_f1 = f1_score(
            y[test_idx],
            predictions,
            labels=classes,
            average="macro",
            zero_division=0
        )

        fold_accuracies.append(accuracy)
        fold_f1_scores.append(macro_f1)

        print(
            f"Fold {fold_number}: "
            f"Accuracy={accuracy * 100:.2f}% | "
            f"Macro F1={macro_f1:.4f} | "
            f"Test signers={sorted(np.unique(groups[test_idx]))}"
        )

    if any(pred is None for pred in oof_predictions):
        raise RuntimeError("Missing out-of-fold predictions.")

    oof_accuracy = accuracy_score(y, oof_predictions)

    oof_macro_f1 = f1_score(
        y,
        oof_predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    oof_weighted_f1 = f1_score(
        y,
        oof_predictions,
        labels=classes,
        average="weighted",
        zero_division=0
    )

    mean_fold_accuracy = np.mean(fold_accuracies)
    mean_fold_macro_f1 = np.mean(fold_f1_scores)

    all_results[name] = {
        "Mean Fold Accuracy (%)": mean_fold_accuracy * 100,
        "OOF Accuracy (%)": oof_accuracy * 100,
        "Mean Fold Macro F1": mean_fold_macro_f1,
        "OOF Macro F1": oof_macro_f1,
        "OOF Weighted F1": oof_weighted_f1,
        "Total Training Time (seconds)": total_training_time
    }

    print("\nOOF Classification Report:")
    print(
        classification_report(
            y,
            oof_predictions,
            labels=classes,
            zero_division=0
        )
    )

print("\n" + "=" * 70)
print("FINAL 5-FOLD SIGNER-INDEPENDENT RESULTS")
print("=" * 70)

results_df = pd.DataFrame(all_results).T

print(results_df.round(4).to_string())

print("\nEvaluation completed.")
print("No model or dataset files were saved or modified.")
