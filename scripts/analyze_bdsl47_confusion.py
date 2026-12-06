
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from landmark_utils import normalize_landmarks

CSV_PATH = os.path.join(
    ROOT, "datasets", "processed", "bdsl47_landmarks.csv"
)

OUTPUT_DIR = os.path.join(ROOT, "reports", "bdsl47_confusion")
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_SPLITS = 5
RANDOM_STATE = 42

print("\nLoading BdSL alphabet dataset...")

df = pd.read_csv(CSV_PATH)

alphabet = df[
    df["label"].astype(str).str.contains(
        "Sign Alphabets", case=False, na=False
    )
].copy()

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

print("Rows:", len(y))
print("Classes:", len(classes))
print("Signers:", len(np.unique(groups)))

print("\nNormalizing landmarks...")

X = np.array(
    [normalize_landmarks(row) for row in X_raw],
    dtype=np.float32
)

cv = GroupKFold(n_splits=N_SPLITS)
folds = list(cv.split(X, y, groups))

oof_predictions = np.empty(len(y), dtype=object)
test_counts = np.zeros(len(y), dtype=np.int32)

print("\nRunning 5-fold SVM evaluation...")

for fold_number, (train_idx, test_idx) in enumerate(folds, 1):

    train_signers = set(groups[train_idx])
    test_signers = set(groups[test_idx])

    if train_signers.intersection(test_signers):
        raise RuntimeError("Signer leakage detected!")

    model = SVC(
        C=10,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=False,
        random_state=RANDOM_STATE
    )

    model.fit(X[train_idx], y[train_idx])

    predictions = model.predict(X[test_idx])

    oof_predictions[test_idx] = predictions
    test_counts[test_idx] += 1

    accuracy = accuracy_score(y[test_idx], predictions)

    print(
        f"Fold {fold_number}: "
        f"Accuracy={accuracy * 100:.2f}% | "
        f"Test signers={sorted(np.unique(groups[test_idx]))}"
    )

if not np.all(test_counts == 1):
    raise RuntimeError("OOF prediction verification failed!")

oof_accuracy = accuracy_score(y, oof_predictions)

print("\nOOF Accuracy:", round(oof_accuracy * 100, 2), "%")

# Confusion matrix
cm = confusion_matrix(
    y,
    oof_predictions,
    labels=classes
)

# Save confusion matrix CSV
cm_df = pd.DataFrame(
    cm,
    index=classes,
    columns=classes
)

cm_path = os.path.join(OUTPUT_DIR, "svm_confusion_matrix.csv")
cm_df.to_csv(cm_path)

# Top 20 incorrect sign pairs
errors = []

for true_idx, true_label in enumerate(classes):
    for pred_idx, pred_label in enumerate(classes):

        count = int(cm[true_idx, pred_idx])

        if true_idx != pred_idx and count > 0:
            errors.append({
                "Actual Sign": true_label.split("__")[-1],
                "Predicted Sign": pred_label.split("__")[-1],
                "Error Count": count
            })

errors_df = pd.DataFrame(errors)

if not errors_df.empty:
    errors_df = errors_df.sort_values(
        "Error Count", ascending=False
    ).head(20).reset_index(drop=True)

top20_path = os.path.join(OUTPUT_DIR, "svm_top20_confusions.csv")
errors_df.to_csv(top20_path, index=False)

# Per-class performance
report = classification_report(
    y,
    oof_predictions,
    labels=classes,
    output_dict=True,
    zero_division=0
)

class_rows = []

for label in classes:
    metrics = report[label]

    class_rows.append({
        "Sign": label.split("__")[-1],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1 Score": metrics["f1-score"],
        "Support": int(metrics["support"]),
        "Wrong Predictions": int(
            np.sum((y == label) & (oof_predictions != y))
        )
    })

class_df = pd.DataFrame(class_rows)

class_path = os.path.join(OUTPUT_DIR, "svm_class_performance.csv")
class_df.to_csv(class_path, index=False)

# Confusion matrix image
plt.figure(figsize=(18, 15))

plt.imshow(cm, interpolation="nearest", aspect="auto")
plt.title("BdSL Alphabet - SVM RBF Confusion Matrix")
plt.colorbar()

short_labels = [label.split("__")[-1] for label in classes]

plt.xticks(range(len(classes)), short_labels, rotation=90)
plt.yticks(range(len(classes)), short_labels)

plt.xlabel("Predicted Sign")
plt.ylabel("Actual Sign")
plt.tight_layout()

image_path = os.path.join(OUTPUT_DIR, "svm_confusion_matrix.png")
plt.savefig(image_path, dpi=200)
plt.close()

print("\n" + "=" * 65)
print("TOP 20 MOST CONFUSED SIGN PAIRS")
print("=" * 65)

if errors_df.empty:
    print("No incorrect predictions found.")
else:
    print(errors_df.to_string(index=False))

print("\n" + "=" * 65)
print("CLASS PERFORMANCE")
print("=" * 65)

print(
    class_df.sort_values(
        "Recall", ascending=True
    ).head(15).round(4).to_string(index=False)
)

print("\nSaved reports:")
print(cm_path)
print(top20_path)
print(class_path)
print(image_path)

print("\nConfusion analysis completed.")
print("Original dataset and trained models were not modified.")
