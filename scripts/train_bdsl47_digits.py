
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
MAX_PER_CLASS = 1000
TEST_SIZE = 0.20

DATASET_PATH = Path("datasets/processed/bdsl47_landmarks.csv")

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_PATH = MODEL_DIR / "bdsl47_digits_extratrees.joblib"
REPORT_PATH = REPORT_DIR / "bdsl47_digits_report.txt"
PREDICTIONS_PATH = REPORT_DIR / "bdsl47_digits_predictions.csv"
METRICS_PATH = REPORT_DIR / "bdsl47_digits_metrics.json"
CONFUSION_PATH = REPORT_DIR / "bdsl47_digits_confusion_matrix.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LANDMARK FEATURES
# ============================================================

FEATURES = [
    f"{axis}{i:02d}"
    for i in range(21)
    for axis in ("x", "y", "z")
]


# ============================================================
# 3. LANDMARK NORMALIZATION
# ============================================================

def normalize_landmarks(values):
    """
    Normalize 21 hand landmarks:
    - Wrist (landmark 0) becomes the origin.
    - Coordinates are divided by maximum 3D distance.
    """

    points = np.asarray(values, dtype=np.float32).reshape(21, 3)

    # Wrist origin
    points = points - points[0]

    # Scale normalization
    distances = np.linalg.norm(points, axis=1)
    max_distance = np.max(distances)

    if max_distance > 1e-8:
        points = points / max_distance

    return points.flatten()


# ============================================================
# 4. LOAD DATASET
# ============================================================

print("\nLoading BdSL47 dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print("Dataset shape:", df.shape)
print("\nAvailable columns:")
print(df.columns.tolist())


# ============================================================
# 5. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = FEATURES + ["label", "signer"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 6. SELECT DIGIT DATASET
# ============================================================

print("\nSelecting BdSL Digit dataset...")

digit_mask = (
    df["label"]
    .astype(str)
    .str.contains("Sign Digits", case=False, na=False)
)

digit_df = df.loc[digit_mask].copy()

print("Digit samples:", len(digit_df))

if digit_df.empty:
    raise ValueError(
        "No digit samples found. Check the label column."
    )


# ============================================================
# 7. EXTRACT CLASS LABELS
# ============================================================

digit_df["class_label"] = (
    digit_df["label"]
    .astype(str)
    .str.split("__")
    .str[-1]
    .str.strip()
)

expected_classes = [
    f"sign{i:02d}"
    for i in range(10)
]

print("\nDetected classes:")
print(sorted(digit_df["class_label"].unique()))

digit_df = digit_df[
    digit_df["class_label"].isin(expected_classes)
].copy()

print("\nValid digit samples:", len(digit_df))

if digit_df.empty:
    raise ValueError("No valid digit classes found.")


# ============================================================
# 8. CLEAN DATA
# ============================================================

digit_df[FEATURES] = digit_df[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

digit_df = digit_df.dropna(
    subset=FEATURES + ["class_label", "signer"]
).copy()

digit_df = digit_df[
    np.isfinite(digit_df[FEATURES]).all(axis=1)
].copy()

print("\nSamples after cleaning:", len(digit_df))


# ============================================================
# 9. BALANCE / LIMIT SAMPLES PER CLASS
# ============================================================

print("\nDigit Classes:")
print(sorted(digit_df["class_label"].unique()))

print("\nSamples per class before sampling:")
print(
    digit_df["class_label"]
    .value_counts()
    .sort_index()
)

sampled_groups = []

for class_name, group in digit_df.groupby("class_label"):

    sampled_group = group.sample(
        n=min(len(group), MAX_PER_CLASS),
        random_state=RANDOM_STATE
    )

    sampled_groups.append(sampled_group)

digit_df = pd.concat(
    sampled_groups,
    ignore_index=True
)

print("\nSamples per class after sampling:")
print(
    digit_df["class_label"]
    .value_counts()
    .sort_index()
)

print("\nTotal samples:", len(digit_df))


# ============================================================
# 10. NORMALIZE LANDMARKS
# ============================================================

print("\nNormalizing landmarks...")

X = np.vstack([
    normalize_landmarks(row)
    for row in digit_df[FEATURES].to_numpy()
])

y = digit_df["class_label"].to_numpy()

groups = digit_df["signer"].astype(str).to_numpy()

print("Feature matrix shape:", X.shape)
print("Label shape:", y.shape)
print("Unique signers:", len(np.unique(groups)))


# ============================================================
# 11. SIGNER-INDEPENDENT TRAIN / TEST SPLIT
# ============================================================

print("\nCreating signer-independent split...")

unique_signers = np.unique(groups)

if len(unique_signers) < 2:
    raise ValueError(
        "At least two different signers are required."
    )

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]

train_signers = set(groups[train_indices])
test_signers = set(groups[test_indices])

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training signers:", len(train_signers))
print("Testing signers:", len(test_signers))

print("Training classes:", len(np.unique(y_train)))
print("Testing classes:", len(np.unique(y_test)))

overlap = train_signers.intersection(test_signers)

if overlap:
    raise RuntimeError(
        f"Signer leakage detected: {overlap}"
    )

missing_test_classes = sorted(
    set(expected_classes) - set(np.unique(y_test))
)

if missing_test_classes:
    print(
        "\nWARNING: Some classes are missing from test data:",
        missing_test_classes
    )


# ============================================================
# 12. TRAIN EXTRA TREES MODEL
# ============================================================

print("\nTraining ExtraTrees model...")
print("Please wait...")

model = ExtraTreesClassifier(
    n_estimators=200,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)

print("\nTraining completed!")


# ============================================================
# 13. PREDICTION
# ============================================================

print("\nEvaluating model...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n================================")
print("BdSL DIGIT RECOGNITION RESULTS")
print("================================")

print(f"Accuracy:   {accuracy:.4f}")
print(f"Macro F1:   {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")


# ============================================================
# 14. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    y_pred,
    labels=expected_classes,
    target_names=expected_classes,
    zero_division=0
)

print("\nClassification Report:")
print(report)


# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=expected_classes
)

cm_df = pd.DataFrame(
    cm,
    index=expected_classes,
    columns=expected_classes
)

cm_df.index.name = "Actual"
cm_df.columns.name = "Predicted"

cm_df.to_csv(CONFUSION_PATH)

print("\nConfusion matrix saved:")
print(CONFUSION_PATH)


# ============================================================
# 16. SAVE PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "actual": y_test,
    "predicted": y_pred,
    "correct": y_test == y_pred
})

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

print("\nPredictions saved:")
print(PREDICTIONS_PATH)


# ============================================================
# 17. SAVE CLASSIFICATION REPORT
# ============================================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write("BdSL47 Digit Recognition Report\n")
    file.write("================================\n\n")

    file.write(f"Dataset samples: {len(digit_df)}\n")
    file.write(f"Training samples: {len(X_train)}\n")
    file.write(f"Testing samples: {len(X_test)}\n")

    file.write(
        f"Training signers: {len(train_signers)}\n"
    )

    file.write(
        f"Testing signers: {len(test_signers)}\n\n"
    )

    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Macro F1: {macro_f1:.4f}\n")
    file.write(f"Weighted F1: {weighted_f1:.4f}\n\n")

    file.write("Classification Report:\n")
    file.write(report)


# ============================================================
# 18. SAVE METRICS JSON
# ============================================================

metrics = {
    "dataset": "BdSL47 Sign Digits",
    "total_samples": int(len(digit_df)),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test)),
    "training_signers": int(len(train_signers)),
    "testing_signers": int(len(test_signers)),
    "classes": expected_classes,
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "model": "ExtraTreesClassifier"
}

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ============================================================
# 19. SAVE MODEL
# ============================================================

print("\nSaving trained model...")

joblib.dump(
    {
        "model": model,
        "classes": expected_classes,
        "features": FEATURES,
        "normalization": "wrist_origin_max_distance"
    },
    MODEL_PATH
)

print("\n================================")
print("ALL TASKS COMPLETED")
print("================================")

print("\nSaved files:")
print("Model:", MODEL_PATH)
print("Report:", REPORT_PATH)
print("Predictions:", PREDICTIONS_PATH)
print("Metrics:", METRICS_PATH)
print("Confusion Matrix:", CONFUSION_PATH)

print("\nFinal Accuracy:", f"{accuracy:.4f}")
print("Final Macro F1:", f"{macro_f1:.4f}")
print("Final Weighted F1:", f"{weighted_f1:.4f}")
