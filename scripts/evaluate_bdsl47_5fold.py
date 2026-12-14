
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT / "datasets" / "processed"
    / "bdsl47_landmarks.csv"
)

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = (
    REPORT_DIR / "bdsl47_alphabet_svm_fold_accuracy.csv"
)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading BdSL47 dataset...")

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)

print("\nAvailable Columns:")
print(df.columns.tolist())


# ==========================================
# 3. DETECT LABEL COLUMN
# ==========================================

label_candidates = [
    "label",
    "class",
    "sign",
    "target"
]

LABEL_COL = next(
    (
        col for col in label_candidates
        if col in df.columns
    ),
    None
)

if LABEL_COL is None:
    raise ValueError(
        "Label column not found. "
        f"Available columns: {df.columns.tolist()}"
    )


# ==========================================
# 4. SELECT ALPHABET DATA
# ==========================================

label_text = df[LABEL_COL].astype(str)

alphabet_mask = label_text.str.contains(
    "Sign Alphabets",
    case=False,
    na=False
)

if alphabet_mask.any():

    alphabet_df = df.loc[alphabet_mask].copy()

    alphabet_df[LABEL_COL] = (
        alphabet_df[LABEL_COL]
        .astype(str)
        .str.split("__")
        .str[-1]
    )

else:

    category_candidates = [
        "section",
        "dataset",
        "source",
        "category",
        "data_type",
        "sign_type"
    ]

    CATEGORY_COL = next(
        (
            col for col in category_candidates
            if col in df.columns
        ),
        None
    )

    if CATEGORY_COL is None:
        raise ValueError(
            "Could not identify alphabet data. "
            "Please check the label/category columns. "
            f"Available columns: {df.columns.tolist()}"
        )

    alphabet_mask = df[CATEGORY_COL].astype(str).str.contains(
        "Sign Alphabets",
        case=False,
        na=False
    )

    alphabet_df = df.loc[alphabet_mask].copy()

if alphabet_df.empty:
    raise ValueError("Alphabet dataset is empty.")


# ==========================================
# 5. DETECT SIGNER COLUMN
# ==========================================

signer_candidates = [
    "signer",
    "signer_id",
    "signer_group",
    "user",
    "user_id",
    "participant",
    "participant_id",
    "group",
    "group_id"
]

SIGNER_COL = next(
    (
        col for col in signer_candidates
        if col in alphabet_df.columns
    ),
    None
)

if SIGNER_COL is None:
    raise ValueError(
        "Signer column not found. "
        f"Available columns: {alphabet_df.columns.tolist()}"
    )


# ==========================================
# 6. LANDMARK FEATURES
# ==========================================

FEATURES = [
    f"{axis}{i:02d}"
    for i in range(21)
    for axis in ("x", "y", "z")
]

missing_features = [
    col for col in FEATURES
    if col not in alphabet_df.columns
]

if missing_features:
    raise ValueError(
        f"Missing landmark features: {missing_features}"
    )


# ==========================================
# 7. PREPARE DATA
# ==========================================

X_df = alphabet_df[FEATURES].copy()

X_df = X_df.replace(
    [np.inf, -np.inf],
    np.nan
)

X_df = X_df.fillna(0)

X = X_df.to_numpy(dtype=np.float32)

y = alphabet_df[LABEL_COL].astype(str).to_numpy()

groups = alphabet_df[SIGNER_COL].astype(str).to_numpy()

classes = np.unique(y)

total_classes = len(classes)
total_signers = len(np.unique(groups))

print("\n===================================")
print("BdSL Alphabet Dataset")
print("===================================")

print("Total Rows:", len(X))
print("Total Classes:", total_classes)
print("Total Signers:", total_signers)
print("Total Features:", X.shape[1])

if total_classes != 37:
    raise ValueError(
        f"Expected 37 alphabet classes, found {total_classes}. "
        "Check alphabet filtering before training."
    )

if total_signers < 5:
    raise ValueError(
        "At least 5 different signers are required."
    )


# ==========================================
# 8. SVM RBF MODEL
# ==========================================

model = SVC(
    C=10,
    kernel="rbf",
    gamma="scale",
    class_weight="balanced",
    probability=False,
    random_state=42
)


# ==========================================
# 9. 5-FOLD GROUP CROSS VALIDATION
# ==========================================

gkf = GroupKFold(n_splits=5)

fold_results = []

oof_predictions = np.empty(
    len(y),
    dtype=object
)

fold_accuracies = []

print("\n===================================")
print("Results: BdSL Alphabet Recognition")
print("Model: SVM RBF")
print("5-Fold GroupKFold Evaluation")
print("===================================")


for fold, (train_idx, test_idx) in enumerate(
    gkf.split(X, y, groups),
    start=1
):

    print(f"\n---------- Fold {fold}/5 ----------")

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    predictions = model.predict(X_test)

    oof_predictions[test_idx] = predictions

    # Actual fold-level accuracy
    fold_accuracy = accuracy_score(
        y_test,
        predictions
    )

    fold_accuracy_percent = fold_accuracy * 100

    fold_accuracies.append(
        fold_accuracy_percent
    )

    print(
        f"Fold {fold} Accuracy: "
        f"{fold_accuracy_percent:.2f}%"
    )

    print(
        f"Training Samples: {len(train_idx)}"
    )

    print(
        f"Testing Samples: {len(test_idx)}"
    )

    print(
        f"Training Signers: "
        f"{len(np.unique(groups[train_idx]))}"
    )

    print(
        f"Testing Signers: "
        f"{len(np.unique(groups[test_idx]))}"
    )

    print(
        f"Training Time: {training_time:.2f} seconds"
    )

    fold_results.append({
        "Fold": fold,
        "Accuracy (%)": fold_accuracy_percent,
        "Training Samples": len(train_idx),
        "Testing Samples": len(test_idx),
        "Training Signers": len(
            np.unique(groups[train_idx])
        ),
        "Testing Signers": len(
            np.unique(groups[test_idx])
        ),
        "Training Time (seconds)": training_time
    })


# ==========================================
# 10. FINAL FOLD-LEVEL RESULTS
# ==========================================

fold_df = pd.DataFrame(fold_results)

mean_fold_accuracy = np.mean(
    fold_accuracies
)

overall_oof_accuracy = accuracy_score(
    y,
    oof_predictions
) * 100

print("\n===================================")
print("FINAL FOLD-LEVEL ACCURACY")
print("Results: BdSL Alphabet Recognition")
print("Model: SVM RBF")
print("===================================")

for _, row in fold_df.iterrows():

    print(
        f"Fold {int(row['Fold'])}: "
        f"{row['Accuracy (%)']:.2f}%"
    )

print("\n-----------------------------------")

print(
    f"Mean Fold Accuracy: "
    f"{mean_fold_accuracy:.2f}%"
)

print(
    f"Overall OOF Accuracy: "
    f"{overall_oof_accuracy:.2f}%"
)


# ==========================================
# 11. SAVE CSV
# ==========================================

fold_df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\nFold results saved:")
print(OUTPUT_CSV)


# ==========================================
# 12. COMPLETED
# ==========================================

print("\n===================================")
print("EVALUATION COMPLETED SUCCESSFULLY")
print("===================================")
