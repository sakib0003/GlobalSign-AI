
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.patches import FancyBboxPatch

from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "datasets" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = (
    PROCESSED_DIR / "bdsl126_landmarks_clean_train.csv"
)

VAL_CSV = (
    PROCESSED_DIR / "bdsl126_landmarks_clean_val.csv"
)

MODEL_PATH = (
    MODEL_DIR / "bdsl126_landmark_model_clean.joblib"
)


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading clean landmark datasets...")

if not TRAIN_CSV.exists():
    raise FileNotFoundError(TRAIN_CSV)

if not VAL_CSV.exists():
    raise FileNotFoundError(VAL_CSV)

train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print("Train samples:", len(train_df))
print("Validation samples:", len(val_df))

print("Train classes:", train_df["label"].nunique())
print("Validation classes:", val_df["label"].nunique())


# ==========================================
# FEATURES AND LABELS
# ==========================================

excluded_columns = [
    "label",
    "split",
    "source"
]

feature_columns = [
    col
    for col in train_df.columns
    if col not in excluded_columns
]

if not feature_columns:
    raise ValueError("No feature columns found.")

if feature_columns != [
    col
    for col in val_df.columns
    if col not in excluded_columns
]:
    raise ValueError(
        "Train/Validation feature columns do not match!"
    )

if set(train_df["label"].unique()) != set(
    val_df["label"].unique()
):
    raise ValueError(
        "Train/Validation class lists do not match!"
    )


X_train = train_df[
    feature_columns
].astype(np.float32)

y_train = train_df["label"].astype(str)

X_val = val_df[
    feature_columns
].astype(np.float32)

y_val = val_df["label"].astype(str)


if X_train.isna().any().any():
    raise ValueError("Missing values found in training features.")

if X_val.isna().any().any():
    raise ValueError("Missing values found in validation features.")


# ==========================================
# TRAIN EXTRATREES MODEL
# ==========================================

print("\n" + "=" * 55)
print("TRAINING EXTRATREES CLASSIFIER")
print("=" * 55)

model = ExtraTreesClassifier(
    n_estimators=300,
    max_features="sqrt",
    class_weight="balanced",
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nModel training started...")

model.fit(
    X_train,
    y_train
)

print("Model training completed!")


# ==========================================
# REAL MODEL VALIDATION
# ==========================================

print("\nEvaluating model...")

predictions = model.predict(X_val)

# Actual validation accuracy

accuracy = accuracy_score(
    y_val,
    predictions
)

# Actual number of classes

total_classes = len(model.classes_)

# Classification report

report = classification_report(
    y_val,
    predictions,
    zero_division=0
)

# Confusion matrix

matrix = confusion_matrix(
    y_val,
    predictions,
    labels=model.classes_
)


# ==========================================
# PRINT REAL RESULTS
# ==========================================

print("\n" + "=" * 55)
print("BDSL126 REAL MODEL RESULTS")
print("=" * 55)

print(
    f"Validation Accuracy: {accuracy * 100:.2f}%"
)

print("Training Samples:", len(X_train))

print("Validation Samples:", len(X_val))

print("Word Classes:", total_classes)

print("Classifier: ExtraTrees")

print("\nClassification Report:")

print(report)


# ==========================================
# SAVE MODEL
# ==========================================

model_data = {
    "model": model,
    "feature_columns": feature_columns,
    "classes": list(model.classes_),
    "normalized": True
}

joblib.dump(
    model_data,
    MODEL_PATH
)

print("\nModel saved:", MODEL_PATH)


# ==========================================
# SAVE TEXT REPORT
# ==========================================

report_path = (
    REPORT_DIR / "bdsl126_landmark_clean_report.txt"
)

with open(
    report_path,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "BdSL126 ExtraTrees Model Report\n\n"
    )

    file.write(
        f"Validation Accuracy: {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Train samples: {len(X_train)}\n"
    )

    file.write(
        f"Validation samples: {len(X_val)}\n"
    )

    file.write(
        f"Word classes: {total_classes}\n"
    )

    file.write(
        "Classifier: ExtraTrees\n\n"
    )

    file.write(report)


# ==========================================
# SAVE CONFUSION MATRIX
# ==========================================

matrix_path = (
    REPORT_DIR / "bdsl126_landmark_clean_confusion.csv"
)

confusion_df = pd.DataFrame(
    matrix,
    index=model.classes_,
    columns=model.classes_
)

confusion_df.to_csv(
    matrix_path,
    encoding="utf-8-sig"
)

print("\nReport saved:", report_path)

print("Confusion matrix saved:", matrix_path)


# ==========================================
# BDSL126 THREE-CARD DASHBOARD
# ==========================================

print("\nGenerating Real Accuracy Dashboard...")


def show_results_dashboard(
    accuracy,
    total_classes
):

    fig, ax = plt.subplots(
        figsize=(12, 3.6)
    )

    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)

    ax.axis("off")

    # Dashboard title

    ax.text(
        0.05,
        3.15,
        "Results: BdSL Word Recognition",
        fontsize=21,
        fontweight="bold",
        color="#1C2C45"
    )

    # Three result cards

    cards = [
        {
            "x": 0.25,
            "value": f"{accuracy * 100:.2f}%",
            "title": "Reported validation accuracy",
            "subtitle": "Existing dataset split",
            "color": "#36577F"
        },
        {
            "x": 4.15,
            "value": str(total_classes),
            "title": "Word classes",
            "subtitle": "BdSL126",
            "color": "#A51F35"
        },
        {
            "x": 8.05,
            "value": "ExtraTrees",
            "title": "Classifier family",
            "subtitle": "Hand + pose features",
            "color": "#A51F35"
        }
    ]

    for card in cards:

        x = card["x"]

        # Card background

        rectangle = FancyBboxPatch(
            (x, 0.55),
            3.05,
            1.75,
            boxstyle=(
                "round,pad=0.035,"
                "rounding_size=0.25"
            ),
            facecolor="#FFFFFF",
            edgecolor="#D8D8D8",
            linewidth=1.2
        )

        ax.add_patch(rectangle)

        # Main result

        ax.text(
            x + 0.20,
            1.80,
            card["value"],
            fontsize=22 if card["value"] != "ExtraTrees" else 19,
            fontweight="bold",
            color=card["color"]
        )

        # Card title

        ax.text(
            x + 0.20,
            1.25,
            card["title"],
            fontsize=10.5,
            fontweight="bold",
            color="#172B4D"
        )

        # Card subtitle

        ax.text(
            x + 0.20,
            0.85,
            card["subtitle"],
            fontsize=9,
            color="#334155"
        )

    # Footer

    ax.text(
        6,
        0.18,
        "GLOBAL AI SIGN LANGUAGE TRANSLATOR",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#334155"
    )

    plt.tight_layout(pad=1)

    # Save dashboard

    dashboard_path = (
        REPORT_DIR / "bdsl126_word_results_dashboard.png"
    )

    plt.savefig(
        dashboard_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    print("\nDashboard saved:", dashboard_path)

    plt.show()

    plt.close(fig)


# ==========================================
# DISPLAY DASHBOARD
# ==========================================

show_results_dashboard(
    accuracy,
    total_classes
)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)

print("BDSL126 MODEL TRAINING COMPLETED")

print("=" * 55)

print(
    f"REAL VALIDATION ACCURACY: {accuracy * 100:.2f}%"
)

print("WORD CLASSES:", total_classes)

print("CLASSIFIER: ExtraTrees")

print("\nGenerated files:")

print(MODEL_PATH)

print(report_path)

print(matrix_path)

print(
    REPORT_DIR / "bdsl126_word_results_dashboard.png"
)

print("\nAll reports generated successfully!")
