
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import FancyBboxPatch

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

from landmark_utils import normalize_landmarks


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURES = [
    f"{axis}{i:02d}"
    for i in range(21)
    for axis in ("x", "y", "z")
]

REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# ALPHABET RESULTS DASHBOARD
# ==========================================

def show_alphabet_dashboard(
    accuracy,
    X_train,
    X_test,
    model,
    train_df,
    test_df,
    report_data
):

    fig = plt.figure(figsize=(12, 5.5))
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "BdSL Alphabet Recognition Results",
        fontsize=20,
        fontweight="bold",
        color="#123D69",
        y=0.96
    )

    ax1 = fig.add_axes([0.05, 0.16, 0.34, 0.68])

    ax1.pie(
        [accuracy, 1 - accuracy],
        startangle=90,
        counterclock=False,
        colors=["#16A34A", "#E5E7EB"],
        wedgeprops={
            "width": 0.17,
            "edgecolor": "white"
        }
    )

    ax1.text(
        0,
        0.08,
        f"{accuracy * 100:.2f}%",
        ha="center",
        va="center",
        fontsize=27,
        fontweight="bold",
        color="#15803D"
    )

    ax1.text(
        0,
        -0.19,
        "Test Accuracy",
        ha="center",
        va="center",
        fontsize=13,
        color="#334155"
    )

    ax1.set_title(
        "MODEL ACCURACY",
        fontsize=13,
        fontweight="bold",
        color="#123D69",
        pad=15
    )

    # Performance table

    ax2 = fig.add_axes([0.44, 0.15, 0.51, 0.72])
    ax2.axis("off")

    table_data = [
        ["Training samples", f"{len(X_train):,}"],
        ["Testing samples", f"{len(X_test):,}"],
        ["Alphabet classes", str(len(model.classes_))],
        ["Training signers", str(train_df["signer"].nunique())],
        ["Testing signers", str(test_df["signer"].nunique())],
        ["Macro F1-score", f'{report_data["macro avg"]["f1-score"]:.4f}'],
        ["Weighted F1-score", f'{report_data["weighted avg"]["f1-score"]:.4f}']
    ]

    table = ax2.table(
        cellText=table_data,
        colLabels=["Performance Metric", "Result"],
        cellLoc="left",
        loc="center",
        colWidths=[0.68, 0.32]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.85)

    for (row, col), cell in table.get_celld().items():

        cell.set_edgecolor("#DCE5EF")

        if row == 0:
            cell.set_facecolor("#123D69")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F1F6FC")
            cell.set_text_props(color="#172B4D")

    fig.text(
        0.5,
        0.035,
        "GLOBAL AI SIGN LANGUAGE TRANSLATOR",
        ha="center",
        fontsize=13,
        fontweight="bold",
        color="#123D69"
    )

    dashboard_path = (
        REPORT_DIR / "bdsl47_alphabet_accuracy_dashboard.png"
    )

    fig.savefig(
        dashboard_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    print("\nAlphabet Dashboard saved:", dashboard_path)

    plt.show()
    plt.close(fig)


# ==========================================
# DIGIT EXTRATREES REAL RESULT DASHBOARD
# ==========================================

def show_digit_extratrees_dashboard(
    accuracy,
    model,
    train_df,
    test_df
):

    accuracy_percent = accuracy * 100

    digit_class_count = len(model.classes_)

    train_signer_count = train_df["signer"].nunique()

    test_signer_count = test_df["signer"].nunique()

    fig, ax = plt.subplots(figsize=(12, 4))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)

    ax.axis("off")

    # Title

    ax.text(
        0.3,
        3.45,
        "Results: BdSL Digit Recognition",
        fontsize=22,
        fontweight="bold",
        color="#1C2C45"
    )

    # Actual model results

    cards = [
        {
            "x": 0.3,
            "value": f"{accuracy_percent:.2f}%",
            "title": "ExtraTrees accuracy",
            "subtitle": "Held-out test accuracy",
            "color": "#27845E"
        },
        {
            "x": 4.3,
            "value": str(digit_class_count),
            "title": "Digit classes",
            "subtitle": "Classes learned by the model",
            "color": "#36577F"
        },
        {
            "x": 8.3,
            "value": f"{train_signer_count} / {test_signer_count}",
            "title": "Signer split",
            "subtitle": "Train signers / Test signers",
            "color": "#A51F35"
        }
    ]

    for card in cards:

        x = card["x"]

        rectangle = FancyBboxPatch(
            (x, 0.8),
            3.3,
            2.0,
            boxstyle="round,pad=0.04,rounding_size=0.22",
            facecolor="white",
            edgecolor="#D8D8D8",
            linewidth=1.2
        )

        ax.add_patch(rectangle)

        ax.text(
            x + 0.2,
            2.25,
            card["value"],
            fontsize=23 if len(card["value"]) < 10 else 19,
            fontweight="bold",
            color=card["color"]
        )

        ax.text(
            x + 0.2,
            1.65,
            card["title"],
            fontsize=11,
            fontweight="bold",
            color="#172B4D"
        )

        ax.text(
            x + 0.2,
            1.15,
            card["subtitle"],
            fontsize=9,
            color="#334155"
        )

    # Footer

    fig.text(
        0.5,
        0.035,
        "GLOBAL AI SIGN LANGUAGE TRANSLATOR",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="#334155"
    )

    fig.tight_layout()

    dashboard_path = (
        REPORT_DIR / "bdsl47_digits_extratrees_results.png"
    )

    fig.savefig(
        dashboard_path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    print("\nDigit ExtraTrees Dashboard saved:", dashboard_path)

    plt.show()
    plt.close(fig)


# ==========================================
# TRAIN AND EVALUATE SECTION
# ==========================================

def train_section(
    df,
    section,
    output_path,
    max_per_class
):

    print("\n" + "=" * 55)
    print("Training:", section)
    print("=" * 55)

    data = df[
        df["label"].str.startswith(section + "__")
    ].copy()

    if data.empty:
        raise ValueError(f"No data found for {section}")

    # Limit samples per class

    if max_per_class > 0:

        data = pd.concat(
            [
                group.sample(
                    n=min(len(group), max_per_class),
                    random_state=42
                )
                for _, group in data.groupby("label")
            ],
            ignore_index=True
        )

    train_parts = []
    test_parts = []

    # Signer-independent split

    for label, class_df in data.groupby("label"):

        signers = sorted(class_df["signer"].unique())

        if len(signers) < 2:
            raise ValueError(
                f"Not enough signers for {label}"
            )

        test_signers = set(signers[::5])

        train_signers = set(signers) - test_signers

        train_parts.append(
            class_df[
                class_df["signer"].isin(train_signers)
            ]
        )

        test_parts.append(
            class_df[
                class_df["signer"].isin(test_signers)
            ]
        )

    train_df = pd.concat(
        train_parts,
        ignore_index=True
    )

    test_df = pd.concat(
        test_parts,
        ignore_index=True
    )

    # Verify signer leakage

    overlap = (
        set(train_df["signer"])
        & set(test_df["signer"])
    )

    if overlap:
        raise ValueError(
            f"Signer leakage detected: {overlap}"
        )

    # Normalize training landmarks

    print("\nNormalizing training landmarks...")

    X_train_values = np.vstack([
        normalize_landmarks(row)
        for row in train_df[FEATURES].to_numpy()
    ])

    # Normalize testing landmarks

    print("Normalizing testing landmarks...")

    X_test_values = np.vstack([
        normalize_landmarks(row)
        for row in test_df[FEATURES].to_numpy()
    ])

    X_train = pd.DataFrame(
        X_train_values,
        columns=FEATURES
    )

    X_test = pd.DataFrame(
        X_test_values,
        columns=FEATURES
    )

    y_train = train_df["label"].astype(str)

    y_test = test_df["label"].astype(str)

    # Dataset information

    print("\nClasses:", data["label"].nunique())

    print("Training rows:", len(train_df))

    print("Testing rows:", len(test_df))

    print(
        "Training signers:",
        train_df["signer"].nunique()
    )

    print(
        "Testing signers:",
        test_df["signer"].nunique()
    )

    # ======================================
    # EXTRATREES CLASSIFIER
    # ======================================

    model = ExtraTreesClassifier(
        n_estimators=200,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )

    print("\nExtraTrees model training started...")

    model.fit(
        X_train,
        y_train
    )

    # ======================================
    # REAL MODEL EVALUATION
    # ======================================

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    report_data = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    print(
        "\nAccuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    print("\nClassification Report:")

    print(report)

    # ======================================
    # SAVE MODEL
    # ======================================

    output = BASE_DIR / output_path

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURES,
            "section": section,
            "normalized": True
        },
        output
    )

    print("\nModel saved:", output)

    # ======================================
    # DIGIT DASHBOARD
    # ======================================

    if "Sign Digits" in section:

        show_digit_extratrees_dashboard(
            accuracy,
            model,
            train_df,
            test_df
        )

    # ======================================
    # ALPHABET DASHBOARD
    # ======================================

    elif "Sign Alphabets" in section:

        show_alphabet_dashboard(
            accuracy,
            X_train,
            X_test,
            model,
            train_df,
            test_df,
            report_data
        )

    # ======================================
    # SAVE CLASSIFICATION REPORT
    # ======================================

    if "Sign Alphabets" in section:

        report_name = "bdsl47_alphabet_report.txt"

    else:

        report_name = "bdsl47_digits_report.txt"

    report_path = REPORT_DIR / report_name

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(f"Section: {section}\n")

        file.write(
            f"Accuracy: {accuracy * 100:.2f}%\n"
        )

        file.write(
            f"Training samples: {len(X_train)}\n"
        )

        file.write(
            f"Testing samples: {len(X_test)}\n"
        )

        file.write(
            f"Classes: {len(model.classes_)}\n"
        )

        file.write(
            f"Training signers: {train_df['signer'].nunique()}\n"
        )

        file.write(
            f"Testing signers: {test_df['signer'].nunique()}\n\n"
        )

        file.write(report)

    print("\nReport saved:", report_path)


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        default="datasets/processed/bdsl47_landmarks.csv"
    )

    parser.add_argument(
        "--max-per-class",
        type=int,
        default=1000
    )

    args = parser.parse_args()

    if args.max_per_class < 0:
        raise ValueError(
            "--max-per-class must be zero or positive."
        )

    csv_path = BASE_DIR / args.csv

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    # Load dataset

    print("Loading dataset...")

    df = pd.read_csv(csv_path)

    # Check required columns

    missing_columns = [
        col
        for col in FEATURES + ["label", "signer"]
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    # Remove missing values

    df = df.dropna(
        subset=FEATURES + ["label", "signer"]
    ).copy()

    df["label"] = df["label"].astype(str)

    df["signer"] = df["signer"].astype(str)

    print("Total usable rows:", len(df))

    # ======================================
    # TRAIN ALPHABET MODEL
    # ======================================

    train_section(
        df,
        "Bangla Sign Language Dataset - Sign Alphabets",
        "models/bdsl47_alphabet_normalized.joblib",
        args.max_per_class
    )

    # ======================================
    # TRAIN DIGIT MODEL
    # ======================================

    train_section(
        df,
        "Bangla Sign Language Dataset - Sign Digits",
        "models/bdsl47_digits_normalized.joblib",
        args.max_per_class
    )

    # ======================================
    # COMPLETED
    # ======================================

    print("\n" + "=" * 55)

    print(
        "BOTH NORMALIZED MODELS TRAINED SUCCESSFULLY"
    )

    print("=" * 55)

    print("\nGenerated reports:")

    print(
        REPORT_DIR /
        "bdsl47_alphabet_accuracy_dashboard.png"
    )

    print(
        REPORT_DIR /
        "bdsl47_digits_extratrees_results.png"
    )

    print(
        REPORT_DIR /
        "bdsl47_alphabet_report.txt"
    )

    print(
        REPORT_DIR /
        "bdsl47_digits_report.txt"
    )


# ==========================================
# RUN PROJECT
# ==========================================

if __name__ == "__main__":
    main()
