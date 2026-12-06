
from pathlib import Path
import torch
from PIL import Image

from src.asl_cnn import ASLCNNPredictor
from src.asl_experiment_predictor import ASLExperimentPredictor

ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "datasets" / "raw" / "asl_alphabet" / "asl_alphabet_train"

print("Loading old model...")
old_model = ASLCNNPredictor()

print("Loading new model...")
new_model = ASLExperimentPredictor()

test_labels = ["A", "W"]

for label in test_labels:

    folder = TEST_DIR / label

    images = sorted(folder.glob("*.jpg"))[:5]

    print("\n" + "=" * 45)
    print("ACTUAL SIGN:", label)
    print("=" * 45)

    for image_path in images:

        image = Image.open(image_path).convert("RGB")

        old_result = old_model.predict(image)
        new_result = new_model.predict(image)

        print("\nImage:", image_path.name)

        print(
            "OLD MODEL:",
            old_result["label"],
            f'{old_result["confidence"] * 100:.2f}%'
        )

        print(
            "NEW MODEL:",
            new_result["label"],
            f'{new_result["confidence"] * 100:.2f}%'
        )

        print("NEW MODEL TOP 5:")

        for item in new_result["top5"]:
            print(
                f'  {item["label"]}: '
                f'{item["confidence"] * 100:.2f}%'
            )

        old_correct = old_result["label"] == label
        new_correct = new_result["label"] == label

        print("Old correct:", old_correct)
        print("New correct:", new_correct)

print("\nMODEL COMPARISON FINISHED")
