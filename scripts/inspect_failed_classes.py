import pandas as pd
from PIL import Image
from src.hand_crop import crop_hand_for_asl

df = pd.read_csv("datasets/processed/asl_alphabet/train.csv")

for label in ["K", "W", "X"]:
    row = df[df["label"] == label].iloc[0]
    image = Image.open(row["image_path"]).convert("RGB")
    crop = crop_hand_for_asl(image)

    print(label, "DETECTED" if crop is not None else "NOT DETECTED")
    if crop:
        crop.save(f"debug_{label}.jpg")
