import pandas as pd
from PIL import Image
from src.hand_crop import crop_hand_for_asl

df = pd.read_csv("datasets/processed/asl_alphabet/train.csv")
rows = df[df["label"].isin(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))].groupby("label").first().reset_index()

ok = 0
total = 0

for _, row in rows.iterrows():
    image = Image.open(row["image_path"]).convert("RGB")
    crop = crop_hand_for_asl(image)
    total += 1

    if crop is not None:
        ok += 1
        print(row["label"], "DETECTED")
    else:
        print(row["label"], "NOT DETECTED")

print(f"\nTOTAL: {ok}/{total}")
