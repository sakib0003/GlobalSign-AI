import pandas as pd
from PIL import Image
from src.hand_crop import crop_hand_for_asl

df = pd.read_csv("datasets/processed/asl_alphabet/train.csv")
sample = df.groupby("label", group_keys=False).head(10)

results = {}

for _, row in sample.iterrows():
    image = Image.open(row["image_path"]).convert("RGB")
    detected = crop_hand_for_asl(image) is not None
    label = row["label"]
    results[label] = results.get(label, [0, 0])
    results[label][0] += int(detected)
    results[label][1] += 1

for label, (ok, total) in results.items():
    print(f"{label}: {ok}/{total}")

print("\nTOTAL:", sum(x[0] for x in results.values()), "/", len(sample))
