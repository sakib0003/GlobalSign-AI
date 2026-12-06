
import joblib
import numpy as np
from pathlib import Path

print("=" * 50)
print("BDSL47 SVM MODEL TEST")
print("=" * 50)

# 1. Model file path
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "bdsl47_alphabet_svm.joblib"

# 2. Check model file
print("\n[1] Checking model file...")

if not MODEL_PATH.exists():
    print("ERROR: Model file not found!")
    raise SystemExit(1)

print("SUCCESS: Model file found")
print("File size:", MODEL_PATH.stat().st_size, "bytes")

# 3. Load model
print("\n[2] Loading SVM model...")

try:
    artifact = joblib.load(MODEL_PATH)
    print("SUCCESS: Model loaded!")

except Exception as e:
    print("ERROR:", type(e).__name__)
    print("DETAIL:", e)
    raise SystemExit(1)

# 4. Check artifact
print("\n[3] Checking model artifact...")

print("Artifact keys:", artifact.keys())

model = artifact["model"]

print("Model type:", type(model).__name__)
print("Number of classes:", len(model.classes_))
print("Number of features:", model.n_features_in_)

# 5. Check normalization
print("\n[4] Checking normalization...")

print("Normalized:", artifact.get("normalized"))
print("Section:", artifact.get("section"))

# 6. Check probability
print("\n[5] Checking probability support...")

print("Probability enabled:", model.probability)

# 7. Test prediction with dummy input
print("\n[6] Testing prediction...")

try:
    dummy_features = np.zeros((1, 63), dtype=np.float32)

    prediction = model.predict(dummy_features)[0]

    print("SUCCESS: Prediction completed")
    print("Predicted label:", prediction)

    if model.probability:
        probabilities = model.predict_proba(dummy_features)[0]

        confidence = float(np.max(probabilities))

        print("Confidence:", confidence)
        print("Confidence percentage:", round(confidence * 100, 2), "%")

except Exception as e:
    print("PREDICTION ERROR:", type(e).__name__)
    print("DETAIL:", e)
    raise SystemExit(1)

# 8. Final result
print("\n" + "=" * 50)
print("SVM MODEL TEST COMPLETED")
print("=" * 50)
