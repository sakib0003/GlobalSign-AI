
import os
import joblib

files = [
    "models/bdsl47_alphabet_svm.joblib",
    "models/comparison_SVM_RBF.joblib"
]

print("\n========== SVM MODEL COMPARISON ==========")

for path in files:
    print("\n--------------------------------")
    print("File:", path)

    if not os.path.exists(path):
        print("NOT FOUND")
        continue

    data = joblib.load(path)
    model = data["model"]

    print("Size:", round(os.path.getsize(path) / (1024 * 1024), 2), "MB")
    print("Model:", type(model).__name__)
    print("Classes:", len(model.classes_))
    print("Features:", len(data["feature_columns"]))
    print("Normalized:", data.get("normalized"))
    print("Section:", data.get("section"))
    print("Parameters:", model.get_params())

print("\n========== CHECK COMPLETE ==========")
