
from pathlib import Path
import joblib
import numpy as np

from src.features import normalize_bdsl
from src.asl_cnn import ASLCNNPredictor


ROOT = Path(__file__).resolve().parent.parent


class SignModelLoader:

    def __init__(self):

        # BdSL Alphabet - SVM Model
        self.bdsl_alphabet = joblib.load(
            ROOT / "models" / "bdsl47_alphabet_svm.joblib"
        )

        # BdSL Digits - ExtraTrees Model
        self.bdsl_digits = joblib.load(
            ROOT / "models" / "bdsl47_digits_normalized.joblib"
        )

        # ASL - Existing CNN Model
        self.asl_cnn = ASLCNNPredictor()

    def predict_bdsl(self, raw_landmarks, mode="alphabet"):

        # Select model
        if mode == "digits":
            artifact = self.bdsl_digits
        else:
            artifact = self.bdsl_alphabet

        # Normalize hand landmarks
        features = normalize_bdsl(raw_landmarks).reshape(1, -1)

        # Predict probabilities
        model = artifact["model"]

        probabilities = model.predict_proba(features)[0]

        # Get highest probability
        index = int(np.argmax(probabilities))

        label = str(model.classes_[index])

        # Return prediction
        return {
            "label": label.split("__")[-1],
            "confidence": float(probabilities[index]),
            "language": "BdSL"
        }

    def predict_asl_image(self, image):

        return self.asl_cnn.predict(image)
