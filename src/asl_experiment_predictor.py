
from pathlib import Path
import torch
from torchvision import transforms
from src.asl_cnn import ASLCNN

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "models" / "asl_experiments" / "asl_alphabet_robust.pth"
)


class ASLExperimentPredictor:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(MODEL_PATH)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=False
        )

        self.classes = checkpoint["classes"]
        self.image_size = checkpoint["image_size"]

        self.model = ASLCNN(len(self.classes))

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize(
                (self.image_size, self.image_size)
            ),
            transforms.ToTensor()
        ])

    def predict(self, image):

        image = image.convert("RGB")

        tensor = self.transform(image).unsqueeze(0)

        with torch.no_grad():

            probabilities = torch.softmax(
                self.model(tensor), dim=1
            )[0]

        top_values, top_indices = torch.topk(
            probabilities, k=min(5, len(self.classes))
        )

        results = []

        for value, index in zip(
            top_values.tolist(),
            top_indices.tolist()
        ):

            results.append({
                "label": self.classes[index],
                "confidence": float(value)
            })

        best = results[0]

        return {
            "label": best["label"],
            "confidence": best["confidence"],
            "language": "ASL",
            "top5": results
        }
