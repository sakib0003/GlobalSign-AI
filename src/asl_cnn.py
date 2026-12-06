from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "asl_alphabet_cnn.pth"

class ASLCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ASLCNNPredictor:
    def __init__(self):
        checkpoint = torch.load(
            MODEL_PATH, map_location="cpu", weights_only=False
        )
        self.classes = checkpoint["classes"]
        self.image_size = checkpoint["image_size"]

        self.model = ASLCNN(len(self.classes))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor()
        ])

    def predict(self, image):
        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0)

        with torch.no_grad():
            probabilities = torch.softmax(
                self.model(tensor), dim=1
            )[0]

        index = int(probabilities.argmax())
        return {
            "label": self.classes[index],
            "confidence": float(probabilities[index]),
            "language": "ASL"
        }
