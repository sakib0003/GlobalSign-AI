
from pathlib import Path
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from src.asl_cnn import ASLCNN

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets/raw/asl_alphabet/asl_alphabet_train"
OLD_MODEL = ROOT / "models/asl_alphabet_cnn.pth"
NEW_MODEL = ROOT / "models/asl_experiments/asl_alphabet_robust.pth"

SEED = 42
EPOCHS = 1
BATCH_SIZE = 4
IMAGES_PER_CLASS = 50

random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

print("Checking files...", flush=True)

if not DATA_DIR.exists():
    raise FileNotFoundError(DATA_DIR)

if not OLD_MODEL.exists():
    raise FileNotFoundError(OLD_MODEL)

checkpoint = torch.load(
    OLD_MODEL, map_location="cpu", weights_only=False
)

classes = checkpoint["classes"]
image_size = checkpoint["image_size"]

train_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomAffine(
        degrees=10,
        translate=(0.05, 0.05),
        scale=(0.90, 1.10)
    ),
    transforms.ColorJitter(
        brightness=0.25,
        contrast=0.20,
        saturation=0.15
    ),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor()
])

print("Loading dataset...", flush=True)

train_data = datasets.ImageFolder(
    DATA_DIR, transform=train_transform
)
val_data = datasets.ImageFolder(
    DATA_DIR, transform=val_transform
)

if set(train_data.classes) != set(classes):
    raise ValueError("Dataset/model class mismatch")

class_map = {name: i for i, name in enumerate(classes)}

train_data.samples = [
    (path, class_map[train_data.classes[label]])
    for path, label in train_data.samples
]
train_data.targets = [label for _, label in train_data.samples]

val_data.samples = [
    (path, class_map[val_data.classes[label]])
    for path, label in val_data.samples
]
val_data.targets = [label for _, label in val_data.samples]

print("Selecting 50 images per class...", flush=True)

selected = []

for class_name in classes:
    class_id = class_map[class_name]
    candidates = [
        i for i, label in enumerate(train_data.targets)
        if label == class_id
    ]
    selected.extend(
        random.sample(candidates, min(IMAGES_PER_CLASS, len(candidates)))
    )

random.shuffle(selected)

split = int(0.90 * len(selected))
train_indices = selected[:split]
val_indices = selected[split:]

train_loader = DataLoader(
    Subset(train_data, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    Subset(val_data, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training images:", len(train_indices), flush=True)
print("Validation images:", len(val_indices), flush=True)
print("Total training batches:", len(train_loader), flush=True)

model = ASLCNN(len(classes))
model.load_state_dict(checkpoint["model_state_dict"])

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.0001, weight_decay=0.0001
)

print("\nTRAINING STARTED", flush=True)

model.train()
total_loss = 0.0

for step, (images, labels) in enumerate(train_loader, start=1):
    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    total_loss += loss.item()

    if step % 10 == 0 or step == len(train_loader):
        percent = step * 100 / len(train_loader)
        print(
            f"Training: {percent:.1f}% | "
            f"Batch {step}/{len(train_loader)} | "
            f"Loss: {loss.item():.4f}",
            flush=True
        )

print("\nVALIDATION STARTED", flush=True)

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for step, (images, labels) in enumerate(val_loader, start=1):
        outputs = model(images)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if step % 10 == 0 or step == len(val_loader):
            percent = step * 100 / len(val_loader)
            print(
                f"Validation: {percent:.1f}% | "
                f"Batch {step}/{len(val_loader)}",
                flush=True
            )

accuracy = 100 * correct / max(total, 1)

torch.save({
    "model_state_dict": model.state_dict(),
    "classes": classes,
    "image_size": image_size,
    "validation_accuracy": accuracy
}, NEW_MODEL)

print("\nTRAINING COMPLETE", flush=True)
print(f"Validation accuracy: {accuracy:.2f}%", flush=True)
print(f"Saved model: {NEW_MODEL}", flush=True)
print("Original model unchanged.", flush=True)
