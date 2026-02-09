import os
import torch
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms

from vision.models.model import PlantDiseaseModel
from vision.training.dataset import PlantDiseaseDataset
from vision.training.losses import get_loss
from vision.training.metrics import multilabel_f1


# =====================
# CONFIG (SANITY FIRST)
# =====================
NUM_EPOCHS = 3            # 🔥 не 10
BATCH_SIZE = 4            # 🔥 безопасно
LEARNING_RATE = 1e-3
TRAIN_SPLIT = 0.8
SEED = 42


# =====================
# REPRODUCIBILITY
# =====================
torch.manual_seed(SEED)


# =====================
# TRANSFORMS
# =====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================
# TRAIN / VAL STEPS
# =====================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_logits, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            all_logits.append(logits)
            all_labels.append(labels)

    f1 = multilabel_f1(
        torch.cat(all_labels),
        torch.cat(all_logits),
        threshold=0.5
    )

    return total_loss / len(loader), f1


# =====================
# MAIN
# =====================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ---- classes ----
    DATASET_ROOT = "vision/data/raw/plant-disease-detection"

    class_names = sorted([
        d for d in os.listdir(DATASET_ROOT)
        if os.path.isdir(os.path.join(DATASET_ROOT, d))
    ])
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    num_classes = len(class_to_idx)

    print(f"Number of classes: {num_classes}")

    # ---- dataset ----
    dataset = PlantDiseaseDataset(
        csv_file="vision/data/splits/train.csv",
        image_dir=DATASET_ROOT,
        transform=transform,
        class_to_idx=class_to_idx
    )

    # ---- split ----
    train_size = int(len(dataset) * TRAIN_SPLIT)
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ---- model ----
    model = PlantDiseaseModel(num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = get_loss()

    best_f1 = 0.0

    # ---- loop ----
    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_f1 = validate(
            model, val_loader, criterion, device
        )

        print(
            f"[Epoch {epoch}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            os.makedirs("vision/models/checkpoints", exist_ok=True)
            torch.save(
                model.state_dict(),
                "vision/models/checkpoints/best.pt"
            )
            print(f"  -> Best model saved (F1={val_f1:.4f})")

        torch.save(
            model.state_dict(),
            "vision/models/checkpoints/sanity.pt"
        )
        print("Sanity checkpoint saved")


if __name__ == "__main__":
    main()
