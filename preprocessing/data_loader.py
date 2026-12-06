
import csv
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "downloaded"

IMAGE_DIR = DATA_DIR / "images"
METADATA_FILE = DATA_DIR / "HAM10000_metadata.csv"
SPLITS_FILE = DATA_DIR / "splits.csv"

IMAGE_SIZE = 224
BATCH_SIZE = 16

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

CLASS_TO_IDX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    NORMALIZE
])

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    NORMALIZE
])


# ==========================================
# CUSTOM DATASET CLASS
# ==========================================

class HAM10000Dataset(Dataset):

    def __init__(self, rows, image_lookup, transform=None):
        self.rows = rows
        self.image_lookup = image_lookup
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image_id = row["image_id"]
        label = CLASS_TO_IDX[row["dx"]]
        image_path = self.image_lookup[image_id]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# ==========================================
# CSV READER
# ==========================================

def read_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


# ==========================================
# BUILD DATA LOADERS
# ==========================================

def build_loaders():

    print("Building image lookup...")

    image_lookup = {
        path.stem: path
        for path in IMAGE_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    metadata_rows = read_csv(METADATA_FILE)
    split_rows = read_csv(SPLITS_FILE)

    metadata = {
        row["image_id"]: row
        for row in metadata_rows
    }

    print("Validating images and labels...")

    for row in split_rows:

        image_id = row["image_id"]

        if image_id not in image_lookup:
            raise FileNotFoundError(
                f"Image missing: {image_id}"
            )

        if image_id not in metadata:
            raise ValueError(
                f"Metadata missing: {image_id}"
            )

        if row["dx"] != metadata[image_id]["dx"]:
            raise ValueError(
                f"Label mismatch: {image_id}"
            )

        if row["dx"] not in CLASS_TO_IDX:
            raise ValueError(
                f"Unknown class: {row['dx']}"
            )

    # ======================================
    # GROUP DATA BY EXISTING SPLITS
    # ======================================

    split_groups = {
        "train": [],
        "validation": [],
        "test": []
    }

    for row in split_rows:

        split_name = row["split"].strip().lower()

        if split_name == "val":
            split_name = "validation"

        if split_name not in split_groups:
            raise ValueError(
                f"Unknown split name: {split_name}"
            )

        split_groups[split_name].append(row)

    if any(len(rows) == 0 for rows in split_groups.values()):
        raise ValueError(
            "One or more dataset splits are empty."
        )

    # ======================================
    # CREATE PYTORCH DATASETS
    # ======================================

    train_dataset = HAM10000Dataset(
        split_groups["train"],
        image_lookup,
        TRAIN_TRANSFORM
    )

    val_dataset = HAM10000Dataset(
        split_groups["validation"],
        image_lookup,
        EVAL_TRANSFORM
    )

    test_dataset = HAM10000Dataset(
        split_groups["test"],
        image_lookup,
        EVAL_TRANSFORM
    )

    # ======================================
    # CREATE DATA LOADERS
    # ======================================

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

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ======================================
    # DISPLAY DATASET INFORMATION
    # ======================================

    print("\nDataset split summary:")

    for name, rows in split_groups.items():

        distribution = Counter(
            row["dx"] for row in rows
        )

        print(f"\n{name.upper()}: {len(rows)} images")
        print(dict(sorted(distribution.items())))

    return train_loader, val_loader, test_loader


# ==========================================
# TEST DATA LOADER
# ==========================================

if __name__ == "__main__":

    train_loader, val_loader, test_loader = build_loaders()

    images, labels = next(iter(train_loader))

    print("\nDataLoader verification successful!")

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    print("Number of classes:", len(CLASS_NAMES))
    print("Class mapping:", CLASS_TO_IDX)
