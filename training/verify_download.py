
import csv
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "downloaded"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def read_ids(csv_path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames or "image_id" not in reader.fieldnames:
            raise ValueError(f"Missing image_id column: {csv_path}")

        return [row["image_id"] for row in reader]

def main():
    metadata_file = DATA_DIR / "HAM10000_metadata.csv"
    splits_file = DATA_DIR / "splits.csv"

    if not metadata_file.exists() or not splits_file.exists():
        raise FileNotFoundError(
            "Metadata or splits.csv not found in data/downloaded."
        )

    images = [
        p for p in (DATA_DIR / "images").rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    image_ids = [p.stem for p in images]
    metadata_ids = read_ids(metadata_file)
    split_ids = read_ids(splits_file)

    image_set = set(image_ids)
    metadata_set = set(metadata_ids)
    split_set = set(split_ids)

    print("Images:", len(images))
    print("Unique image IDs:", len(image_set))
    print("Metadata records:", len(metadata_ids))
    print("Split entries:", len(split_ids))
    print("Images missing metadata:", len(image_set - metadata_set))
    print("Images missing split:", len(image_set - split_set))
    print("Extra metadata:", len(metadata_set - image_set))
    print("Extra split entries:", len(split_set - image_set))
    print("Duplicate image IDs:", len(image_ids) - len(image_set))

    if (
        len(images) == 10008
        and len(image_set) == 10008
        and len(metadata_ids) == 10008
        and len(split_ids) == 10008
        and image_set == metadata_set == split_set
    ):
        print("\nSUCCESS: Downloaded dataset verified!")
    else:
        print("\nWARNING: Dataset verification needs attention.")

if __name__ == "__main__":
    main()
