
"""
Create group-safe HAM10000 train, validation and test splits.

Ratios:
    Training   : 70%
    Validation : 15%
    Testing    : 15%

Images from the same lesion_id never cross splits.
"""

import csv
from pathlib import Path
from collections import Counter

from sklearn.model_selection import GroupShuffleSplit


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset"
METADATA_FILE = DATASET_DIR / "HAM10000_metadata.csv"

OUTPUT_DIR = ROOT_DIR / "data" / "interim"
OUTPUT_FILE = OUTPUT_DIR / "splits.csv"

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD METADATA
# --------------------------------------------------

print("\n===== HAM10000 DATASET SPLITTING =====")

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        f"Metadata not found: {METADATA_FILE}"
    )

with open(METADATA_FILE, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

required = {"image_id", "dx", "lesion_id"}

if not rows or not required.issubset(rows[0].keys()):
    raise ValueError("Required metadata columns are missing.")

print("Metadata records:", len(rows))


# --------------------------------------------------
# 3. FIND ALL IMAGE FILES
# --------------------------------------------------

extensions = {".jpg", ".jpeg", ".png"}

image_map = {}

for path in DATASET_DIR.rglob("*"):

    if path.is_file() and path.suffix.lower() in extensions:

        image_id = path.stem

        if image_id in image_map:
            raise ValueError(
                f"Duplicate image ID found: {image_id}\n"
                f"{image_map[image_id]}\n{path}"
            )

        image_map[image_id] = path

print("Image files found:", len(image_map))


# --------------------------------------------------
# 4. VALIDATE METADATA
# --------------------------------------------------

metadata_ids = [row["image_id"] for row in rows]

if len(metadata_ids) != len(set(metadata_ids)):
    raise ValueError("Duplicate image IDs in metadata.")

for row in rows:

    if not row["image_id"] or not row["dx"] or not row["lesion_id"]:
        raise ValueError("Missing essential metadata values.")

missing = set(metadata_ids) - set(image_map)

if missing:
    print(
        f"Metadata records without local images: "
        f"{len(missing)} (excluded)"
    )

extra = set(image_map) - set(metadata_ids)

if extra:
    raise ValueError(
        f"{len(extra)} images are not listed in metadata."
    )

rows = [row for row in rows if row["image_id"] in image_map]
metadata_ids = [row["image_id"] for row in rows]

print("Usable image records:", len(rows))
print("Image and metadata matching: PASSED")


# --------------------------------------------------
# 5. CHECK LESION LABEL CONSISTENCY
# --------------------------------------------------

lesion_labels = {}

for row in rows:

    lesion_id = row["lesion_id"]
    diagnosis = row["dx"]

    if lesion_id in lesion_labels:
        if lesion_labels[lesion_id] != diagnosis:
            raise ValueError(
                f"Inconsistent diagnosis for lesion: {lesion_id}"
            )
    else:
        lesion_labels[lesion_id] = diagnosis


# --------------------------------------------------
# 6. FIRST SPLIT: 70% TRAIN / 30% TEMPORARY
# --------------------------------------------------

indices = list(range(len(rows)))
groups = [row["lesion_id"] for row in rows]

first_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=RANDOM_STATE
)

train_indices, temporary_indices = next(
    first_split.split(indices, groups=groups)
)


# --------------------------------------------------
# 7. SECOND SPLIT: 15% VALIDATION / 15% TEST
# --------------------------------------------------

temporary_rows = [
    rows[index] for index in temporary_indices
]

temporary_groups = [
    row["lesion_id"] for row in temporary_rows
]

second_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=RANDOM_STATE
)

validation_local, test_local = next(
    second_split.split(
        list(range(len(temporary_rows))),
        groups=temporary_groups
    )
)

validation_indices = [
    temporary_indices[index] for index in validation_local
]

test_indices = [
    temporary_indices[index] for index in test_local
]


# --------------------------------------------------
# 8. BUILD FINAL SPLITS
# --------------------------------------------------

split_indices = {
    "train": train_indices,
    "validation": validation_indices,
    "test": test_indices
}

split_groups = {}

for split_name, selected_indices in split_indices.items():

    split_groups[split_name] = {
        rows[index]["lesion_id"]
        for index in selected_indices
    }


# --------------------------------------------------
# 9. VERIFY NO LESION LEAKAGE
# --------------------------------------------------

train_groups = split_groups["train"]
validation_groups = split_groups["validation"]
test_groups = split_groups["test"]

assert train_groups.isdisjoint(validation_groups)
assert train_groups.isdisjoint(test_groups)
assert validation_groups.isdisjoint(test_groups)

print("\nLesion separation: PASSED")


# --------------------------------------------------
# 10. CREATE OUTPUT MANIFEST
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "image_id",
    "lesion_id",
    "dx",
    "split",
    "image_path"
]

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for split_name, selected_indices in split_indices.items():

        for index in selected_indices:

            row = rows[index]
            image_path = image_map[row["image_id"]]

            relative_path = image_path.relative_to(
                ROOT_DIR
            ).as_posix()

            writer.writerow({
                "image_id": row["image_id"],
                "lesion_id": row["lesion_id"],
                "dx": row["dx"],
                "split": split_name,
                "image_path": relative_path
            })


# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n===== SPLIT SUMMARY =====")

for split_name, selected_indices in split_indices.items():

    print(
        f"{split_name.upper():12}: "
        f"{len(selected_indices):5} images "
        f"({len(selected_indices) / len(rows) * 100:.2f}%)"
    )

print("\n===== CLASS DISTRIBUTION =====")

for split_name, selected_indices in split_indices.items():

    counts = Counter(
        rows[index]["dx"] for index in selected_indices
    )

    print(f"\n{split_name.upper()}")

    for diagnosis, count in sorted(counts.items()):
        print(f"  {diagnosis}: {count}")


# --------------------------------------------------
# 12. FINAL VALIDATION
# --------------------------------------------------

total = (
    len(train_indices)
    + len(validation_indices)
    + len(test_indices)
)

assert total == len(rows)

print("\nManifest saved:", OUTPUT_FILE)
print("Total images assigned:", total)
print("Lesion leakage: NONE")
print("\n===== SPLITTING COMPLETED SUCCESSFULLY =====")
