
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "interim" / "splits.csv"

print("\n===== DATASET SPLIT VALIDATION =====")

if not MANIFEST.exists():
    raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

with open(MANIFEST, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

required = {"image_id", "lesion_id", "dx", "split", "image_path"}

if not rows or not required.issubset(rows[0].keys()):
    raise ValueError("Required manifest columns are missing.")

# 1. Check total records
print("Total records:", len(rows))

# 2. Check split distribution
split_counts = Counter(row["split"] for row in rows)

print("\nSplit distribution:")

for name in ["train", "validation", "test"]:
    count = split_counts[name]
    percentage = count / len(rows) * 100
    print(f"{name}: {count} ({percentage:.2f}%)")

# 3. Check image paths
missing_files = [
    row["image_path"]
    for row in rows
    if not (ROOT / row["image_path"]).is_file()
]

print("\nMissing image files:", len(missing_files))

# 4. Check duplicate image IDs
image_ids = [row["image_id"] for row in rows]
duplicate_ids = len(image_ids) - len(set(image_ids))

print("Duplicate image IDs:", duplicate_ids)

# 5. Check lesion leakage
lesion_sets = {}

for row in rows:
    lesion_sets.setdefault(row["split"], set()).add(row["lesion_id"])

train = lesion_sets.get("train", set())
validation = lesion_sets.get("validation", set())
test = lesion_sets.get("test", set())

leakage = (
    train & validation
    or train & test
    or validation & test
)

print("Lesion leakage:", len(leakage))

# 6. Check diagnosis distribution
print("\nDiagnosis distribution:")

for split in ["train", "validation", "test"]:
    counts = Counter(
        row["dx"] for row in rows
        if row["split"] == split
    )

    print(f"\n{split.upper()}")

    for diagnosis, count in sorted(counts.items()):
        print(f"  {diagnosis}: {count}")

# 7. Final result
valid_splits = set(split_counts) == {
    "train", "validation", "test"
}

passed = (
    len(rows) == 10008
    and valid_splits
    and duplicate_ids == 0
    and len(missing_files) == 0
    and len(leakage) == 0
    and all(row["lesion_id"] for row in rows)
)

print("\n===== FINAL VALIDATION =====")
print("STATUS:", "PASSED" if passed else "FAILED")

if missing_files:
    print("Missing paths:", missing_files[:10])

if leakage:
    print("Overlapping lesions:", list(leakage)[:10])
