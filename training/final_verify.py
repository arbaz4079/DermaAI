
from pathlib import Path
from collections import Counter
import csv
from PIL import Image

BASE = Path(__file__).parent
CSV_FILE = BASE / "HAM10000_metadata.csv"

print("\n===== FINAL HAM10000 VERIFICATION =====")

# Read metadata
with open(CSV_FILE, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

required = {"image_id", "dx", "lesion_id"}

assert rows, "Metadata is empty!"
assert required.issubset(rows[0].keys()), "Required columns missing!"

metadata_ids = [r["image_id"] for r in rows]
metadata_set = set(metadata_ids)

print("Metadata records:", len(rows))
print("Unique metadata IDs:", len(metadata_set))

# Find all image files recursively
extensions = {".jpg", ".jpeg", ".png"}

image_paths = [
    p for p in BASE.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

# Map image IDs to file paths
image_map = {}

for path in image_paths:
    image_map.setdefault(path.stem, []).append(path)

image_ids = set(image_map)

# Compare images and metadata
missing = metadata_set - image_ids
unlisted = image_ids - metadata_set

duplicates = {
    image_id: paths
    for image_id, paths in image_map.items()
    if len(paths) > 1
}

print("\nTotal image files:", len(image_paths))
print("Unique image IDs:", len(image_ids))
print("Missing images:", len(missing))
print("Images missing from metadata:", len(unlisted))
print("Duplicate image IDs across folders:", len(duplicates))

# Check metadata values
missing_values = sum(
    1 for r in rows
    if not r["image_id"] or not r["dx"] or not r["lesion_id"]
)

print("Rows with missing essential values:", missing_values)

# Diagnosis distribution
print("\nDiagnosis distribution:")

for label, count in sorted(
    Counter(r["dx"] for r in rows).items()
):
    print(label, ":", count)

# Validate image readability
bad_images = []

for image_id, paths in image_map.items():
    for path in paths:
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception:
            bad_images.append(str(path))

print("\nUnreadable image files:", len(bad_images))

# Unique lesion count
lesions = {
    r["lesion_id"]
    for r in rows
    if r["lesion_id"]
}

print("Unique lesions:", len(lesions))

# Final status
passed = (
    len(rows) == 10015
    and len(metadata_set) == 10015
    and len(image_ids) == 10015
    and len(missing) == 0
    and len(unlisted) == 0
    and len(duplicates) == 0
    and missing_values == 0
    and len(bad_images) == 0
)

print("\n===== FINAL RESULT =====")
print("STATUS:", "PASSED" if passed else "NEEDS ATTENTION")

if missing:
    print("Missing IDs:", sorted(missing))

if unlisted:
    print("Unlisted IDs:", sorted(unlisted))

if duplicates:
    print("Duplicate IDs:", sorted(duplicates))

if bad_images:
    print("Unreadable files:", bad_images[:20])
