
import csv
import shutil
from pathlib import Path

project = Path(__file__).resolve().parent.parent
upload = project / "hf_upload"

metadata_file = upload / "HAM10000_metadata.csv"
images_dir = upload / "images"
backup_file = project / "data" / "interim" / "HAM10000_metadata_original_backup.csv"

# Collect image IDs from the actual 10,008 image files
image_ids = {
    image.stem
    for image in images_dir.rglob("*")
    if image.is_file()
    and image.suffix.lower() in {".jpg", ".jpeg", ".png"}
}

# Read metadata
with metadata_file.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

if not fieldnames or "image_id" not in fieldnames:
    raise ValueError("Metadata must contain an image_id column.")

# Keep only metadata belonging to available images
filtered_rows = [
    row for row in rows
    if row["image_id"] in image_ids
]

if len(filtered_rows) != len(image_ids):
    raise ValueError(
        f"Mismatch: {len(image_ids)} images but "
        f"{len(filtered_rows)} matching metadata rows."
    )

# Keep the original metadata outside hf_upload
backup_file.parent.mkdir(parents=True, exist_ok=True)
if not backup_file.exists():
    shutil.copy2(metadata_file, backup_file)

# Save filtered metadata
with metadata_file.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(filtered_rows)

print("Original metadata rows:", len(rows))
print("Filtered metadata rows:", len(filtered_rows))
print("Available images:", len(image_ids))
print("Backup saved:", backup_file)
print("Metadata filtering completed.")
