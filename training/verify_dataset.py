
from pathlib import Path
import csv

BASE_DIR = Path(__file__).parent

# Find metadata
csv_path = next(BASE_DIR.rglob("HAM10000_metadata.csv"))

with open(csv_path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# Find all image formats
extensions = {".jpg", ".jpeg", ".png"}

all_images = [
    p for p in BASE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

available_ids = {p.stem for p in all_images}

# Identify missing image IDs
missing_ids = sorted(
    row["image_id"]
    for row in rows
    if row["image_id"] not in available_ids
)

print("\n===== MISSING IMAGE DETAILS =====")
print("Total missing:", len(missing_ids))

for image_id in missing_ids:
    print(image_id)

# Save report
report_path = BASE_DIR / "missing_image_report.txt"

report_path.write_text(
    "\n".join(missing_ids),
    encoding="utf-8"
)

print("\nReport saved:", report_path)
