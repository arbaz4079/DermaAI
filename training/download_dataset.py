
from pathlib import Path
from huggingface_hub import snapshot_download

REPO_ID = "arbaz4079/ham10000-skin-cancer-dataset"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOWNLOAD_DIR = PROJECT_ROOT / "data" / "downloaded"

def main():
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading HAM10000 dataset from Hugging Face...")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(DOWNLOAD_DIR),
    )

    print("\nDataset download completed!")
    print("Location:", DOWNLOAD_DIR)

if __name__ == "__main__":
    main()
