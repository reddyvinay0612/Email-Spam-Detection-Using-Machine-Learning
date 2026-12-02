"""Download public spam/phishing corpora via kagglehub into data/raw/ (gitignored)."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATASETS, RAW_DATA_DIR  # noqa: E402


def download_kaggle_dataset(key: str, slug: str, force: bool = False) -> Path:
    """Download a Kaggle dataset into data/raw/<key>/ using kagglehub."""
    target_dir = RAW_DATA_DIR / key
    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        print(f"[{key}] Already present at {target_dir}; skipping download.")
        return target_dir

    # Store kagglehub cache inside workspace so sandboxed runs can access it
    cache_dir = RAW_DATA_DIR / ".kagglehub_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = str(cache_dir)

    import kagglehub

    print(f"[{key}] Downloading {slug} via kagglehub...")
    downloaded_path = Path(kagglehub.dataset_download(slug))
    target_dir.mkdir(parents=True, exist_ok=True)

    for item in downloaded_path.rglob("*"):
        if item.is_file():
            rel = item.relative_to(downloaded_path)
            dest = target_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest)

    files = [p.name for p in target_dir.rglob("*") if p.is_file()]
    print(f"[{key}] Downloaded {len(files)} file(s): {files}")
    return target_dir


def download_nltk_resources() -> None:
    """Ensure NLTK stopwords corpus is downloaded into project-local nltk_data."""
    import nltk

    nltk_dir = RAW_DATA_DIR / "nltk_data"
    nltk_dir.mkdir(parents=True, exist_ok=True)
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))
    try:
        nltk.data.find("corpora/stopwords")
        print("[nltk] stopwords already available.")
    except LookupError:
        print(f"[nltk] Downloading stopwords to {nltk_dir}...")
        nltk.download("stopwords", download_dir=str(nltk_dir), quiet=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets A, B, C and NLTK stopwords.")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist.")
    parser.add_argument(
        "--keys",
        nargs="+",
        default=list(DATASETS.keys()),
        choices=list(DATASETS.keys()),
        help="Dataset keys to download (default: A B C).",
    )
    args = parser.parse_args()

    download_nltk_resources()
    for key in args.keys:
        info = DATASETS[key]
        download_kaggle_dataset(key=key, slug=info["kaggle_slug"], force=args.force)


if __name__ == "__main__":
    main()
