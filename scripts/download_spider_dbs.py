"""
Download Spider SQLite databases for evaluation.
These are needed to run execution-accuracy tests.
"""

import argparse
import os
import subprocess
import zipfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import SPIDER_DB_DIR


SPIDER_DB_URL = "https://drive.google.com/uc?export=download&id=1iRDVHLr6a7B2Go0millbhb9yJMwOIVIN"
# Alternative: direct download from the Spider repo
SPIDER_TABLES_URL = "https://raw.githubusercontent.com/taoyds/spider/master/tables.json"


def download_with_gdown(url: str, output_path: Path):
    """Download from Google Drive using gdown."""
    try:
        import gdown
        gdown.download(url, str(output_path), quiet=False)
    except ImportError:
        print("gdown not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gdown"])
        import gdown
        gdown.download(url, str(output_path), quiet=False)


def download_tables_json(output_dir: Path):
    """Download tables.json from Spider repo."""
    import urllib.request
    tables_path = output_dir / "tables.json"
    if tables_path.exists():
        print(f"tables.json already exists at {tables_path}")
        return
    print(f"Downloading tables.json...")
    urllib.request.urlretrieve(SPIDER_TABLES_URL, str(tables_path))
    print(f"Saved to {tables_path}")


def main():
    parser = argparse.ArgumentParser(description="Download Spider SQLite databases")
    parser.add_argument(
        "--output-dir", type=str, default=str(SPIDER_DB_DIR),
        help="Output directory for databases"
    )
    parser.add_argument(
        "--tables-only", action="store_true",
        help="Only download tables.json (lighter download)"
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Always download tables.json
    download_tables_json(output_dir)

    if args.tables_only:
        print("✅ tables.json downloaded. Skipping database files.")
        return

    zip_path = output_dir / "spider_databases.zip"

    if not zip_path.exists():
        print(f"Downloading Spider databases...")
        print(f"  URL: {SPIDER_DB_URL}")
        print(f"  Destination: {zip_path}")
        print()
        print("NOTE: If the Google Drive download fails, you can manually download")
        print("the Spider dataset from: https://yale-lily.github.io/spider")
        print(f"and extract the database/ folder to: {output_dir}")
        print()

        try:
            download_with_gdown(SPIDER_DB_URL, zip_path)
        except Exception as e:
            print(f"\n⚠️  Automatic download failed: {e}")
            print(f"\nPlease manually download the Spider databases and extract to:")
            print(f"  {output_dir}")
            print("You can get them from: https://yale-lily.github.io/spider")
            return
    else:
        print(f"Using cached zip: {zip_path}")

    # Extract
    print(f"Extracting databases to {output_dir}...")
    try:
        with zipfile.ZipFile(str(zip_path), "r") as z:
            z.extractall(str(output_dir))
        print(f"✅ Extracted databases to {output_dir}")
    except zipfile.BadZipFile:
        print(f"⚠️  Downloaded file is not a valid zip. Please download manually.")
        print(f"  Delete {zip_path} and try again, or download from:")
        print(f"  https://yale-lily.github.io/spider")

    # Count databases
    db_files = list(output_dir.rglob("*.sqlite"))
    print(f"\nFound {len(db_files)} SQLite databases")


if __name__ == "__main__":
    main()
