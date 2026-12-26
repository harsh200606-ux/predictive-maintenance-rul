"""Copy the FD001 files from a downloaded zip or folder into data/raw/.

Usage: python -m src.download_data path/to/download.zip
"""
import io
import sys
import zipfile
from pathlib import Path

from src.config import DATA_FILES, RAW_DIR


def extract_zip(source: Path | io.BytesIO) -> None:
    """Extract the needed files, looking inside nested zips too."""
    with zipfile.ZipFile(source) as archive:
        for name in archive.namelist():
            base = Path(name).name
            if base in DATA_FILES:
                (RAW_DIR / base).write_bytes(archive.read(name))
            elif base.lower().endswith(".zip"):
                extract_zip(io.BytesIO(archive.read(name)))


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(
            "Search 'NASA C-MAPSS' on NASA's data portal or Kaggle, download it,\n"
            "then run: python -m src.download_data <zip or folder path>"
        )
    source = Path(sys.argv[1])
    if not source.exists():
        sys.exit(f"Not found: {source}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        for name in DATA_FILES:
            for match in source.rglob(name):
                (RAW_DIR / name).write_bytes(match.read_bytes())
    else:
        extract_zip(source)

    missing = [f for f in DATA_FILES if not (RAW_DIR / f).exists()]
    if missing:
        sys.exit(f"Missing files: {missing}")
    print(f"Data is ready in {RAW_DIR}")


if __name__ == "__main__":
    main()