"""Download the Genius lyrics dataset from Kaggle and keep French rap songs.

Usage:
    python data/download.py

Needs Kaggle credentials: KAGGLE_USERNAME and KAGGLE_KEY in the environment (or a .env file),
or ~/.kaggle/kaggle.json. The lyrics are copyrighted: outputs stay in data/raw and data/processed,
which are ignored by git.
"""
import os
import zipfile
from pathlib import Path

import pandas as pd

DATASET = "carlosgdcj/genius-song-lyrics-with-language-information"
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PROCESSED = HERE / "processed"
COLUMNS = ["id", "title", "artist", "year", "views", "tag", "language", "lyrics"]


def load_env():
    """Read KEY=VALUE lines from .env at the repository root, without overriding existing variables."""
    env = HERE.parent / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def download():
    """Download the zipped dataset once (about 3 GB)."""
    RAW.mkdir(parents=True, exist_ok=True)
    zips = list(RAW.glob("*.zip"))
    if zips:
        return zips[0]
    from kaggle.api.kaggle_api_extended import KaggleApi  # imported here: it authenticates on import

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(DATASET, path=str(RAW), quiet=False)
    return next(RAW.glob("*.zip"))


def filter_french_rap(archive):
    """Read the CSV inside the zip by chunks and keep rows where tag == 'rap' and language == 'fr'."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as f:
            parts = []
            for chunk in pd.read_csv(f, usecols=COLUMNS, chunksize=200_000):
                parts.append(chunk[(chunk["tag"] == "rap") & (chunk["language"] == "fr")])
    rap_fr = pd.concat(parts, ignore_index=True)
    out = PROCESSED / "rap_fr.csv"
    rap_fr.to_csv(out, index=False)
    return rap_fr, out


if __name__ == "__main__":
    load_env()
    archive = download()
    rap_fr, out = filter_french_rap(archive)
    print(f"{len(rap_fr)} French rap songs saved to {out}")
    print("\nArtists with the most songs:")
    print(rap_fr["artist"].value_counts().head(30).to_string())
