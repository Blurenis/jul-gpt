"""Download the public Kaggle archive locally, checking lengths and its ZIP directory."""
import argparse
import concurrent.futures
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

import requests


DATASET = "carlosgdcj/genius-song-lyrics-with-language-information"
API = "https://www.kaggle.com/api/v1/datasets"


def download(out: Path, workers: int = 4) -> None:
    if workers < 1:
        raise ValueError("workers must be positive")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Archive already exists at {out}")
    card = requests.get(f"{API}/view/{DATASET}", timeout=60)
    card.raise_for_status()
    metadata = card.json()
    with requests.get(f"{API}/download/{DATASET}", stream=True, timeout=60) as response:
        response.raise_for_status()
        url = response.url
        size = int(response.headers["Content-Length"])
        revision = metadata["currentVersionNumber"]
    parts = out.parent / f".{out.name}.v{revision}-{size}.parts"
    parts.mkdir(exist_ok=True)
    chunk = 32 * 1024**2
    starts = list(range(0, size, chunk))

    def fetch(start: int) -> Path:
        end = min(start + chunk, size) - 1
        part = parts / str(start)
        if part.exists() and part.stat().st_size == end - start + 1:
            return part
        for attempt in range(4):
            try:
                have = part.stat().st_size if part.exists() else 0
                if have > end - start + 1:
                    raise ValueError(f"Oversized partial range {part}")
                with requests.get(url, headers={"Range": f"bytes={start + have}-{end}"},
                                  stream=True, timeout=90) as r:
                    r.raise_for_status()
                    if r.headers.get("Content-Range") != f"bytes {start + have}-{end}/{size}":
                        raise ValueError("Kaggle did not return the requested byte range")
                    with part.open("ab") as target:
                        for block in r.iter_content(1024**2):
                            target.write(block)
                if part.stat().st_size != end - start + 1:
                    raise IOError("Truncated download")
                return part
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("Download retries exhausted")

    staging = out.with_suffix(out.suffix + ".assembling")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool, staging.open("wb") as dest:
        for part in pool.map(fetch, starts):
            with part.open("rb") as source:
                shutil.copyfileobj(source, dest, length=1024**2)
    with zipfile.ZipFile(staging) as archive:
        csv_member = archive.getinfo("song_lyrics.csv")
        if csv_member.file_size != metadata["totalBytesNullable"]:
            raise ValueError("Archive member size differs from the Kaggle dataset card")
    hasher = hashlib.sha256()
    with staging.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            hasher.update(block)
    checksum = hasher.hexdigest()
    staging.replace(out)
    for start in starts:
        (parts / str(start)).unlink()
    parts.rmdir()
    provenance = {"dataset": DATASET, "version": revision, "bytes": size,
                  "sha256": checksum, "license": metadata["licenseNameNullable"],
                  "dataset_updated": metadata["lastUpdated"]}
    out.with_name(out.name + ".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/genius.zip"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    download(args.out, args.workers)
