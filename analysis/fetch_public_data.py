"""Fetch pinned public datasets for offline numerical checks (no extraction).

No author-supplied program is executed. Existing data are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "berkeley": (
        7187202,
        [
            ("Fig2.csv", 8452, "894b694107aee107c0dbc087a83ff67d",
             "af48be5a03b26d1ad8d692e709c0f83474096e84d212d1a5209f2b8e70a71618"),
            ("Fig3a.csv", 697, "b4a5143c90bcbdc4c3ade2403c46bbc0",
             "bf525f36d5eb238314b3bf01257eb720a9dbacedc16a4e2871f0a868ce89bcc6"),
            ("Fig3b.csv", 1227, "24ff4be91b3db71016c5439d8cec6031",
             "ea6b9b6c2e08e514fe2ee635c1ccbccf7ee10632c37a65cfc98b262d0a5bef6b"),
            ("Fig3c.csv", 9329, "da0ed570c8abf9ff38250cbeb1bf1aed",
             "fdb38bfa3faa4d181b19ff206dd51c9cbe39c2f2566708922b49a7321f27b7d1"),
            ("Fig3d.csv", 1174, "62a14deeb880948a24d7fcda7169e01e",
             "cce5f3028c1953fca2c04c387341d90d1da87b3ef72711f8b9e4d1ef959d7f3c"),
        ],
    ),
    "aion": (
        19592552,
        [
            ("data_analysis.zip", 134533837, "f2898d155564d1ec9e11cdea17e76de6",
             "16d694bd3fa7ac9f40cb80a302232fdf49b33eff3b6297dcbc119c4d669f22b6")
        ],
    ),
}


def verify(path: Path, size: int, md5: str, sha256: str) -> None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size != size:
        raise ValueError(f"missing or incorrect size: {path.name}")
    with path.open("rb") as stream:
        a = hashlib.file_digest(stream, "md5").hexdigest()
    with path.open("rb") as stream:
        b = hashlib.file_digest(stream, "sha256").hexdigest()
    if a != md5 or b != sha256:
        raise ValueError(f"checksum mismatch: {path.name}")


def fetch(record: int, item: tuple, root: Path, check_only: bool) -> Path:
    name, size, md5, sha256 = item
    dest = root / f"external_zenodo_{record}" / name
    if dest.exists() or dest.is_symlink() or check_only:
        verify(dest, size, md5, sha256)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.parent.is_symlink():
        raise ValueError("refusing symlink dataset directory")
    url = f"https://zenodo.org/records/{record}/files/{name}?download=1"
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            temp = Path(out.name)
            total = 0
            with urlopen(url, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > size:
                        raise ValueError("download exceeded pinned byte count")
                    out.write(chunk)
        verify(temp, size, md5, sha256)
        # Atomic no-overwrite publication of a verified local file.
        os.link(temp, dest)
        verify(dest, size, md5, sha256)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["berkeley", "aion", "both"],
                        default="both")
    parser.add_argument("--check-only", action="store_true",
                        help="verify local files without network access")
    args = parser.parse_args()
    names = DATASETS if args.dataset == "both" else (args.dataset,)
    for dataset in names:
        record, items = DATASETS[dataset]
        for item in items:
            path = fetch(record, item, ROOT / "data", args.check_only)
            print(f"verified: {path.name} (Zenodo {record})")


if __name__ == "__main__":
    main()
