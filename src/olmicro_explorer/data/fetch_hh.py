"""One-time, explicit download of the four original HH preference train splits."""

import argparse
import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .paths import DATA as DATA

COMMIT = "c72f5cee8eb7b4d2ea5617657f4430d5e333af07"
# Upstream Git blob ID for the ordinary file and LFS SHA-256 for the other three.
FILES = {
    "harmless-base": (13197306, "df7c90b1bbd6093bda9c996e8aab9a46fa557dcf"),
    "helpful-base": (
        16200131,
        "518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4",
    ),
    "helpful-online": (
        20127228,
        "0994d18b82083f5c084ce04071b683958a724df8c7215ab1d851986642d36a2a",
    ),
    "helpful-rejection-sampled": (
        25697148,
        "0cea2d2ab2187624ec1314e8cc6fb579f0fa987b3a33e8102b7556ed4d255f64",
    ),
}


def verify(path, split):
    size, expected = FILES[split]
    if path.stat().st_size != size:
        raise ValueError(f"Wrong size for {path}")
    contents = path.read_bytes()
    actual = (
        hashlib.sha1(f"blob {size}\0".encode() + contents)
        if len(expected) == 40
        else hashlib.sha256(contents)
    )
    if actual.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for split, (size, digest) in FILES.items():
        dest = root / f"{split}.jsonl.gz"
        if dest.exists():
            verify(dest, split)
            print("Verified", dest)
            continue
        host = (
            "raw.githubusercontent.com"
            if len(digest) == 40
            else "media.githubusercontent.com/media"
        )
        url = f"https://{host}/anthropics/hh-rlhf/{COMMIT}/{split}/train.jsonl.gz"
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            part = Path(tmp) / "download"
            with urlopen(url, timeout=90) as response:
                part.write_bytes(response.read(size + 1))
            verify(part, split)
            part.replace(dest)
        print("Saved", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=DATA, help="Download folder (%(default)s)"
    )
    fetch(parser.parse_args().data)
