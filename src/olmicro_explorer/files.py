"""File helpers shared by every lab: content digests, JSON, gzip JSON and CSV tables."""

import csv
import gzip
import hashlib
import json
from pathlib import Path


def digest(path):
    """SHA-256 of a file's bytes, the identity recorded for inputs, code and weights."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_gz(path):
    """Read a gzip-compressed JSON measurement."""
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def write_gz(path, data):
    """Write compact gzip JSON atomically. A fixed mtime keeps equal data byte-identical."""
    path = Path(path)
    part = path.with_suffix(".part")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    part.write_bytes(gzip.compress(raw, mtime=0))
    part.replace(path)


def write_csv(path, rows):
    """Write a list of dicts as CSV, with the first row's keys as the header."""
    with Path(path).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
