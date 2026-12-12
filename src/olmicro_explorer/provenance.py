"""Verify saved checksums across the package move from commit 0240da7."""

import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
LEGACY = json.loads((PACKAGE / "legacy_sources.json").read_text())


def matches(path: Path, expected: str) -> bool:
    """Only allow a previous digest for its exact replacement at the same path.

    Six scripts changed loader imports. The trace producer also checks the
    relocated focus script. New measurements still record the actual file hash.
    """
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual == expected:
        return True
    resolved = path.resolve()
    if not resolved.is_relative_to(PACKAGE):
        return False
    return LEGACY.get(resolved.relative_to(PACKAGE).as_posix()) == {
        "source": actual, "previous": expected
    }
