"""Check that a saved measurement was produced by the code in this checkout.

Each measurement records the SHA-256 digest of the source files that produced it.
Report builders call `matches` before they show a measurement, so a page never
mixes results from different code.

Some later changes to a source file leave what it measures unchanged: a package
move, a renamed import, or an optional argument whose default keeps the original
behaviour. `legacy_sources.json` lists those files. Each entry names the digest of
the current file, the earlier digests it replaces and the reason. An entry only
applies while the current file still has exactly the listed digest, so any later
edit has to be reviewed and recorded again.
"""

import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
LEGACY = json.loads((PACKAGE / "legacy_sources.json").read_text())


def digest(path) -> str:
    """SHA-256 of a file's bytes, as recorded in measurement metadata."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matches(path, expected: str) -> bool:
    """True if `path` is the file that produced a measurement recorded as `expected`.

    `path` is a source file in this package (a Path or a module's `__file__`).
    Files outside the package must match exactly.
    """
    actual = digest(path)
    if actual == expected:
        return True
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(PACKAGE):
        return False
    entry = LEGACY.get(resolved.relative_to(PACKAGE).as_posix())
    if not entry or entry["source"] != actual:
        return False
    previous = entry["previous"]
    return expected in (previous if isinstance(previous, list) else [previous])
