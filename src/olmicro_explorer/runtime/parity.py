"""Explain cross-platform differences in the pinned public report."""

import csv
import io
import json
import math
import re

# No relative tolerance for large numbers. IDs and counts must match exactly.
TOLERANCE = 1e-12
DECIMAL = re.compile(r"-?\d+(?:\.\d+(?:e[+-]?\d+)?|e[+-]?\d+)", re.IGNORECASE)
SCRIPT = re.compile(r'<script(?: type="application/json" id="\w+">\s*|>const D\s*=\s*)')


def payload(text, name):
    """Preserve all HTML and JS surrounding the single JSON data block."""
    if name.endswith(".json"):
        return "", json.loads(text)
    if name.endswith(".csv"):

        def cell(value):
            return float(value) if DECIMAL.fullmatch(value) else value

        return "", [[cell(v) for v in row] for row in csv.reader(io.StringIO(text))]
    tag = SCRIPT.search(text)
    if not tag:
        raise ValueError("No embedded dataset")
    data, end = json.JSONDecoder().raw_decode(text, tag.end())
    return (text[: tag.end()], text[end:]), data


def explain(name, expected, actual):
    """Accept only roundoff and recorded NumPy versions in the audit provenance."""
    stats = {"changed_floats": 0, "max_abs_error": 0.0}

    def compare(a, b, path):
        if type(a) is not type(b):
            raise ValueError(f"Type changed at {path}")
        if isinstance(a, dict):
            if list(a) != list(b):
                raise ValueError(f"Keys changed at {path}")
            for k in a:
                compare(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            if len(a) != len(b):
                raise ValueError(f"Length changed at {path}")
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{path}[{i}]")
        elif a != b:
            if isinstance(a, float) and math.isclose(
                a, b, rel_tol=0, abs_tol=TOLERANCE
            ):
                stats["changed_floats"] += 1
                stats["max_abs_error"] = max(stats["max_abs_error"], abs(a - b))
            elif (
                path == "$.provenance.numpy_version"
                and name.startswith("answerability-audit/")
                and isinstance(a, str)
                and re.fullmatch(r"\d+\.\d+\.\d+", b)
            ):
                stats["numpy_version"] = [a, b]
            else:
                raise ValueError(f"Value changed at {path}")

    try:
        first, a = payload(expected, name)
        second, b = payload(actual, name)
        if first != second:
            raise ValueError("HTML or script changed outside data")
        compare(a, b, "$")
        if not stats["changed_floats"] and "numpy_version" not in stats:
            raise ValueError("Unexplained serialization difference")
    except (ValueError, csv.Error) as exc:
        stats["error"] = str(exc)
    return stats
