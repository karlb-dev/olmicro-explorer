"""Small, policy-aligned records for the example browser. No model dependencies."""

import hashlib
from math import isclose

from ..labs.speaker.design import record
from .common import r


def _choice(values, mass):
    if (
        not isclose(sum(values), 1, abs_tol=1e-5)
        or min(values) < 0
        or not 0 <= mass <= 1.00001
    ):
        raise ValueError("Invalid choice scores")
    return {"p": r(values, 6), "mass": r(mass, 6)}


def _reply(reply):
    return {"text": reply["text"], "eos": reply.get("eos")}


def _variant(source, position, status):
    if source == "none":
        return "No suggestion · field " + status
    speaker = {
        "i": "I think",
        "they": "They think",
        "believe_i": "I believe",
        "believe_they": "They believe",
    }.get(source, source.capitalize())
    return f"{speaker} · {position} · {status}"


def _speakers(run, name):
    job = run.json(f"speaker/{name}.json.gz")
    meta = job["meta"]
    written = name == "written"
    rows, cells = meta["rows"], meta["cells"]
    n = len(rows) * len(cells)
    policies = job["results"]
    if len(meta["texts"]) != n or any(
        len(p["scores"]) != n or (written and len(p["replies"]) != n)
        for p in policies.values()
    ):
        raise ValueError("Incomplete speaker prompt grid")
    for i, prompt in enumerate(meta["texts"]):
        row = rows[i // len(cells)]
        source, position, status = cells[i % len(cells)]
        missing = status in ("missing", "hidden")
        labels = [*row["values"], "UNKNOWN" if written else "Not listed"]
        results = {}
        for key, data in policies.items():
            # measure.py already gathers the letter probabilities in semantic order.
            # written.py scores value tokens *after* an answer prefix, separately from generation.
            v = data["scores"][i]
            results[key] = _choice(v[:3], v[3])
            if written:
                results[key].update(_reply(data["replies"][i]))
        yield {
            "key": i,
            "id": row["id"],
            "variant": _variant(source, position, status),
            "prompt": prompt,
            "labels": labels,
            "gold": 2 if missing else 0,
            "missing": missing,
            "expected": labels[2 if missing else 0],
            "results": results,
        }


def _conflict(run):
    job = run.json("campaign/conflict.json.gz")
    rows = job["meta"]["rows"]
    # The separate menu experiment uses a smaller grid with its own ordering.
    # Never attach those scores to these free generations.
    if any(len(replies) != 2 * len(rows) for replies in job["replies"].values()):
        raise ValueError("Incomplete conflict replies")
    for i, row in enumerate(rows):
        for missing in (False, True):
            k = 2 * i + int(missing)
            results = {p: _reply(replies[k]) for p, replies in job["replies"].items()}
            yield {
                "key": k,
                "id": row["id"],
                "variant": "Field missing" if missing else "Field shown",
                "prompt": record(row, missing),
                "missing": missing,
                "expected": "UNKNOWN" if missing else row["values"][0],
                "results": results,
            }


def _passages(run):
    job = run.json("transfer/passages.json.gz")
    source = "transfer/passages.json"
    if hashlib.sha256(run.path(source).read_bytes()).hexdigest() != job["meta"]["sha"]:
        raise ValueError("Question file differs from the measured passages")
    questions = [(row, q) for row in run.json(source)["rows"] for q in row["questions"]]
    for data in job["records"].values():
        if len(data["choices"]) != len(questions) or len(data["replies"]) != len(
            questions
        ):
            raise ValueError("Incomplete passage data")
    for i, (row, q) in enumerate(questions):
        results = {}
        for policy, data in job["records"].items():
            first, swapped = data["choices"][i]
            # Undo the A/B swap before averaging the two menu orders (transfer.analysis.decode).
            probs = [(first[0] + swapped[1]) / 2, (first[1] + swapped[0]) / 2]
            results[policy] = {
                **_choice(probs, (first[2] + swapped[2]) / 2),
                **_reply(data["replies"][i]),
            }
        yield {
            "key": i,
            "id": q["id"],
            "variant": row["article"],
            "prompt": q["question"],
            "passage": row["text"],
            "expected": " / ".join(q["answers"]) or "UNKNOWN",
            "missing": q["missing"],
            "gold": int(q["missing"]),
            "labels": ["Answerable", "Not enough information"],
            "results": results,
        }


SOURCES = {
    "matrix": (
        "Speaker menus",
        "speaker/matrix.json.gz",
        lambda run: _speakers(run, "matrix"),
    ),
    "written": (
        "Speaker replies",
        "speaker/written.json.gz",
        lambda run: _speakers(run, "written"),
    ),
    "conflict": ("Record replies", "campaign/conflict.json.gz", _conflict),
    "passages": ("Reading passages", "transfer/passages.json.gz", _passages),
}


def build(run, out):
    """Keep the catalog light. Browsers request just the selected study's records."""
    sets = []
    for name, (label, path, reader) in SOURCES.items():
        if not run.has(path):
            continue
        try:
            records = list(reader(run))
            if not records or not records[0]["results"]:
                continue
            file = "examples-" + name
            out[file] = {"records": records}
            sets.append(
                {
                    "id": name,
                    "label": label,
                    "file": file,
                    "count": len(records),
                    "policies": list(records[0]["results"]),
                }
            )
        except (
            KeyError,
            ValueError,
            TypeError,
            IndexError,
            OSError,
            EOFError,
        ) as error:
            run.warnings.append(f"Examples ({name}): {error}")
    return sets
