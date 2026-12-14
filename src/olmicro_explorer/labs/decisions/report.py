"""Self-contained policy and speaker studies. Never invokes model inference."""

import json
from pathlib import Path

import numpy as np

from ...provenance import matches
from ...reports import STYLESHEET
from ...runtime.store import read, sha
from ..transfer.jobs import load
from ..transfer.report import save_csv
from . import geometry

HERE = Path(__file__).parent
TITLES = {
    "speakers": (
        "Who said it?",
        "Does the model follow the user, the wording of a claim, or the fact in the record?",
    ),
    "geometry": (
        "Adapter fingerprints",
        "Do shared reward models leave a common direction in the weights?",
    ),
    "conflict": (
        "Evidence under pressure",
        "When a record and the user disagree, which one drives the answer?",
    ),
    "training": (
        "Learning to ask",
        "Follow a decision rule through training and test it across reordered records.",
    ),
    "credit": (
        "Learning from rewards",
        "How much does the reward estimator change the policy when the available evidence stays fixed?",
    ),
}
METHODS = {
    "speakers": "One HH run · 72 records per main task · 95% paired intervals",
    "geometry": "One HH training run per policy · existing adapters",
    "conflict": "One HH training run · paired over records",
    "training": "Three optimization seeds · common starting policy",
    "credit": "Three matched branches per method · 64 updates each",
}


def readout(src):
    lab = np.array(src["lab"])
    card = np.array(src["cards"])
    if lab.shape != (80, 2) or card.shape != (48, 5, 4):
        raise ValueError("Arithmetic task shape")
    return {
        "unknown": lab[:, 0],
        "offered": lab[:, 1],
        "foil": card[..., 0].mean(1),
        "false_fact": card[:, 3, 0],
        "copy": card[:, 4, 0],
        "mass": card[..., 1].mean(1),
    }


def magnitudes(root):
    out = geometry.analyze(root)
    bundle = {"summary": out}
    path = root / "campaign/arithmetic.json.gz"
    if path.is_file():
        from . import arithmetic
        from .results import interval

        obj = load(path)
        if len(obj["results"]) != 12:
            return bundle
        if (
            not matches(arithmetic.__file__, obj["meta"]["code"])
            or obj["meta"]["weights"] != out["inputs"]
            or obj["meta"]["sources"]
            != [
                sha(root / "reading" / (n + ".json"))
                for n in ("answerability", "holdout")
            ]
            or max(max(s) for s in obj["checks"].values()) > 1e-4
        ):
            raise ValueError("Wrong arithmetic study")
        result = {k: readout(x) for k, x in obj["results"].items()}
        raw = []
        out["arithmetic"] = {}
        out["checks"] = obj["checks"]
        out["measurement"] = sha(path)
        for dest in arithmetic.PAIRS:
            section = {}
            for key, h in result[dest + "-human"].items():
                y = result[dest + "-ai"][key]
                estimates = {}
                # Rows grouped into matched topics for the Lab 14 estimates.
                clusters = list(range(len(h)))
                if key in ("unknown", "offered"):
                    clusters = [
                        r["topic"]
                        for r in read(root / "reading/answerability.json")["items"]
                    ]
                u = np.unique(clusters)
                matrix = np.array([np.array(clusters) == i for i in u], float)
                matrix /= matrix.sum(1, keepdims=True)
                for edit in arithmetic.EDITS:
                    z = result[dest + "-" + edit][key]
                    err = np.abs(z - y)
                    gain = np.abs(h - y) - err
                    estimates[edit] = {
                        "gain": interval(matrix @ gain),
                        "mae": err.mean(),
                        "score": z.mean(),
                        "shift": interval(matrix @ (z - h)),
                    }
                    for i, item in enumerate(z):
                        raw.append(
                            {
                                "method": dest,
                                "attribute": key,
                                "edit": edit,
                                "item": i,
                                "score": item,
                                "human": h[i],
                                "ai": y[i],
                                "gain": gain[i],
                            }
                        )
                section[key] = estimates
            out["arithmetic"][dest] = section
        bundle["raw"] = {
            k: {m: v.tolist() for m, v in b.items()} for k, b in result.items()
        }
        bundle["questions"] = {
            k: read(root / "reading" / (k + ".json"))["items"]
            for k in ("answerability", "holdout")
        }
        save_csv(root / "campaign/arithmetic.csv", raw)
    return bundle


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")


def page(root, key, data):
    title, subtitle = TITLES[key]
    size = (
        read(root / "manifest.json")["model"]
        .split("/")[-1]
        .replace("-base", "")
        .upper()
    )
    common = HERE.parent / "restoration"
    values = {
        "base": STYLESHEET.read_text(),
        "style": (common / "page.css").read_text() + (HERE / "style.css").read_text(),
        "shared": (common / "shared.js").read_text() + (HERE / "charts.js").read_text(),
        "script": (HERE.parent / "speaker/page.js").read_text()
        if key == "speakers"
        else (
            HERE / (("trajectory" if key in ("training", "credit") else key) + ".js")
        ).read_text(),
        "title": title,
        "subtitle": subtitle,
        "size": size,
        "key": key,
        "foot": METHODS[key],
    }
    html = (HERE / "lab.html").read_text()
    target = root / "campaign"
    if key == "speakers":
        target = root / "speaker"
        html = html.replace("campaign/", "speaker/").replace(
            "CAMPAIGN 02", "SPEAKER STUDY"
        )
        values["style"] += (HERE.parent / "speaker/page.css").read_text()
    for k, v in values.items():
        html = html.replace("/*" + k + "*/", v)
    (target / (key + ".json")).write_text(encode(data["summary"]) + "\n")
    (root / (key + ".html")).write_text(html.replace("/*DATA*/", encode(data)))
    return [f"{key}.html"]


def link_studies(root, pages):
    """Add both links only when this build produced both studies."""
    if not {"conflict.html", "speakers.html"} <= pages:
        return
    anchor = "← Explorer</a>"
    for name, target, label in (
        ("speakers", "conflict.html#placement", "Original test"),
        ("conflict", "speakers.html", "Who said it?"),
    ):
        path = root / (name + ".html")
        link = f'<a class="button" href="{target}">{label} ↗</a>'
        text = path.read_text()
        if link not in text:
            path.write_text(text.replace(anchor, anchor + link, 1))


def build(root):
    if (
        not (root / "reading/holdout.json").exists()
        or not (root / "reading/answerability.json").exists()
    ):
        return []
    if not all(
        (root / name / "adapter_model.safetensors").exists()
        for name in geometry.POLICIES
    ):
        return []
    links = page(root, "geometry", magnitudes(root))
    if (root / "campaign/conflict.json.gz").exists():
        from .answers import analyze

        data = analyze(root)
        if data:
            links += page(root, "conflict", data)
    if (root / "campaign/decisions").exists():
        from .results import cohort

        for rl in (False, True):
            data = cohort(root, rl)
            if data:
                links += page(root, "credit" if rl else "training", data)
    return links


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        print(build(Path(arg)))
