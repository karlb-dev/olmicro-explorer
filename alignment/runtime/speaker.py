"""Persistent measurements for the speaker study."""

from pathlib import Path

from . import archive
from .pack import RUNS

AREA = "outputs/speaker-03"
MANIFEST = "speaker-03.json"
STUDIES = {
    "3b": (
        "matrix",
        "roles",
        "written",
        "patch",
        "duel",
        "triad",
        "route",
        "titles",
        "longform",
    ),
    "275m": ("matrix", "roles"),
}
MODELS = {"3b": "olmicro-2.7b-base", "275m": "olmicro-275m-base"}


def files():
    return {
        f"{MODELS[size]}/{k}.json.gz": Path(RUNS[size]) / "speaker" / (k + ".json.gz")
        for size, studies in STUDIES.items()
        for k in studies
    }


def publish(store):
    archive.publish(store, AREA, MANIFEST, files())


def recover(store):
    archive.recover(store, AREA, MANIFEST, files())


def check(store):
    return archive.check(store, MANIFEST, files())
