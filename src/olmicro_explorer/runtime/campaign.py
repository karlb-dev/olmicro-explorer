"""Persistent catalog for the second alignment campaign."""

from pathlib import Path

from . import archive
from .pack import RUNS

AREA = "outputs/campaign-02"
MANIFEST = "campaign-02.json"
STEPS = (26, 64, 128, 256)
SEEDS = (17, 29, 43)
ARMS = ("sorted", "fixed", "multi", "repair")
METHODS = ("teacher", "expectation", "rloo", "group")
EXTRA = {"3b": ("conflict", "placement", "arithmetic"), "275m": ("arithmetic",)}
PAGES = {"3b": ("geometry", "conflict"), "275m": ("geometry", "training", "credit")}


def files():
    root = Path(RUNS["275m"]) / "campaign"
    names = ["decisions/sft-0.json.gz"]
    adapter = ("adapter_config.json", "adapter_model.safetensors")
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}-{seed}"
            folder = "trajectories/" + name
            names.append(folder + "/training.json")
            for step in STEPS:
                names.extend(f"{folder}/{step}/{k}" for k in adapter)
                names.append(f"decisions/{name}-{step}.json.gz")
        for method in METHODS:
            name = f"credit/{method}-{seed}"
            names.append(name + ".json.gz")
            names.extend(name + "/" + k for k in adapter)
    entries = {k: root / k for k in names}
    for size, studies in EXTRA.items():
        for key in studies:
            file = key + ".json.gz"
            entries[size + "/" + file] = Path(RUNS[size]) / "campaign" / file
    return entries


def publish(store):
    archive.publish(store, AREA, MANIFEST, files())


def recover(store):
    archive.recover(store, AREA, MANIFEST, files())


def check(store):
    return archive.check(store, MANIFEST, files())
