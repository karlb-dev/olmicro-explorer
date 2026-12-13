"""Read and package the reviewed model measurements and supplementary studies."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import details, site
from .provenance import PACKS, REVISION

DATASETS = Path(__file__).resolve().parents[3] / "runsets" / "results"
ARCHIVES = {"measurements.zip": "data", "supplements.zip": "studies"}


def members(runs, group):
    """Only admit public JSON and the individually reviewed study attachments."""
    if [run["id"] for run in runs] != list(PACKS):
        raise ValueError("Unexpected models in the collection")
    names = []
    for run in runs:
        model = run["id"]
        if group == "data":
            for key in run["files"]:
                if not site.valid_name(key):
                    raise ValueError(f"Invalid measurement key {key}")
                names.append(f"data/{model}/{key}.json")
        elif group == "studies":
            if not set(run["assets"]).issubset(details.ALLOWED):
                raise ValueError("Unknown study attachment")
            names.extend(f"studies/{model}/{name}" for name in run["assets"])
        else:
            raise ValueError(group)
    return sorted(names)


def package(source, destination):
    """Import the reference export once. Exclude its UI, wrappers and derived claims."""
    site.check(source)
    runs = json.loads((source / "explorer.json").read_bytes())["runs"]
    for run in runs:
        run["files"] = [key for key in run["files"] if key != "findings"]
        run.pop("label")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"source": REVISION, "runs": runs, "sha256": {}}
    for name, group in ARCHIVES.items():
        path = destination / name
        with ZipFile(path, "x") as archive:
            for member in members(runs, group):
                info = ZipInfo(member)
                info.create_system = 3
                archive.writestr(info, (source / member).read_bytes(), ZIP_DEFLATED, 6)
        manifest["sha256"][name] = sha256(path.read_bytes()).hexdigest()
    with (destination / "collection.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")


def stage(root, datasets=DATASETS):
    """Populate an empty build tree using declared paths and verified bytes only."""
    manifest = json.loads((datasets / "collection.json").read_bytes())
    if manifest["source"] != REVISION:
        raise ValueError("Unknown input collection")
    runs = manifest["runs"]
    for name, group in ARCHIVES.items():
        path = datasets / name
        if sha256(path.read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise ValueError(f"Checksum mismatch for {name}")
        with ZipFile(path) as archive:
            expected = members(runs, group)
            if sorted(archive.namelist()) != expected:
                raise ValueError(f"Unexpected files in {name}")
            for member in expected:
                if archive.getinfo(member).file_size > site.LIMIT:
                    raise ValueError(f"Oversized entry {member}")
                target = root / member
                target.parent.mkdir(parents=True, exist_ok=True)
                content = archive.read(member)
                target.write_bytes(
                    details.study_header(content)
                    if member.endswith(".html")
                    else content
                )
    for model, digests in PACKS.items():
        for key, digest in digests.items():
            path = root / "data" / model / f"{key}.json"
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected {key} input for {model}")
    return runs
