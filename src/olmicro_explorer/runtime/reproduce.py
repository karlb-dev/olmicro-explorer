"""Check a published snapshot, rebuild it from measurements, or collect a new run."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .store import STORE, copy, read, sha, write

REPO = Path(__file__).resolve().parents[3]
SPLIT = Path("alignment/runs/colab-3b/split.json.gz")
HOLDOUT = "363a889be1e561787dbbc2eac5d182f1bd7ccde85dc6d449a0eb5eefad4c0588"
SMOKE = {
    "sft": 8,
    "sft_epochs": 1,
    "dpo": 8,
    "dpo_epochs": 1,
    "rm": 8,
    "rl": 4,
    "tokens": 8,
    "probes": 4,
    "probe_tokens": 12,
    "holdout": 8,
    "group": 2,
}


def workspace(path, plan, resume):
    """Refuse adoption of an existing folder, even one containing an old run."""
    marker = path / "reproduction.json"
    if resume:
        if not marker.is_file() or read(marker) != plan:
            raise ValueError(
                "Resume needs the same checkout, seed, inputs and settings"
            )
    else:
        path.mkdir(parents=True, exist_ok=False)
        write(marker, plan)
    # The data and model modules bind paths at import time.
    os.chdir(path)
    for name in ("CHECKPOINTS", "FOLLOWUP", "SPEAKER", "CAMPAIGN", "EXPERIMENTS"):
        os.environ.pop("OLMICRO_" + name, None)
    os.environ.update(
        PYTHONPATH=str(REPO / "src"),
        OLMICRO_WORKSPACE=str(path),
        OLMICRO_CERTAINTY=str(path / "datasets/certainty_calibration_items.csv"),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        PYTHONUNBUFFERED="1",
    )


def archive(destination, mode):
    """Keep the verified result in a new folder, excluding caches and environments."""
    from .pack import bundle

    roots = (
        ["site", "reference.json"]
        if mode == "reference"
        else ["alignment/runs/colab-3b", "validation.json"]
    )
    files = {}
    for name in [*roots, "reproduction.json"]:
        path = Path(name)
        if not path.exists():
            raise FileNotFoundError(path)
        for item in path.rglob("*") if path.is_dir() else [path]:
            if item.is_file() and item.suffix not in (".part", ".partial"):
                files[str(item)] = item
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        info = bundle(Path(tmp), mode, files)
        destination.mkdir(parents=True, exist_ok=False)
        name = mode + ".tgz"
        copy(Path(tmp) / name, destination / name, info["sha256"])
        write(destination / "archive.json", {"file": name, **info})
    print("Saved verified archive", destination / name, flush=True)


def snapshot():
    from ..pages import check
    from .reference import compare_site, published

    revision, expected = published(REPO)
    site = Path("site")
    site.mkdir()
    for name in expected:
        path = site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            subprocess.check_output(["git", "-C", REPO, "show", f"{revision}:{name}"])
        )
    check(site)
    if compare_site(site, expected):
        raise ValueError("Snapshot file mismatch")
    print("Verified archived public files", revision)


def run(module, *args):
    print("Running", module, *args, flush=True)
    subprocess.run(
        [sys.executable, "-m", "olmicro_explorer." + module, *args], check=True
    )


def collect(root, split, seed, smoke, holdout=None):
    opts = [
        "--device",
        "cuda",
        "--checkpoint-layers",
        "--model",
        "3b",
        "--prepared",
        split,
        "--seed",
        str(seed),
        "--out",
        root,
    ]
    if smoke:
        for key, value in SMOKE.items():
            opts.extend(["--" + key.replace("_", "-"), str(value)])
    resume = ["--resume"] if (root / "manifest.json").exists() else []
    run("compare", *opts, "--through", "train", *resume)
    run("cues", root, "--device", "cuda")
    run("compare", *opts, "--through", "ready", "--resume")
    run("reward_check", root)
    if not smoke:
        studies(root, holdout)
    run("report", root)


def studies(root, holdout=None):
    """Collect from this run's adapters only. Reuse no earlier experiment outputs."""
    for module, dest in (("reading", "holdout"), ("answerability", "answerability")):
        if not (root / "reading" / f"{dest}.json").exists():
            run(module, "--run", root, "--device", "cuda")
    (root / "campaign").mkdir(exist_ok=True)  # Enables adapter geometry.
    run("mechanics.study", root, "--device", "cuda", "--resume")
    if holdout:
        (root / "focus").mkdir(exist_ok=True)
        run("mechanics.preference", root)
        folder = root / "reward_lab"
        copy(holdout, folder / "holdout.json.gz", HOLDOUT)
        run("reward_lab.score", root, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="mode")
    public = modes.add_parser("snapshot", help="Check the reviewed Git files only")
    replay = modes.add_parser(
        "reference", help="Render from pinned private measurements"
    )
    train = modes.add_parser(
        "train", help="Train from pinned base weights and prepared pairs on CUDA"
    )
    for mode in (public, replay, train):
        mode.add_argument("workspace", type=Path, help="A new local directory")
    for mode in (train, replay):
        mode.add_argument(
            "--archive", type=Path, help="Save a verified .tgz in this new directory"
        )
    replay.add_argument(
        "--exact", action="store_true", help="Fail on any byte difference"
    )
    train.add_argument(
        "--prepared",
        type=Path,
        help="Use a local split and cached HF weights without Drive",
    )
    train.add_argument(
        "--certainty", type=Path, help="Lab 14 CSV for a full local split run"
    )
    train.add_argument(
        "--rewards",
        action="store_true",
        help="Also score the separate 1,536-pair Drive holdout",
    )
    train.add_argument("--seed", type=int, default=1337)
    train.add_argument(
        "--smoke", action="store_true", help="Tiny prefixes of all training arms"
    )
    train.add_argument(
        "--resume", action="store_true", help="Resume this same train command"
    )
    args = parser.parse_args()
    path = args.workspace.expanduser().resolve()
    store = Path(os.environ.get("OLMICRO_STORE", STORE)).expanduser().resolve()
    backup = None
    if getattr(args, "archive", None):
        backup = args.archive.expanduser().resolve()
        if backup.exists() or backup.is_relative_to(path):
            parser.error("Choose a new archive directory outside the workspace")
    if path.is_relative_to(store):
        parser.error("Choose a local workspace outside the reference store")
    revision = subprocess.check_output(
        ["git", "-C", REPO, "rev-parse", "HEAD"], text=True
    ).strip()
    plan = {"mode": args.mode, "code": revision}
    local = args.mode == "train" and args.prepared is not None
    if args.mode != "snapshot" and not local and not (store / "catalog.json").is_file():
        parser.error(f"Missing {store}/catalog.json. Mount Drive or set OLMICRO_STORE")
    if args.mode == "train":
        if args.seed < 0:
            parser.error("Choose a nonnegative seed")
        plan.update(seed=args.seed, smoke=args.smoke)
        holdout = None
        if args.rewards:
            if local or args.smoke:
                parser.error(
                    "--rewards requires the full Drive split and its scale-up exclusions"
                )
            holdout = store / "data" / f"holdout-{HOLDOUT[:16]}.json.gz"
            if not holdout.is_file() or sha(holdout) != HOLDOUT:
                parser.error(f"Missing or changed reward holdout: {holdout}")
            plan["reward_sha256"] = HOLDOUT
        if local:
            if not args.smoke and not args.certainty:
                parser.error("Use --certainty with --prepared for a full run")
            split = args.prepared.expanduser().resolve()
            plan["split_sha256"] = sha(split)
            if args.certainty:
                csv = args.certainty.expanduser().resolve()
                plan["certainty_sha256"] = sha(csv)
        elif args.certainty:
            parser.error("--certainty requires --prepared")
        else:
            plan["archive_sha256"] = read(
                Path(__file__).with_name("reference_inputs.json")
            )["data/prepared"]
    workspace(path, plan, getattr(args, "resume", False))
    print("Workspace", path, "at", revision, flush=True)
    if args.mode == "snapshot":
        snapshot()
    elif args.mode == "reference":
        from .reference import rebuild

        rebuild(store, REPO, exact=args.exact)
    else:
        import torch
        from huggingface_hub.constants import HF_HUB_CACHE

        from .bases import stage
        from .reference import unpack
        from .validation import validate

        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime for training")
        if local:
            SPLIT.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(split, SPLIT)
            if args.certainty:
                target = Path(os.environ["OLMICRO_CERTAINTY"])
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(csv, target)
        else:
            unpack(store, "data/prepared")
        stage(store, Path(HF_HUB_CACHE), offline=True, sizes=("3b",))
        root = SPLIT.parent / f"seed-{args.seed}"
        collect(root, SPLIT, args.seed, args.smoke, holdout)
        result = validate(root)
        write(Path("validation.json"), result)
        print(f"Verified {result['updates']} updates and {result['replies']} replies")
        print((root / "index.html").resolve())
    if backup:
        archive(backup, args.mode)
    print("Completed", args.mode, flush=True)


if __name__ == "__main__":
    main()
