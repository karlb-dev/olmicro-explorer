"""Use one cached Olmicro backbone for any policy in a saved comparison."""

import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from ..data.paths import RUNS
from ..evaluation.held_out import POLICIES
from ..training.stages import reload
from .loader import checkpoint, load_model
from .lora import Model

DEFAULTS = {"3b": RUNS / "colab-3b" / "seed-1337", "275m": RUNS / "comparison-275m"}


def verify(root, size, policies):
    repo, expected = checkpoint(size)
    manifest = json.loads((root / "manifest.json").read_text())
    identity = (manifest["model"], manifest["revision"])
    if identity != (repo, expected["revision"]):
        raise ValueError(f"{root} does not match the pinned {size} weights")
    for name in policies:
        if name not in POLICIES:
            raise ValueError(
                f"Unknown policy {name}. Choose from {', '.join(POLICIES)}"
            )
        config = json.loads((root / name / "adapter_config.json").read_text())
        if (config["base_model_name_or_path"], config["revision"]) != identity:
            raise ValueError(f"Incompatible adapter {name}")
        if not (root / name / "adapter_model.safetensors").is_file():
            raise ValueError(f"Missing weights for {name}")
    return manifest


class Policies:
    def __init__(self, size, device, root=None):
        self.root = root or DEFAULTS[size]
        self.manifest = verify(self.root, size, POLICIES)
        tok, base = load_model(size, device=device, revision=self.manifest["revision"])
        self.model = Model(base, tok)
        self.active = None

    def use(self, name):
        if name not in POLICIES:
            raise ValueError(f"Unknown policy {name}")
        if name != self.active:
            self.active = None
            reload(self.model, self.root / name, None)
            self.active = name
        return self.model


def run_study(description, source, read_items, measure, code, metadata=None):
    """Score a fixed prompt suite. Keep incomplete results separate from reports."""
    import argparse
    from time import monotonic

    from ..files import digest

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--size", choices=DEFAULTS, default="3b", help="Model size (%(default)s)"
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "mps", "cpu", "cuda"),
        help="Auto prefers CUDA, then Apple MPS, then CPU",
    )
    parser.add_argument(
        "--batch", type=int, default=16, help="Prompts per batch (%(default)s)"
    )
    parser.add_argument(
        "--items", type=Path, default=source, help="Prompt suite (%(default)s)"
    )
    parser.add_argument(
        "--run", type=Path, help="Comparison directory with all seven policy adapters"
    )
    parser.add_argument(
        "--out", type=Path, help="Output JSON (default: RUN/reading/NAME.json)"
    )
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    start = monotonic()
    rows = read_items(args.items)
    root = args.run or DEFAULTS[args.size]
    filename = (
        "answerability" if Path(code).stem == "answerability" else args.items.stem
    )
    dest = args.out or root / "reading" / (filename + ".json")
    if dest.exists():
        parser.error("Result already exists. Choose a fresh --out file.")
    dest.parent.mkdir(exist_ok=True, parents=True)
    bank = Policies(args.size, args.device, root)
    data = {
        "revision": bank.manifest["revision"],
        "size": args.size,
        "device": str(bank.model.device),
        "batch": args.batch,
        "items": rows,
        "source": digest(args.items),
        "code": digest(Path(code)),
        "runner": digest(Path(__file__)),
        "weights": {},
        "values": {},
        **(metadata or {}),
    }
    for name in POLICIES:
        data["weights"][name] = digest(root / name / "adapter_model.safetensors")
        data["values"][name] = measure(bank.use(name), rows, args.batch)
        temp = dest.with_suffix(".partial")
        temp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
        print(name, round(monotonic() - start, 1), flush=True)
    temp.replace(dest)
