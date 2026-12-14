"""Run selective SFT/donor restoration on the existing 80-item Lab 14 pilot.

Run with the repository's existing Python environment, from the repository root:
  python -m olmicro_explorer.labs.restoration.run_abstention_surgery \
    --recipient dpo_ai --donor sft --blocks 16:20 \
    --out /fresh/path/dpo_ai_blocks16-20.json

This is a development-set localization tool. It does not create a new held-out
evaluation, claim equivalence, or modify any saved adapter. Whole-donor and no-op
endpoint checks run before selective interventions. Failed checks abort.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .adapter_surgery import capture, interpolate


def block_list(text):
    try:
        start, end = (
            map(int, text.split(":")) if ":" in text else (int(text), int(text))
        )
        if start < 1 or end < start:
            raise ValueError
        return tuple(range(start, end + 1))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use one-based block N or START:END") from exc


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def errors(left, right):
    import numpy as np

    if len(left) != len(right) or any(len(a) != len(b) for a, b in zip(left, right)):
        raise ValueError("Incompatible measurement structures")

    def array(data, field):
        return np.asarray([[row[field] for row in item] for item in data], dtype=float)

    return {
        "probability_max_abs": float(
            np.abs(array(left, "p") - array(right, "p")).max()
        ),
        "mass_max_abs": float(np.abs(array(left, "mass") - array(right, "mass")).max()),
        "greedy_mismatches": int(
            np.count_nonzero(array(left, "greedy") != array(right, "greedy"))
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run", type=Path, help="Defaults to olmicro_explorer.models.policies.DEFAULTS[size]"
    )
    p.add_argument("--size", choices=("3b", "275m"), default="3b")
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    p.add_argument("--recipient", default="dpo_ai")
    p.add_argument("--donor", default="sft")
    p.add_argument("--blocks", type=block_list, default=block_list("16:20"))
    p.add_argument(
        "--projections",
        nargs="+",
        choices=("q_proj", "v_proj"),
        default=["q_proj", "v_proj"],
    )
    p.add_argument("--alpha", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--items",
        type=Path,
        help="The frozen Lab 14 CSV; other datasets are rejected by examples()",
    )
    p.add_argument("--parity-tolerance", type=float, default=1e-5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.with_suffix(".partial").exists():
        p.error("Choose a fresh output path; existing results are never overwritten")
    if (
        args.batch < 1
        or not math.isfinite(args.parity_tolerance)
        or args.parity_tolerance < 0
        or any(not 0 <= a <= 1 for a in args.alpha)
    ):
        p.error("Invalid batch, tolerance or alpha")
    if len(set(args.alpha)) != len(args.alpha) or len(set(args.projections)) != len(
        args.projections
    ):
        p.error("Repeated alphas or projections")
    import torch

    from ...models.policies import DEFAULTS, Policies
    from ..policy_tests import answerability

    source = args.items or answerability.DATA
    rows = answerability.examples(source)
    root = (args.run or DEFAULTS[args.size]).resolve()
    bank = Policies(args.size, args.device, root)
    result = {
        "schema": "olmicro.adapter_surgery.lab14.v1",
        "purpose": "development localization, not independent confirmation",
        "revision": bank.manifest["revision"],
        "size": args.size,
        "recipient": args.recipient,
        "donor": args.donor,
        "source_sha256": digest(source),
        "items": rows,
        "weights": {
            name: digest(root / name / "adapter_model.safetensors")
            for name in {args.recipient, args.donor}
        },
        "code": {
            f.name: digest(f)
            for f in (
                Path(__file__).with_name(name + ".py")
                for name in ("adapter_surgery", "factor_math", "run_abstention_surgery")
            )
        },
        "batch": args.batch,
        "checks": {},
        "values": {},
        "interventions": {},
    }

    def measured(model):
        return answerability.measure(model, rows, args.batch)

    def checked(name, actual, expected):
        err = errors(actual, expected)
        result["checks"][name] = err
        if (
            max(err["probability_max_abs"], err["mass_max_abs"]) > args.parity_tolerance
            or err["greedy_mismatches"]
        ):
            raise RuntimeError(
                f"{name} failed: {err}. Do not interpret selective results."
            )

    with torch.inference_mode():
        donor_model = bank.use(args.donor)
        donor = capture(donor_model.peft, label=args.donor)
        direct_donor = measured(donor_model)
        model = bank.use(args.recipient)
        result["device"] = str(model.device)
        result["dtype"] = str(model.base.dtype)
        baseline = measured(model)
        result["values"].update(recipient=baseline, direct_donor=direct_donor)
        with interpolate(model.peft, donor, alpha=0):
            checked("no_op", measured(model), baseline)
        with interpolate(model.peft, donor, alpha=1):
            checked("whole_donor", measured(model), direct_donor)
        for alpha in args.alpha:
            key = f"selected_alpha_{alpha:g}"
            with interpolate(
                model.peft,
                donor,
                blocks=args.blocks,
                projections=args.projections,
                alpha=alpha,
            ) as meta:
                result["values"][key] = measured(model)
                result["interventions"][key] = meta
            print(key, flush=True)
        checked("after_context", measured(model), baseline)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    temp = args.out.with_suffix(".partial")
    with temp.open("x") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    temp.replace(args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
