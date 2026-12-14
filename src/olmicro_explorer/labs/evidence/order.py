"""Matched training-order control on fresh confirm cases, both presentation orders."""

from pathlib import Path

from ...models.policies import Policies
from ...runtime.store import copy
from ...training.stages import reload
from ..restoration.trial import Study
from ..suggestion.focus_report import digest
from ..transfer.jobs import load
from . import queries as q
from . import world


def main():
    bank = Policies("275m", "cuda")
    path = bank.root / "followup"
    original = load(path / "queries.json.gz")
    cases = [q.ew.make_case("confirm", i, q.SEED) for i in range(250)]
    assert not {x["case_id"] for x in cases} & {
        x["id"] for x in original["meta"]["cases"]
    }
    prior = original["records"]["training"]["weights"]
    if digest(path / "oracle-sft/adapter_model.safetensors") != prior:
        raise ValueError("Different sorted policy")
    job = Study(
        bank,
        "order",
        __file__,
        ["sft"],
        {
            "prior": prior,
            "trainer": digest(Path(q.__file__)),
            "renderer": digest(Path(world.__file__)),
            "cases": [{"id": c["case_id"], "mode": c["mode"]} for c in cases],
        },
    )
    model = bank.use("sft")
    dest = path / "shuffled-sft"
    if "training" not in job.records:
        train = q.train(model, dest, True)
        if job.backup:
            for f in dest.iterdir():
                if f.is_file():
                    copy(f, job.backup.parent / dest.name / f.name, digest(f))
        job.save("training", train)
    if digest(dest / "adapter_model.safetensors") != job.records["training"]["weights"]:
        raise ValueError("Wrong shuffled policy")
    for name, adapter in (("sorted", path / "oracle-sft"), ("random", dest)):
        reload(model, adapter, None)
        for label in ("sorted", "random"):
            key = name + "_" + label
            if key not in job.records:
                job.save(key, q.evaluate(cases, model, label == "random"))
    for key in ("oracle", "highest"):
        if key not in job.records:
            job.save(key, [world.episodes(cases, c, key) for c in world.COSTS])
    job.finish(
        [
            "training",
            "oracle",
            "highest",
            "sorted_sorted",
            "sorted_random",
            "random_sorted",
            "random_random",
        ]
    )


if __name__ == "__main__":
    main()
