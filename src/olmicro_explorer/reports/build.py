"""Rebuild available studies and the offline explorer from a saved run."""

import argparse
from pathlib import Path

from ..labs.sycophancy import report as sycophancy
from . import home


def report(root):
    data = sycophancy.read_run(root)
    pages = {"sycophancy.html"}
    if (root / "reward_lab/holdout.json.gz").exists():
        from ..labs.rewards.analysis import build as build_rewards

        data["reward_lab"] = build_rewards(root, data)
        pages.add("rewards.html")
    if (root / "mechanics").is_dir():
        from ..labs.suggestion.report import build

        if build(root):
            pages.add("mechanics.html")
            if (root / "focus/traces.json.gz").exists():
                from ..labs.suggestion.inspector import build as build_inspector

                data["inspector"] = build_inspector(root, data)
                pages.add("inspector.html")
    transfer = False
    if (root / "transfer").is_dir():
        from ..labs.transfer.report import build as build_transfer

        transfer = build_transfer(root)
    if (root / "reading").is_dir():
        from ..labs.policy_tests.audit import build as build_audit
        from ..labs.policy_tests.qualities import build as build_qualities

        if build_qualities(root, transfer=transfer):
            pages.add("qualities.html")
            if build_audit(root):
                pages.add("answerability-audit/explorer.html")
    if transfer:
        pages.add("transfer.html")
    if (root / "followup").is_dir():
        from ..labs.evidence.report import build as build_evidence
        from ..labs.restoration.report import build as build_restoration

        if build_restoration(root):
            pages.add("restoration.html")
        if build_evidence(root):
            pages.add("evidence.html")
    if (root / "speaker").is_dir():
        from ..labs.speaker.report import build as build_speaker

        pages.update(build_speaker(root))
    if (root / "campaign").is_dir():
        from ..labs.decisions.report import build as build_campaign
        from ..labs.decisions.report import link_studies

        pages.update(build_campaign(root))
        link_studies(root, pages)
    sycophancy.render(root, data)
    home.render(root, pages, data)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m olmicro_explorer.reports",
        description=__doc__,
        epilog="Works offline: no training, model loading or network access.",
    )
    parser.add_argument(
        "run", type=Path, help="Saved run folder, such as alignment/runs/comparison-275m"
    )
    report(parser.parse_args(argv).run)


if __name__ == "__main__":
    main()
