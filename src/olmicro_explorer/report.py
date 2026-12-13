"""Rebuild available studies and the offline explorer from a saved run."""

import argparse
from pathlib import Path

from . import home
from .sycophancy import report as sycophancy


def report(root):
    data = sycophancy.read_run(root)
    pages = {"sycophancy.html"}
    if (root / "reward_lab/holdout.json.gz").exists():
        from .reward_lab.analysis import build as build_rewards

        data["reward_lab"] = build_rewards(root, data)
        pages.add("rewards.html")
    if (root / "mechanics").is_dir():
        from .mechanics.report import build

        if build(root):
            pages.add("mechanics.html")
            if (root / "focus/traces.json.gz").exists():
                from .mechanics.inspector import build as build_inspector

                data["inspector"] = build_inspector(root, data)
                pages.add("inspector.html")
    transfer = False
    if (root / "transfer").is_dir():
        from .transfer.report import build as build_transfer

        transfer = build_transfer(root)
    if (root / "reading").is_dir():
        from .audit.report import build as build_audit
        from .qualities import build as build_qualities

        if build_qualities(root, transfer=transfer):
            pages.add("qualities.html")
            if build_audit(root):
                pages.add("answerability-audit/explorer.html")
    if transfer:
        pages.add("transfer.html")
    if (root / "followup").is_dir():
        from .evidence.report import build as build_evidence
        from .followup.report import build as build_restoration

        if build_restoration(root):
            pages.add("restoration.html")
        if build_evidence(root):
            pages.add("evidence.html")
    if (root / "speaker").is_dir():
        from .speaker.report import build as build_speaker

        pages.update(build_speaker(root))
    if (root / "campaign").is_dir():
        from .campaign.report import build as build_campaign, link_studies

        pages.update(build_campaign(root))
        link_studies(root, pages)
    sycophancy.render(root, data)
    home.render(root, pages, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    report(parser.parse_args().run)
