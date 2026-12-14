"""Resolve the checkpoint's TeX and Markdown routes against a generated site."""

import argparse
import html
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from olmicro_explorer.explorer.provenance import PACKS

DOCS = Path(__file__).resolve().parents[1] / "docs"
BIG, SMALL = PACKS


def tex_routes(src):
    src = src.split(r"\begin{document}", 1)[-1].replace(r"\&", "&").replace(r"\_", "_")
    for name, text in re.findall(
        r"\\(bigview|smallview|classic|little|lab|mini)\{([^}]+)\}", src
    ):
        rid = SMALL if name in ("little", "mini", "smallview") else BIG
        if name in ("classic", "little"):
            yield f"studies/{rid}/{text}.html"
        else:
            suffix = (
                text if name in ("bigview", "smallview") else "research?tab=" + text
            )
            yield f"#/{rid}/{suffix}"


def check_commands(src):
    """Check the guide's Python entry points without importing training dependencies."""
    modules = set(
        re.findall(
            r"\bpython3?\s+-m\s+(olmicro_explorer(?:\.\w+)*)\b", src.replace(r"\_", "_")
        )
    )
    for module in sorted(modules):
        path = DOCS.parent / "src" / Path(*module.split("."))
        if not (path.with_suffix(".py").is_file() or (path / "__main__.py").is_file()):
            raise ValueError(f"Unknown report command: python -m {module}")


def check(root):
    catalogs = {
        rid: json.loads((root / "data" / rid / "catalog.json").read_bytes())
        for rid in PACKS
    }
    report = (DOCS / "reports/report.tex").read_text()
    sections = [report]
    for section in re.findall(r"\\input\{([\w-]+)\}", report):
        sections.append((DOCS / "reports" / f"{section}.tex").read_text())
    check_commands("\n".join(sections))
    links = [link for src in sections for link in tex_routes(src)]
    if not links:
        raise ValueError("No TeX routes found")
    for src in (DOCS / "RESEARCH_RESULTS.md", root / "research.html"):
        links += re.findall(r'#/[^\s"<>)]+', html.unescape(src.read_text()))
    for link in links:
        if link.startswith("studies/"):
            if not (root / link).is_file():
                raise ValueError(f"Missing classic page {link}")
            continue
        path = urlsplit(link[1:])
        rid, name = path.path.lstrip("/").split("/")
        catalog = catalogs[rid]
        mods = {m["id"]: m for m in catalog["modules"] if m["state"] == "built"}
        if name != "studies" and name not in mods:
            raise ValueError(f"Missing screen {link}")
        for tab in parse_qs(path.query, keep_blank_values=True).get("tab", []):
            if name == "compare":
                if (
                    tab not in catalog.get("comparisons", {})
                    or "compare" not in mods[name]["files"]
                ):
                    raise ValueError(f"Unknown comparison tab {link}")
            elif name == "methods":
                if (
                    tab
                    not in {
                        "map",
                        "decode",
                        "sparse",
                        "swap",
                        "circuit",
                        "inspect",
                        "training",
                        "language",
                        "reward",
                        "editing",
                        "prices",
                    }
                    or "methods" not in mods[name]["files"]
                ):
                    raise ValueError(f"Missing Methods lab tab {link}")
            elif name == "answers":
                if (
                    tab
                    not in {
                        "trajectory",
                        "contrast",
                        "cases",
                        "judges",
                        "codes",
                        "heads",
                        "terminal",
                        "twins",
                    }
                    or "answers" not in mods[name]["files"]
                ):
                    raise ValueError(f"Missing Answer lab tab {link}")
            elif name == "pressure":
                if tab not in ("effect", "lens") or (
                    tab == "lens"
                    and not any(f.startswith("lens-") for f in mods[name]["files"])
                ):
                    raise ValueError(f"Missing pressure tab {link}")
            elif (
                name != "research"
                or tab not in catalog["experiments"]
                or "research-" + tab not in mods[name]["files"]
            ):
                raise ValueError(f"Unknown tab {link}")
    print(f"Verified {len(links)} report links, {len(set(links))} distinct")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check(p.parse_args().root)
