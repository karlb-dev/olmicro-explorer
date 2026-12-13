"""Build the reading guide for the public studies."""

import argparse
import hashlib
import html
import json
from pathlib import Path
from urllib.parse import urljoin

from olmicro_explorer.explorer import site


def link(tab):
    run = "comparison-275m" if tab in ("rollouts", "budget") else "colab-3b--seed-1337"
    return f"index.html#/{run}/research?tab={tab}"


def launch(title, tab):
    return f'<a class="btn" href="{link(tab)}">{title} <b>↗</b></a>'


links = [
    [("Reward fits", "fits")],
    [("Reward inspector", "reward"), ("PPO replay", "replay")],
    [
        ("Answer trials", "answers"),
        ("Pushback", "challenge"),
        ("Mention order", "order"),
        ("Training stages", "development"),
    ],
    [
        ("Speaker paths", "paths"),
        ("Head patches", "heads"),
        ("Directions", "directions"),
        ("Written transfer", "written"),
        ("Fact edit", "edits"),
    ],
    [("Rollout budget", "rollouts"), ("Decision lab", "budget")],
    [],
]


def metric(metric, title, body, tab):
    return f'<a href="{link(tab)}"><small>{title} <b>↗</b></small><strong>{metric}</strong><span>{body}</span></a>'


COMPARISONS = {
    "replication": "Replications",
    "styles": "Reward transfer",
    "signals": "Reward signals",
    "controls": "Evidence control",
    "pressure": "Suggestion gap",
    "selection": "Candidate pools",
    "dynamics": "Training dynamics",
    "costs": "Query cost",
    "transfer": "Interventions",
}


def replication_article(src, md, revision):
    """Link the replication results to the comparison views."""
    title, _, body = src.partition("\n")
    if not title.startswith("# "):
        raise ValueError("Missing replication title")
    base = f"https://github.com/karlb-dev/olmicro-explorer/blob/{revision}/docs/"
    tokens = md.parse(body)
    for token in tokens:
        if token.tag in ("h2", "h3"):
            token.tag = "h3" if token.tag == "h2" else "h4"
        for child in token.children or ():
            if child.type == "link_open":
                child.attrSet("href", urljoin(base, child.attrGet("href")))
    tools = "".join(
        f'<a class="btn" href="index.html#/colab-3b--seed-1337/compare?tab={k}">{label} ↗</a>'
        for k, label in COMPARISONS.items()
    )
    return (
        '<section id="replications"><small>Matched runs</small>'
        f"<h2>{html.escape(title[2:])}</h2><nav>{tools}</nav>"
        + md.renderer.render(tokens, md.options, {})
        + "</section>"
    )


def render(src, revision="main", followup=None):
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    title, _, body = src.partition("\n")
    if not title.startswith("# "):
        raise ValueError("Missing report title")
    out = md.render(body)
    for doc in ("RESEARCH.md", "REWARDS.md"):
        out = out.replace(
            f'href="{doc}"',
            f'href="https://github.com/karlb-dev/olmicro-explorer/blob/{revision}/docs/{doc}"',
        )
    titles = [
        "Reward data",
        "Endings and selection",
        "Written answers",
        "Speaker mechanisms",
        "Policy training",
        "Limits and checks",
    ]
    parts = out.split("<h2>")
    if len(parts) != len(links) + 1:
        raise ValueError("Update the study links to match the report sections")
    main = parts[0]
    for i, section in enumerate(parts[1:]):
        q, body = section.split("</h2>", 1)
        main += (
            f'<section id="part-{i}"><h2>{q}</h2><nav>'
            + "".join(launch(*v) for v in links[i])
            + "</nav>"
            + body
            + "</section>"
        )
    if followup:
        main += replication_article(followup, md, revision)
    main = main.replace("<table>", '<div class="table"><table>').replace(
        "</table>", "</table></div>"
    )
    cards = "".join(
        [
            metric(
                "+1.76 pp",
                "Reward data",
                "Distinct vs repeated on reserved disputes. The interval includes zero.",
                "fits",
            ),
            metric(
                "+23.7 pp",
                "Speaker cues",
                "Selected vs control heads on named speakers under AI DPO.",
                "paths",
            ),
            metric(
                "1 of 3",
                "GRPO replication",
                "New seeds favoring fresh prompts on both word lists.",
                "rollouts",
            ),
        ]
    )
    toc = "".join(
        f'<a href="#part-{i}">{str(i + 1).zfill(2)}&nbsp; {v}</a>'
        for i, v in enumerate(titles)
    )
    replication_link = ""
    if followup:
        toc += '<a href="#replications">07&nbsp; Matched runs</a>'
        replication_link = (
            '<a class="primary" href="#replications">Replication results ↓</a>'
        )
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <meta name="referrer" content="no-referrer">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; base-uri 'none'">
    <title>Olmicro Explorer · Reward and behavior experiments</title>
    <style>
    :root{--ink:#172237;--muted:#4d5d74;--rule:#d6dde6;--link:#3446a6}
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{background:#f4f6fa;color:var(--ink);margin:0;font:16px/1.64 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
    header{background:#111a30;color:white;padding:36px max(5vw,calc((100vw - 1130px)/2)) 58px}
    .logo{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:36px}
    .logo span{font-size:14px;letter-spacing:.04em;font-weight:600}a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
    h1,h2,h3{line-height:1.14;letter-spacing:-.032em}h1{font-size:clamp(34px,5vw,62px);max-width:920px;margin:10px 0 23px}
    h2{font-size:30px;margin:0 0 17px}h3{font-size:21px;margin-top:32px}
    small{letter-spacing:.1em;text-transform:uppercase;font-weight:600;font-size:12px}
    header small{color:#bac4ff}.primary{padding:10px 17px;color:#101e39;background:#b8e8df;display:inline-block;border-radius:8px;font-size:14px;font-weight:650}
    .deck{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.deck a{padding:20px 22px;background:#202c48;border:1px solid #384968;color:white;border-radius:13px}
    .deck strong{display:block;font-size:32px;letter-spacing:-.04em;color:#b8e8df;margin:4px 0}.deck span{color:#d3ddeb;font-size:15px;line-height:1.5;display:block}
    .deck b{float:right}main{display:grid;grid-template-columns:224px minmax(0,1fr);gap:46px;max-width:1130px;width:90%;margin:40px auto 100px}
    aside{align-self:start;position:sticky;top:34px}aside a{display:block;color:#394563;font-size:14px;margin:13px 0}
    section{border-top:1px solid var(--rule);padding-top:36px;margin-top:36px;scroll-margin-top:12px}
    nav{display:flex;gap:8px;flex-wrap:wrap}.btn{background:#e4e9fb;padding:7px 12px;border-radius:7px;font-size:14px;font-weight:600}
    p,li{color:#36445b}strong{color:var(--ink)}li{margin-bottom:12px}
    .table{overflow-x:auto;background:white;border:1px solid var(--rule);border-radius:12px;margin:25px 0}
    table{font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%}
    th,td{padding:12px 14px;border-bottom:1px solid #e4e9f0;vertical-align:middle;text-align:left}th{background:#e8edf6;color:var(--muted);line-height:1.35}
    tr:last-child td{border:0}tr:hover td{background:#f2f5ff}article{min-width:0}article>p:first-child{font-size:21px;line-height:1.52;margin-top:0;color:var(--ink)}
    @media(max-width:850px){main{display:block;margin-top:24px}aside{position:static;margin-bottom:22px;display:flex;flex-wrap:wrap;gap:7px 18px}aside a{margin:0}aside small{display:none}.deck{grid-template-columns:1fr;gap:10px}.deck a{padding:13px 16px}.deck strong{font-size:25px}.logo{margin-bottom:18px}header{padding-bottom:27px}h2{font-size:26px}.table{font-size:13px}td{min-width:88px}}
    @media print{aside,nav,.logo a{display:none}main{display:block;margin:2em auto}header,.deck a{background:white;color:black}header small,.deck span,.deck strong{color:black}table,.deck{break-inside:avoid}}
    </style><body>"""
    page += f"""<header><div class="logo"><span><a href="index.html" style="color:inherit"><img src="favicon.svg" width="22" height="22" alt=""> Back to Explorer</a> &nbsp; / &nbsp; Research guide</span>
    <nav>{replication_link}<a class="primary" href="index.html#/colab-3b--seed-1337/studies">Open Study library &nbsp; ↗</a></nav></div>
    <small>Preference training &nbsp; · &nbsp; Olmicro 275M and 2.7B</small>
    <h1>What changes when we train a better reward model?</h1>
    <div class="deck">{cards}</div></header>
    <main><aside><small>In this guide</small>{toc}</aside><article>{main}</article></main></body></html>"""

    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    root = parser.parse_args().export
    attach(root)


def attach(root):
    manifest = root / "explorer.json"
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta.get("legacyRun") != "colab-3b--seed-1337" or "researchReport" in meta:
        raise ValueError(
            "Expected the two-run public export before attaching the report"
        )
    for rid in ("colab-3b--seed-1337", "comparison-275m"):
        catalog = json.loads(
            (root / "data" / rid / "catalog.json").read_text(encoding="utf-8")
        )
        expected = {
            tab for section in links for _, tab in section if f"#/{rid}/" in link(tab)
        }
        if not expected.issubset(catalog.get("experiments", [])):
            raise ValueError(f"Missing research tabs for {rid}")
    source = Path(__file__).resolve().parents[1] / "docs" / "RESEARCH_RESULTS.md"
    revision = meta.get("provenance", {}).get("commit", "main")
    followup = None
    if meta.get("provenance", {}).get("comparison"):
        followup = source.with_name("REPLICATIONS_RESULTS.md").read_text(
            encoding="utf-8"
        )
    report = render(source.read_text(encoding="utf-8"), revision, followup).encode(
        "utf-8"
    )
    with (root / "research.html").open("xb") as f:
        f.write(report)
    meta["researchReport"] = hashlib.sha256(report).hexdigest()
    text = json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    manifest.write_text(text, encoding="utf-8")
    (root / "explorer.js").write_text(site.site_wrapper(text), encoding="utf-8")
    site.check(root)


if __name__ == "__main__":
    main()
