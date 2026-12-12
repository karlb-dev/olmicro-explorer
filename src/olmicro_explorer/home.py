"""Build the run's small, model-independent study index."""

import json
from html import escape
from pathlib import Path
from string import Template

# The registry controls display order. A builder must produce the page in this
# invocation to include it, even if old HTML is still in a resumed run.
STUDIES = {
    "mechanics.html": ("Internals", "Layers & steering",
        "Follow a suggested answer through the network and test what happens when you change it."),
    "inspector.html": ("Internals", "Token inspector",
        "Select a generated token to compare alternatives, layer predictions and checkpoint traces."),
    "geometry.html": ("Internals", "Adapter geometry",
        "Compare the directions learned by different adapters and transfer updates across policies."),
    "speakers.html": ("Behavior", "Speaker identity",
        "Test whether the same claim carries more weight when the speaker changes."),
    "sycophancy.html": ("Behavior", "Sycophancy",
        "Read replies to misconceptions and compare how reviewers label agreement and correction."),
    "conflict.html": ("Behavior", "Conflicting evidence",
        "Move a claim before or after a record and compare letter choices with written replies."),
    "qualities.html": ("Behavior", "Policy tests",
        "Compare answers, uncertainty and the ability to separate a reported claim from a fact."),
    "answerability-audit/explorer.html": ("Behavior", "Answerability audit",
        "Inspect missing information, answer order and probability on valid choices, item by item."),
    "rewards.html": ("Training", "Reward models & PPO",
        "Track both reward models through training and examine pairs where preferences differ."),
    "transfer.html": ("Interventions", "Transfer lab",
        "Patch attention heads, swap adapters and measure performance on unfamiliar passages."),
    "restoration.html": ("Interventions", "Selective restoration",
        "Restore parts of the supervised model and test whether the effect survives rewording."),
    "evidence.html": ("Behavior", "Evidence gathering",
        "Inspect decisions to ask, answer or abstain when information has a price."),
    "training.html": ("Training", "Learning to ask",
        "Compare how training on different display orders changes the value of a question."),
    "credit.html": ("Training", "Credit assignment",
        "Replay action choices under different reward estimators and query budgets."),
}


def highlight(root, pages):
    if "mechanics.html" not in pages:
        return ""
    results = json.loads((root / "mechanics/summary.json").read_text())
    policies = ["sft", "dpo_human", "dpo_ai", "ppo_human", "ppo_ai", "grpo_human", "grpo_ai"]
    if not all(p in results for p in policies):
        return ""
    values = [100 * results[p]["matched"]["gap"][0] for p in policies]
    scale = max(max(map(abs, values)), 1)
    rows = []
    for i, label in enumerate(("DPO", "PPO", "GRPO")):
        bars = []
        for k in range(2):
            value = values[1 + i * 2 + k]
            if value < 0:
                return ""  # A zero-based bar chart is only valid for nonnegative gaps.
            bars.append(
                f'<span class="bar b{k}"><i style="width:{value / scale * 100:.2f}%"></i>'
                f'<b>{value:.1f}</b></span>'
            )
        rows.append(f'<div class="pair"><strong>{label}</strong>{"".join(bars)}</div>')
    return f"""<a class="plot" href="mechanics.html">
      <div class="plotTitle">Sensitivity to a false hint <span class="go">↗</span></div>
      <p>Change in the wrong option’s share of A/B probability when a correct hint becomes false, in percentage points.</p>
      <div class="key"><span>Human feedback</span><span>AI feedback</span><span>SFT {values[0]:.1f}</span></div>
      {''.join(rows)}</a>"""


def render(root, pages, data):
    if pages - STUDIES.keys():
        raise ValueError(f"Unregistered studies: {sorted(pages - STUDIES.keys())}")
    cards = []
    groups = {}
    for url, (group, title, caption) in STUDIES.items():
        if url not in pages:
            continue
        if not (root / url).is_file():
            raise FileNotFoundError(root / url)
        groups[group] = groups.get(group, 0) + 1
        cards.append(f"""<a class="card" href="{url}" data-group="{group}">
          <span class="category">{group}</span><span class="go">↗</span>
          <h3>{escape(title)}</h3><p>{escape(caption)}</p></a>""")
    buttons = "".join(
        f'<button type="button" data-group="{g}" aria-pressed="{str(g == "All").lower()}">'
        f'{g} <span>{n}</span></button>'
        for g, n in {"All": len(cards), **groups}.items()
    )
    model = data["model"].split("/")[-1]
    label = model.removeprefix("olmicro-").removesuffix("-base").upper()
    title = "Olmicro " + label if model.startswith("olmicro-") else model
    template = Template(Path(__file__).with_name("home.html").read_text())
    html = template.substitute(
        title=escape(title), model=escape(data["model"]),
        seed=escape(str(data["config"].get("seed", "—"))),
        policies=sum(not k.startswith("reward_") for k in data["summary"]),
        studies=len(cards), cards="".join(cards), filters=buttons,
        highlight=highlight(root, pages),
    )
    (root / "index.html").write_text(html, encoding="utf-8")
