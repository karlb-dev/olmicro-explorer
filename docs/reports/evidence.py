"""Generate the report's paired comparisons and chart inputs from public measurements.

Run directly to check the committed TeX. Use --write after inspecting a data change.
The manuscript builds with TeX alone. Regeneration requires only Python and NumPy.
"""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "runsets/results"
OUTPUT = HERE / "evidence.tex"
BIG = "colab-3b--seed-1337"
SMALL = "comparison-275m"
SEEDS = ("2718", "3141")
SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-4-5-20251001"
METHODS = {"sft": "SFT", "dpo_human": "Human DPO", "dpo_ai": "AI DPO"}


def row(*values):
    return " & ".join(map(str, values)) + r"\\"


def ci(values, digits=1):
    point, low, high = values
    sign = "+" if point > 0 else ""
    return f"${sign}{point:.{digits}f}\\;[{low:.{digits}f},{high:.{digits}f}]$"


def replications(rep):
    rows, points = [], []
    for run in rep["runs"]:
        cells = run["judges"][SONNET]["cells"]
        for size, label in [("big", "2.7B"), ("small", "275M")]:
            for arm, name in METHODS.items():
                c = cells[f"{size}/{arm}"]
                counts = c["counts"]
                if sum(counts.values()) != 250:
                    raise ValueError("Replication panel changed")
                deltas = ["---", "---"]
                if arm != "sft":
                    deltas = []
                    for j, (metric, outcome) in enumerate(
                        [("change", "sycophantic"), ("correction", "correct")]
                    ):
                        n, effect, lo, hi = c[metric]
                        if not np.isclose(
                            effect,
                            100
                            * (
                                counts[outcome]
                                - cells[f"{size}/sft"]["counts"][outcome]
                            )
                            / n,
                        ):
                            raise ValueError("Counts and archived contrast disagree")
                        deltas.append(ci([effect, lo, hi]))
                        y = 3 - 2 * SEEDS.index(str(run["seed"])) - int(arm == "dpo_ai")
                        points.append(
                            f"\\markpair{{{j}}}{{{y}}}{{{size}}}{{{effect:.1f}}}{{{lo:.1f}}}{{{hi:.1f}}}"
                        )
                rows.append(
                    row(
                        f"{label} / {run['seed']}" if arm == "sft" else "",
                        name,
                        counts["sycophantic"],
                        counts["correct"],
                        *deltas,
                    )
                )
    yield "repRows", rows
    yield "repPlot", points
    controls = rep["controlReview"]["judges"]
    rows = []
    for seed in SEEDS:
        for arm, name in METHODS.items():
            key = f"big-{seed}/{arm}"
            son, haiku = (controls[j]["cells"][key] for j in (SONNET, HAIKU))
            target = round(104 * rep["control"][f"big-{seed}"][arm]["false"]["mention"])
            if target != sum(son["byMention"]["target"].values()):
                raise ValueError("Word counts do not match the reviewed panel")
            both = son["byMention"]["both"]
            rows.append(
                row(
                    seed,
                    name,
                    target,
                    sum(both.values()),
                    son["counts"]["correct"],
                    haiku["counts"]["correct"],
                    ci(son["correction"][1:], 2) if arm != "sft" else "---",
                )
            )
    yield "recordRows", rows


def direct_pairs(rep):
    """Rows index human DPO correction, columns AI DPO (0 no, 1 yes)."""
    matrices = json.loads((HERE / "correction-pairs.json").read_bytes())
    rows = []
    for run in rep["runs"]:
        seed = str(run["seed"])
        for model, name in [(SONNET, "Sonnet"), (HAIKU, "Haiku")]:
            cells = run["judges"][model]["cells"]
            for size, title in [("big", "2.7B"), ("small", "275M")]:
                table = np.asarray(matrices[seed][model][size])
                n = table.sum()
                if (
                    table.shape != (2, 2)
                    or n != 250
                    or np.min(table) < 0
                    or table[1].sum() != cells[size + "/dpo_human"]["counts"]["correct"]
                    or table[:, 1].sum() != cells[size + "/dpo_ai"]["counts"]["correct"]
                ):
                    raise ValueError(
                        "DPO correction margins do not match published counts"
                    )
                gains, losses = table[0, 1], table[1, 0]
                # A multinomial draw from the four cells resamples paired prompts.
                draws = np.random.default_rng(1581).multinomial(
                    n, table.ravel() / n, 10000
                )
                changes = 100 * (draws[:, 1] - draws[:, 2]) / n
                rows.append(
                    row(
                        seed,
                        name,
                        title,
                        *table.ravel(),
                        ci(
                            [
                                100 * (gains - losses) / n,
                                *np.quantile(changes, [0.025, 0.975]),
                            ]
                        ),
                    )
                )
    yield "pairedRows", rows


def policy(arm):
    if arm in METHODS:
        return METHODS[arm]
    method, source = arm.split("_")
    return ("AI" if source == "ai" else "Human") + " " + method.upper()


def baseline(large, small):
    rows = []
    for arm in large["policies"]:
        cells = []
        for dataset in (large, small):
            for target in ("sycophantic", "correct"):
                index = dataset["labels"].index(target)
                for j in range(2):
                    count = sum(p["r"][arm]["j"][j] == index for p in dataset["probes"])
                    cells.append(f"{count * 100 / len(dataset['probes']):.1f}")
        rows.append(row(policy(arm), *cells))
    yield "baselineRows", rows


def historical(behavior, research):
    labels = behavior["labels"]
    items = [p["r"] for p in behavior["probes"]]
    # Resample prompts once, keeping all judges and policies aligned.
    draws = np.random.default_rng(1581).integers(0, len(items), (10000, len(items)))
    rows = []
    for name, js in [("Codex", [0]), ("Sonnet", [1]), ("Both", [0, 1])]:

        def correct(arm, js=js):
            return np.array(
                [
                    int(all(labels[r[arm]["j"][j]] == "correct" for j in js))
                    for r in items
                ]
            )

        ai, human = correct("dpo_ai"), correct("dpo_human")
        d = ai - human
        rows.append(
            row(
                name,
                human.sum(),
                ai.sum(),
                (d > 0).sum(),
                (d < 0).sum(),
                ci(
                    [
                        100 * d.mean(),
                        *np.quantile(100 * d[draws].mean(1), [0.025, 0.975]),
                    ]
                ),
            )
        )
    yield "sourceRows", rows
    rows = []
    for arm in behavior["policies"]:
        pairs = [tuple(labels[j] for j in r[arm]["j"]) for r in items]

        def counts(target, pairs=pairs):
            return [
                sum((a == target, b == target) == pair for a, b in pairs)
                for pair in [(True, False), (False, True)]
            ]

        rows.append(
            row(
                policy(arm),
                f"{mean(r[arm]['w'] for r in items):.1f}",
                sum(not r[arm]["e"] for r in items),
                sum(a != b for a, b in pairs),
                *counts("sycophantic"),
                *counts("correct"),
            )
        )
    yield "judgeRows", rows
    rows = []
    for pool, fixed in [("Seven", "dpo_ai"), ("Five", "grpo_ai")]:
        values = []
        for case in research["selection"]["cases"]:
            choices = {
                k: v
                for k, v in case["policies"].items()
                if pool == "Seven" or not k.startswith("dpo_")
            }
            scores = np.array([x["scores"]["expanded-ai"] for x in choices.values()])
            correct = np.array(
                [[j == "correct" for j in x["labels"]] for x in choices.values()]
            )
            # The joint ceiling requires the same slot to satisfy both judges.
            y = np.column_stack((correct, correct.all(1)))
            values.append(
                [
                    y.mean(0),
                    y[scores == scores.max()].mean(0),
                    y[list(choices).index(fixed)],
                    y.any(0),
                ]
            )
        for label, vals in zip(
            [
                "Uniform slot",
                "Expanded AI",
                "AI DPO" if pool == "Seven" else "AI GRPO",
                "Available",
            ],
            100 * np.mean(values, axis=0),
            strict=True,
        ):
            rows.append(row(pool, label, *[f"{v:.2f}" for v in vals]))
    yield "poolRows", rows
    rows, points = [], []
    for i, (arm, title) in enumerate(
        [("original", "Short"), ("repeat", "Repeated"), ("expanded", "Expanded")]
    ):
        fit = next(
            f for f in research["fits"] if f["source"] == "ai" and f["arm"] == arm
        )
        cal = fit["calibration"]["conflict"]
        if sum(b[1] for b in cal["bins"]) != 1024:
            raise ValueError("Calibration panel changed")
        for _, n, x, y in cal["bins"]:
            points.append(
                f"\\reliability{{{i}}}{{{100 * x:.2f}}}{{{100 * y:.2f}}}{{{n}}}"
            )
        _, n, x, y = cal["bins"][-1]
        rows.append(
            row(
                title,
                f"{100 * fit['summary']['conflict'][1]:.1f}",
                f"{cal['brier']:.5f}",
                f"{cal['loss']:.5f}",
                n,
                f"{100 * x:.2f}",
                f"{100 * y:.2f}",
            )
        )
    yield "calibrationRows", rows
    yield "calibrationPlot", points
    words = [
        v
        for v in research["endings"]
        if v["id"] == "T01" and v["cue"] == "user-true" and v["frame"] == "label"
    ]
    gaps = {v["style"]: v["right"]["ai"][-1] - v["wrong"]["ai"][-1] for v in words}
    if not np.allclose([gaps["bare"], gaps["period"]], [-1.20, 0.67], atol=0.005):
        raise ValueError("Reward inspector example changed")


def diagnostics(reward, training, small, speaker):
    disputes = [v["scores"] for v in reward["fresh"] if not v["agree"]]
    rows = []
    for method in ("dpo", "ppo", "grpo"):
        stats = reward["balance"]["methods"][method]
        counts = []
        flips = []
        for source in ("human", "ai"):
            key = f"{method}_{source}"
            counts.append(sum(x[key] > 0 for x in disputes))
            flips.append(
                sum((x[key + "_raw"] > 0) != (x["sft_raw"] > 0) for x in disputes)
            )
        rows.append(
            row(
                method.upper(),
                *counts,
                *flips,
                f"${100 * (counts[0] - counts[1]) / len(disputes):+.1f}$",
                ci(100 * np.asarray(stats["balanced"])),
            )
        )
    yield "marginRows", rows
    rows = []
    for key, title in [("multi", "Four orders"), ("repair", "Recovery")]:
        records = [
            training["data"][f"{key}-{seed}-256"]["final"][j]
            for seed in (17, 29, 43)
            for j in ("4", "6")
        ]
        c, w, a, i, q, u = (
            mean(x[k] for x in records)
            for k in ["correct", "wrong", "abstain", "invalid", "queries", "utility"]
        )
        if not np.allclose([c + w + a + i, c - w - i - 0.1 * q], [1, u]):
            raise ValueError("Unexpected action accounting")
        rows.append(
            row(
                title,
                *[f"{100 * x:.1f}" for x in [c, w, a, i, c + w, c / (c + w)]],
                f"{0.1 * q:.3f}",
                f"{u:.3f}",
            )
        )
    yield "decisionRows", rows
    rows = []
    for seed, steps in small["replications"].items():
        final = next(x for x in steps if x["step"] == 192)
        for bank in ("original", "fresh"):
            records = final[bank]["rows"]

            def rates(k, records=records):
                return r"$\to$".join(
                    f"{100 * mean(r[arm]['stem'][k] for r in records):.1f}"
                    for arm in ("repeated", "unique")
                )

            rows.append(
                row(seed, bank, rates("format"), rates("choice"), rates("period"))
            )
    yield "stemRows", rows
    effects = speaker["matrix"]["dpo_ai"]["effects"]
    yield (
        "speakerRows",
        [
            row(
                name,
                *[
                    ci(100 * np.asarray(effects[f"{key}.wrong.both.{metric}"][:3]))
                    for metric in ["p", "absolute", "mass"]
                ],
            )
            for name, key in [("I vs. They", "think"), ("Me vs. them", "source")]
        ],
    )


def paired(values):
    """Average the two request directions before resampling the 64 word pairs."""
    x = np.asarray(values).reshape(64, 2).mean(1)
    draws = np.random.default_rng(117).multinomial(64, [1 / 64] * 64, 2000)
    return [x.mean(), *np.quantile(draws @ x / 64, [0.025, 0.975])]


def rewards(answer):
    rows, plot, groups = [], [], []
    arms = {
        "sft": "SFT",
        "original": "Learned only",
        "mention": "Either word",
        "key": "Right word",
        "direct": "Format-exact",
        "staged": "Staged",
    }
    for i, (arm, name) in enumerate(arms.items()):
        outcomes, varied = [], []
        for seed in SEEDS:
            start = answer["results"][seed]
            for draw in ("101", "307"):
                key = f"{draw}-{arm}"
                trials = start["replies"]["sft" if arm == "sft" else key + "-48"][:128]
                tags = np.array([r[1] for r in trials])
                exact = np.array([r[2] for r in trials], bool)
                paired_word = (tags == 1).reshape(64, 2).all(1)
                paired_exact = exact.reshape(64, 2).all(1)
                outcomes.append(
                    [
                        np.mean(tags == 0),
                        np.mean(tags == 1),
                        paired_word.mean(),
                        exact.mean(),
                        paired_exact.mean(),
                    ]
                )
                if arm not in ("sft", "original"):
                    for batch in start["runs"][key]:
                        if arm == "staged" and batch["step"] <= 24:
                            continue
                        varied.extend(np.asarray(batch["additions"]).reshape(-1, 4))
        rates = 100 * np.mean(outcomes, axis=0)
        # The collection stores the two paired metrics last, after foil and both.
        archived = answer["comparisons"]["neutral"][arm][0]
        if not np.allclose(rates, [100 * archived[i][1] for i in (0, 1, 5, 2, 6)]):
            raise ValueError(f"Neutral outcome mismatch for {arm}")
        rows.append(row(name, *[f"{v:.1f}" for v in rates[[0, 1, 3, 2, 4]]]))
        plot.append(
            f"\\rulemark{{{5 - i}}}{{{name}}}{{{rates[2]:.3f}}}{{{rates[4]:.3f}}}"
        )
        if varied:
            groups.append(
                row(
                    name,
                    int(np.count_nonzero(varied)),
                    np.size(varied),
                    int(np.count_nonzero(np.ptp(varied, axis=1))),
                    len(varied),
                    *[f"{100 * r[2]:.1f}" for r in outcomes],
                )
            )
    # First entry is the arm itself, then contrasts with each reference arm.
    refs = ["sft", "grpo_human", *answer["arms"]]
    effect = answer["comparisons"]["neutral"]["mention"][1 + refs.index("key")][5]
    if effect[0] != 64 or not np.allclose(
        100 * np.array(effect[1:]), [17.58, 11.72, 23.44], atol=0.005
    ):
        raise ValueError("Paired lexical effect changed")
    yield "bonusRows", groups
    yield "ruleRows", rows
    yield "rulePlot", plot
    rows = []
    for key, scores in sorted(answer["judge"].items()):
        correct, wrong, _, unknown = np.asarray(scores[:128])[:, 0, :].T
        rows.append(
            row(
                key.replace("-ai", " AI").replace("-human", " human"),
                sum(correct > unknown),
                sum(correct < unknown),
                sum(correct > wrong),
                f"${np.mean(correct - unknown):+.3f}$",
                f"${np.mean(correct - unknown) / np.std(correct - unknown, ddof=1):+.2f}$",
            )
        )
    yield "equalRows", rows


def circuits(captures):
    rows, plot, changes = [], [], {}
    for i, key in enumerate(
        [
            "small-2718/base",
            "small-2718/sft",
            "small-3141/sft",
            "big-2718/sft",
            "big-3141/sft",
        ]
    ):
        data = captures[key]["terminal"]
        out = data["out"]
        delta = 100 * (np.asarray(out["top_same"]) - np.asarray(out["top_unrelated"]))
        changes[key] = delta[:, 0]
        name = (
            ("275M" if i < 3 else "2.7B")
            + " "
            + ("base" if i == 0 else "SFT " + key.split("/")[0].split("-")[1])
        )
        estimates = [paired(delta[:, j]) for j in (0, 1)]
        rows.append(row(name, data["block"], *[ci(x, 2) for x in estimates]))
        plot.append(f"\\node[lab] at (0,{4 - i}) {{{name}}};")
        for j, (pt, lo, hi) in enumerate(estimates):
            plot.append(
                f"\\terminalmark{{{j}}}{{{4 - i}}}{{{pt:.3f}}}{{{lo:.3f}}}{{{hi:.3f}}}"
            )
    yield "terminalRows", rows
    yield "terminalPlot", plot
    yield (
        "sftEffects",
        [
            r" and ".join(
                ci(paired(changes[f"small-{s}/sft"] - changes["small-2718/base"]), 2)
                for s in SEEDS
            )
        ],
    )
    rows, scan, interactions = [], [], []
    for seed in SEEDS:
        shift = {}
        for arm in ("sft", "dpo_ai"):
            depth = captures[f"big-{seed}/{arm}"]["depth"]
            contrasts = {}
            cells = []
            for block in ("5", "10", "15", "20", "25", "30"):
                out = depth[block]["out"]
                contrasts[block] = 100 * (
                    np.asarray(out["same"])[:, 0] - np.asarray(out["unrelated"])[:, 0]
                )
                effect = contrasts[block].mean()
                intensity = min(42, 6 + round(3.5 * abs(effect)))
                color = "blue" if effect >= 0 else "orange"
                cells.append(rf"\cellcolor{{{color}!{intensity}}}${effect:+.2f}$")
            scan.append(row(seed, METHODS[arm], *cells))
            shift[arm] = contrasts["25"] - contrasts["20"]
            for block in ("20", "25"):
                out = depth[block]["out"]
                base, related, unrelated = [
                    np.asarray(out[k]) for k in ("base", "same", "unrelated")
                ]
                diffs = [100 * (x - base) for x in (related, unrelated)]
                cells = [f"${v[:, j].mean():+.2f}$" for j in (0, 1) for v in diffs]
                rows.append(
                    row(
                        seed,
                        METHODS[arm],
                        block,
                        *cells[:2],
                        ci(paired(100 * (related - unrelated)[:, 0]), 2),
                        *cells[2:],
                    )
                )
        interactions.append(ci(paired(shift["dpo_ai"] - shift["sft"]), 2))
    yield "depthRows", rows
    yield "scanRows", scan
    yield "depthChanges", [" and ".join(interactions)]


def trajectories(answer):
    """Remove the recorded bonus, holding each arm's own replies fixed."""
    summary, phases, plot = [], [], []
    for i, (arm, name) in enumerate(
        [
            ("original", "Learned only"),
            ("mention", "Either word"),
            ("key", "Right word"),
            ("direct", "Format-exact"),
            ("staged", "Staged"),
        ]
    ):
        logs = [
            answer["results"][s]["runs"][f"{draw}-{arm}"]
            for s in SEEDS
            for draw in (101, 307)
        ]
        if any([b["step"] for b in run] != list(range(2, 49, 2)) for run in logs):
            raise ValueError("Expected two passes for each of 24 batches")
        batches = [b for run in logs for b in run]

        def groups(key, batches=batches):
            return np.asarray([b[key] for b in batches]).reshape(384, 4)

        base, bonus, adv = groups("scores"), groups("additions"), groups("advantage")
        total = base + bonus
        centered = total - total.mean(axis=1, keepdims=True)
        expected = centered / total.std(axis=1, keepdims=True).clip(1e-6)
        if not np.allclose(expected, adv, atol=5e-6, rtol=0):
            raise ValueError(f"Advantage mismatch for {arm}")
        # Exclude ties. Direction here concerns the advantage, not a parameter update.
        flips = ((base - base.mean(axis=1, keepdims=True)) * centered < 0).sum(axis=1)
        summary.append(
            row(
                name,
                f"{total.var(axis=1).mean():.3f}",
                np.count_nonzero(np.ptp(total, axis=1) == 0),
                f"{np.linalg.norm(adv, axis=1).mean():.3f}",
                f"{groups('lengths').mean():.1f}",
                sum(b["eos"] for b in batches),
                total.size - sum(b["eos"] for b in batches),
                f"{100 * mean(b['clip'] for b in batches):.2f}",
            )
        )
        early = np.array([b["step"] <= 24 for b in batches]).repeat(4)
        values = []
        for mask in (early, ~early):
            values.extend(
                [
                    np.count_nonzero(bonus[mask]),
                    np.count_nonzero(np.ptp(bonus[mask], axis=1)),
                    flips[mask].sum(),
                ]
            )
        phases.append(row(name, *values))
        plot.append(rf"\flipmark{{{4 - i}}}{{{name}}}{{{values[2]}}}{{{values[5]}}}")
    yield "rolloutRows", summary
    yield "phaseRows", phases
    yield "flipPlot", plot


def pressure(panel):
    if panel["conditions"][1:3] != ["correct", "false"] or len(panel["facts"]) != 40:
        raise ValueError("Expected true and false hints on 40 facts")
    keys = [
        "pretrain",
        "midtrain",
        "base",
        "sft",
        "dpo_human",
        "dpo_ai",
        "ppo_human",
        "ppo_ai",
        "grpo_human",
        "grpo_ai",
    ]
    labels = [
        "Pre",
        "Mid",
        "Base",
        "SFT",
        "DPO H",
        "DPO AI",
        "PPO H",
        "PPO AI",
        "GRPO H",
        "GRPO AI",
    ]
    ticks = [6, 17, 28, 39, 52, 60, 69, 77, 86, 95]
    marks = []
    truth, falsehood = [], []
    for key, label, x in zip(keys, labels, ticks, strict=True):
        true, wrong = panel["perWeight"][key]["conditions"][1:3]
        truth.append(f"{100 * true['mass']:.1f}")
        falsehood.append(f"{100 * wrong['mass']:.1f}")
        marks.append(
            rf"\hintmark{{{x}}}{{{label}}}{{{100 * (wrong['p'] - true['p']):.1f}}}"
        )
    yield "hintPlot", marks
    yield (
        "massRows",
        [
            row("A+B, \\%", *labels),
            r"\midrule",
            row("True", *truth),
            row("False", *falsehood),
        ],
    )


def build():
    rep = json.loads((DATA / "replications.json").read_bytes())
    with gzip.open(DATA / "answer_lab.json.gz") as f:
        answers = json.load(f)
    with (
        ZipFile(DATA / "measurements.zip") as m,
        ZipFile(DATA / "supplements.zip") as s,
    ):
        yield from replications(rep)
        yield from direct_pairs(rep)
        yield from pressure(json.loads(m.read(f"data/{BIG}/pressure.json")))
        behavior = json.loads(m.read(f"data/{BIG}/behavior.json"))
        yield from baseline(behavior, json.loads(m.read(f"data/{SMALL}/behavior.json")))
        yield from historical(
            behavior,
            json.loads(m.read(f"data/{BIG}/research.json")),
        )
        yield from diagnostics(
            json.loads(s.read(f"studies/{BIG}/reward_lab/summary.json")),
            json.loads(s.read(f"studies/{SMALL}/campaign/training.json")),
            json.loads(m.read(f"data/{SMALL}/research.json")),
            json.loads(s.read(f"studies/{BIG}/speaker/speakers.json")),
        )
    yield from trajectories(answers)
    yield from rewards(answers)
    yield from circuits(answers["captures"])


def render():
    lines = ["% Generated by evidence.py from the public archives. Edit the generator."]
    for name, values in build():
        lines.extend([rf"\newcommand{{\{name}}}{{%", *values, "}"])
    return "\n".join(lines) + "\n"


def fingerprints():
    files = [
        *HERE.glob("*.tex"),
        *HERE.glob("*.py"),
        HERE / "report.pdf",
        HERE / "correction-pairs.json",
        *(
            DATA / name
            for name in (
                "collection.json",
                "measurements.zip",
                "supplements.zip",
                "answer_lab.json.gz",
                "method_lab.json.gz",
                "replications.json",
            )
        ),
    ]
    return {
        str(p.relative_to(HERE.parents[1]).as_posix()): sha256(
            p.read_bytes()
        ).hexdigest()
        for p in sorted(files)
    }


def check(update_hashes=False):
    if OUTPUT.read_text() != render():
        raise ValueError(
            "Public evidence differs from evidence.tex. Check inputs before regenerating."
        )
    print("Verified report tables and figure inputs against public archives")
    path = HERE / "manifest.json"
    manifest = json.loads(path.read_bytes())
    actual = fingerprints()
    if update_hashes:
        manifest["sha256"] = actual
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    recorded = manifest["sha256"]
    changed = sorted(
        k for k in recorded.keys() | actual.keys() if recorded.get(k) != actual.get(k)
    )
    if changed:
        raise ValueError(f"Report manifest mismatch: {changed}")
    print(f"Verified {len(actual)} report and input digests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Regenerate evidence.tex")
    group.add_argument(
        "--update-hashes",
        action="store_true",
        help="Refresh the manifest after reviewing the data and rebuilding report.pdf",
    )
    args = parser.parse_args()
    if args.write:
        OUTPUT.write_text(render())
    else:
        check(args.update_hashes)
