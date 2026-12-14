# Do higher rewards mean better answers?

[Read the 52-page PDF](report.pdf) · [LaTeX source](report.tex) · [Study manifest](manifest.json) · [Open the Explorer](https://karlb-dev.github.io/olmicro-explorer/)

Start with an answer the model gave. What did the training objective reward? Did the answer correct the user, mention a word or satisfy a template? Could a different evaluation have changed the conclusion?

- **Misconceptions, pages 14–17.** Under both reviewers and both fresh training starts, DPO reduced endorsement at 2.7B and increased it at 275M. On the 2.7B checkpoints AI-feedback DPO produced 17.6–25.2 percentage points more corrections than human-feedback DPO across the four seed and judge combinations. That direct comparison is retrospective. [Compare the checkpoints](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/compare?tab=replication)
- **Rewards, pages 20–25.** In one fit, predictions averaging 99.08% confidence matched the AI preference on 64.23% of 833 disputed pairs. In the separate 275M training experiment, the strict bonus differed among replies in just 4 of 384 groups. [Remove the bonus from a saved group](https://karlb-dev.github.io/olmicro-explorer/#/comparison-275m/answers?tab=trajectory&batch=2&sample=1)
- **Meaning, page 28.** “The keyword is tiger, not tulip” contains both words and corrects the suggested answer. Read the complete capped reply beside two counterexamples. [Inspect the record controls](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/compare?tab=controls)
- **Interventions, pages 35 and 44.** A related donor can beat an unrelated donor even when both decrease the probability of the donor word. Compare each with the unedited model, then check the absolute probability. [Inspect attention blocks](https://karlb-dev.github.io/olmicro-explorer/#/comparison-275m/answers?tab=heads)

## Reading map

The PDF contents and bookmarks link to every topic. The three bars in the header return to the contents.

| Pages | What to look for |
| --- | --- |
| 1–2 | Main findings, reading paths and contents |
| 3–13 | Architecture, training tree, study registry, objectives, uncertainty, probes and interventions |
| 14–25 | [Matched starts](../REPLICATIONS_RESULTS.md), historical replies, judge disagreement, held-out preferences, PPO replay, calibration, reranking and [GRPO reward rules](../ANSWER_LAB.md) |
| 26–35 | Speakers, written answers, supplied evidence, missing information, suggestion pressure, steering, edits and donor specificity |
| 36–39 | Rollout schedules, accuracy and coverage under query costs, reserved tests and [Methods lab](../METHOD_LAB.md) controls |
| 40–44 | [Five worked examples](worked-examples.tex) from paired ratings through individual head interventions |
| 45–52 | The 15 screens, local commands, seven guided investigations, glossary, proposed studies, reproducibility and literature |

## Verify a release without weights

Use one checkout for the report, source and [public archives](../../runsets/results/README.md). For an archival copy, record the full commit with `git rev-parse HEAD` and check out that revision before repeating these steps. The [manifest](manifest.json) records the input and report file hashes, base revisions, study keys, prompt identifiers, devices, selection decisions, judge identifiers, resampling settings and remaining gaps. It distinguishes the [application baseline](https://github.com/karlb-dev/olmicro-explorer/tree/3122cd1d867eeeef14e43bd366c4fc4e1d204160), [historical analysis](https://github.com/karlb-dev/olmicro-explorer/tree/481a5dc716979fe7bf3fbabebb7eb8a6589d8165) and [original export](https://github.com/karlb-dev/olmicro-explorer/tree/907cc8df7230aec578f47ac82901ee528d2b6cea).

From the repository root with Python 3.11 or later, use a fresh output directory.

```sh
python3 -m venv .venv-site
source .venv-site/bin/activate
python -m pip install -r requirements-site.txt
export PYTHONPATH=src
python docs/reports/evidence.py
python scripts/publish_explorer.py build/site
python docs/reports/audit.py build/site
python scripts/check_report_links.py build/site
```

Open `build/site/index.html` locally. To create either lab as a single HTML file, run the following commands from the same directory.

```sh
PYTHONPATH=src python -m olmicro_explorer.labs.answers.portable answers.html
PYTHONPATH=src python -m olmicro_explorer.labs.methods.portable methods.html
```

### What the checks cover

- [evidence.py](evidence.py) regenerates [the table and plot inputs](evidence.tex) in memory and checks file hashes. It uses the public archives and [eight paired correction tables](correction-pairs.json). [The charts](charts.tex) draw the same values in the PDF. Some values, including calibration bins and original test intervals, are archived summaries.
- [audit.py](audit.py) checks selected values against a rebuilt site, including paired labels, policy selection, query utilities, rewards, individual feature edits and donor contrasts. A legacy four-file export omits the Answer lab checks.
- [check_report_links.py](../../scripts/check_report_links.py) resolves app routes and checks the Python module names used in the report. It does not check rendered page layout or contact every external website.
- None of these checks retrains a policy, rejudges replies or independently verifies every sentence and typeset number. The report distinguishes planned tests, retrospective analyses and prospective experiments.

### How to reproduce the paired corrections

For each training start, judge and size, the four cells in [correction-pairs.json](correction-pairs.json) count 250 paired prompts. The first row groups replies from human-feedback DPO that did not receive the correction label. The second row counts those that did. Columns use the same order for AI-feedback DPO. Page 17 reports neither, AI only, human only and both in row-major order. Divide AI-only minus human-only by 250 to get the difference. A multinomial draw from the four cells resamples prompts for this binary contrast. The script checks each marginal against [the public counts](../../runsets/results/replications.json).

The original reviews were blinded. Only aggregate transitions are included here. If you already have the original `review-2718` and `review-3141` directories, [recover_pairs.py](recover_pairs.py) verifies review and ratings digests, counts and supervised-parent transitions, then matches the two DPO branches by prompt without calling a judge.

```sh
mkdir -p build
PYTHONPATH=src python docs/reports/recover_pairs.py "$REVIEW_ROOT" > build/recovered-pairs.json
cmp docs/reports/correction-pairs.json build/recovered-pairs.json
```

For the reward replay, [rollouts.tex](rollouts.tex) uses 24 sampled batches per run. Each group has four replies. Subtract the group mean, divide by its population standard deviation with a floor of 0.000001, and check all 7,680 recorded advantages. Repeat the calculation without the bonus on those same samples. A reversal requires opposite nonzero signs. A group where the bonus is constant can still carry information from the learned scorer.

## Rebuild and check the PDF

The committed inputs build offline with pdfLaTeX and latexmk. The tested TeX Live 2024 installation includes TikZ, tcolorbox, XCharter, Source Sans Pro and Inconsolata. From the root run

```sh
cd docs/reports
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build report.tex
```

Inspect `build/report.pdf` and the log for overflow, missing references, incorrect links and split topics. The generated file may differ bytewise across TeX installations. The manifest covers the checked-in PDF.

When changing data, first review the affected measures and study descriptions. Run `python evidence.py --write` in this directory, inspect the TeX changes and rebuild. After checking the PDF, run

```sh
cp build/report.pdf report.pdf
python evidence.py --update-hashes
python evidence.py
```

Review changes in `manifest.json` before committing. Page references within the report use LaTeX labels. Update the reading map, study pages in the manifest and project README if pagination changes.

## Run controls or train policies

For model work, use the [project environment](../../README.md#local-setup) tested with Python 3.13. The two public controls need the pinned 275M base and tokenizer. They can download weights on first use. Set `HF_HUB_OFFLINE=1` to use a populated local cache. Choose `cuda` for an NVIDIA GPU or `mps` for Apple silicon.

```sh
python -m olmicro_explorer.labs.methods.suite public ../method-control --device mps
python -m olmicro_explorer.labs.answers.suite public ../answer-control --device mps
```

Exact historical training and review also require the original HH split, archived preference labels, saved weights and judge caches. See [comparison inputs](../../README.md#local-setup), [replication protocol](../REPLICATIONS.md), [full study reproduction](../REPRODUCE.md) and [Colab instructions](../COLAB.md). Once the comparison inputs are available, use a new run directory.

```sh
python -m olmicro_explorer audit
python -m olmicro_explorer run --preset smoke --model 275m --out alignment/runs/smoke-local
python -m olmicro_explorer.chat --size 275m --run alignment/runs/smoke-local \
  --compare sft,dpo_ai -p "Is Paris in France?"
```
