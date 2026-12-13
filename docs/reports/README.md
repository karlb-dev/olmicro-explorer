# Do higher rewards mean better answers?

[Read the 40-page PDF](report.pdf) · [LaTeX source](report.tex) · [Interactive results](https://karlb-dev.github.io/olmicro-explorer/research.html) · [Study protocols](../RESEARCH.md)

The [matched replications](../REPLICATIONS_RESULTS.md) and [Methods lab](../METHOD_LAB.md) extend the comparison on new weights, summarized on page 29. The [Answer lab](../ANSWER_LAB.md) examines rewards, written answers and attention heads. See the [roadmap](../LAB_ROADMAP.md) for open questions.

This expanded research report and learning guide pairs self-contained background theory (hybrid Gated DeltaNet + full-attention architecture, LoRA, SFT, Bradley--Terry reward models, DPO derivation, PPO/GRPO/RLOO, statistical evaluation, and mechanistic interpretability) with the audited December 13, 2026 Olmicro 2.7B and 275M checkpoint results, a full architecture and screen map of the Olmicro Explorer app, hands-on commands, and a desk glossary. Open the downloaded PDF in a reader to navigate by bookmark and launch individual studies from the page footers. The three-bar mark returns to the contents.

| Pages | Topic |
| --- | --- |
| 1–2 | Executive summary, reading paths and full contents |
| 3–11 | **Part I · Foundations & Theory:** Residual stream, Gated DeltaNet & LoRA, experiment tree, SFT/Bradley--Terry, DPO derivation, PPO/GRPO/RLOO, statistical methodology, logit lens/probes and causal patching/SAEs |
| 12–17 | **Part II · Preference Training & Rewards:** 250 misconceptions, held-out pairs, PPO replay, eight reward fits, last-token shortcuts and best-of-pool selection |
| 18–25 | **Part III · Speakers, Format & Mechanisms:** Speaker identity, answer format, written evidence, SQuAD 2.0 answerability, pressure across stages, tokens/probes/weights, block-20 speaker paths and intervention transfer |
| 26–29 | **Part IV · Replication, Decisions & Interventions:** 275M seed replication, budgeted decisions, exact expected utility and matched replications and mechanistic controls |
| 30–34 | **Part V · [Worked examples](worked-examples.tex)** · Paired judgments, a four-sample GRPO calculation, reward failures, sparse and dense edits, and attention controls |
| 35–40 | **Part VI · Explorer App & Reference** · 15-screen app map, hands-on CLI workflow, five guided investigations, desk glossary, proposed experiments, reproducibility and curated further reading |

## Rebuild the PDF

From the repository root, use pdfLaTeX and latexmk. The source contains the figures, tables and references. It builds offline with TeX Live 2024, including TikZ, tcolorbox, XCharter, Source Sans Pro and Inconsolata. The build directory is ignored.

```sh
cd docs/reports
mkdir -p build
latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build report.tex
cp build/report.pdf report.pdf
```

Check the log for missing references and overflowing text. If pagination changes, review the contents, page links, guide, README and audit labels together.

## Check the public measurements

From a fresh checkout or source ZIP, build the app and check the examples with Python. No weights or GPU are needed.

```sh
python -m pip install -r requirements-site.txt
PYTHONPATH=src python scripts/publish_explorer.py build/site
python docs/reports/audit.py build/site
PYTHONPATH=src python scripts/check_report_links.py build/site
```

The [audit](audit.py) verifies the original four input digests and checks selected results on pages 1, 15–17, 20, 24, 26 and 28. It checks the paired labels on page 30, verifies the Answer lab data digest against the site manifest, and recomputes key results on pages 31–34. Try the [four-sample batch](https://karlb-dev.github.io/olmicro-explorer/#/comparison-275m/answers?tab=trajectory&batch=2&sample=1) and switch to **Without bonus**. The reward calculation changes while the sampled completions stay fixed.

For archival comparisons, the [original analysis](https://github.com/karlb-dev/olmicro-explorer/tree/481a5dc716979fe7bf3fbabebb7eb8a6589d8165) used a [four-file export](https://github.com/karlb-dev/olmicro-explorer/tree/907cc8df7230aec578f47ac82901ee528d2b6cea). The audit accepts that older layout and skips the Answer lab checks when those measurements are absent.

Two additional analyses also appear in the updated research notes. Page 17 tracks joint correction gains and losses from individual policy scores, splitting credit across tied slots. Page 28 averages the saved expected utilities by price across matched cases and seeds. The public export contains summary accuracy for the reserved preference pairs. The audit checks those totals and uses the stored expectations for decision cases. It does not rescore private pairs, replay training, recalculate every interval or parse the typeset tables.
