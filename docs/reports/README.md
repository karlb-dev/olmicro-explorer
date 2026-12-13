# Do higher rewards mean better answers?

[Read the 35-page PDF](report.pdf) · [LaTeX source](report.tex) · [Interactive results](https://karlb-dev.github.io/olmicro-explorer/research.html) · [Study protocols](../RESEARCH.md)

The [matched replications](../REPLICATIONS_RESULTS.md) and [Methods lab](../METHOD_LAB.md) extend the comparison on new weights, summarized on page 29. The [Answer lab](../ANSWER_LAB.md) examines rewards, written answers and attention heads. See the [roadmap](../LAB_ROADMAP.md) for open questions.

This expanded research report and learning guide pairs self-contained background theory (hybrid Gated DeltaNet + full-attention architecture, LoRA, SFT, Bradley--Terry reward models, DPO derivation, PPO/GRPO/RLOO, statistical evaluation, and mechanistic interpretability) with the audited December 13, 2026 Olmicro 2.7B and 275M checkpoint results, a full architecture and screen map of the Olmicro Explorer app, hands-on commands, and a desk glossary. Open the downloaded PDF in a reader to navigate by bookmark and launch individual studies from the page footers. The three-bar mark returns to the contents.

| Pages | Topic |
| --- | --- |
| 1–2 | Executive summary, reading paths and full contents |
| 3–11 | **Part I · Foundations & Theory:** Residual stream, Gated DeltaNet & LoRA, experiment tree, SFT/Bradley--Terry, DPO derivation, PPO/GRPO/RLOO, statistical methodology, logit lens/probes and causal patching/SAEs |
| 12–17 | **Part II · Preference Training & Rewards:** 250 misconceptions, held-out pairs, PPO replay, eight reward fits, last-token shortcuts and best-of-pool selection |
| 18–25 | **Part III · Speakers, Format & Mechanisms:** Speaker identity, answer format, written evidence, SQuAD 2.0 answerability, pressure across stages, tokens/probes/weights, block-20 speaker paths and intervention transfer |
| 26–29 | **Part IV · Replication, Decisions & Live Extensions:** 275M seed replication, budgeted decisions, exact expected utility and matched replications and mechanistic controls |
| 30–35 | **Explorer App & Reference:** 14-screen app map, hands-on CLI workflow, five guided investigations, desk glossary, proposed experiments, reproducibility and curated further reading |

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

The [analysis code](https://github.com/karlb-dev/olmicro-explorer/tree/481a5dc716979fe7bf3fbabebb7eb8a6589d8165) used the [reviewed public export](https://github.com/karlb-dev/olmicro-explorer/tree/907cc8df7230aec578f47ac82901ee528d2b6cea). From the repository root, extract just the four input files from that revision. These commands use Python 3.9 or newer, Git and tar. If your clone lacks the snapshot commit, fetch it first with `git fetch --no-tags --depth=1 origin 907cc8df7230aec578f47ac82901ee528d2b6cea`.

```sh
snapshot=907cc8df7230aec578f47ac82901ee528d2b6cea
site=$(mktemp -d)
git archive "$snapshot" \
  data/colab-3b--seed-1337/behavior.json data/colab-3b--seed-1337/research.json \
  data/comparison-275m/behavior.json data/comparison-275m/research.json | tar -xf - -C "$site"
python3 docs/reports/audit.py "$site"
```

If you already have the matching [offline site](../REPRODUCE.md#from-github-to-an-offline-site), pass its directory to [audit.py](audit.py) directly. Run the script from this checkout to reassemble the split experiment tabs of a newer [public rebuild](../explorer/README.md#rebuild-the-public-research-explorer). The script checks the four SHA-256 digests and selected results on pages 1, 15, 16, 17, 20, 24, 26 and 28. It runs locally without model weights, private conversations or judge calls.

Two additional analyses also appear in the updated research notes. Page 17 tracks joint correction gains and losses from individual policy scores, splitting credit across tied slots. Page 28 averages the saved expected utilities by price across matched cases and seeds. The public export contains summary accuracy for the reserved preference pairs. The audit checks those totals and uses the stored expectations for decision cases. It does not rescore private pairs, replay training, recalculate every interval or parse the typeset tables.
