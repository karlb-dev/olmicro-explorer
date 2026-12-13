# Do higher rewards mean better answers?

[Read the 25-page PDF](report.pdf) · [LaTeX source](report.tex) · [Interactive results](https://karlb-dev.github.io/olmicro-explorer/research.html) · [Study protocols](../RESEARCH.md)

The [matched replications](../REPLICATIONS_RESULTS.md) extend the PDF on new weights. The [roadmap](../LAB_ROADMAP.md) lists the next tests and decision points.

This second research checkpoint covers the Olmicro 2.7B and 275M results available on December 13, 2026. The first checkpoint's training and behavior comparisons now sit alongside the follow-up reward fits, speaker interventions, written tests and policy replications. Open the downloaded PDF in a reader to navigate by bookmark and launch individual studies from the page footers. The three-bar mark returns to the contents.

| Pages | Question |
| --- | --- |
| 1–5 | What can the model architecture, shared training setup and objectives tell us? |
| 6–8 | Did the policies correct more misconceptions, shift likelihoods or increase reward? |
| 9–11 | Do distinct examples beat repeated updates? Which replies did the scorer choose? |
| 12–15 | What happens when we change the speaker, answer format or available evidence? |
| 16–19 | Which behaviors can we read, change and transfer across contexts? |
| 20–22 | Do the policy effects replicate? When does enforcing a budget help? |
| 23–25 | What can you investigate in the Explorer, and which experiments should come next? |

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

If you already have the matching [offline site](../REPRODUCE.md#from-github-to-an-offline-site), pass its directory to [audit.py](audit.py) directly. Run the script from this checkout to reassemble the split experiment tabs of a newer [public rebuild](../explorer/README.md#rebuild-the-public-research-explorer). The script checks the four SHA-256 digests and selected results on pages 1, 9, 10, 11, 14, 18, 20 and 22. It runs locally without model weights, private conversations or judge calls.

Two additional analyses also appear in the updated research notes. Page 11 tracks joint correction gains and losses from individual policy scores, splitting credit across tied slots. Page 22 averages the saved expected utilities by price across matched cases and seeds. The public export contains summary accuracy for the reserved preference pairs. The audit checks those totals and uses the stored expectations for decision cases. It does not rescore private pairs, replay training, recalculate every interval or parse the typeset tables.
