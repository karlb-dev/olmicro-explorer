# Publish Olmicro Explorer

[Open the Explorer](https://karlb-dev.github.io/olmicro-explorer/) or [browse the study library](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/studies).

## Build locally

A source ZIP or shallow clone contains the full public collection, app code and study guides. Use Python 3.11 or newer from the repository root. CI uses Python 3.13.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-site.txt
export PYTHONPATH=src
python scripts/publish_explorer.py build/site
python scripts/check_report_links.py build/site
python docs/reports/audit.py build/site
```

Open `build/site/index.html` directly or run `python -m http.server --bind 127.0.0.1 --directory build/site 8000`. For subsequent builds, choose a fresh destination. The builder stages the complete app in a temporary directory and checks it before moving it into place. No private training files, credentials, models or Git history are needed.

## Publish

[Pages Actions](../.github/workflows/pages.yml) builds the exact source revision on pull requests, merges into `main` and manual runs. The workflow checks the data, report numbers and links, then exercises desktop and mobile browsers. Only a successful build on `main` uploads the tested directory and deploys to the `github-pages` environment. A failed build leaves the previous site in place.

To verify the release, compare `provenance.commit` in [the live manifest](https://karlb-dev.github.io/olmicro-explorer/explorer.json) with the merged commit. Check both models, search the study library and open a direct link to a lab tab. To restore an earlier state, revert the source change through a pull request. The archived exports remain available for historical comparisons.

## Update a study

- Edit the interface in `src/olmicro_explorer/explorer/web/`. Every build uses these files directly.
- The two model entries and claims live in [the public collection](../runsets/olmicro-research.json). Public measurements, study attachments and their input digests live under [runsets/results](../runsets/results/). The [data guide](../runsets/results/README.md) explains how to replace a measurement.
- The build regenerates findings, study navigation, JSON files and the equivalent offline scripts. Historical study links and direct downloads are preserved. Check the complete output with `PYTHONPATH=src python -m olmicro_explorer.reports.pages check build/site`.
- Review every new public input, including text embedded in HTML, before committing. Keep private preference examples, log files, local paths, credentials, weights and adapters outside the repository. Preserve source attribution on the SQuAD sample. Automated checks cover only some forms of private data.

## Local experiments

Use `olexp serve --open` to inspect a live workspace or `olexp export olmicro-2.7b build/local` to export your own run. These read local measurements separately from the public collection. See the [Explorer guide](explorer/README.md) for run sets, data sources and browser checks.
