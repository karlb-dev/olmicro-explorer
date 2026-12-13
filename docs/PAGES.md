# Publish a reviewed Explorer snapshot

The [public explorer](https://karlb-dev.github.io/olmicro-explorer/) is a static site. GitHub Actions reads the exact commit named by `pages-revision.txt` on `main`. The separate `pages-snapshot` branch contains only the exported website. Changes to the code or to this branch alone leave the current site in place.

## Publish the two-model research site

The [research report](https://karlb-dev.github.io/olmicro-explorer/research.html) accompanies the December 2026 snapshot. Follow [Build the two-run Explorer](RESEARCH.md#build-the-two-run-explorer) to produce the matching export. Keep the 2.7B comparison first in the public set. The app opens that run by default and retains the existing study and download URLs. Check for 23 studies on 2.7B and 11 on 275M, including 12 and two Experiment lab views respectively.

The following step uses Markdown rendering only when preparing the report. It reads the measured results in `docs/RESEARCH_RESULTS.md` and checks that each study is available. The public workflow validates the report digest and all local links using the standard library. Only attach this report to its matching data.

```sh
python -m pip install "markdown-it-py==4.3.0"
PYTHONPATH=src python scripts/research_report.py "$PRIVATE/explorer"
stage=$(mktemp -d)
cp -R "$PRIVATE/explorer" "$stage/site"
python -m olmicro_explorer.pages check "$stage/site"
python -m http.server --bind 127.0.0.1 --directory "$stage/site" 8000
```

Open [the report](http://127.0.0.1:8000/research.html) and try the study links. Review embedded data as described below, then proceed to [Publish](#publish).

## Prepare a standalone 2.7B export

Use `main` with the reviewed 2.7B run under `alignment/runs/colab-3b/seed-1337` and the local package installed. Run the following from the repository root.

```sh
stage=$(mktemp -d)
olexp findings olmicro-2.7b
olexp export olmicro-2.7b "$stage/site"
python -m olmicro_explorer.pages check "$stage/site"
python -m http.server --bind 127.0.0.1 --directory "$stage/site" 8000
```

The export uses the checked-out app, the findings in `runsets/olmicro-2.7b.json` and the existing measurements. Check that all recomputable findings match. The original seed 1337 run has 11 classic studies. An optional research pack adds the Experiment lab views. The full export retains old study bookmarks and download URLs. The older `python -m olmicro_explorer.pages export` command produces the classic report used by the historical replay.

Open [the local preview](http://127.0.0.1:8000/), try the filters, study tabs and download links, and stop the server with Ctrl-C. Review the **embedded data** as well as the files. Study HTML includes prompts, generated answers, passage excerpts, ratings and measurements. Preserve attribution on the SQuAD selection. The export strips the original HH conversation examples from the restoration viewer and removes links to local raw files. The automated checks for private paths and credentials have limited coverage. Treat every uploaded snapshot commit as public.

## Publish

Use a fresh worktree to update the website without putting run outputs in the source tree. The commands below assume the local preview has been reviewed and the remote is named `origin`.

```sh
git switch -c publish/explorer-refresh
git fetch origin pages-snapshot
git worktree add --detach "$stage/publish" origin/pages-snapshot
git -C "$stage/publish" rm -r --quiet -- .
cp -R "$stage/site/." "$stage/publish/"
git -C "$stage/publish" add --all
git -C "$stage/publish" diff --cached --stat
```

After checking the staged list, commit the snapshot, validate its exact contents, then publish the new revision.

```sh
git -C "$stage/publish" commit -m "Refresh the 2.7B explorer"
mkdir "$stage/check"
git -C "$stage/publish" archive HEAD | tar -x -C "$stage/check"
python -m olmicro_explorer.pages check "$stage/check"
git -C "$stage/publish" push origin HEAD:pages-snapshot
git -C "$stage/publish" rev-parse HEAD > pages-revision.txt
git worktree remove "$stage/publish"
git add pages-revision.txt
git commit -m "Deploy the reviewed explorer snapshot"
git push -u origin HEAD
```

Open a pull request against `main`. Check the proposed snapshot before merging. The [Pages workflow](../.github/workflows/pages.yml) validates proposed snapshot changes and deploys when the revision or workflow changes on `main`. It validates the staged file list and links using the Python standard library before uploading the artifact. Only the deployment job on `main` can write to Pages. Use `gh run list --workflow pages.yml` to find the run. To redeploy a known version, use `gh workflow run pages.yml --ref main`. To roll back, revert the revision change on `main`.

For new study assets, update the reviewed file list in [details.py](../src/olmicro_explorer/explorer/details.py) and the [site validator](../src/olmicro_explorer/explorer/site.py) tests. The historical single-run profile in [pages.py](../src/olmicro_explorer/pages.py) remains separate.
