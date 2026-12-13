# Publish a reviewed Explorer snapshot

The [public explorer](https://karlb-dev.github.io/olmicro-explorer/) is a static site. GitHub Actions reads the exact commit named by `pages-revision.txt` on `main`. The separate `pages-snapshot` branch contains only the exported website. Changes to the code or to this branch alone leave the current site in place.

## Publish the two-model research site

The [live Round 3 results](https://karlb-dev.github.io/olmicro-explorer/research.html#round3) combine the historical two-run export with the new measurements in `runsets/results/round3.json`. Start in a clean checkout at the source commit you want the site to identify. The [public builder](explorer/README.md#rebuild-the-public-research-explorer) includes both sets of research notes, verifies all 38 findings, and generates the nine comparison tabs. It uses Python 3.13 and Git. No model weights, private run folders or judge credentials are needed.

```sh
stage=$(mktemp -d)
export PYTHONPATH=src
python -m pip install 'numpy>=2,<3' 'markdown-it-py>=3,<5'
git fetch --no-tags --depth=1 origin 907cc8df7230aec578f47ac82901ee528d2b6cea
python scripts/publish_explorer.py "$stage/site"
python scripts/check_report_links.py "$stage/site"
python docs/reports/audit.py "$stage/site"
python -m olmicro_explorer.pages check "$stage/site"
python -m http.server --bind 127.0.0.1 --directory "$stage/site" 8000
```

The fetch is optional if the historical export is already in your clone. Its revision stays fixed when `pages-revision.txt` advances. Open [the report](http://127.0.0.1:8000/research.html#round3) and try [Compare experiments](http://127.0.0.1:8000/#/colab-3b--seed-1337/compare?tab=replication). Check both runs, review the embedded data as described below and stop the server. Proceed to [Publish](#publish).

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
