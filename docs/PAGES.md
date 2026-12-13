# Publish a reviewed 2.7B snapshot

The [public explorer](https://karlb-dev.github.io/olmicro-explorer/) is a static site. GitHub Actions reads the exact commit named by `pages-revision.txt` on `main`. The separate `pages-snapshot` branch contains only the exported website. Changes to the code or to this branch alone leave the current site in place.

## Prepare the files

Use a repository checkout with the 2.7B run, matching prepared splits and local package installed. From the repository root run

```sh
run=alignment/runs/colab-3b/seed-1337
stage=$(mktemp -d)
python -m olmicro_explorer.report "$run"
python -m olmicro_explorer.pages export "$run" "$stage/site"
python -m http.server --bind 127.0.0.1 --directory "$stage/site" 8000
```

Open [the local preview](http://127.0.0.1:8000/), try the filters, study tabs and download links, and stop the server with Ctrl-C. Review the **embedded data** as well as the files. Study HTML includes prompts, generated answers, passage excerpts, ratings and measurements. Preserve attribution on the SQuAD selection. The export strips the original HH conversation examples from the restoration viewer and removes links to local raw files. The automated checks for private paths and credentials have limited coverage. Treat every uploaded snapshot commit as public.

## Publish

Use a fresh worktree to update the website without putting run outputs in the source tree. The commands below assume the local preview has been reviewed and the remote is named `origin`.

```sh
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
git push origin main
```

The [Pages workflow](../.github/workflows/pages.yml) runs when the revision or workflow changes on `main`. It validates the staged file list and links using the Python standard library before uploading the artifact. Only the deployment job can write to Pages. Use `gh run list --workflow pages.yml` to find the run. To redeploy a known version, use `gh workflow run pages.yml --ref main`. To roll back, revert the revision change on `main`.

To support another model size or new downloads, update the explicit export profile in [pages.py](../src/olmicro_explorer/pages.py) and its tests first.

## Publish an explorer run set

The [explorer app](explorer/README.md) exports a whole run set, with every run's data embedded, as a site in the same snapshot format. `pages check` recognizes it by its `explorer.json` and applies the explorer's checks, so the workflow and the `pages-snapshot` branch stay unchanged. Stage and preview the site, then follow [Publish](#publish) above with this `$stage/site`.

```sh
stage=$(mktemp -d)
olexp findings olmicro-2.7b                      # every recheck should match
olexp export olmicro-2.7b "$stage/site"
python -m olmicro_explorer.pages check "$stage/site"
python -m http.server --bind 127.0.0.1 --directory "$stage/site" 8000
```

Open the [local preview](http://127.0.0.1:8000/) and read every screen of every run. The export copies built explorer data, not run folders, and drops absolute paths and log lines. It still contains prompts, generated replies, passages and ratings. Publishing an explorer site replaces the classic report at the same address; the previous snapshot commit stays on `pages-snapshot` for a rollback.
