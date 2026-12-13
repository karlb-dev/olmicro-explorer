# Olmicro Explorer app

The explorer is a local app for preference-training runs, in the spirit of TensorBoard. It reads run folders as training writes them, shows every study a run holds, and follows runs in progress on this machine or on Colab. The same app exports a **run set**: a campaign of runs with its findings. The export is a static site with the data embedded, for GitHub Pages or to open from disk.

- **Live:** `olexp serve` reads run folders and refreshes open pages when files change.
- **Static:** `olexp export` writes the app with the built data next to it. It needs no server, makes no network requests and works from `file://`.

The [plan](PLAN.md) records the design decisions and the data contract.

## Start

After `pip install -e .` in the repository's environment (the setup in the [main README](../../README.md#local-setup)):

```sh
olexp serve --open                  # every run under alignment/runs, at http://127.0.0.1:8765/
olexp status                        # what each run holds and is doing, in the terminal
olexp sets                          # the run sets in runsets/
```

`python -m olmicro_explorer.explorer` does the same without the console script. The server binds to 127.0.0.1. It refuses requests whose `Host` or `Origin` is not its own, so other web pages cannot read your runs through it. It never writes into a run folder; the only file it writes is a run set you save from the app.

| Option | Meaning |
| --- | --- |
| `--root DIR` | Folder to search for runs, up to four levels deep. Repeat it to add folders. When given, it replaces the default `alignment/runs` |
| `--site DIR` | An exported site to load as read-only "saved" runs, for example last month's snapshot to compare with |
| `--workspace DIR` | Repository root holding `alignment/` and `runsets/`. Defaults to this checkout or `$OLMICRO_WORKSPACE` |
| `serve --port N --host H --set ID --open` | Port (8765), bind address, run set to open first and whether to open a browser tab |

## Runs, live updates and Colab

Any folder with a `manifest.json` is a run; its stage folders are not runs. Run ids come from the path under the root: `colab-3b/seed-1337` becomes `colab-3b--seed-1337`.

The **Runs** screen lists every run in the open set. It shows the phase, one block per planned training stage, the stage training now with its step count, the study folders present, background jobs and the last write. Phases:

| Phase | Meaning |
| --- | --- |
| starting | A job is running but no stage has written metrics yet |
| training | A stage is writing `metrics.jsonl` |
| stalled | A stage has metrics but nothing has changed for 15 minutes and no job is running |
| interrupted | Some stages finished, then the run stopped |
| evaluating | Every stage trained; `summary.json` is not written yet |
| complete | Training and the summary are done |
| failed | A job beside the run exited non-zero |

Jobs are read from `<name>.log`, `<name>.pid` and `<name>.exit` in the folder that holds the run, the files the Colab collector and the local scripts already write. The server checks every run's files every two seconds. When a run changes, the open page refetches what it shows and keeps your selection. The top bar's **Live** button pauses auto-refresh; a **New data** button then appears when the run changes. Press `r` to reload by hand.

Runs on Colab reach the explorer in either of two ways:

- **The collector** (`python -m olmicro_explorer.colab_pull`, see the [Colab guide](../COLAB.md)) copies logs while training and results when it finishes into `alignment/runs/…`. The explorer follows those files like any local run.
- **Google Drive for desktop.** If the Colab job writes its run folder to Drive, serve the synced folder as well: `olexp serve --root alignment/runs --root "~/Library/CloudStorage/GoogleDrive-…/My Drive/olmicro/outputs"`. Drive syncs in bursts, so updates arrive when Drive copies them.

Each screen is built separately from the study folders it reads. A run in progress shows **Overview** and **Training and rewards** as soon as metrics exist. The other screens fill in as their studies land. If a study's output is malformed, only that screen shows an error, and the others keep working. **Overview** lists any build notes.

## Run sets

A run set is a campaign: some runs, a title and the findings written about them. The implicit set **All local runs** lists every run found. Saved sets live in `runsets/<id>.json`:

```json
{
  "title": "Preference training on Olmicro 2.7B",
  "description": "One frozen backbone, one SFT adapter and six preference policies…",
  "repo": "https://github.com/karlb-dev/olmicro-explorer",
  "runs": [{"path": "alignment/runs/colab-3b/seed-1337", "label": "2.7B, seed 1337"}],
  "headline": ["dpo-fewer-endorsements", "label-source-gap"],
  "findings": [ … ]
}
```

Run paths are relative to the workspace. A run may also be `{"site": "path/to/exported-site"}`, which loads the runs of an earlier export as saved snapshots. Use the set switcher in the top bar to change sets. To make a set from the app, open **Runs**, tick runs (choose **Whole workspace** to see runs outside the set), fill in an id and a title, and choose **Save set**. Saving again keeps the findings already in the file. Edit findings in the JSON file; the app picks up the change.

## Findings

Each finding is a claim with its evidence: `id`, `title`, `statement`, `screen` (where to inspect it), `topic`, `metric`, `estimate` (`[m]` or `[m, lo, hi]` in display units), `unit` (`pp`, `pct`, `sd`, `auc`, `cos`, `num`), `n`, `tier` (`primary`, `exploratory`, `descriptive`), `verdict` (`supported`, `not supported`, `mixed`, `inconclusive`), `policies`, `source` and optionally `runs` (the run ids it applies to; otherwise the set's first run).

A finding can carry a **check** that the build recomputes from the run's data:

```json
"check": {"module": "behavior", "path": "judges.codex.est.baseline[left=dpo_ai].est", "scale": 100}
```

`path` walks into the module's JSON: `.name`, `["dotted.name"]`, `[3]`, `[-1]`, `[1:4]` and `[key=value]` to pick the first list item whose field matches. `minus` subtracts a second path and `scale` multiplies. The Findings screen marks each claim **Rechecked**, **Recheck disagrees**, **Recheck failed**, **Module not built** or **Stated only**. On the command line, `olexp findings <set>` prints the same and exits with status 1 when any recheck disagrees. Use it before publishing.

## Export and publish

```sh
olexp findings olmicro-2.7b                  # every recheck should match
olexp export olmicro-2.7b /tmp/olx-site      # --run ID to export only some runs
olexp check /tmp/olx-site
open /tmp/olx-site/index.html                # works from disk
python -m http.server --bind 127.0.0.1 --directory /tmp/olx-site 8000   # or as Pages serves it
```

The export holds the app, `explorer.json` (the set and its runs), and `data/<run>/<file>.json`, each with a `.js` twin for opening from disk. The `studies/<run>/` directory holds the interactive reports and reviewed CSV and JSON downloads. It drops absolute paths, job log lines and tracebacks. The check then rejects symbolic links, unlisted or missing files, invalid JSON, broken references, external scripts, and anything that looks like a home path, key or e-mail address. **The check has limited coverage.** The data includes prompts, generated replies, passages and ratings. Read the site before you publish it.

To publish on GitHub Pages, follow the [publishing guide](../PAGES.md#publish) with the exported folder as the site. `python -m olmicro_explorer.pages check` recognizes an explorer site and applies these checks, so the existing workflow and `pages-snapshot` branch work unchanged.

## Using the app

| Key | Action |
| --- | --- |
| `⌘K`, `Ctrl K` or `/` | Search screens, runs, sets, findings and measures |
| `[` and `]` | Previous or next screen |
| `j` and `k` | Next or previous item on screens with a list (prompt, finding, fact, token, question) |
| `s` | Replies and judges: save or unsave the open prompt |
| `h` and `l` | Suggestion pressure: previous or next block in the logit lens |
| `n` and `p`, `,` and `.` | Token traces: next or previous prompt; previous or next block |
| `r` | Reload the open run |
| `?` | Help, including the open screen's keys |

The compared pair (A and B, in lavender) and the judge apply on every screen and persist in the browser. Selections go into the address, so a link opens the same view. Data tables export their rows as CSV. **Study library** lists the available interactive reports for this run. Search by topic or filter by study group. Links below each analysis also open the related studies. Follow the Explorer link inside a study to return to the library.

Live and exported runs use the same reviewed study pages and tables. Only the files present in a run are shown. Each report loads when opened. Exports omit local-only links and archived HH conversations. Exporting the complete 2.7B report adds the original interactive pages to the site, so allow space for those alongside the app's JSON and offline JS data.

## Inspecting matched examples

Use **Context and evidence** to open the examples behind a study, or choose
**Examples** in the sidebar. Compare two policies on the same input, search for
a record ID, prompt or reply, and use `j` and `k` to step through matches.
The filters and selected record are in the URL. The policy pair follows your
local selection. Sorting by largest change ranks the absolute difference in
expected-choice probability. The displayed sign is B minus A.

| Source | What you can inspect |
| --- | --- |
| Speaker menus | Probabilities aligned by answer text, regardless of menu order |
| Speaker replies | The free reply and a separate value-token test after an answer prefix |
| Record replies | Two free responses per record, with the field shown or missing |
| Reading passages | The passage and question, generated answer and answerability probabilities averaged after reversing the letter swap |

The percentages within each choice set are conditional. Check the total mass to see
how much probability the model assigned to those choices in the full vocabulary.
Disagreement compares the highest conditional choice for menus and trimmed text for
free replies. Differences in phrasing alone can trigger a match. Reading examples use
selected [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) passages and
questions by Rajpurkar, Jia and Liang (2018), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Extending

- **New measure for an existing screen:** add it to the module's builder in `src/olmicro_explorer/explorer/studies.py`. Add it to the Overview atlas in `_behavior_rows`, `_pressure_rows` or `_context_rows`. Counts and labels come from the data.
- **New module:** write `studies.<name>(run)`, returning `None` when the run lacks its inputs. Register it in `build.MODULES` and `STUDY_MODULES`, then add a screen file under `web/js/screens/`, its stylesheet under `web/css/`, and both tags in `web/index.html`. A screen registers itself with `OLX.screen({...})`; the header of `web/js/app.js` documents the fields.
- **Tests:** `python -m unittest tests.test_explorer -v` covers the path language, findings, discovery and status, module isolation, run sets, export, the site check and the server.

## Checking a change

The PR workflow uses small synthetic runs. To run the same checks from the repository
root with Python 3.13 and Node installed, use an isolated environment.

```sh
python3 -m venv .venv-check
. .venv-check/bin/activate
python -m pip install 'numpy>=2,<3' 'playwright>=1.50,<2'
export PYTHONPATH=src
find src/olmicro_explorer/explorer/web/js -name '*.js' -print0 | xargs -0 -n1 node --check
python -m unittest tests.test_explorer tests.test_explorer_review
python -m playwright install --only-shell chromium
python -m tests.browser_explorer
```

With Google Chrome installed, skip the browser download and use
`CHROME_CHANNEL=chrome python -m tests.browser_explorer`. The browser checks open
a saved site directly from disk and at a project URL on a local HTTP server. A separate
loopback server exercises live updates. The full experiment suite needs the project dependencies in the root README.

## Answer lab

Version 5 adds [eight Round 5 views](../ROUND5.md) for reward interventions, request reversals, response inspection, matched feature edits and donor controls. Pick **Answer lab** in either published run. Its model selectors are specific to these experiments. Click a saved update to read actual replies. In **Patch inspector**, switch the requested ID and compare what the intervention did to both candidate probabilities.

`PYTHONPATH=src python3 -m olmicro_explorer.round5.portable answers.html` builds just this screen offline. The full builder records and validates the digest of both copies of the measurements.

## Methods lab

Version 4 adds a shared Methods lab to published exports with [Round 4 measurements](../ROUND4.md). Select the model size, training seed, policy and task inside this screen. These selections are independent of the legacy run in the sidebar. The URL retains a selected item and token. Start at **Interventions** to compare answer letters with words. **Training** includes saved updates and raw metric trajectories. **Item inspector** includes both option orders and generated text where measured.

The publisher validates the compressed release, writes its data alongside each run and loads it when the screen opens. Existing exports without these data retain their original views. To build this screen alone, run `PYTHONPATH=src python3 -m olmicro_explorer.round4.portable methods.html` at the repository root.

## Rebuild the public research Explorer

The two-run set is [olmicro-research](../../runsets/olmicro-research.json). It inherits the 27 first-checkpoint claims from the historical one-run set and adds checks against both sizes. All 38 claims must match. With Python 3.13, Git and a clean checkout, run the following from the repository root. The commands write a local site. Deployment is a separate action.

```sh
python -m pip install 'numpy>=2,<3' 'markdown-it-py>=3,<5'
export PYTHONPATH=src
git fetch --no-tags --depth=1 origin 907cc8df7230aec578f47ac82901ee528d2b6cea
python scripts/publish_explorer.py /tmp/olmicro-study
python scripts/check_report_links.py /tmp/olmicro-study
python -m olmicro_explorer.pages check /tmp/olmicro-study
```

Skip the fetch when that object is already in the clone. To use an existing checkout of the reviewed Pages artifact, pass its root with `--snapshot`. Use a new output directory. The builder preserves legacy URLs, uses the current web app and notes, records the source commit, and splits each research pack into on-demand tab files. The checker reconstructs the packs and compares their SHA-256 digests with the original release, including any fields shared by several tabs. The report also includes the [round 3 results](../ROUND3_RESULTS.md) and a shared **Compare experiments** screen with nine tabs. See [the study plan](../ROUND3.md) for what was measured again. This route rebuilds the presentation from published measurements. It does not train models.

### Private runs

To regenerate the two original packs from private experiment outputs, first restore the two original run directories and the reserved comparison panel. Keep raw text, credentials, weights and keys outside Git. With the training environment and `PYTHONPATH=src` active, use the following steps.

```sh
python -m olmicro_explorer.studies.pack "$results" alignment/runs/colab-3b/seed-1337 --reserve "$reserve"
python -m olmicro_explorer.studies.pack "$results" alignment/runs/comparison-275m --small
olexp findings olmicro-research
olexp export olmicro-research /tmp/my-study
python scripts/research_report.py /tmp/my-study
```

The private export follows the local data. New measurements require a new registry and a separate release review before publication.
