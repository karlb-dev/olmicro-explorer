# Olmicro Explorer app

The explorer is a local app for preference-training runs, in the spirit of TensorBoard. It reads run folders as training writes them, shows every study a run holds, and follows runs in progress on this machine or on Colab. The same app exports a **run set**: a campaign of runs with its findings. The export is a static site with the data embedded, for GitHub Pages or to open from disk.

- **Live:** `olexp serve` reads run folders and refreshes open pages when files change.
- **Static:** `olexp export` writes the app with the built data next to it. It needs no server, makes no network requests and works from `file://`.

## How it works

```
run folders (local, Drive-synced or collected from Colab)
        │   manifest.json, <stage>/metrics.jsonl, review.jsonl, mechanics/, focus/, …
        ▼
olmicro_explorer.explorer.build   one builder per module; a failure is isolated
        │                         and recorded in catalog.json
        ├──► olexp serve   (live)    HTTP and server-sent events on 127.0.0.1;
        │                            rebuilds on change, never writes into a run
        └──► olexp export  (static)  web app + explorer.json + data/<run>/*.json|.js,
                                     checked for private paths and credentials
        ▼
web app (no build step, no network)  index.html + js/*.js + app.css + css/*.css
        loads /api/… (live), data/… over HTTP (static) or <script> under file://
```

| Term | Meaning |
| --- | --- |
| Run | A folder with `manifest.json`, or a snapshot folder of already-built data |
| Run set | A JSON file in `runsets/` naming runs, a title and findings. The implicit set `local` lists every run under the workspace's run roots |
| Module | One data file family built from a run, such as `overview`, `behavior`, `tokens`, `pressure`, `weights`, `training`, `context` or `status` |
| Screen | One view in the app. It appears when its modules exist for the run |
| Finding | A claim in a run set with a tier, verdict, estimate and an optional check: a path into module data that each build recomputes |

Each module builder runs inside its own error boundary, so a smoke run, a run in progress and a full study all load. Counts, policies and judges come from the run's data rather than constants. The web app uses classic scripts in one `OLX` namespace because module scripts do not load from `file://`. Screens render HTML strings that a small DOM morph applies, keeping focus, scroll and input values. Linkable state lives in the URL hash, such as `#/<run>/<screen>?probe=192`.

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

- **The collector** (`python -m olmicro_explorer.runtime.colab_pull`, see the [Colab guide](../COLAB.md)) copies logs while training and results when it finishes into `alignment/runs/…`. The explorer follows those files like any local run.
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

For the public collection, [Pages builds the app from source](../PAGES.md#publish). Keep private exports on your machine.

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

Use a question as the entry point. Name the producer, dataset and screen after the subject. Preserve the stable screen ID and use query parameters for the selected evidence.

- For a shared panel, add a renderer and a short question to the screen’s `topics` map. Its `topicTitle` resolves the filter label. `OLX.studyIndex` drives the library, navigation count and keyboard search. Each topic resolves to a normal bookmarkable URL.
- For a shared lab, add its loader to `study_data`, metadata to `LABS` in `scripts/publish_explorer.py` and a checked payload in `explorer/provenance.py`. Register the screen with a matching ID, add its script to the allowlist and index, and include a browser test.
- Keep the public app separate from operational views. In a live workspace, stages and jobs still update. The learning app uses the checked model collection and presents a model picker and guided questions.
- `explorer/portable.py` provides an offline shell for a self-contained lab. Keep the loader free of training dependencies so the single-file report remains portable.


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

The [Answer lab](../ANSWER_LAB.md) includes eight views for reward interventions, request reversals, response inspection, matched feature edits and donor controls. Pick **Answer lab** in either published run. Its model selectors are specific to these experiments. Click a saved update to read actual replies. In **Patch inspector**, switch the requested ID and compare what the intervention did to both candidate probabilities.

`PYTHONPATH=src python3 -m olmicro_explorer.labs.answers.portable answers.html` builds just this screen offline. The full builder records and validates the digest of both copies of the measurements.

## Methods lab

The [Methods lab](../METHOD_LAB.md) compares probes, interventions and controls across both model sizes. Select the model size, training seed, policy and task inside this screen. These selections are independent of the model selected on the overview. The URL retains a selected item and token. Start at **Interventions** to compare answer letters with words. **Training** includes saved updates and raw metric trajectories. **Item inspector** includes both option orders and generated text where measured.

Try [the hint tour](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/methods?tab=map&tour=hint). On **Map**, select a depth to inspect the readouts, or select a track name for its explanation. The seed overlay compares the two letter probes and the running margin. The patch grid always uses a false hint. In **Circuits**, switch the recipient to a true hint to reverse the direction of the head intervention. Compare the paired donor contrast with its interval. In **Interventions**, both ends of the slope chart condition on two candidate tokens. Open **Show the tables** for absolute probabilities and controls.

In [Replications](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/compare?tab=replication), each arrow compares one policy with its own SFT baseline. Select an arrow or scorecard cell to see the paired transitions. The 1337 matrices come from the individual public ratings. Their row and column totals must match the published label counts. Only seeds 2718 and 3141 share both reviewers and the matched training setup. Each interval resamples prompts while holding the models and reviewers fixed.

The publisher validates the compressed release, writes its data alongside each run and loads it when the screen opens. Existing exports without these data retain their original views. To build this screen alone, run `PYTHONPATH=src python3 -m olmicro_explorer.labs.methods.portable methods.html` at the repository root.

## Rebuild the public research Explorer

The [public collection](../../runsets/olmicro-research.json) specifies the models and checked claims. Run these commands in a clean checkout or extracted source ZIP with Python 3.11 or newer.

```sh
python -m pip install -r requirements-site.txt
export PYTHONPATH=src
python scripts/publish_explorer.py build/site
python scripts/check_report_links.py build/site
python docs/reports/audit.py build/site
```

The [public inputs](../../runsets/results/README.md) are part of the source tree. The builder checks the model order, every finding, study file names and measurements. It regenerates the browser data wrappers, shared labs and research guide. The checker reassembles experiment panels and compares their digests with the original inputs. Open `build/site/index.html` directly. See the [Pages guide](../PAGES.md) for publication.

### Private runs

To regenerate the two original packs from private experiment outputs, first restore the two original run directories and the reserved comparison panel. Keep raw text, credentials, weights and keys outside Git. With the training environment and `PYTHONPATH=src` active, use the following steps.

```sh
python -m olmicro_explorer.labs.research.pack "$results" alignment/runs/colab-3b/seed-1337 --reserve "$reserve"
python -m olmicro_explorer.labs.research.pack "$results" alignment/runs/comparison-275m --small
olexp findings olmicro-research
olexp export olmicro-research /tmp/my-study
python scripts/research_report.py /tmp/my-study
```

The private export follows the local data. New measurements require a new registry and a separate release review before publication.
