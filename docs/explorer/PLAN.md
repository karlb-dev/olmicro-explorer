# Olmicro Explorer app: plan

Branch `feature/olexp` replaces the per-run report pages with one local-first explorer app. It reads run folders as they change on this machine or arrive from Colab. It can also export a run set as a static site with the data inside, for GitHub Pages or for opening from disk.

For the current research priorities, controls and viewer backlog, see the [lab roadmap](../LAB_ROADMAP.md). This document records the original UI design.

## Goals

1. **One app, many runs.** A shell like TensorBoard's or Perfetto's: a run set, a run, then screens. The same app works served live, served statically, or opened from `file://`.
2. **Live while training.** The local server watches run folders and Colab job logs, rebuilds what changed and pushes an update to the open page. Training curves and stage progress grow while a run trains.
3. **Run sets.** Named, saved collections of runs (a campaign), loadable on demand: all local runs, a saved set, a downloaded snapshot or runs in progress.
4. **Generic chrome, campaign content.** Screens, labels and navigation contain no experiment-specific wording (no lab numbers, no fixed counts such as "250 prompts", no seed-1337 sentences). Headline findings, their wording and their checks live in the run set file, beside the runs they describe.
5. **Embeddable.** `olexp export` writes the app plus data for one run set into a folder that GitHub Pages can serve and that opens offline.

## What carries over from each UI

| From the design canvas | From the current reports |
| --- | --- |
| App shell: grouped left navigation, top bar, the same header on every screen | Navy surfaces, lavender accent, mint and coral meaning colors |
| Method-hued policy palette; human feedback filled and solid, AI feedback ringed and dashed | Stat tiles over a chart; in-page tabs instead of 4,000-pixel scrolls |
| Compared pair and judge chosen once and followed by every screen | Prompt inspector with previous, next, jump-to and saved items |
| Findings registry with tier, verdict, interval and automatic recheck | CSV export on every table |
| Lineage tree painted by a measure; policy atlas shaded by change from SFT | Heatmap tables and the From → To flow matrix |
| Interval whiskers and forests with a sign on every change | Keyboard-friendly controls; segmented buttons |
| Small JSON files per module, heavy files loaded on demand | Self-contained output that opens without a server |

New in this branch, from neither: run sets, live updates, a Runs screen with stage progress and job status, URL state for deep links, a command palette, a run-state indicator and per-module build diagnostics.

## Architecture

```
run folders (local, Drive-synced, downloaded from Colab)
        │   manifest.json, <stage>/metrics.jsonl, review.jsonl, mechanics/, focus/, …
        ▼
olmicro_explorer.explorer.build   ── one builder per module; each failure is isolated
        │                              and reported in catalog.json
        ├──► olexp serve   (live)    HTTP + server-sent events on 127.0.0.1
        │                             rebuilds on change, never writes into a run
        └──► olexp export  (static)  site/ = web app + explorer.json + data/<run>/*.json|.js
                                      checked for private paths and credentials
        ▼
web app (no build step, no network)  index.html + js/*.js + app.css
        loads data from /api/… (live), data/… over HTTP (static) or <script> under file://
```

### Concepts

| Term | Meaning |
| --- | --- |
| Run | A folder with `manifest.json`, or a snapshot folder of already-built data |
| Run set | A JSON file in `runsets/` naming runs, a title and findings. The implicit set `local` lists every run under the workspace's run roots |
| Module | One data file family built from a run: `overview`, `behavior`, `tokens`, `pressure`, `weights`, `training`, `context`, `findings`, `status` |
| Screen | One view in the app. A screen appears when its modules exist for the run, and is disabled otherwise |
| Finding | A claim in a run set with tier, verdict, estimate and an optional check: a path into module data that the build recomputes |

## Data layer: `src/olmicro_explorer/explorer/`

Port the bundle's `alignment/portal` package into the installed package and harden it:

- Every module builder runs inside its own error boundary. The catalog records `built`, `missing` or `failed: <error>` per module, so a smoke run, a run in progress and a full study all load.
- Counts come from the data (prompt count, fact count, block count, policy list, judges present), never from constants.
- Policies, judges and weight sets are read from the run; unknown ids get neutral colors and their raw names.
- Lab numbers and study codenames are replaced with descriptive names, such as "Label-source gap on fresh disagreements" and "Answerability set (80 items)".
- Findings move from Python lambdas to data. A check is `{"module", "path", "minus"?, "scale"?}` where `path` uses dots, indexes, slices and `[key=value]` filters, for example `judges.codex.est.baseline[left=dpo_ai].est`.
- Fix the bundle's shared trace cache, which leaks between runs.
- `status` is a new module: stages done, running or pending with step counts, current phase, study folders present, Colab job state from `<job>.log` and `<job>.exit` beside the run, and the last update time.

## Live mode: `olexp serve`

- Binds to 127.0.0.1 by default. Serves the app, a read-only JSON API and a server-sent event stream.
- Discovers runs under `alignment/runs` and any `--root` (for example a Google Drive for desktop folder that Colab writes to).
- Polls each run's file fingerprint (count, size and newest modification time, plus the parent job logs) every two seconds. A change invalidates that run's cache and sends a `run` event. The page refetches the files on screen and keeps its state.
- Builds on first request and caches in memory per fingerprint. The 2.7B run builds in about two seconds.
- `PUT /api/sets/<id>` saves a run set from the app; findings already in the file are kept.
- Classic per-study pages that a run already holds are linked from the app in local mode, so per-record browsers not yet ported stay reachable.

## Static mode: `olexp export`

- `olexp export <set> <site>` writes the app, `explorer.json`, and `data/<run>/<module>.json` with a `.js` twin for `file://`.
- `olexp check <site>` validates: no symbolic links, every file referenced, JSON parses, no private paths, keys or e-mail addresses, and no external scripts.
- `python -m olmicro_explorer.pages check` recognizes the explorer layout, so the existing Pages workflow and `pages-snapshot` branch publish it unchanged.

## App: `src/olmicro_explorer/explorer/web/`

- Classic scripts in one `OLX` namespace, because module scripts do not load from `file://`.
- Rendering: each screen returns an HTML string; a small DOM morph applies it and keeps focus, scroll and input values. Events are delegated through `data-click`, `data-input`, `data-change` and `data-hover` attributes.
- State: run set, run, screen, compared pair, judge and search are global and saved in the browser. Each screen keeps local state; keys it marks as linkable go into the URL hash: `#/<run>/<screen>?probe=192`.
- Shared kit: card, tabs, segmented control, select, stat tile, chips, interval whisker, forest plot, heat cell, sortable table with CSV export, tooltip, empty and error states; SVG charts for lines, small multiples, scatter, heatmap, strip plot and stacked bars.
- Shell: grouped navigation (Workspace, Run, Behavior, Inside the model, Training, Context), top bar with set and run switchers, compared pair, judge, search and live indicator, command palette (Ctrl or Cmd K), keyboard help (`?`).

### Screens

| Screen | Modules | Source |
| --- | --- | --- |
| Runs | status | New: run table, stage progress, job state, last update, set editor |
| Overview | overview, findings | Design `Main`: facts, lineage tree, atlas, headline findings, module cards |
| Findings | findings | Design `Findings`: tier × verdict grid, search, grouped list, detail panel |
| Replies and judges | behavior, behavior-tokens | Design `Behavior` with the current inspector, flow matrix and saved items |
| Suggestion pressure | pressure, lens-* | Design `Pressure` with current-style tabs |
| Token traces | tokens-index, tokens-* | Design `Tokens` |
| Adapters | weights | Design `Weights` |
| Training and rewards | training, findings | Design `Training`; curves update live |
| Context and evidence | context, findings | Design `Context` |

## Milestones

- [x] 1. Branch, plan and data contract
- [x] 2. Data layer port, hardening, data-driven findings, status module, tests on all local runs
- [x] 3. Run sets, server with live events, static export and check, CLI (`olexp`)
- [x] 4. App core: shell, router, loader (live, static, file), morph, UI kit, charts
- [x] 5. Screens: Runs, Overview, Findings
- [x] 6. Screens: Replies and judges, Suggestion pressure, Token traces, Adapters, Training and rewards, Context and evidence
- [x] 7. Verification: every local run in every mode, screenshots, export check, Pages check compatibility
- [x] 8. Docs: README, [explorer guide](README.md), publishing guide

## Testing

- Unit tests for helpers, the path language, the findings engine, run discovery and status, run set loading and saving, the export check and the server API (stdlib only, no model).
- A build test over fixture runs: a smoke-shaped run, a run with one stage in progress and a run with a failing module.
- An optional real-run suite with `OLMICRO_RUN` set: every seed-1337 finding check matches its data.
- Headless Chrome screenshots of every screen in live and `file://` mode during development.

## Research release

The [two-run build](README.md#rebuild-the-public-research-explorer) preserves the first release URLs. The Experiment lab has one catalog entry and one lazy payload per instrument. The shared Compare experiments screen aligns sizes, seeds and judges, with a separate panel for the controlled reward study. Verification includes the checksummed source packs, linked report routes and live sync bursts.

## Remaining work

- Finish migrating the speaker and token inspector browsers. Preserve classic links until every record, prompt and layer has an equivalent view.
- Extend the two-run comparison to arbitrary local runs once the prompt and outcome definitions match.
- A light theme.
- Retiring the classic report pages: they still build, and their tests still run.
