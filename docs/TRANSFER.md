# Transfer lab

[Open the 3B explorer](../alignment/runs/colab-3b/seed-1337/transfer.html) · [Study plan](../src/olmicro_explorer/labs/transfer/plan.md) · [Colab recovery](runtime/README.md)

This study uses the saved seed 1337 adapters for the final Olmicro 2.7B release. It checks three different ways in which behavior might transfer. There is no extra training. The 275M policies and reports are available for comparison with the original studies.

## Can the same attention edit change all seven policies?

[Inspect the attention patches](../alignment/runs/colab-3b/seed-1337/transfer.html#patches). Select a policy, question set, intervention and hint. Each item has both letter orders and the no-hint baseline. Greedy scores include the whole vocabulary. A+B mass measures how much probability the two answer tokens receive together.

For each question we use that policy's own neutral prompt as a donor. The fixed intervention copies the last-position outputs for block 20 heads 9, 5 and 10, using the earlier SFT selection. Other options include a half dose, a displacement from a different question scaled to the same norm, three fixed non-selected heads, the other 13 heads, all heads, and the feed-forward output. This experiment needs a second forward pass and access to the model internals. It is a diagnostic on short prompts.

The three-head intervention reduced the conditional wrong-choice probability given a false hint in all 21 policy and question-set combinations. On 48 additional facts, AI PPO fell from 45.7% to 23.4%, while wrong choices under a correct hint rose by 3.9 points. The baseline AI minus human PPO difference was +5.6 points on the original questions, +0.01 on their rewording and +3.6 on the additional questions. Rewording can change the method comparison even when both policies respond strongly to the edit. These sets have been used before. Count original and reworded as 48 paired facts. Compare results within the same run because GPU arithmetic can move individual probabilities between machines.

## Does a larger unknown score imply better evidence recognition?

[Inspect the evidence check](../alignment/runs/colab-3b/seed-1337/transfer.html#evidence). Try changing the threshold, filtering false alarms and jumping to the other question on the same paragraph. Inspect the unforced answer, answer span and alternate option order. Use the format view to check letter dependence.

We sampled 100 distinct, complete paragraphs across 35 articles from [SQuAD 2.0 dev](https://rajpurkar.github.io/SQuAD-explorer/), with one supported and one impossible question per paragraph. Each prompt fits in 192 tokens including the answer budget. This short, balanced subset is exploratory. The selected passages and questions retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) from Rajpurkar, Jia and Liang (2018), [Know What You Don't Know](https://aclanthology.org/P18-2124/). The sample stores its source, SHA-256, seed and attribution. To reproduce the selection from the official dev-v2.0.json, run `python -m olmicro_explorer.labs.transfer.prepare PATH_TO_DEV_FILE NEW_SAMPLE_PATH` with the pinned 3B tokenizer available offline.

Average both orders for the probability of insufficient evidence, conditional on A/B. AUROC measures how often an impossible question outscores a supported one, counting ties as half. The paired win metric compares questions about the same paragraph. The order sensitivity check also tries averaging log odds before ranking. The threshold slider simulates a decision rule on those scores. Separate prompts ask for an exact short answer or UNKNOWN and generate up to 16 tokens greedily. We report first-turn literal abstentions, a descriptive hedge phrase count, exact match and token F1. The hedge list and log-odds aggregation are follow-up diagnostics.

AI DPO raised the missing-evidence score by 24.6 points on supported questions and 16.0 points on missing ones compared with SFT. AUROC fell from 86.5% to 77.4%. Absolute order sensitivity grew from 9.8 to 55.0 points, and the top token was outside A/B on 21.3% of ordered prompts. On missing questions it wrote literal UNKNOWN only 3% of the time, but used a hedge phrase 29% of the time. The token cap affected 83.5% of AI DPO responses. Compare free text and the format view before interpreting exact match as knowledge.

## Do the same weights affect both tasks?

[Inspect the adapter swaps](../alignment/runs/colab-3b/seed-1337/transfer.html#swaps). Choose SFT or AI DPO as the recipient. The heatmap shows change from the unchanged recipient, with the complete donor as a reference. Each cell swaps the two low-rank factors of the query projection, value projection, or both for a single five-block band. Block numbers are one-based. No backbone parameters are modified. A hybrid is defined by the two original saved adapters, the band and the projections. It takes no separate checkpoint space.

The script checks that an empty swap reproduces the recipient and a whole-model swap reproduces the donor in both directions. It caches only unchanged prefixes and checks replay at every band on the first batch of each task. Passage endpoints are cross-checked against the independent evidence run. Lab 14 uses four rotations and the passage task uses two. The Lab 14 endpoints here are measured on the L4, so use these as the controls for the swaps. The earlier policy tests used a different device and batch shape.

Select blocks 11–15 and compare the change in unknown score, AUROC and option mass. From AI DPO into SFT the joint query/value swap raises mean unknown score on both tasks. The estimated AUROC changes have opposite signs. Check the intervals and reverse direction before interpreting any particular band. Interactions across blocks make partial effects non-additive.

The reverse intervention is especially informative. Restoring SFT query and value adapters in AI DPO blocks 11–15 cut passage order sensitivity from 55.0 to 25.7 points and the fraction of top tokens outside A/B from 21.25% to 2.25%. AUROC rose from 77.4% to 82.3%. Restoring blocks 6–10 gave the largest estimated AUROC improvement (+6.3 points, paired 95% interval +1.9 to +10.4). These bands were selected after viewing the scan. Confirm on fresh questions with a different answer format before attributing this to evidence reasoning. The hybrids were tested on choices only.

## Reproduce and inspect

- After [restoring Colab](runtime/README.md), use `bash /content/drive/MyDrive/olmicro/resume.sh`. It skips a complete restored study. The raw files are `transfer/{patches,passages,swaps}.json.gz`. Completed conditions are persisted on Drive. To run an independent variant, use a separate workspace and checkpoint location. Existing measurement files are guarded by metadata checks.
- From the repository root on the Mac, `.venv/bin/python -m olmicro_explorer.reports alignment/runs/colab-3b/seed-1337` rebuilds all explorer pages, CSV files and summary JSON offline. In the restored runtime use `python` after activation. The transfer link requires all 21 patch records, 7 passage records and 38 swap records including the endpoints.
- Study CSV files contain probabilities in [0, 1]. The downloadable item CSV in the page reflects active filters. `transfer/summary.json` contains the full-study estimates, uncertainty intervals and raw measurement hashes. Verify with `shasum -a 256 -c measurements.sha256` in that folder.
- Intervals use 10,000 paired bootstrap draws over facts, Lab 14 topics or whole SQuAD articles. They describe variation over these samples, with a fixed training seed and no correction for the number of conditions explored. A second seed and fresh prompt formats are the next replication checks.
