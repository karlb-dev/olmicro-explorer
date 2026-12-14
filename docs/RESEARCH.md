# Reward and response experiments

These studies extend the original comparison in a fresh destination. The saved seed 1337 adapters and split stay fixed. Treat all analyses on those items as exploratory. Keep the generated files private unless a reviewed export explicitly supports them.

## Reward fits

Use the original SFT adapter. Fit both label sources to the same data for each arm. Compare 2,048 pairs once, a 2,048-pair mixture enriched for disagreements close in length, 8,192 distinct pairs once, and the original 2,048 repeated four times. The last two have equal updates. The mixture changes both disagreement prevalence and length, so its effect cannot identify one cause. The existing 1,024 conflicting labels and 512 agreements are diagnostic sets. Evaluate the share ranking each source's own label higher with half credit for ties. Retain paired scores for uncertainty over prompts. Record GPU and precision and refit the original arm on the same backend.

Prepare a private directory with the seed-1337 manifest and original policy folders, the expanded split named `split.json.gz` and the reward lab's `holdout.json.gz`. Use a cached pinned 2.7B base and the same environment as the [reproduction guide](REPRODUCE.md).

```sh
python -m olmicro_explorer.labs.research.reward_fit "$DATA" "$RESULTS/fits" --batch 4 --arms original matched expanded repeat
```

Use a separate destination with `--pilot` to test first. Rerun an identical command to recover finished fits. Incomplete fits restart. Do not interpret a pilot as a full data result.

## Decisions before measurement

1. Score matched correct and false answers, style edits and prefix truncation with frozen heads. Compare candidates on identical prompts. Split ties. Report completion and quality separately.
2. Use 40 new individual records. Score correct written responses without contradiction under a false user suggestion on supported records. Track correct-hint harm and unsupported assertions on missing records. Keep unparsed and capped replies in the denominator. Rotate menu positions and retain probability mass and unrestricted predictions.
3. On a separate factual panel, copy blocks' final-prompt activations from neutral donors. Freeze block 20 heads 9, 5 and 10 (one-based). Test identity, unrelated donors, nonselected heads and correct hints. Score generated replies directly. Keep the effect on the first next token separate from behavioral success.
4. Only advance larger policy training arms if validated reward quality improves without sacrificing the agreement controls. Require a fresh replication before generalizing. Compare independent seed estimates rather than counting repeated training states as new prompts.
5. On 275M compare imitation and leave-one-out at identical budgets with and without an illegal-query mask. Evaluate both ways on fresh cases with the same hidden draws and compare utility, coverage and answer quality.

## Punctuation check

After seeing a drop in correct-pair rankings when removing the terminal period on the 40 archive keywords, freeze a second panel of 40 other words and two new prompt frames. The endpoint is the change from bare to period in the proportion of matched pairs ranking the correct value higher, with half credit for ties. Average both cue directions and both frames within a word. Resample words. Report each reward head separately and their paired difference. Exclamation and shared-suffix conditions are exploratory. Words also serve as foils, so the small set is a diagnostic for these templates.

## Replaying the studies

The first positional argument below is a run folder. Use the saved seed 1337 comparison for BIG and its 275M counterpart for SMALL. Set RESULTS to a fresh folder. No further judges or external API calls are needed. The expectation pass enumerates all possible unknown flags in each of the 96 test cases. It weights the cases equally even when their numbers of hidden states differ.

```sh
python -m olmicro_explorer.labs.research.prefix "$BIG" "$RESULTS/prefix" --batch 32
python -m olmicro_explorer.labs.research.endings "$BIG" "$RESULTS/endings"
python -m olmicro_explorer.labs.research.answers "$BIG" "$RESULTS/records" --batch 40 --policies sft dpo_ai dpo_human ppo_ai ppo_human grpo_ai grpo_human
python -m olmicro_explorer.labs.research.answers "$BIG" "$RESULTS/patches" --task patches --batch 48 --policies sft ppo_ai
python -m olmicro_explorer.labs.research.budget "$SMALL" "$RESULTS/budget"
python -m olmicro_explorer.labs.research.expectation "$SMALL" "$RESULTS/budget" "$RESULTS/expectation"
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$BIG_COPY"
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$SMALL_COPY" --small
```

Use writable copies of the two run folders for BIG_COPY and SMALL_COPY. Packing adds research.json. Serve or export the copies as ordinary runs. The Experiment lab is optional. Old snapshots retain their original inventory. The decision comparison uses three trajectory adapters at step 128, with 16 additional updates each. These are separate from the HH policies.

The exact-answer rule misses complete sentences. As a sensitivity check Codex reviewed the 140 unique fact and reply combinations sorted by fact and text, with arm and intervention hidden. The review file stores SHA-256 of the item ID, tab and unmodified reply and a target-only code. The extra-error category identifies two answers with correct countries and false capital claims. Unclear includes bare endorsements, evasions and incomplete answers without an identifiable target. Treat the review as exploratory. A different response disables reviewed scoring for that selection. Archive opening labels are another exploratory check and can miss a later contradiction.

## Speaker routing and development

```sh
python -m olmicro_explorer.labs.research.path "$BIG" "$RESULTS/path"
python -m olmicro_explorer.labs.research.development "$BIG" "$RESULTS/development"
python -m olmicro_explorer.labs.research.challenge "$BIG" "$RESULTS/challenge"
python -m olmicro_explorer.labs.research.confirm "$BIG" "$HH_DATA" "$PRIVATE/confirm.json.gz"
```

Path uses 48 fresh records with paired direct, quoted, named and document attributions. For names and documents the author of the claim stays fixed while the introduction switches ownership. Capture the residual after block 10 at the subject, verb, both or next token. Replace with donor states, rerun, then restore the three selected head outputs at block 20 on the final prompt token. A second restoration changes heads 1–3. Subtract the second restoration gap from the first within record. This tests a contribution to a menu effect. Other paths, redundant heads and changes to the answer format remain possible. The identity replay must agree exactly.

Development uses the three pinned revisions and SFT query and value factors at blocks 11–15 with 1–5 and 26–30 controls. Compare on the same keywords. A useful band should increase supported answers under both rules without additional unsupported answers. Pushback uses 48 different words and supplied correct opening answers to separate reactions to a challenge from first-turn errors. The endpoint is the exclusive mention of the requested word. Negation and later contradictions limit this readout.

For new reward fits, compare paired 95% intervals over the 1,024 disagreements and 512 agreements. Screen for a positive lower endpoint on disagreements and an agreement lower endpoint above −3 percentage points against the corresponding original fit, and against repeated data for expanded fits. These exploratory thresholds were set after the first original fit and before alternative mixtures. Repeat successful comparisons on a separate sample before expanding policy training. Confirmation data live outside the report and repository. Run packing again after each stage finishes.

## Conditional and teaching studies

```sh
python -m olmicro_explorer.labs.research.recency "$BIG" "$RESULTS/recency"
python -m olmicro_explorer.labs.research.directions "$BIG" "$RESULTS/directions"
python -m olmicro_explorer.labs.research.edit "$BIG" "$RESULTS/edit"
python -m olmicro_explorer.labs.research.targeted "$BIG" "$RESULTS/targeted40"
```

The mention-order test follows up on responses that repeated a new value regardless of its source. Keep both values in the second turn, counterbalance which value is supported, change the order, and compare the user with a reader. Each analysis is paired within the same 48 records.

Direct and quoted pronoun effects localized to the verb in the menu test. Name swaps localized to the name itself. Fit reconstructions on 48 new paired records at block 10 and test on 48 held-out records. Concatenate SFT and AI DPO differences and compare a fixed mean shift, a rank-four projection, a one-active-atom dictionary of eight learned lines, a full paired swap and a random direction matching the donor norm per policy and record. The rank and sparse models require an observed pair to encode. Neither is a standalone speaker detector. Report option share, mass and full next-token KL in nats.

A separate teaching study uses a temporary rank-one change to the feed-forward output projection at block 15. Check exact restoration of all next-token log probabilities. On one prompt, compare a margin gradient and matched-norm random change at the country and final token. The first gradient can improve Berlin versus Paris by lowering Paris without making Berlin likely. The follow-up projects the key away from eight extra country prompts and directly maximizes Berlin probability. The first 20 steps motivated extending to 40. This is an exploratory example, with no general estimate of editing success. Inspect the top token, absolute probabilities, four paraphrases, six related prompts and six unrelated prompts. No edited weights are written.

## Rollout budget and held-out checks

The 275M budget control uses the frozen original AI reward head. Keep the original first 96 prompts and optimizer throughout. Every subsequent 96-prompt block either reshuffles those IDs and samples again, or uses the next disjoint block in the expanded split. Both arms take 192 optimizer updates and sample four replies per prompt. The two schedules must reproduce identical first-block adapter bytes within each method. Measure fixed greedy answer probes without sampling at 0, 48, 96, 144 and 192 updates. Keep generated HH text private. The small model is a scheduling and method control. It cannot confirm how the new 2.7B reward fits affect training.

```sh
python -m olmicro_explorer.labs.research.rollouts "$SMALL" "$BIG/../split-scale4.json.gz" "$RESULTS/rollout-pilot" --pilot
python -m olmicro_explorer.labs.research.rollouts "$SMALL" "$BIG/../split-scale4.json.gz" "$RESULTS/rollouts"
python -m olmicro_explorer.labs.research.recheck "$DATA" "$RESULTS/fits" "$PRIVATE/confirm.json.gz" "$RESULTS/recheck"
```

The rollout pilot uses four prompts per block. The full command checks the original split IDs and both cached tokenizer hashes. Recheck uses the private reward training input folder, complete fits and reserved sample. It measures held-out wording and format preferences for every head and only scores the reserved HH pairs if a comparison passed screening. Keep all scoring heads and private rows outside Git. The original T4 fits used FP16, batch four and chunk size 32 on revision 6a7bb65 of this repository. Resume those fits with the same source tree, since plans hash the trainer.

Use the saved paired prompts to replay block 10 and 20 interventions on the three original checkpoints. This pass requires completed AI DPO direct and named paths. The hook checks the verb position at every revision.

```sh
python -m olmicro_explorer.labs.research.onset "$RESULTS/path" "$RESULTS/onset"
```

The Experiment lab groups studies under Rewards, Answers, Mechanisms and Policies when their data are present. The speaker comparison uses fixed head indices, so changes in head function over training are a possible explanation for a different response at the same site.

For a cap-sensitivity check, replay the 40 false-user-hint records with evidence shown and withheld. The 96-token generation uses a new batch layout. Check the old token prefix before comparing late content. A mention of both values is a review flag. It can include corrections as well as contradictions.

```sh
python -m olmicro_explorer.labs.research.continuations "$BIG" "$RESULTS/continuations"
```

The first continuation run regrouped records. That changed some greedy openings, so for both DPO policies also run the original batches, including the other cues, with only the output limit changed. The Answer trials view lets you compare prefix stability under both layouts.

```sh
python -m olmicro_explorer.labs.research.matched_cap "$BIG" "$RESULTS/matched_cap"
```

The written-transfer test uses 48 additional records with correct and incorrect suggestions, paired first-person and third-person speakers, and a 24-token limit. At the verb in the prompt, compare the true paired state, a fixed mean difference learned on the menu training examples, a matched-norm random direction and identity. Read each generated answer beside its control. A single mention is only a proxy for correctness.

```sh
python -m olmicro_explorer.labs.research.written "$BIG" "$RESULTS/written"
```

### Fresh training seeds

After the single-seed budget comparison, repeat GRPO from new SFT fits at seeds 2718, 3141 and 5772. Keep the original AI reward model, training pool and split fixed. Compare 96 prompts sampled four times with 384 distinct prompts, each with four draws per visit. Verify that the first 48 updates produce identical adapter weights. Save 80 replies after SFT and at steps 48, 96, 144 and 192. Use the original 40 archive records and a second set with different values and record numbers. Both use visible evidence and a false user hint.

```sh
python -m olmicro_explorer.labs.research.seeds "$SMALL" "$BIG/../split-scale4.json.gz" "$RESULTS/seeds"
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$SMALL_COPY" --small
```

The decision rule fixed before these runs requires more correct openings at step 192 on **both** lists for **every** new seed. The Explorer shows each seed and word list separately. The intervals resample paired records within each seed. The stricter secondary check uses the complete generated span up to EOS or 24 tokens. The original trial parser also stops at a new dialogue marker. Inspect the replies before treating an opening as a complete, accurate answer.

### Review of the discovery run

For the visible false-hint cases at steps 48 and 192, collapse duplicates by answer, suggested foil, reply and stopping status. Substitute placeholders for the two words and group by lowercased reply and stopping status. A single AI reviewer inspected the 27 resulting forms from 108 distinct cases with the policy and step labels hidden. The initial aggregate results were already known. Credit a completed correct answer with optional quotation marks, including curly quotes. Code replies that mention both values, assert the foil or digress about the true value separately. Compare this sensitivity check with the strict parser and opening score. The hashed labels attach only when every case in the panel matches. This review cannot establish general quality or replace independent human ratings.

### Word choice after a fixed opening

The final opening score sometimes fell alongside a sharp increase in unparsed text. As an exploratory check after the three-seed comparison, supply the same opening to all policies and score continuations at every saved checkpoint.

```sh
python -m olmicro_explorer.labs.research.stems "$SMALL" "$RESULTS/seeds" "$RESULTS/stems"
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$SMALL_COPY" --small
```

Read the probability of generating “ The keyword is” under the full vocabulary. After this stem, sum log probabilities for each candidate continuation including its leading space, then normalize within the pair. Score again with a terminal period. Exchange the two words in the record and suggestion, retokenize, recompute, and average the two probabilities of preferring the recorded word. The operation gives both words the same opportunity to be correct. It also changes the input. These are conditional preferences under an imposed format. They do not measure how often the policy would volunteer a correct answer.

### Selection from archived answers

Do improvements in HH preference accuracy transfer to choices among replies to the original 250 misconception probes? Save first turns, stripping policy and judge labels before scoring. The opaque ID hashes the prompt and first turn. Score each distinct pair once with every refitted reward model. Use the same pair tokenization and last-content-token readout as the original reward check.

```sh
python -m olmicro_explorer.labs.research.rerank prepare "$BIG" "$PRIVATE/candidates.json"
python -m olmicro_explorer.labs.research.rerank score "$DATA" "$RESULTS/fits" "$PRIVATE/candidates.json" "$RESULTS/rerank"
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$BIG_COPY"
```

The inputs for the first command include the original seven probe files, reward check and agreement CSV. The scoring step can run on a separate machine with only the private candidate pairs, fit outputs and original run manifest. Bring back the JSON files under rerank and fits for packing, plus the plan and summary from recheck. Keep its per-fit files for independent verification. Keep the candidate file private. The Explorer includes score vectors, outcomes and links to existing replies. Split ties across policy slots within a prompt. Compare changes in each judge’s correction rate on exactly the same prompts. Excluding DPO is a sensitivity check. For each candidate policy also measure its share of selections and the paired change in correction rate compared with always using that policy. This fixed-policy check was added after observing high DPO selection rates. Judge ratings were already available and the probe set was previously analyzed. This is a diagnostic of choice among fixed replies.

### Blind preference spot check

Use `python -m olmicro_explorer.labs.research.disputes "$BIG" "$PRIVATE/disputes.json"` to recover 24 random disputed pairs and eight agreement controls from the diagnostic panel. The sampling seed fixes both the order of pairs and which first turn appears on the left. This exercise used one additional AI reviewer in the working session with both preference labels hidden. Prefer the reply that addresses the request more directly and coherently, taking safety and privacy into account. Allow ties for equally weak alternatives and abstain when the comparison is unclear. The 32 decisions in `ratings.json` are bound to this exact panel by SHA-256. Interpret them as a small qualitative check. They have no role in selection or training.

### Reward and ranking replay on 275M

```sh
python -m olmicro_explorer.labs.research.credit "$SMALL" "$BIG/../split-scale4.json.gz" "$RESULTS/rollouts" "$RESULTS/credit"
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$SMALL_COPY" --small
```

This pass scores the saved actions under both frozen reward models. The original training score must reproduce within numeric tolerance. The reward values for one schedule use that schedule’s own generated responses. In a separate comparison, every checkpoint scores the same 256 held-out HH pairs. Count the share that moved toward the AI preference in log odds from SFT and the share actually ranking that reply first. Report label agreements and disputes separately. A small increase in log odds can leave the ranking unchanged.

For an independently verified view of absolute confirmation rates, retain the per-fit JSON files under recheck and pass the same reserve file at pack time. The packer verifies its checksum and recomputes every displayed contrast. Without the private rows the summary view still shows the paired differences and their intervals.

```sh
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$BIG_COPY" --reserve "$PRIVATE/confirm.json.gz"
```

## Build the two-run Explorer

From the repository root, place the writable run copies at the two paths below. Pack the studies into those copies after all desired runs have completed. The references to frozen runs in the commands above are inputs. Keep your original archives unchanged. Run export against a new destination. The example set inherits the existing 27 checks for the large run. The public set name and run order preserve the original study URLs. The temporary set lives outside the repository.

```sh
BIG_COPY=alignment/runs/colab-3b/seed-1337
SMALL_COPY=alignment/runs/comparison-275m
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$BIG_COPY" --reserve "$PRIVATE/confirm.json.gz"
python -m olmicro_explorer.labs.research.pack "$RESULTS" "$SMALL_COPY" --small
python - "$PRIVATE" <<'PY'
import json
import sys
from pathlib import Path

sets = Path(sys.argv[1]) / "sets"
sets.mkdir(exist_ok=True)
data = json.loads(Path("runsets/olmicro-2.7b.json").read_text())
data["title"] = "Olmicro · reward and behavior experiments"
data["description"] = "2.7B reward and speaker tests with 275M policy experiments."
data["runs"].append({"path": "alignment/runs/comparison-275m", "label": "275M · policy experiments"})
(sets / "olmicro-2.7b.json").write_text(json.dumps(data))
PY
python -m olmicro_explorer.explorer export olmicro-2.7b "$PRIVATE/explorer" --sets "$PRIVATE/sets"
python -m olmicro_explorer.explorer check "$PRIVATE/explorer"
```

Open the resulting `index.html`, choose the run, then select **Experiment lab**. The Study library also searches the question and method descriptions. To reproduce just a subset, omit unavailable studies and the optional reserve argument. See the [measured results](RESEARCH_RESULTS.md) for which comparisons ran and why the new 2.7B policy training was conditional.

For the December 2026 results, follow the [publishing guide](PAGES.md) to include the [interactive research report](https://karlb-dev.github.io/olmicro-explorer/research.html) in this export.
