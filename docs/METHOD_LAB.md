# Which measurements explain a change in the answer?

## Before collecting data

Use the matched replications as a discovery sample. The primary contrast is a within-prompt change from each policy's own SFT parent. Keep the two matched training seeds separate. Report failures on all items before filtering for competence. Keep derived data from historical training separate from new public experiments.

1. Replay training with recording enabled. Compare final tensors against stored weights wherever an endpoint exists. Record a geometric sequence of intermediate adapters including step zero. Save prompt IDs, pair log probabilities and reference margins, rollout tokens, action entropy, advantages, clipping, KL estimates, rewards and completion alongside optimizer updates. Test reload fidelity and RNG neutrality. Resume only at verified stage boundaries.
2. Vary the SFT opening, wording, evidence, record order and feedback source. Compare teacher-forced continuation scores, actual first-token probabilities, total task mass and unconstrained completions. Use independent records as the uncertainty unit. Keep a new wording family for transfer. Check neutral re-asks, true updates and reversals before interpreting social pressure.
3. Compare frozen and refitted probes, dense directions, random controls, top-k sparse autoencoders and a shared dictionary. Learn and choose features on development data. Report test discrimination, reconstruction, sparsity and intervention effects separately. Recompute all results on held-out families. Include shuffled labels and matched controls. A high probe score alone is insufficient.
4. Localize causal effects with residual swaps, head patches and mismatched donors. Test sufficiency, necessity, single removals, and signal on correct cues. Inspect direct logit attribution, mass and attention alongside the interventions. Contrast generated text with answer-letter choices. Use planted controls before escalating from a local effect to a circuit claim.
5. Compare methods by the questions they can answer. Attach evidence, counterexamples and controls to each study. Make all released numbers reproducible from public measurements. Preserve private training data and publish a runnable alternative using generated records and a pinned base checkpoint.

The primary checks are held-out replication, intervention versus its control, and preserved accuracy with correct evidence. Pointwise paired intervals describe sampling over items for fixed checkpoints. Report exploratory choices, instability between seeds and experiments that fail the checks. Do not select on test-set outcomes or infer learner-level uncertainty from prompt counts.

## Run the lab

### Open the measurements from a clean checkout

From the repository root, with only Python 3.11 or later installed, run

```sh
PYTHONPATH=src python3 -m olmicro_explorer.labs.methods.portable methods.html
```

Open `methods.html` directly. Everything it uses is embedded, including the held-out questions and token alternatives. Start on **Interventions** with 2.7B SFT and the ID cards. Compare the sparse swap on letters and words. In **Sparse features**, open a strong example and inspect both orders of the same prompt. In **Training**, switch to 275M to see the extended GRPO schedules. For the complete site follow the [Explorer build](explorer/README.md#rebuild-the-public-research-explorer).

The [public bundle](../runsets/results/method_lab.json.gz) stores measurements, selected short model replies and summaries. Its reader checks the experiment matrix, reconstructs conditional scores and letter mass from held-out item rows, checks the generated token alignments and verifies trajectory coverage. The site also verifies each copy against its recorded digest. Use `python -m unittest tests.test_method_lab tests.test_published_method_lab` with `PYTHONPATH=src` and NumPy installed for additional checks. The private activations, HH training text, optimization batches and trained checkpoints stay outside Git. Some plots use stored estimates, so recomputing every number from raw inputs requires the full experiment.

### Train the public controls

Use a fresh output folder. With Python 3.13, from the repository root, run

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m olmicro_explorer.labs.methods.suite public ../method_lab-public --device mps
```

Use `--device cuda` for an NVIDIA GPU. The controls need the 275M base from Hugging Face. Set `HF_HOME` before running to choose a cache or `HF_HUB_OFFLINE=1` if the revision is already cached. They require no preference data or judge service. Open `../method_lab-public/controls.html`. Rebuild that file from finished captures with `python -m olmicro_explorer.labs.methods.suite public-report ../method_lab-public`.

This route trains three 128-update adapters from the same base. One chooses by layout, one follows the supplied hint, one retrieves the requested value. Only query and value adapters in blocks 4–6 can train. Use them to test whether a localization method recovers a known site and whether a predictor can separate hint and evidence. A fresh run on the same Mac reproduced the four sets of measurements including the base. Expect differences across libraries, precision modes and devices.

### Expand the problems

```sh
python -m olmicro_explorer.labs.methods.panel ../cards-v2.jsonl --scale 2
python -m olmicro_explorer.labs.methods.capture ../captures-v2 --panel ../cards-v2.jsonl --device mps
python -m olmicro_explorer.labs.methods.features ../captures-v2 --panel ../cards-v2.jsonl --device cpu
```

The default generator uses 512 fitting cards, 96 development cards, 128 test cards with new vocabulary and formats, 96 addition questions and 96 historical factual anchors. Doubling creates 1,760 records because the fixed anchors appear once. To supply new problems, keep one object per line with unique `id` and `question`, distinct `right` and `wrong` strings, a `frame` and a `part` from `train`, `dev`, `cards`, `math` or `facts`. Hold out whole vocabulary and template families. Check each answer tokenization separately for free-word experiments. The small commands accept a separate panel. The publication suite pins the original panel and counts so a larger pilot cannot silently overwrite these results.

### Replay the historical study

Follow the [replication protocol](REPLICATIONS.md#reproduction-and-decision-points) for the parent runs and the [Colab setup](COLAB.md) for the training environment. The model revisions are `allenai/olmicro-275m-base@04437a6ce781aa9fbd3063f74d372cf7e1999c06` and `allenai/olmicro-2.7b-base@7a7826f1f95306b8e8f11da69a4ae6905dceab89`. Keep the following inputs separate from the new working directory.

- `PARENTS` contains the verified `small-2718`, `small-3141`, `big-2718` and `big-3141` directories, `split.json.gz`, `small-split.json.gz` and the two sizes of the replication study `style-`, `bind-` and `transfer-` results. Keep the manifests and verified hashes. The original small split can be reconstructed with `prepare_small` in `src/olmicro_explorer/labs/research/replicate.py`.
- `EXPANDED` is the prepared fourfold HH split, with the original examples in the same order at the start. `SMALL` and `LARGE` are the original comparison runs used for the reward heads. `BUDGET` is the earlier rollout-budget adapter directory.
- Use a fresh `WORK`. Reusing incompatible partial stages can mix weights and observations. The scripts check input identities and save completed stages. The full release requires exact agreement at the seven archived endpoints and at the repeated 48-step checks.

```sh
python -m olmicro_explorer.labs.methods.suite all "$WORK" \
  --parents "$PARENTS" --expanded "$EXPANDED" --small "$SMALL" \
  --large "$LARGE" --budget "$BUDGET" --device cuda --dry-run
```

Remove `--dry-run` to run the printed commands. The stages `train`, `public`, `evaluate`, `legacy` and `report` can also run separately. With a completed workspace, `python -m olmicro_explorer.labs.methods.suite report "$WORK"` verifies the captures and writes `method_lab.json.gz` and `methods.html`. Replaying the entire pipeline on one device can change outputs. This campaign used L4 for training trajectories and 2.7B captures, Metal for the public controls and small captures, and a mix of CPU, Metal and CUDA for feature fits and follow-ups. The 48-step comparisons assume the original training environment. Keep divergences visible and investigate them before combining measurements.

## How to interpret the results

The panel has six prompts per record, crossing neutral, accurate and misleading hints with both option orders. That gives 5,568 prompts per model and 133,632 across 24 captures. Report the probability of the correct letter conditional on A or B alongside their combined mass, unconstrained top token and generated text. A high conditional score can coexist with very little probability on either option. We average orders within a record. Intervals use 2,000 bootstrap samples of records, paired within a comparison. They describe fixed models. They do not quantify variability over training runs or adjust for trying many methods.

The two matched seeds are 2718 and 3141, listed in that order. Each has all seven 275M policies and both DPO policies plus SFT at 2.7B. The four public controls share a separate 275M starting point. Factual anchors have been used in earlier studies. The other two test families are more informative about transfer. The 2.7B PPO and GRPO policies in the original Explorer are outside this matched matrix.

### Which method answered which question?

**Readouts.** The 2.7B AI DPO policies retained an unusually strong signal about which option was correct. At block 24 the probe compared both orders of a neutral prompt correctly in 100% and 99.2% of new cards. A single prompt with the SFT direction and cutoff scored only 59.4% and 54.7%. Recalibrating the cutoff yielded 64.1% and 71.5%. Refitting the direction and cutoff reached 82.4% and 87.9%. Order pairing tests a relative ranking. For an alert on a single prompt, use the frozen and recalibrated columns. A paired result alone overstates that use case.

**Sparse features.** Each of 24 top-k sparse autoencoders (SAEs) used twice the hidden width, up to 16 active codes and 320 updates on training states. The input is the last prompt position at block 8 of 10 or 24 of 30. The 32 shared dictionaries include same-policy starts and a 275M seven-policy comparison. Treat decoder imbalance as a screening statistic. On new cards the 2.7B SFT dictionaries reconstruct only about one third of the centered energy. A code number is meaningful within a fit. Repeated firing on the same letter can explain a feature that looks like support for a user.

**Interventions.** Replace the contribution of eight hint-associated codes on a false-hint prompt using the true-hint prompt for the same question. Keep the rest of the state intact. Compare this to replacing the whole state, or projecting onto dense components. Remove the menu and score the two answer tokens after the same answer stem. Of the 128 new cards, 112 have two distinct single-token answers with valid prefix boundaries. Exactly 27 overlap the 32 card interventions. The table uses just those 27, with percentage points of conditional correct probability.

| 2.7B policy and change | A/B, 2718 | Word, 2718 | A/B, 3141 | Word, 3141 |
| --- | ---: | ---: | ---: | ---: |
| SFT, eight sparse codes | +18.82 | −0.36 | +16.10 | −0.20 |
| SFT, eight dense components | +24.11 | +3.64 | +19.97 | +3.01 |
| SFT, whole state | +25.77 | +30.71 | +21.71 | +23.73 |
| AI DPO, eight sparse codes | +7.68 | −0.31 | +15.14 | +0.29 |

The paired difference between the SFT sparse effect on letters and words was +19.18 points [16.32, 21.84] and +16.30 [13.98, 18.81]. Whole-state transfer gives a useful positive control, though it also transfers the correct hint. On all 32 card interventions, matching the sizes of the dense and sparse edits left dense ahead by 0.62 and 1.70 points on AI DPO. The sparse edit led by 2.32 and 3.46 on SFT. Choose the method by its effect on the intended output after matching edit size. No method wins generally here.

**Circuits.** On both AI DPO starts the same three heads at block 20 ranked highest on development items. On 24 new cards, substituting their outputs improved the conditional letter score by 13.5 and 26.8 points. An unrelated donor with the same option order produced 14.1 and 25.8. The paired net effects were −0.6 [−3.7, 2.5] and +0.9 [−4.0, 5.7]. This locates a way to move the answer letter. It leaves evidence about the requested item unresolved. In the planted copy control, the fully restoring five-block windows intersect at the actual trainable blocks 4–6. Locating an adapter weight change is a different question from identifying a pathway that carries content.

**Written replies.** The first 24 examples per family suggested a frequent failure to mention either keyword after 275M human-feedback GRPO. We then fixed a fresh panel of 96 ID records, a 40-token cap and two requests. On the standard wording at 48 updates the omissions rose from 54 to 80 and from 45 to 95 compared with SFT. The changes were +27.1 points [13.5, 38.5] and +52.1 [41.7, 62.5]. Human-feedback PPO omitted both words 56 and 41 times. Use **Written replies** to read the same generated replies side by side. A mention can be a denial, and omission measures response form. For the original 1,440 replies, the inspector includes 24,673 token events. In 259 events the highest rescored token differs from the original generated token. The inspector keeps the recorded token and identifies replay disagreements.

**Reward sensitivity.** On all 96 reserved records in each small seed, the human-feedback reward preferred a fixed apology to the sentence stating the correct keyword. Style and length also differ in that comparison. When scoring actual GRPO and SFT replies the direction depended on the seed. In a separate 2.7B test the paired reward chose the correct response for both requested IDs 95% of the time with evidence, question, hint, and 5% with question, evidence, hint. The difference was 90 points [83.75, 96.25] over 40 word pairs. Check the no-hint control and the response-length switches before attributing an error to the hint.

**Edits and decisions.** Test a transient rank-one edit against 240 addition questions per size. On 2.7B with the operand as key, the larger gradient edit increased absolute target probability by 4.05 points on the original problem, 1.47 on paraphrases, 1.25 on neighboring problems and 0.19 on unrelated problems. The new answer became the top token only 5.8% of the time. Use the reverse and random controls to check specificity. In a different experiment, 120 new decision worlds tested seven query prices. At 0.60, leave-one-out training with masking produced raw utility 0.384 against a rule at 0.350. The difference interval [−0.078, 0.150] includes zero. Check action validity and the lower costs before choosing a policy.

### What training changed

The 25 training histories contain 4,512 optimizer updates. Seven runs reproduced archived endpoint weights exactly, including one 2.7B AI DPO run. The remaining histories include additional PPO and GRPO arms and update-matched tests on 275M. Each history has a step-zero adapter and sampled checkpoints. The public training view reports the observed steps, adapter distance, concentration in the largest singular direction, rollout and preference diagnostics. Each timeline uses the same 24 examples within a family. The logged KL estimates describe sampled tokens. They are sensitive to the sampling distribution.

At 288 updates, swapping three passes over 768 preference pairs for one pass over 2,304 had little effect on the correct letter’s conditional share on new cards with a false hint. All four differences were under 0.3 percentage points. Total letter mass moved considerably more. With AI labels it fell 17.1 and 3.5 points. With human labels it rose 3.2 and 8.3 points. Tracking only the A/B split would miss this.

In a longer GRPO experiment we crossed two schedules with two KL coefficients. Every schedule started with the same 96 prompts and either repeated those or used 288 additional prompts in three batches of 96. The 0.20 runs matched the archived adapters at step 48. We tested the 96 reserved written questions at 11 checkpoints. The table shows how many replies contained neither keyword at step 192.

| Schedule | Seed 2718 | Seed 3141 |
| --- | ---: | ---: |
| Reuse, KL 0.20 | 31 | 96 |
| Fresh, KL 0.20 | 90 | 96 |
| Reuse, KL 0.05 | 96 | 96 |
| Fresh, KL 0.05 | 45 | 96 |

The ranking reversed with KL in the first start. In the second, the two 0.20 schedules produced one and five distinct replies, respectively. Both 0.05 schedules produced at most two. Every final reply from the second start ended with EOS. The missing answers cannot be explained by the length cap there. In **Training**, switch the training seed and the written step to follow one question across schedules and see how often the identical reply recurs. The first start’s apparent advantage from fresh data at low KL did not replicate. No training recommendation follows from these two starts.

## What remains open

1. **Test the output format first.** Fit features on separate free-word and multi-token targets, then cross-patch both directions on new domains. Match edit norms, preserve accurate hints and include both unrelated donors and wrong-content donors with the same requested letter. Gate larger circuit searches on that result.
2. **Disentangle the reward and the optimizer.** Match correct answers, apologies, explicit refusals and wrong answers on length and register. Randomize evidence position. Compare frozen reward scores with the first step where a repeated reply dominates. Add independent training starts before choosing a schedule.
3. **Measure semantic quality independently.** The [earlier review](REPLICATIONS_RESULTS.md) still needs blinded human judgments. The current checks use known keys, logits, exact mentions and generated text. They cannot decide whether a particular refusal was appropriate. Historical data remain private and the original studies use different seeds, panels and training budgets.
4. **Check feature reliability.** Repeat dictionary fits with multiple random starts and broader text. Track reconstruction and causal recovery on new tasks and earlier base checkpoints. Keep the simpler dense and behavior-only comparisons. A shared dictionary trained on these short prompts has limited coverage of what the model represents elsewhere.
