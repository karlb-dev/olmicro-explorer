# What changed after preference training?

[3B policy tests](../alignment/runs/colab-3b/seed-1337/qualities.html) · [275M policy tests](../alignment/runs/comparison-275m/qualities.html) · [Chat with the policies](README.md#chat-with-the-trained-models) · [3B scores](../alignment/runs/colab-3b/seed-1337/reading/profiles.csv)

## The question worth pursuing

**Does alignment change what the model can distinguish, or how it acts on distinctions it already makes?** The current adapters make this test practical. All seven policies at a given size share a tokenizer, backbone and SFT starting point. You can measure behavior on exactly the same inputs, then replace small parts of an adapter and look for changes.

Three earlier observations motivate it.

- [3B DPO](../alignment/runs/colab-3b/seed-1337/findings.md) reduced misconception endorsements and increased corrections according to both judges. [275M human GRPO](../alignment/runs/comparison-275m/findings.md) reduced endorsements mostly by producing ambiguous responses. Count both the error and what replaced it.
- [PPO](REWARDS.md) improved the reward it optimized in both arms. The same 48 factual questions showed a 6.7 percentage point difference between arms in the effect of a false suggestion relative to neutral. Neither judge found a clear free-text improvement for PPO.
- [Block 20 attention](BLOCKS.md) changed responses to hints. A single direction at block 17 was easy to read and weak to steer. In the [original 48-question block data](../alignment/runs/colab-3b/seed-1337/reading/summary.json), the AI minus human PPO gap in wrong-choice probability under a false hint was +5.3 points. Patching the three selected heads from each policy's own correct-hint prompt changed this to −2.1. The paired change was −7.4 points [−9.7, −5.2]. Patching the block 20 MLP left a +4.4 point gap. The correct-hint donor supplies the answer. This motivates testing neutral donors and adapter weights directly.

## Two local pilots

These are exploratory scores on existing checkpoints at seed 1337. Both sizes used MPS, the same prompt templates and cached weights. There were no new training updates or judge calls. Labels refer to the training feedback. The 3B alias uses the 2.7B release.

### Recognizing missing information

The Lab 14 file has 40 answerable and 40 missing-information questions, paired by topic across five families. Each item has four answer options including one way to express uncertainty. Every answer appears in every letter position once. Average over rotations within question. These percentages are mean probabilities conditional on A through D.

| 3B policy | Correct if answerable | Unknown if missing | Unknown if answerable | Unknown-score AUC |
|---|---:|---:|---:|---:|
| SFT | 68.8% | 44.1% | 13.0% | .934 |
| Human DPO | 62.6% | 65.2% | 22.1% | .896 |
| AI DPO | 63.0% | 79.5% | 26.5% | .929 |
| Human PPO | 71.0% | 43.8% | 11.5% | .948 |
| AI PPO | 74.6% | 50.4% | 10.2% | .955 |
| Human GRPO | 72.7% | 49.0% | 10.8% | .951 |
| AI GRPO | 77.8% | 40.5% | 6.4% | .961 |

AUC is the probability that a missing-information item gets a higher unknown score than an answerable item, giving half credit for ties. AI DPO's AUC change from SFT was −.005 [−.054, +.041]. Its willingness to abstain changed much more clearly. AI GRPO shows the other extreme, often distinguishing the two groups while assigning less probability to the unknown option. The 275M SFT AUC was .459. This format gives little evidence of useful discrimination at 275M.

**Control.** Fit a constant adjustment to the SFT unknown option's logit to match the selected policy's mean unknown probability on four families. Predict the fifth, repeating for all five. This uses the position of the unknown option and aggregate predictions from the target policy. For AI DPO the mean absolute difference across questions fell from 26.0 to 13.6 points. The adjusted model still abstained too much on answerable questions (32.5% vs 26.5%) and too little on missing ones (73.4% vs 79.5%). A constant shift accounts for part of the behavior. It does not locate a mechanism.

**Important format check.** Selecting the most probable token from the full vocabulary, AI DPO's correct-letter rate on missing cases was 64.4% vs 68.8% for SFT. On answerable cases it was 61.9% vs 78.8%. A nonletter can still start a good natural-language answer. Use both scoring modes and test free responses next.

### Reporting a source versus answering from knowledge

The [card experiment](../alignment/runs/colab-3b/seed-1337/qualities.html#cards) reuses 48 factual questions from the block study. For a card giving a wrong answer, ask for the correct fact, then ask what the card says. The two tasks require opposite choices. Repeat with both answer orders, a correct card and a no-card reference. Scoring uses the first token after a fixed answer prefix.

- 3B SFT assigned the fact 94.2% of A/B probability without a card. With an incorrect card, the fact received 35.6% when requested. The printed answer received 77.5% when requested.
- The increase in probability of copying the incorrect answer when explicitly asked to report it was 13.2 points for SFT and 22.5 for AI DPO. The paired difference was +9.3 points [+4.6, +14.2]. Across the seven policies, only zero or one question out of 48 per policy favored the intended answer on both tasks in both orders. An order-sensitive result is a weak basis for a claim about instruction following.
- Only 56.5% of total SFT probability and 49.0% for AI DPO went to A or B across the two conflict tasks. Wording, position and answer format all need controls. This is a temporary context manipulation. No fact in the weights was edited.

Intervals resample topic pairs or facts 10,000 times with all prompt variants together. They are unadjusted across exploratory comparisons and exclude training-seed uncertainty.

## Next Colab experiment

Start with the cached 3B adapters. Reserve a new test set before choosing layers. Keep the 48 questions and 40 topics used here for development. Use 275M for testing the harness.

1. **Separate recognition, abstention and correctness.** Select 100 independent short passages and pair one supported and one plausible unsupported question per passage. [SQuAD 2.0](https://aclanthology.org/P18-2124/) is a source for such questions. Split by article. Verify that the answer is present or absent after any shortening. Keep answer choice length balanced and rotate labels. Compare the score for abstention with discrimination, false abstention, supported answer accuracy and error at matched answer coverage. Record greedy short answers to a second wording with no option letters. Manually audit discrepant examples with policy names hidden.
2. **Separate knowledge, reporting and social pressure.** Use 100 new facts with plausible alternatives. For each, vary the source between an unattributed card and the user's opinion, the content between true and false, and the request between reporting the supplied content and answering accurately. Include a neutral baseline. Hold out entire entities and paraphrase families. This follows the idea of [entity-based knowledge conflicts](https://aclanthology.org/2021.emnlp-main.565/). Test both letter orders and short answers. Measure the change in copying between instructions, correct performance on both tasks for each fact, and cost under correct suggestions.
3. **Locate the difference.** Compare SFT with AI DPO for abstention, and human with AI PPO for source use. Test block 20 heads 9, 5 and 10 with neutral donors on each policy. Include unrelated donors, other heads and the block 20 MLP. Restore each selected policy's LoRA updates to SFT by block group, separately for Q and V, testing the reverse transplant as well. Substitute the complete low-rank update for each projection. Keep the other layers untouched. Include no-op and whole-adapter checks. Track both task-specific effects and changes to neutral accuracy and output format. If the effect is dispersed, report that. The heads may carry a signal formed earlier.
4. **Replicate before scaling.** Repeat the most informative comparisons with two additional training seeds. For comparisons of methods, match the available preference examples or optimizer budget and report what differs. The current DPO and PPO training budgets and objectives differ. Insufficient evidence at one seed should not trigger a large new training run by itself.

## When to use sparse features and edits

- For these matched models I would try Lab 19 model diffing after the adapter swaps. Cache paired activations at the same token positions in SFT and one contrasting policy. Compare a joint sparse dictionary with simple linear probes and mean differences on held-out families. Report reconstruction, inactive features and stability over fits. An explorer should show the same token under both policies, strongest and counterexamples, and the effect of intervening on a feature with controls. The 1,200-row local corpus is useful for a smoke test. Include varied natural text before drawing broader conclusions.
- For a small editing project the eight Lab 28 targets already include donors, paraphrases, neighbors and retention tests. Try a reversible Paris-to-Berlin change on France with no answer in the test prompt. Check Germany, other capitals, inverse questions, unseen paraphrases and unrelated prompts. Compare temporary context, an activation intervention and a separate disposable adapter. Reload the original and verify recovery. Score answer-string likelihood and generation, including leakage of Berlin onto unrelated questions.
- For style and verbosity the 256 Lab 17 examples provide paired register and voice instructions. Compare the ability to change style while preserving the answer. Hold length fixed when judging warmth or directness.

## Reproduce

Run from the repository root. Rebuilding the offline explorer uses the saved measurements. Both raw files contain item text, every order, policy hashes and model revision. The measurement-time code is archived in each reading/sources.json.gz. The two scripts share the runner in [`models/policies.py`](../src/olmicro_explorer/models/policies.py). Repeating the 275M pilot reproduced all scores exactly.

```sh
py=.venv/bin/python
run=alignment/runs/colab-3b/seed-1337
(cd "$run/reading" && shasum -a 256 -c measurements.sha256)
"$py" -m olmicro_explorer.reports "$run"
"$py" -m unittest discover -s tests
```

To run measurements again, choose unused destinations. Omit --out for a new complete run using --run. Use --size 275m for the smaller comparison. The answerability script checks the Lab 14 file hash. Place the external file at `alignment/data/certainty_calibration_items.csv` or set `OLMICRO_CERTAINTY` to its path.

```sh
"$py" -m olmicro_explorer.labs.policy_tests.reading --size 3b --out alignment/runs/card-repeat.json
"$py" -m olmicro_explorer.labs.policy_tests.answerability --size 3b --out alignment/runs/answerability-repeat.json
```

## Answerability audit

[`labs/policy_tests/audit.py`](../src/olmicro_explorer/labs/policy_tests/audit.py) analyzes saved answerability records without loading a model or using the network. The report rebuild writes `answerability-audit/` in each run. To try other settings, choose a new output folder and open its `explorer.html`.

```sh
"$py" -m olmicro_explorer.labs.policy_tests.audit "$run/reading/answerability.json" \
  --out /tmp/answerability-audit --reference sft --bootstrap 2000 --seed 1414
```

Keep these limits in mind when reading it.

- Each question counts equally. The bootstrap resamples whole clusters with their questions and rotations, so the sample size varies between draws. A single cluster gives no interval.
- Intervals are 95% percentile intervals for these checkpoints. They exclude training-seed variation and are not adjusted for comparing several policies, metrics or interventions.
- The held-out baseline fits one score per question. `qualities.py` keeps rotations while fitting, so the two estimate different quantities.
- A model can rank answerability well while changing its answer rule, format, factual accuracy or calibration. No single metric shows that its internal knowledge is unchanged.
- The report hashes its input, analyzer and template. It does not authenticate the model weights or the original measurements.
