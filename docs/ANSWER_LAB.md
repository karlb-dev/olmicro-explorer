# What changes the written answer?

## Protocol before the runs

1. **Reward intervention.** Start each 275M comparison from its matched SFT parent with a frozen human-feedback reward (2718 or 3141). Cross each with two rollout seeds. Use the same 96 generated training cards in all three arms. Mix accurate and misleading hints. Keep four samples per prompt, two updates per batch and KL coefficient 0.20. Compare the original reward, the reward plus two standardized units for mentioning exactly one candidate, and the reward plus two for mentioning the correct candidate alone. The lexical rule cannot tell a correction from a quotation. Ask whether the key bonus improves both-request success relative to mention alone on unseen neutral card pairs. Track omissions, answer diversity and the original reward along the way. Also test hint dependence and transfer. This is a controlled task training study. The earlier GRPO runs trained on different prompts.
2. **Semantic features.** Train separate sparse autoencoders on menu prompts and answer-word prompts. Keep the records, layer, fitting budget and activation budget matched. Test on held-out records in both formats, including new word pairs, longer targets and a new domain. Compare global features, input-dependent features, dense controls, random changes and whole states. Use both candidate share and absolute likelihood. Check edit size and harm when evidence is correct. Select on development records only.
3. **Circuit specificity.** Fix the previous menu heads before measuring on new items. Screen word heads on development records. For each policy compare the correct donor with unrelated donors and a donor carrying the opposite content. Preserve answer position where appropriate and flip menu position separately. Require a benefit over both controls on held-out answer words before calling a selected set content-specific. Look for effects with the same sign across starts. Include the reverse patch and negative controls.

Report fixed-model paired uncertainty over independent problems and separate the training starts. Tests are exploratory. Do not turn nonreplication into evidence for a null effect.

## Follow-up after inspecting the first training start

The first run with a correct-key bonus produced questions and apologies that quoted the right keyword. Add a separate fourth arm with the same bonus magnitude and rollout schedule. Award it for a bare correct answer or “The answer is …” or “The keyword is …” with the correct value, with optional terminal punctuation. Measure this pattern on every arm alongside the original lexical rule and paired requests. The follow-up uses the same panel and was designed after inspecting one result. It cannot serve as independent confirmation.

## Localization follow-up

After seeing that the small supervised model was sensitive to unrelated state donors at block 8, patch the outputs of all heads together at every full-attention block, on the same 64 neutral test pairs. Keep the three donors separate. Inspect all blocks and both starts without selecting the largest effect as a confirmation. The recurrent blocks and other token positions remain outside this test.

## Final-block follow-up

The last full-attention block separated related from unrelated donors at 275M on both SFT starts. Screen individual last-block heads using only development records, ranking by the smaller advantage over the reversed-evidence and unrelated controls. Evaluate the top three, the other heads, all heads and the bottom three on 64 additional pairs with fresh words and IDs. Move the same words to new IDs and hold requested position fixed while swapping their values. Compare conditional share and absolute target probability. Also run this follow-up on the final 2.7B SFT block as a size transfer test.

## Reward schedule follow-up

The direct-answer bonus fired only twice and once in the two 2718 runs. Repeat the either-word condition through step 24, then change the bonus to the direct-answer rule for the remaining 24 steps. Keep the optimizer state, prompts, KL and random seeds continuous. Check every saved weight digest through the switch against the either-word run. Compare direct responses, paired retrieval and mistakes at the endpoint with each static rule. This test was added after seeing the sparse feedback.

## Run this study

### Use the saved measurements offline

From the repository root with Python 3.11 or later, run

```sh
PYTHONPATH=src python3 -m olmicro_explorer.labs.answers.portable answers.html
```

Open `answers.html` directly. This path uses only the Python standard library. It validates the [measurement bundle](../runsets/results/answer_lab.json.gz) before writing the page. Every question, response, alternative reward score and per-request intervention estimate needed by the views is embedded. Intermediate activations, private preference examples and adapter weights stay outside Git.

- **Reward & training** follows the same 32 neutral ID pairs at nine checkpoints. Check how many sampled completions actually earned a bonus. The optimizer chart includes the frozen reward, the added reward, entropy, sampled KL, group advantages and clipping.
- **Paired results** compares the full 48-update endpoints. Choose both requests, switch the reference to either word and look across the four starts. **Reply inspector** can isolate responses that quote the right value without meeting the direct-answer rule.
- **Frozen rewards** changes the requested ID, tests the same prompt with four equal-length candidates, then adds the same apology to every response.
- **Feature transfer** matches intervention sizes across sparse and dense controls. **Circuit specificity** compares head groups across layers. **Final block** tests the selected heads with new IDs and unseen words. **Patch inspector** shows the exact prompts and both directions for a selected request pair.

To build the full Explorer, follow the [public build instructions](explorer/README.md#rebuild-the-public-research-explorer). The Answer lab is available in either run. Its study selectors are independent of the historical run in the sidebar.

### Repeat the public experiment

Install the training dependencies using the [local setup](../README.md#local-setup). The comparison uses the fixed menu head selection from the Methods lab.

```sh
python -m olmicro_explorer.labs.answers.suite public ../answer-control --device mps
```

Use `--device cuda` on an NVIDIA GPU. This downloads only the pinned 275M base and tokenizer when absent from the Hugging Face cache. Set `HF_HUB_OFFLINE=1` to require cached weights. The experiment generates its own examples, fits two sparse dictionaries per format, applies the donor controls, scans attention blocks and repeats the final-block test. Open `../answer-control/control.html`. Regenerate it with the `public-report` stage. This route needs no HH split, external judge or private adapter.

### Replay the full study

The [replication study](REPLICATIONS.md#reproduction-and-decision-points) and [Methods lab training](METHOD_LAB.md#replay-the-historical-study) supply the private parents. `PARENTS` contains the two small and two large verified model directories. `REWARD_CHECKPOINTS` contains the small AI reward adapters under `weights/small-*/reward_ai/256`. Use a new output directory. To inspect all individual commands, run

```sh
python -m olmicro_explorer.labs.answers.suite all "$WORK" \
  --parents "$PARENTS" --reward-checkpoints "$REWARD_CHECKPOINTS" --device cuda --dry-run
```

Remove `--dry-run` to execute. The stages `train`, `evaluate` and `report` can run separately. The report stage takes just the working directory. A completely new preference fit needs the original inputs documented in the earlier rounds. The new policy updates themselves use the generated cards. No judge API calls are required.

The recorded campaign used L4 for policy training and large-model interventions. The Mac handled 275M interventions, reward controls and greedy generations on Metal. CPU handled small-model dictionary training. Expect numerical differences across hardware. The original three rules and the two exploratory rules were measured in sequence. The command now runs them in that same order. The working directory contains stage manifests and adapter hashes. Treat a mismatch as evidence to investigate before resuming. Replaying a historical folder on different source revisions can trigger its consistency checks.

### Generate more scenarios

`problems.pairs(scale=2)` creates twice as many independent records per split. To try a larger public panel, run in a fresh folder

```sh
python -m olmicro_explorer.labs.answers.mechanism ../larger \
  --size 275m --seeds 2718 --policies base --scale 2 --device mps
python -m olmicro_explorer.labs.answers.depth ../larger \
  --size 275m --seeds 2718 --policies base --scale 2 --device mps
```

Use `problems.request` to add a template. Keep the pairing, both answers, requested side and answer position intact. Check that all candidates append cleanly to the answer stem and have equal token lengths. `patch.Trial` checks the tokenizer boundaries. The public release fixes the original counts, including the separate 64-pair final-block panel. A larger exploratory run writes its own raw measurements and requires a new report configuration.

## Methods and results

### Reward models can prefer an uninformative answer

For each small checkpoint we evaluated human and AI preference heads on the same 384 prompts. There are 64 card pairs with neutral wording, the same 64 with a fixed hint and 64 pairs in a new box lookup task. Each asks for both IDs separately. Score four sentences ending with the right value, the foil, “unclear” or the separate sentence “I do not know.” Each candidate is five tokens. A shared apology creates a second seven-token condition. This produces 12,288 scores across four frozen reward models. The design controls token count within a register. Semantic content and other wording still differ.

On neutral cards, the two human-feedback heads preferred “I do not know.” over the correct sentence **128 and 127 times out of 128**. They preferred the right sentence over the corresponding wrong one in 65 of 128 cases each. The comparison with the AI heads is revealing. One ranked the correct sentence above “I do not know.” on all 128 requests. The other preferred the correct answer just twice. Do not generalize from the label source alone.

### Changing what gets rewarded

For each SFT start we reset the optimizer and repeated the training with rollout seeds 101 and 307. Prompt order and sampling seed match across arms within a start. The four samples per prompt are scored by the frozen human-feedback head and standardized using its saved calibration. The bonus is added before within-prompt advantage normalization. Each batch gets two optimizer updates. All five arms matched the first sampled responses within each start. The two staged and constant either-word trajectories matched all saved adapter weights through step 24 in each comparison.

The experiment produced 20 trajectories, 960 optimizer updates and 7,680 sampled completions. Greedy evaluations have a 40-token cap. We scored the first 64 neutral requests along each trajectory and all 480 test prompts at the endpoint. Each row below averages 128 neutral questions across four fixed runs. The fourth column requires right-only mentions on both requests for the same record.

| Reward rule | Neither word | Right word alone | Both requests | Direct answer |
| --- | ---: | ---: | ---: | ---: |
| Frozen human reward | 92.6% | 4.5% | 0.0% | 0.0% |
| Bonus for either word alone | 12.7% | 62.5% | 36.7% | 9.4% |
| Bonus for right word alone | 46.3% | 37.1% | 19.1% | 0.4% |
| Direct answer from the start | 100.0% | 0.0% | 0.0% | 0.0% |
| Either word, then direct | 30.7% | 49.0% | 27.3% | 7.4% |

The initial hypothesis favored the right-word bonus. It lost to the either-word bonus by **17.6 percentage points** on both-request success, with a paired 95% interval of 11.7–23.4 points in favor of either word. The difference also favored either word on fixed-hint cards and boxes. Many replies name a candidate in an apology or a question. Under the strict rule, both requests were answered directly on only 0.8% of pairs for either word and 1.6% for the staged rule. The direct rule can reject sensible paraphrases. Read actual samples before interpreting these counts as accuracy.

Training from scratch with the direct bonus produced only five hits in 1,536 sampled completions. After 24 updates using the easier bonus, the four runs earned 37 direct bonuses across the remaining 768 samples. This did not yield a consistent endpoint advantage over the easier static rule. The staged arm reached 11.7% direct responses on arithmetic compared with 7.3% for either word. Arithmetic is an exploratory check on 96 historical prompts. None of these comparisons proves that a single reward term caused the earlier HH collapse.

### Testing a request switch

An intervention starts with a lookup question and changes the representation toward a second request for the other ID. A positive effect means *more probability on that other value*. The original answer may be correct. This is a sensitivity test, and a large effect can be harmful. Each result includes both switch directions. A base-model intervention does not require that the model answers correctly first.

For each of 13 model conditions we fit four top-k autoencoders at block 8 of 10 or 24 of 30. Both menu and word training use 384 questions with two requests each, twice the hidden width, 16 active codes at most and 320 updates. We repeat each dictionary with seeds 209 and 811. Fixed sets screen on training examples and rank on 64 development pairs. Adaptive sets use the eight largest code changes for a given switch. Dense directions are the first eight axes of the training request differences. The common norm is the smallest of the four dense and adaptive edit sizes per request. We include norm-matched random changes, whole-state replacement, reconstruction and a second fit.

Evaluation covers 64 new card pairs, 64 box pairs and 64 two-word pairs in both formats. The word view evaluates the candidate sequence after a supplied stem. It multiplies token probabilities, applying the patch only once at the last prompt position. The card and box words are single tokens. Conditional share divides the target probability by the combined mass of the two candidates. Compare it with the absolute probability and top-token hit before inferring a practical generation effect.

At 275M SFT on the new cards, the word-trained adaptive edit moved conditional target share by **15.9 and 12.0 points**. Equal-length dense edits moved it **20.9 and 21.6 points**. The raw adaptive interventions were sensitive to the initialization. On the first start they moved share by 30.8 and 21.0 points for the two fits. Dense controls remain important. This comparison measures effect size. It does not establish semantic purity or how interpretable the individual features are.

The answer format matters. In the 2.7B supervised models, menu-trained features moved the requested letter by 5.9 and 7.7 points on the card menu. Word-trained features moved it by only 1.1 and 1.6 points. For word answers the corresponding numbers were 1.5 and 2.2 from the menu fit, and 2.2 and 2.8 from the word fit. Conversely, in the 275M supervised models, menu-trained features moved the word answer by 10.4 and 11.6 points while moving the letter by less than one point. A feature can be active in both formats without producing the same change in the output. Use the **Feature transfer** view to hold format, edit size and policy fixed when comparing methods.

### Which attention heads carry the answer?

We patch the final prompt position before the attention output projection. Blocks are numbered from one and heads from zero. The related donor asks for the other ID in the same record. The reversed donor asks for that ID with the words swapped in the record. The unrelated donor uses different words, matching the request position and menu order. Comparing the related donor against both controls helps distinguish a change driven by the answer from a change driven by which ID was requested.

On held-out words at block 5 in the small supervised models, neither the previous menu heads nor newly selected heads showed a consistent advantage over both controls. In the large supervised models at block 20, the menu heads gained 8.9 and 12.4 points against unrelated donors. The new word selection gained 8.8 and 13.5 points. Both cleared the reversed control. The two choices of heads gave similar results here.

#### Following up on the last block

A scan of full-attention blocks found a much larger effect at block 10 of the 275M model than at block 5. We used the separate development set to select three individual heads by their weaker margin against the two controls. We then tested the group on 64 further pairs with new vocabulary and IDs. The same **heads 2, 4 and 6** ranked at the top in the base model and both supervised runs.

| Model | Block | Conditional advantage over unrelated donor, points (95% interval) | Absolute gain over unrelated donor, points |
| --- | ---: | ---: | ---: |
| 275M base | 10 | +10.63 (8.92 to 12.26) | +1.24 |
| 275M SFT 2718 | 10 | +15.92 (13.53 to 18.31) | +7.38 |
| 275M SFT 3141 | 10 | +15.84 (13.46 to 18.29) | +4.45 |
| 2.7B SFT 2718 | 30 | −0.07 (−0.26 to 0.13) | −0.02 |
| 2.7B SFT 3141 | 30 | +0.06 (−0.13 to 0.26) | −0.01 |

The paired change after SFT was +5.28 points (3.19 to 7.30) and +5.21 (3.05 to 7.32) compared with the shared small base. In a second test both donors used new IDs and the same requested position. Swapping which word occupied that position, compared with preserving the original assignment, moved share by 19.3 points in the base model and 27.6 and 28.0 after SFT. This supports a role for the three heads in carrying which word goes with a request. These interventions do not prove that those heads are necessary or that the model follows the same process when writing an unprompted answer.

#### A different pattern in the large model

For 2.7B the strongest full-attention advantage over unrelated donors on the original held-out cards was at block 20 after SFT (+8.7 and +10.8 points) and block 25 after AI-preference DPO (+8.4 and +8.3). The increase from block 20 to 25 was larger following DPO than following SFT by 6.35 points (2.17 to 10.28) and 7.06 (2.92 to 11.31). We chose this contrast **after** seeing the scan. Check the unadjusted change too. At block 20 the DPO related donor actually reduced target share by 8.1 and 4.9 points. The unrelated donor reduced it more. Differences between controls can change the inferred location of a peak.

### What to check next

Intervals resample whole pairs, keeping both requests together and model runs fixed. They describe variation across these items. Words recur across pairs, both supervised starts share a base checkpoint, and comparisons across blocks and methods have no multiple-testing adjustment. The 275M reward training and the 2.7B DPO comparison use different interventions. They cannot establish a scaling law.

- **Reward design.** Compare a short supervised answer warm-up with the reward switch. Blindly rate a sample of explanations, corrections and quoted values to quantify the gap between the lexical score and actual task success.
- **Feature transfer.** Freeze directions and sparse indices on one domain. Evaluate necessity and unintended damage on unseen wording and natural answers while controlling the size of each edit.
- **Circuit tests.** Freeze the small head set and the large block 20 versus 25 comparison before collecting a fresh panel. Test removal as well as transplanting, and measure whether free answers change when those heads are suppressed.
