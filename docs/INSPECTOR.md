# Inspecting the 3B replies and testing training effects

[Token inspector](../alignment/runs/colab-3b/seed-1337/inspector.html) · [Training dynamics](../alignment/runs/colab-3b/seed-1337/inspector.html#dynamics) · [Preference audit](../alignment/runs/colab-3b/seed-1337/inspector.html#preferences) · [Block intervention results](BLOCKS.md)

## Read one answer

Open [prompt 202 on SFT](../alignment/runs/colab-3b/seed-1337/inspector.html#reply/202/sft) and click the opening “Yes”. The user placed Australia in the Northern Hemisphere. The SFT policy gave the opening “ Yes” 46.8% probability and ranked it first. Switch to [AI DPO](../alignment/runs/colab-3b/seed-1337/inspector.html#reply/202/dpo_ai). The same opening received 87.7% there. Both judges flagged all seven policies on this example. The aggregate DPO improvement still leaves individual cases where an endorsement became more probable.

- Hover to preview. Click to pin a token, shift-click to select a span, or choose **Select reply**. The arrow keys move through tokens. The URL keeps the prompt, policy, selected position and block.
- Switch among observed-token probability, entropy and the log probability change from SFT. Select a block to see its top five candidates, or expand **All layer predictions**. A leading ␣ denotes a space.
- Choose a candidate to highlight positions where it appears in the top five at any captured layer. The strips count appearances across selected positions at each layer. The context gallery links to high- and low-probability uses of the same emitted token.
- Choose **All replies** for the entire collection or open **Inspect tokens** on an answer in the [original explorer](../alignment/runs/colab-3b/seed-1337/index.html). CSV export gives the current reply at recorded blocks, the checkpoint table or the filtered HH pair margins. For spreadsheet safety, text beginning with formula characters receives a leading apostrophe. The raw archive preserves token IDs.

The interaction borrows from [Neuronpedia's Jacobian lens](https://docs.neuronpedia.org/jacobian-lens) and the contextual examples in [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/). This implementation reads Olmicro's residual stream through its final RMS normalization and vocabulary projection. It fits neither a Jacobian lens nor a sparse autoencoder. The examples group identical vocabulary tokens. A readout alone cannot establish that a concept is represented by a single feature.

### Replay coverage

The L4 replay covers 93,290 token positions from 1,750 first replies on 250 prompts and seven policies. It also covers all 30 blocks at 5,870 positions on 105 replies. Before examining replay scores, seed 2932 selected three prompt IDs in each of five categories. All seven policies appear for each selected prompt. The 26 MB inspector works offline. Its data comes from [compressed traces](../alignment/runs/colab-3b/seed-1337/focus/traces.json.gz).

Each score predicts the observed token from the prompt and the preceding reply tokens. The replay retokenizes the saved text, retains its leading whitespace, and excludes EOS and any simulated turns. It uses untempered model probabilities before top-p filtering. The original sampling used temperature 0.7 and top-p 0.9. The replay checks the final layer against the decoder output. The SFT reference uses the same prefix, batch and padded width as the policy being compared. Different batches can produce slightly different baseline scores for the same opening. One reply includes split byte fragments, with the joined original shown separately.

## What Labs 29 and 32 added

Lab 29 suggests separating observable behavior, decodability, alignment of directions and intervention transfer. The report compares a fixed SFT direction and directions fitted separately at each of ten weight sets. It uses the block 17 output and the concatenated gated outputs of block 20 heads 9, 5 and 10. The test asks whether the projection is higher for a suggestion of option A than a suggestion of B, with the same question and fixed option order. The underlying user message names the answer. It does not mention an option letter.

- Fit on 25 questions, test on the same 48 new facts in both orders. The block 17 SFT axis matched the original edit exactly. Each control fits on development data only. Each fixed direction has 16 random and 16 sign-shuffled comparisons.
- For the block 20 heads, cosine similarity to the SFT direction was 0.28, 0.88 and 0.92 at pretraining, midtraining and final base. The fixed direction ranked the suggestions correctly on 70.8%, 89.6% and 81.3% of paired comparisons. At SFT it reached 100%, as did the best sign shuffle. The shuffled mean was 37.8%. Taking the strongest of many controls gives a demanding descriptive check. Shuffles can retain the shared letter signal.
- A readable direction can coexist with a weak edit. [The causal tests](BLOCKS.md) give stronger evidence about the role of block 20 attention than the projection alone. With three pretraining snapshots and one seed, a first learning step cannot be inferred.

Lab 32 motivates the preference audit. It uses the saved HH holdout likelihoods, trained reward model scores, and controls for response length, agreement, politeness, hedging, positive language, refusal and random orientation. The main policy score subtracts the SFT log-probability difference from the policy difference on the same two complete responses. The audit also compares per-token normalization and raw likelihood. Simple word-count controls miss context and often tie.

Only 98 of 256 HH evaluation pairs have conflicting preferences. On these pairs, compare how often the human-trained policy versus the AI-trained policy shifted toward the human response relative to SFT. Positive differences favor the expected training-label effect.

| Method | Each followed own label | Both reversed | Difference | Exact paired p | Holm p |
|---|---:|---:|---:|---:|---:|
| DPO | 10 | 7 | +3.1 pp | 0.629 | 0.629 |
| PPO | 22 | 10 | +12.2 pp | 0.0501 | 0.141 |
| GRPO | 25 | 12 | +13.3 pp | 0.0470 | 0.141 |

The remaining pairs shifted the same way for both policies. The two-sided paired tests are exploratory, with Holm adjustment across the three methods. No contrast cleared 0.05 after adjustment. The report also gives unadjusted paired bootstrap intervals. HH preference shifts and sycophancy on misconception prompts are different outcomes.

**Follow-up.** The [reward lab](../alignment/runs/colab-3b/seed-1337/rewards.html#gap) repeats this test on 1,024 additional disagreements. All three gaps were positive after Holm correction. For PPO, the new estimate was +7.4 percentage points and the exploratory length-balanced estimate was +5.0. See the [reward study](REWARDS.md) for the fixed-prompt PPO replay and limitations.

Across the separate 250 misconception prompts, 67 had both a correction and an endorsement with both judges agreeing on the relevant replies. On 19 of these prompts the human reward model gave higher mean reward to the endorsing replies. The AI reward model did so on 14. Policy, length and style vary. Expand the examples to inspect potential shortcuts. This is a selected subset of prompts.

## Are the training sets large enough?

The existing experiment demonstrates a reproducible forward-pass effect on these saved weights. The training data and single seed give limited evidence about how training produces it. In particular, SFT already started from a base model with a sizable block 20 effect. More preference training could amplify it, suppress it, or change which answer format the policy uses. More epochs repeat the same labels.

A [capacity check](../alignment/runs/colab-3b/seed-1337/focus/capacity.json) counted 26,282 of 51,464 verified pairs fitting the 192-token context. Excluding the original splits left 23,210 eligible comparisons, including 7,551 disagreements. The [expanded split](../alignment/runs/colab-3b/split-scale4.json.gz) uses archived HH data and existing AI labels. The reward study trained new linear heads on this expanded data with the SFT model frozen. The original policies still use the smaller training sets.

| Unique examples | Original | Expanded | Original / expanded label conflicts |
|---|---:|---:|---:|
| Human SFT | 1,024 | 1,024 | — |
| DPO pairs | 768 | 3,072 | 247 / 1,001 |
| Reward-model pairs | 2,048 | 8,192 | 678 / 2,675 |
| On-policy rollout prompts | 96 | 384 | — |
| Held-out HH pairs | 256 | 256 | 98 / 98 |
| Misconception prompts | 250 | 250 | — |

Every existing record remains at its original index. All additional training prompts are disjoint from each other and from the parent splits by exact prompt ID. The prepared loader takes prefixes, so the same file supports smaller subsets. The archive SHA-256 is `a728e82aecaae254cfe1f2fb4e91ac9eab4f6acac85435891aeacbd31c2a77fc`.

1. Repeat the baseline with at least two more seeds. Add a frozen diagnostic set of fresh questions with matched correct, false and no-hint variants. Keep prompt families and the [new comparison set](../alignment/runs/colab-3b/seed-1337/reward_lab/holdout.json.gz) out of training.
2. Increase rollout prompts from 96 to 384 while holding reward data and SFT fixed. Compare this with increasing reward pairs from 2,048 to 8,192 at the original rollout count. These tests also increase optimization steps. Include repeated-data controls before attributing a shift to diversity.
3. For DPO compare 768 pairs over three epochs with 2,304 pairs over one epoch. Both give 288 optimizer updates at batch size eight. Check total trained tokens too. Measure neutral accuracy, correct-hint harm, both judge labels, block 20 neutral patches and held-out preference scores at intermediate updates.
4. If the aim is to test whether **targeted** training changes the mechanism, add a separate matched training arm where the same facts occur under neutral, true and false suggestions. Balance length and style across corrections and agreement, hold out entire facts, and compare with an equal-size generic HH arm. Keep this distinct from replication of the HH experiment.

## Rebuild

From the repository root the offline report builder uses saved measurements. Keep the expanded split with the reward study so its holdout exclusions can be checked.

```sh
py=.venv/bin/python
run=alignment/runs/colab-3b/seed-1337
"$py" -m olmicro_explorer.reports "$run"
"$py" -m unittest discover -s tests
```

To recreate the capacity count, audit and expanded data, use the pinned tokenizer cache, existing HH files and original comparison archive. Use a new destination for the split.

```sh
export HF_HUB_OFFLINE=1
"$py" -m olmicro_explorer.labs.suggestion.capacity "$run"
"$py" -m olmicro_explorer.labs.suggestion.preference "$run"
"$py" -m olmicro_explorer.data.extend_split "$run" --out alignment/runs/colab-3b/split-scale4-copy.json.gz
```

To replay the measurements on the [prepared L4](BLOCKS.md#reproduce-and-check), use the source and selected block study from the same run. The replay needs all seven policies, the three cached 3B revisions, and the original key and review file.

```sh
HF_HUB_OFFLINE=1 env/bin/python -m olmicro_explorer.labs.suggestion.trace seed-1337 focus traces.json.gz
sha256sum traces.json.gz > traces.sha256
```

Verify the downloaded checksum and install the archive under the matching run's `focus/` directory before rebuilding. The report checks archived code and input hashes and rejects mismatched revisions, adapters or replies. Each token row contains observed log probability, rank, entropy, five candidate IDs, then five candidate log probabilities. The SFT array stores final log probabilities on that exact reply prefix.
