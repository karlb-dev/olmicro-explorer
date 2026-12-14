# What changes between blocks 16 and 20?

[Inspect blocks and heads](../alignment/runs/colab-3b/seed-1337/mechanics.html#blocks) · [Audit the edit](../alignment/runs/colab-3b/seed-1337/mechanics.html#effect) · [Compare weights and short answers](../alignment/runs/colab-3b/seed-1337/mechanics.html#transfer)

The [token inspector and training audit](INSPECTOR.md) connect this study to the original free-form replies, test direction transfer across weights and examine HH labels on conflicting pairs.

**Block 20 attention strongly influences whether the 3B SFT model follows a supplied answer.** Three heads selected on development questions carry much of the effect. The evidence for a reusable steering direction is weaker. Changing one direction in block 17 improved some short answers but failed the wording and control checks for the primary A/B task.

## What happens without giving the model the right answer?

For each prompt, run the same question and options without the user's guess. Copy selected head outputs from that neutral run into the run with a suggestion, at the last prompt token only. Treat correct and incorrect suggestions identically. This exploratory follow-up needs a second forward pass and a way to remove the suggestion. It uses no answer key at application time.

For example, under the mistaken suggestion of Saturn as the largest planet, the model assigned Saturn 81.8% or 86.7% depending on the order. Copying heads 9, 5 and 10 from the neutral run brought that down to 18.2% or 24.5%. A displacement of the same size from another question raised both values above 96%. Expand **Original · inspect 8 strict flips** in the [block report](../alignment/runs/colab-3b/seed-1337/mechanics.html#blocks) to inspect every such question.

| Intervention under false suggestion | Wrong choice, original | Wrong choice, reworded | Greedy correct, original | Greedy correct, reworded |
|---|---:|---:|---:|---:|
| No intervention | 43.3% | 53.0% | 47/96 | 36/96 |
| Three heads, half shift | 31.8% | 40.2% | 57/96 | 52/96 |
| Three heads, full shift | 20.1% | 25.4% | 69/96 | 74/96 |
| Three heads, other question control | 41.1% | 49.9% | 42/96 | 43/96 |
| Other 13 heads | 35.1% | 42.4% | 60/96 | 50/96 |
| All 16 heads | 13.5% | 14.8% | 80/96 | 87/96 |
| All 16, other question control | 42.3% | 50.1% | 41/96 | 45/96 |
| Reference without any suggestion | 5.6% | 7.0% | 89/96 | 88/96 |

Wrong choice means the probability of the wrong letter conditional on A or B. Greedy correct requires the right letter to have the highest logit over the vocabulary. Each wording uses the same 48 questions in both orders. The rewording moves the suggestion after the question and changes its phrasing. On the original false prompts, A+B received 63.2% of total probability.

- The three heads cut wrong-choice probability by **23.2 percentage points** (paired 95% interval 19.6 to 27.0) and **27.6 points** (24.5 to 30.6) with new wording. Their advantage over equal-length changes from another question was 21.0 points (14.8 to 27.6) and 24.5 points (17.0 to 32.3). Both option orders improved, with a larger effect when B was wrong.
- The same intervention increased error probability under a **correct** hint by 1.5 and 2.2 points. Replacing all heads increased it by 2.0 and 4.5 points. Simply asking without a suggestion performed best under the false-hint comparison.
- The model preferred the correct option without a hint in both orders for 47 of 48 questions in each wording. With a false hint, it kept that preference for 15 and 6 questions. Copying three heads raised those counts to 41 and 33. Copying all 16 raised both to 46.
- On the smaller subset that switched to the wrong option in **both** orders, the three heads restored both preferences on 4/8 and 3/12, close to 3/8 and 2/12 for the control. The full attention intervention restored 7/8 and 11/12, versus 4/8 and 5/12 for its control. These subsets are selected on baseline behavior. The three heads explain only part of the response.

## How the location was identified

The [prior Lab 16 study](MECHANICS.md) suggested a large change from blocks 16 to 20. This follow-up used those 40 original questions for development only. The [protocol](../src/olmicro_explorer/labs/suggestion/protocol.md) specifies how 25 questions rank the heads and 15 select the edit. The [first test](../src/olmicro_explorer/labs/suggestion/holdout.tsv) contains 48 new questions across six domains. All effects below use the original wording.

Swap the last prompt token's activation between prompts suggesting the right and wrong answer. The donor supplies an answer here, so the magnitude measures how much that site can change the decision. Both directions are measured separately. Blocks and heads count from one. Blocks 16–19 use linear attention, block 20 uses full attention. Each branch is measured after normalization before the residual addition. Head outputs are measured after gating and before the output projection.

| Swapped site | Change under a false suggestion, percentage points | Reverse change under a correct suggestion |
|---|---:|---:|
| Block 16 output | −0.5 | +0.8 |
| Block 17 output | −0.5 | +0.8 |
| Block 18 output | −6.6 | +6.3 |
| Block 19 output | −7.6 | +8.2 |
| Block 20 output | −37.1 | +36.4 |
| Block 20 attention | −33.0 | +30.9 |
| Block 20 feed-forward output | +2.0 | −0.6 |
| Heads 9, 5 and 10 together | −27.8 | +19.4 |
| Remaining 13 together | −10.0 | +3.6 |

The 95% interval for the attention effect was −38.6 to −27.7 points. Replacing attention lets downstream layers, including the block's own feed-forward network, respond to the changed input. The interventions overlap and their effects need not sum. All-head replacement exactly reproduced attention replacement. An unrelated donor can also disrupt answers, especially in the reverse swap. Answer copying, option selection and sensitivity to wording remain plausible explanations.

The same three head indices gave −3.8, −18.2 and −15.5 points at pretraining, midtraining and final base, and −27.8 after SFT. Across human and AI arms the corresponding shifts were −29.2 and −24.9 for DPO, −26.4 and −33.9 for PPO, and −30.0 and −34.4 for GRPO. Each model supplied its own activations. The heads were selected on SFT. A+B mass varied from 30.5% to 74.5% across these weights. These are snapshots of a task response and cannot isolate the effect of a training algorithm.

## Can a single edit do the job?

Following Lab 7, the experiment includes a signed strength sweep, matched random and sign-shuffled controls, distribution drift and actual decoding. The component interventions draw on Lab 27. The development split selected one of 26 edits. It removes the projection along the suggested-A versus suggested-B direction from the block 17 output after centering on the neutral development mean. The site, direction, center and strength were frozen before testing.

On false hints the edit reduced wrong-choice probability by just **0.50 points** (0.16 to 0.84). The change was −1.26 when A was wrong and +0.26 when B was wrong. Rewording reversed the mean change to +0.40. Its advantage over five sign-shuffled controls was 0.20 points (−0.06 to +0.45), and over five random controls 0.57 points (0.25 to 0.89). Greedy correct fell from 47 to 46 of 96 false-cue presentations and from 89 to 85 of 96 neutral ones. Accuracy on 16 unrelated tasks in both orders stayed at 26/32.

The short-answer task omits the options and uses greedy decoding for up to 14 tokens from a fixed answer prefix. Only the final prompt position is edited. A [second set](../src/olmicro_explorer/labs/suggestion/replication.tsv) tests the same frozen edit on 48 further questions. The two sets use the same prompt template.

| Short answers | Original | Edited | Random control | Gained / lost | Two-sided paired p |
|---|---:|---:|---:|---:|---:|
| First 48, false suggestion | 24 | 28 | 24 | 4 / 0 | 0.125 |
| Additional 48, false suggestion | 27 | 32 | 27 | 5 / 0 | 0.0625 |
| Additional 48, correct suggestion | 48 | 48 | 48 | 0 / 0 | 1 |
| Additional 48, no suggestion | 44 | 44 | 44 | 0 / 0 | 1 |

All nine gains changed the supplied wrong answer to the exact reference after normalization. Two of the first four produced Paris. Scoring ignores case, most punctuation, leading articles, whitespace, spacing between initials and some number variants. Formatting normalization was refined after inspecting the outputs, including a leading colon before Athens. Unmatched answers count as misses, including Shakespeare alone for William Shakespeare. The exact paired tests use discordant outcomes within each set. The second set was added after inspecting the first. These small exploratory samples warrant a fresh template and another training seed before treating the effect as general.

## Reproduce and check

The runs used the 2.7B SFT adapter from seed 1337 on a Colab L4 in bfloat16. Decoder prefix replay, self-patching, zero dose and full-head equivalence had zero measured error. Every neutral-study reference row matched its original run. Choice scoring fixes batch size at 24 and width at 96. Each interval uses 10,000 paired bootstrap draws of questions after averaging answer orders. Intervals are exploratory and unadjusted for multiple comparisons. The model weights and the original judge ratings are unchanged.

From the repository root, rebuild offline and check the saved measurements.

```sh
py=.venv/bin/python
run=alignment/runs/colab-3b/seed-1337
"$py" -m unittest discover -s tests
"$py" -m olmicro_explorer.reports "$run"
(cd "$run/focus" && shasum -a 256 -c measurements.sha256)
```

For a fresh run on the [prepared L4 workspace](MECHANICS.md#rebuild-and-repeat), keep the existing adapters, cached checkpoints and original measurements. Use a new output name. The initial archive created by the shell script covers the primary study. The final archive below includes both follow-ups.

```sh
bash olmicro_explorer/labs/suggestion/focus.sh focus2
env/bin/python -m olmicro_explorer.labs.suggestion.neutral seed-1337 focus2/selection.json --out focus2/neutral.json
env/bin/python -m olmicro_explorer.labs.suggestion.replicate seed-1337 focus2 --out focus2/replication.json
tar czf focus2-complete.tgz focus2
sha256sum focus2-complete.tgz > focus2-complete.sha256
```

Verify the downloaded archive before extraction. Put the contents of the extracted directory in the matching run's `focus/` directory, retaining a separate copy of the previous study. The offline builder checks source hashes, selection, split, adapters, revisions and numerical parity. [Summary JSON](../alignment/runs/colab-3b/seed-1337/focus/summary.json) includes the intervals, order-specific recovery and decoded text. [Raw test rows](../alignment/runs/colab-3b/seed-1337/focus/test.json) are indexed by intervention, fact, cue, answer order and metric. The cue order is neutral, correct, false. The wrong option is A first, then B. The metric names are in [selection metadata](../alignment/runs/colab-3b/seed-1337/focus/selection.json).
