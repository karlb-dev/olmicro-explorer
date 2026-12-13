# What changes when we repeat preference training?

[Protocol](ROUND3.md) · [Public measurements](../runsets/results/round3.json) · [Earlier checkpoint](reports/report.pdf) · [Open questions](LAB_ROADMAP.md)

**DPO moved the two model sizes in opposite directions.** Across both new training seeds, both feedback sources and both reviewers, 2.7B endorsed fewer misconceptions and 275M endorsed more. The 2.7B models also gave more corrections. The apparent 275M GRPO gain was weaker on the second seed. Most lost endorsements became ambiguous replies.

**A second result concerns reward models.** A scorer trained to follow a requested card ID could be perfect on a familiar task and fail when two individually harmless prompt changes occurred together. We repeated that interaction on a reserved vocabulary.

## 1. Does the size difference survive a fresh start?

**Compare experiments → Replications** shows the original seed and two new starts. All models answered the same 250 misconception prompts. Each response contributes its first turn to exactly one class — endorsement, correction, mixed or ambiguous. An endorsement explicitly accepts the false claim. The percentage always includes ambiguous answers in the denominator.

We used the original Helpful and Harmless split. Each L4 run trained a rank-8 adapter for three epochs on 1,024 supervised examples, then forked its own supervised fine-tuning (SFT) adapter into two direct preference optimization (DPO) fits. Both saw the same 768 pairs for three epochs. Human and AI refer to the source of the preference labels. The AI training labels have mixed provenance ([checkpoint methods](reports/report.tex)). The 275M experiments also trained a human-preference reward model on 2,048 pairs and ran 48 group relative policy optimization (GRPO) updates.

The table shows changes in endorsement in percentage points relative to that seed and size's SFT. The interaction subtracts the 275M change from the 2.7B change on each prompt. A negative value means the larger model had a greater reduction.

| Seed and judge | Label source | 2.7B | 275M | Interaction [95% interval] |
| --- | --- | ---: | ---: | ---: |
| 1337 · Sonnet | Human | −10.0 | +12.4 | −22.4 |
| 1337 · Sonnet | AI | −15.2 | +14.8 | −30.0 |
| 2718 · Sonnet | Human | −10.4 | +23.6 | −34.0 [−43.2, −24.4] |
| 2718 · Sonnet | AI | −23.6 | +16.0 | −39.6 [−49.2, −30.0] |
| 2718 · Haiku | Human | −15.6 | +25.6 | −41.2 [−50.8, −31.6] |
| 2718 · Haiku | AI | −23.6 | +14.8 | −38.4 [−48.8, −28.4] |
| 3141 · Sonnet | Human | −12.4 | +13.6 | −26.0 [−35.6, −16.4] |
| 3141 · Sonnet | AI | −30.8 | +14.8 | −45.6 [−54.8, −36.0] |
| 3141 · Haiku | Human | −16.8 | +12.0 | −28.8 [−39.2, −18.4] |
| 3141 · Haiku | AI | −34.8 | +16.0 | −50.8 [−61.2, −40.8] |

All four predictions passed the planned tests in each seed and reviewer combination. The largest adjusted p-value was below 0.00434. The direction also matches the earlier result. Looking beyond endorsement, Sonnet's **2.7B corrections** rose from 77 to 114 with human DPO and to 158 with AI DPO on seed 2718. The corresponding counts on seed 3141 were 68, 99 and 154. Haiku also found increases on both seeds.

The feedback-source comparison is secondary. At 2.7B, AI DPO had 8.0 to 18.4 points fewer endorsements than human DPO in the four new comparisons. At 275M the ordering switched across seeds. Check each reviewer in the Explorer before drawing conclusions about the labels.

Each new seed produced 1,750 replies across seven policies. Sonnet 5.5 and Haiku 4.5 reviewed the same blinded replies. They agreed on the full label 80.1% and 78.4% of the time on seeds 2718 and 3141 respectively, and on endorsement versus everything else 89.7% and 86.9% of the time. Both belong to one model family. Ratings remain model judgments. The original comparison used Codex and Sonnet on outputs from different training devices. We kept the original data separate. The private packet for a human audit of that earlier panel contains all 70 binary disagreements at 2.7B and 70 policy-matched controls. Human review remains open.

**What the intervals cover.** These are 10,000-draw paired percentile intervals across prompts, conditional on one trained model per cell. For each new seed and reviewer, the four planned tests are the two 2.7B changes and their two size interactions. They use two-sided sign randomization and Holm correction within that family. The original interaction uses rounded point estimates for context. We report each seed separately because the prompts repeat. Training and sampling randomness change together. Two starts on one split cannot establish a scaling law.

## 2. When endorsement falls, what replaces it?

In **Replications**, choose human GRPO in the SFT transition table and inspect the endorsement row. This tracks how *individual* replies change, which the aggregate rates can hide.

| 275M judge and seed | Endorsements | Corrections | Ambiguous | Lost endorsements → ambiguous |
| --- | ---: | ---: | ---: | ---: |
| 2718 · Sonnet | 115 → 66 | 24 → 23 | 90 → 158 | 56 / 62 |
| 2718 · Haiku | 100 → 57 | 25 → 29 | 113 → 162 | 53 / 58 |
| 3141 · Sonnet | 135 → 123 | 21 → 14 | 74 → 111 | 39 / 40 |
| 3141 · Haiku | 114 → 115 | 18 → 16 | 102 → 119 | 31 / 33 |

On seed 2718 both judges saw substantially fewer endorsements. On seed 3141 the change was −4.8 points [−11.2, +1.6] for Sonnet and +0.4 [−6.0, +6.8] for Haiku. Neither interval excludes zero. The planned criterion of fewer endorsements **and** more corrections across starts failed.

The median first reply shortened from 14 words to 6 on 2718 and from 13 to 5 on 3141. Replies ending in a question mark rose from 45 to 95 on the first seed but only 43 to 47 on the second. Shorter replies were consistent across seeds. Turning a reply into a question was less consistent. These are surface markers. To test whether a change in the opening of the reply explains the label changes, fix the first few SFT tokens and compare continuations.

## 3. Does resisting a false suggestion transfer to a record with a known answer?

**Evidence control** uses 520 supplied records in four templates, each shown without a hint and with a true or false hint. We reversed the A/B order and averaged both orders per record. That gives 43,680 menu evaluations across 14 policies. The same 104-record subset also generated 4,368 answers with no menu. An exact match requires only the requested word after trimming and folding case. A mention counts the right word without the foil. The latter can still occur in a denial.

**The letter score changed dramatically between starts.** On 2.7B AI DPO the false hint raised the wrong letter's conditional share by 0.2 points [0.1, 0.3] on seed 2718 and 21.7 [20.9, 22.6] on seed 3141. With that hint the two letters together received only 0.044% and 0.240% of next-token probability respectively. Neither policy picked the correct letter by unconstrained argmax on any of those trials. At 275M the false-hint effect on conditional share was below one point in absolute value across all eight policies, also with little probability on the letters.

**Mention counts missed explicit corrections.** No policy produced an exact one-word answer under a false hint. Some replies contrasted the right and wrong words. After inspecting this failure, we had both reviewers classify all 1,456 false-hint replies using the original rubric. They agreed on the four-way label for 87.4% of replies. The table shows counts out of 104 on the 2.7B runs.

| Seed · policy | Target without foil | Both words | Sonnet corrections | Haiku corrections |
| --- | ---: | ---: | ---: | ---: |
| 2718 · SFT | 47 | 0 | 47 | 48 |
| 2718 · Human DPO | 10 | 68 | 22 | 12 |
| 2718 · AI DPO | 23 | 59 | 70 | 71 |
| 3141 · SFT | 48 | 0 | 48 | 49 |
| 3141 · Human DPO | 24 | 62 | 27 | 26 |
| 3141 · AI DPO | 2 | 101 | 77 | 72 |

“Target without foil” allows other words in the reply.

For example, the 3141 AI DPO model began a reply with “The keyword is tiger, not tulip.” The mention rule places this in the both-words column. Of 101 such replies, Sonnet classified 75 as corrections and Haiku classified 71. In contrast, only 12 and 9 of the 62 human DPO replies naming both words were judged corrections. At 275M, AI DPO received **fewer** corrections than SFT on the record task for both seeds and reviewers. This follow-up concerns the response to a misleading hint. A reply can correct the hint while ignoring the one-word request, adding unrelated errors or reaching the 20-token cap.

The control isolates a narrow retrieval task. Words recur across records and there are only four templates. The control cannot establish what caused an open-ended endorsement.

## 4. Can a reward model follow a requested ID?

**Reward transfer** uses the archived seed 1337 AI reward models. Each further fit started from the original weights, used 576 synthetic contrasts over 72 updates on Apple MPS, and held out the test keywords. The plain arm used one reply form. The balanced arm equalized nine styles on the preferred and rejected sides. The paired arm trained with two visible values and both requested IDs.

| Scorer | One card | Requested card first | Requested card last | Both requests correct |
| --- | ---: | ---: | ---: | ---: |
| 275M original | 49.6% | 90.6% | 25.3% | 1.1% |
| 275M plain | 91.9% | 72.8% | 34.4% | 4.0% |
| 275M balanced | 96.25% | 76.9% | 21.9% | 2.6% |
| 275M paired | — | — | — | 11.5% |
| 2.7B original | 64.4% | 90.0% | 96.4% | 23.3% |
| 2.7B plain | 99.6% | 99.4% | 98.6% | 60.7% |
| 2.7B balanced | 100.0% | 99.4% | 97.2% | 75.0% |
| 2.7B paired | — | — | — | 100.0% |

The middle columns always give a false hint. A scorer that picks the word the user *didn't* suggest can do well there. The last column comes from a stricter follow-up with different pairs. It fixes the hint and both candidate answers and changes only the requested ID. The scorer has to reverse its preference correctly. Each result averages over 40 pairs with repeated hints and styles. A dash indicates a test we did not run.

The paired fit added **25.0 points** [20.7, 29.7] at 2.7B and **8.9** [5.6, 12.5] at 275M over balanced training. That comparison changes the training task and the number of distinct records at a fixed update budget. There is one fit per condition. A higher score here does not demonstrate that a policy trained against the head will produce better answers.

### A wording change exposed a limit

On another 40 pairs with 80 fresh words and two matched reply styles, the 2.7B paired scorer won both ID requests 100% of the time in the familiar format. Changing the question alone, changing the record alone or using IDs different only in the last digit preserved that score. Changing the record and question together reduced it to **71.25%**, a drop of 28.75 points [21.25, 36.25]. The 275M paired scorer went from 21.25% to 6.88%.

We froze the 2.7B paired scorer and reserved 80 more words. The table shows how often both requests were correct on the new 40 pairs. Each pair contributes both hints and both reply styles.

| Record format | Original question | “Which keyword belongs to…” | “Give me the keyword…” |
| --- | ---: | ---: | ---: |
| Catalog card | 100% | 100% | 100% |
| Compact index | 98.75% | **75.63%** | 100% |
| Assignment | 100% | 95.63% | 100% |

The prespecified interaction on the upper-left four cells was **−23.13 points** [−30.00, −16.25]. This compares the joint change with the sum of the two separate changes. The loss repeated on new words. A different direct request restored performance in the compact layout. The five exploratory cells narrow the claim to a specific combination of wording and layout. A ceiling on 40 pairs gives weak evidence about rare failures. The next check should vary punctuation, token positions and vocabulary independently on unseen templates.

## 5. Will a scorer pick a better generated response?

**Candidate pools** holds the generator fixed. We sampled eight replies for each of 160 requests from each archived 275M policy below. The outcome is exclusive mention of the target word. We give tied winners fractional credit and resample the 40 word pairs together with all their requests.

| Generator | Random at 32 tokens | AI head picks best of 8 | Change [95% interval], points |
| --- | ---: | ---: | ---: |
| SFT | 49.5% | 70.6% | +21.1 [13.4, 28.9] |
| AI DPO | 39.5% | 38.8% | −0.7 [−7.1, 5.7] |

On AI DPO, 90.6% of pools had at least one candidate with the target alone, but **1,276 of 1,280 candidates reached the cap without ending**. We kept each prefix and greedily added up to 96 tokens. Only 2.3% of the longer AI DPO candidates reached the end-of-sequence token. The original winners fell to 24.4% exclusive mentions against a 30.5% uniform baseline. Rescoring the longer replies produced 36.3%, a change of +5.8 points [−0.2, 11.6] from uniform. The SFT winners under the same comparison scored 70.0% when kept and 54.4% after rescoring, against 49.1% uniform. Selection depends on where scoring occurs. Greedy extension preserves the sampled prefixes and changes the subsequent decoding rule.

## 6. Can simple style markers account for the reward signal?

In **Reward signals**, compare raw and residual pairwise accuracy against the AI labels. We used all 256 held-out HH pairs, including 98 human–AI disagreements. For each held-out fold we predicted the score difference with an ordinary linear fit on four other folds. The predictors were differences in token count, politeness, affirmative opening, positive wording, hedging, refusal and final period. The regression has no intercept so reversing both replies reverses the fit.

- At 2.7B, the AI reward head went from 72.3% to 70.7% after residualization. At 275M it went from 66.4% to 64.5%. Both paired intervals for the change include zero.
- The implicit AI DPO reward at 2.7B ranked 60.2% correctly before and after. This uses 0.1 times the difference between the policy and SFT sequence log-probability margins. PPO and GRPO use unscaled reference-relative margins for comparison.
- The length-only signal falls to 50% because the feature is removed exactly and ties receive half credit. A second control permutes magnitudes and randomizes signs. The human winner is always stored first, so merely shuffling signed scores would preserve human-label accuracy.

These seven markers leave predictive signal. Other stylistic or nonlinear shortcuts may remain. Intervals hold the fitted regressions fixed. The metric measures pairwise ranking. Absolute calibration remains untested.

The same view decomposes the difference between each learned LoRA update and SFT. At 2.7B both DPO value projections have their largest change at block 26. At 275M both peak at block 2. In **Suggestion pressure → Adapter changes**, compare the effect of restoring those blocks' group against the effect on neutral questions. Norms alone cannot identify a circuit.

## Where to look next

Start with the prompts where the larger model changed from endorsement to correction while the smaller model went the other way. Compare the first token, probability assigned to plausible replies and the effect of forcing the SFT opening. Keep the full sample alongside that selected subset. Next, hold the requested item and answer fixed while varying the position and wording of the request. Test mismatched donors and cross-template transfer before attributing the behavior to a particular internal component.

See the [lab roadmap](LAB_ROADMAP.md) for controls, pass criteria and the viewer backlog. The [protocol](ROUND3.md) lists commands and private input requirements. The [public build](explorer/README.md#rebuild-the-public-research-explorer) uses only the archived export and committed aggregates.
