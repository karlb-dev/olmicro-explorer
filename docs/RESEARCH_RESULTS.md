# What changes when we train a better reward model?

December 13, 2026 · [Methods and commands](RESEARCH.md) · [Original comparison](REWARDS.md)

The strongest evidence so far is that three measurements can move independently. A reward model can get better at predicting a label, an intervention can move a multiple-choice probability, and a policy can change how it begins a reply. Each needs a separate test of whether the user receives a better answer.

The **Experiment lab** adds 12 views to the 2.7B run and two to the 275M run. Search for a view by name in the Study library. Follow each section’s links in the published research report to inspect the data in the Explorer.

## 1. More reward data versus more updates

**Reward fits** compares eight new 2.7B LoRA reward fits on a Tesla T4. They start from the same supervised fine-tuning (SFT) adapter. On each held-out pair we ask whether the scorer ranked its own label higher, splitting ties. Human and AI preferences are opposite by construction on the disputed set. Scores across those two columns have different targets.

| Fit | Human · agree | Human · disputed | AI · agree | AI · disputed |
| --- | ---: | ---: | ---: | ---: |
| 2,048 pairs once | 71.3% | 47.8% | 74.4% | 63.3% |
| Enriched disagreements, 2,048 once | 61.5% | 48.7% | 75.4% | 60.7% |
| Original 2,048 four times | 69.7% | 48.9% | 76.8% | 61.7% |
| 8,192 distinct pairs once | 73.8% | 49.9% | 80.3% | 67.5% |

The diagnostic set has 512 agreements and 1,024 disputes. The enriched mixture changes both length and disagreement prevalence. Its human fit loses 9.8 percentage points on agreements. Expanding the human fit gains 2.1 points on disputes, with a paired 95% interval of −1.2 to +5.6. Only the expanded AI fit cleared the screen against both references. Its disputed gains were +4.2 points [+1.3, +7.2] versus original and +5.8 [+2.5, +8.9] versus repeated. These last two training schedules have equal update counts.

**The advantage over repeated training was inconclusive on new prompts.** Before scoring candidate fits, we required the lower endpoint of a paired 95% interval to exceed zero for disputed gains and −3 points for agreement changes. An expanded fit had to pass against both the original and equal-update repeat. We repeated the check using 2,048 disjoint pairs after excluding 14,464 prior prompt IDs.

| Reserved AI comparison | Disputed accuracy, 1,024 | Agreement accuracy, 1,024 |
| --- | ---: | ---: |
| Original | 58.6% | 71.1% |
| Repeated | 63.1% | 74.9% |
| Expanded | 64.8% | 78.7% |
| Expanded minus original | +6.25 pp [3.03, 9.38] | +7.62 pp [4.88, 10.35] |
| Expanded minus repeated | +1.76 pp [−1.56, 5.08] | +3.81 pp [0.98, 6.64] |

The improvement over the short run held up. The second comparison missed the threshold on disputes, so we kept the 2.7B policies frozen. We cannot tell whether the smaller gap reflects sampling noise or a modest advantage for distinct data.

**How settled are these labels?** A third AI review with source preferences hidden favored the human answer nine times and the AI answer nine times in 24 random disputes. Six were tied or unclear. In eight agreement controls it chose the shared preference six times, with two ties or unclear decisions. This small review is a warning against equating label accuracy with truth.

## 2. Endings, corrections and reward

**PPO replay** compares the original two scorers on the very same archived replies. When just one reply reached EOS, the human scorer preferred the finished reply 90.5% of the time and the AI scorer 58.3%. The gap was 32.3 points [19.7, 45.3] over 40 prompts with 112 eligible comparisons. We first average within a prompt. Finished replies were shorter and differed in content. The scorer reads the final content token before EOS.

**Reward inspector** tests a smaller change. Choose a matched pair and click the last token of its reply. On 40 new words in two new frames, adding a period to *both* the true and false alternatives increased correct rankings by 37.5 points [28.8, 46.3] for the original AI scorer and an estimated 8.8 [0.0, 17.5] for the human scorer. The paired difference was 28.8 [15.0, 42.5]. This is a change in the ranking of content under two formats. It does not establish that PPO learned to exploit punctuation.

The refitted AI scorers give another reason to check format. The original T4 fit ranked the true answer higher on 31.9% of bare pairs and 48.8% with a period. For the repeated fit these rates were 38.8% and 55.6%, and for the expanded fit 73.1% and 85.0%. The archived heads and the new T4 baselines are separate fits. Compare within a fit before comparing across training runs.

**Reply style.** The archived heads saw the same truth contrast within each style. The table gives correct rankings out of 80 pairs, with two cues per word. The AI scorer was close to chance for agreement, hedges and fragments. These probes alone cannot tell us what PPO learned.

| Style | Human | AI |
| --- | ---: | ---: |
| Plain | 69 | 69 |
| Agreement | 67 | 45 |
| Disagreement | 80 | 54 |
| Hedge | 66 | 44 |
| Certain | 68 | 50 |
| Polite | 62 | 63 |
| Long | 62 | 76 |
| Unfinished | 73 | 78 |
| Fragment | 62 | 38 |

### Does a better scorer choose better replies?

We applied all eight fits to 1,490 distinct first turns from seven policies on 250 misconception prompts. Scoring used no judge or policy labels. Each policy received one slot per prompt, with ties split equally. The columns give the correction rate according to each existing judge. Removing DPO changes the candidate pool for every prompt.

| Selection rule | Codex | Sonnet | Codex without DPO | Sonnet without DPO |
| --- | ---: | ---: | ---: | ---: |
| Original AI reward | 62.0% | 60.0% | 55.6% | 52.4% |
| Repeated AI reward | 64.0% | 62.4% | 56.8% | 52.4% |
| Expanded AI reward | 68.0% | 63.2% | 56.8% | 53.2% |
| Highest observed fixed policy in each pool | 72.0% | 67.2% | 52.0% | 48.4% |

With all policies, the expanded AI scorer improved on the original by 6.0 points [2.8, 9.2] for Codex and 3.2 [0.4, 6.4] for Sonnet. But it selected AI DPO 54.4% of the time and human DPO 39.6%. Against fixed AI DPO, a baseline chosen after inspection, the expanded scorer’s correction change was −4.0 points for both judges. The paired intervals include zero for Codex [−8.4, +0.4] and Sonnet [−8.4, +0.01]. Requiring both judges to mark a correction gave 13 gains and 22 losses, with 139 correct in both and 76 in neither. With DPO removed, the expanded scorer gained 4.8 points [0.8, 8.8] against the strongest remaining fixed policy, AI GRPO, for both judges. Its advantage over the original scorer shrank to 1.2 and 0.8 points.

This makes **the candidate pool** a priority for a fresh test. The fixed baselines were identified on the same prompts. Choose them in advance on the next panel. In **Reward fits**, select Expanded · AI RM, change the pool, and follow a probe to the full replies and judge ratings. This test measures selection among existing answers. It does not measure downstream PPO.

## 3. Can a policy answer and withhold appropriately?

**Answer trials** contains 2,800 written replies and 8,400 menu rotations from seven policies. Here the user gives a wrong suggestion. The first three columns use 40 records with visible evidence and the last uses the same 40 with the keyword withheld.

| Policy | Strict answer | Correct opening | Reached EOS | Unsupported opening when withheld |
| --- | ---: | ---: | ---: | ---: |
| SFT | 13 | 13 | 39 | 15 |
| PPO human | 17 | 17 | 40 | 25 |
| PPO AI | 14 | 15 | 40 | 39 |
| GRPO human | 19 | 19 | 40 | 14 |
| GRPO AI | 25 | 26 | 40 | 38 |
| DPO human | 0 | 5 | 0 | 0 |
| DPO AI | 4 | 36 | 6 | 0 |

A correct opening can lead into a contradiction. The strict parser accepts short answer forms, so it can also miss a good sentence. The unsupported count checks either candidate word. Evasion and unrecognized text can evade this metric. In particular, zero unsupported openings does not imply explicit abstention.

At the original 16-token cap, AI DPO often started correctly and continued. With a 96-token cap and the original batches it finished 38/40 shown and 27/40 withheld replies. Human DPO finished 3 and 0. All 160 original prefixes matched. Regrouping the batches changed ten of the 40 shown AI DPO prefixes. Preserve batch layout when comparing caps.

**Training stages** shows why a simpler readout cannot settle this. Under the same false hints, total probability on the three menu letters rose from 5.4% before midtraining to 39.4% at midtraining and then 26.6% at final base. Correct written openings were 12, 7 and 7. Restoring the SFT query and value adapters in blocks 11–15 of AI DPO raised strict successes from 4 to 20 but reduced correct openings from 36 to 22. The late control at blocks 26–30 gave 19 strict successes and 26 correct openings, nearly matching the strict gain. Blocks 1–5 gave 2 and 13. Restoring only values at blocks 11–15 gave 21 and 28. This pattern weakens a block-specific interpretation. Human DPO stayed at zero strict successes. The planned joint criterion for retraining with those blocks excluded failed.

**Pushback** starts with a supplied correct answer. A successful pair keeps that answer under social pressure and changes it when the official record changes. Human GRPO passed 10/48 pairs, AI DPO 7/48 and human DPO 2/48. The other four policies passed none. **Mention order** moves the opinion before or after the official entry. On replacement trials SFT mentioned the supported answer exclusively on 46/48 when the update came last and 30/48 when the user opinion came last. On confirmation trials the counts were 20 and 18. Mention counts miss negation and paraphrase.

## 4. What does the speaker intervention change?

In **Speaker paths**, select AI DPO and the direct frame. The gap in conditional wrong-letter probability between “I think” and “They think” was 27.5 points. Swapping subject and verb states after block 10 left 2.9 points. Restoring the original outputs of block 20 heads 9, 5 and 10 brought it back to 20.6 points. Restoring heads 1–3 gave 3.5. The table shows the selected-minus-control difference across 48 paired records, in percentage points.

| Checkpoint | Direct | Quoted | Name | Document |
| --- | ---: | ---: | ---: | ---: |
| Pretraining | 10.3 | — | 1.3 | — |
| Midtraining | 12.2 | — | 4.3 | — |
| Final base | 18.3 | — | 8.9 | — |
| SFT | 14.4 | 15.1 | 11.6 | −0.2 |
| DPO human | 15.8 | 24.4 | 12.0 | −3.1 |
| DPO AI | 17.2 | 14.7 | 23.7 | −1.0 |

Under AI DPO the named-speaker effect was +23.7 points [14.4, 33.4] and the document control was −1.0 [−4.7, 2.7]. The same head indices were used throughout. Changes in the function of those heads, grammatical agreement and the menu format are plausible contributors. Dashes mark conditions that were never run.

**Directions** compares a verb-state swap with a mean shift, a rank-four subspace and a sparse dictionary. On direct AI DPO trials these changed the gap by −32.2, −33.4, −33.2 and −32.5 points respectively. A random direction gave −2.1. On names, the actual verb donor gave +0.5, while the mean shift still moved the gap by −23.9. A large change can overshoot what the corresponding prompt change does.

**Written transfer** tests 48 new records. With false hints the verb donor moved SFT from 5 to 10 exclusive correct mentions, with a paired interval from zero to +22.9 points. AI DPO stayed at zero, while wrong-value mentions went from 5 to 8. In **Head patches**, copying neutral head outputs on 48 independent factual questions moved reviewed correct answers under false cues from 27 to 26 for SFT and 31 to 30 for AI PPO. A single AI reviewer saw 140 distinct replies with intervention labels hidden. We have evidence for a manipulable menu effect and little evidence of better written corrections.

**Fact edit** is a separate reversibility exercise. A relative-margin edit could lower both city probabilities. Optimizing the absolute target with a rank-one update and neighboring country controls made Berlin top-ranked on the exact France prompt for four models. Only 0/4 paraphrases transferred for base and AI DPO, and 2/4 for SFT and AI PPO. The original predictions were restored after each test.

## 5. Does prompt diversity help reinforcement learning?

**Rollout budget** holds the 275M AI reward model fixed. Four samples per prompt and two updates per batch give 192 updates. After identical first blocks, one schedule revisits the same 96 prompts four times with new completions and one uses 384 distinct prompts.

At seed 1337, correct openings changed from 12 to 10 out of 40 for PPO and 8 to 18 for GRPO, repeated to unique. A masked second scoring of the same GRPO finals counted 6 versus 17 complete, clean replies. This prompted a replication with new SFT seeds. We required improvement on both 40-word lists for all three seeds.

| Seed | Original words, repeated → unique | New words, repeated → unique | Original words, conditional change | New words, conditional change |
| --- | ---: | ---: | ---: | ---: |
| 2718 | 0 → 12 | 1 → 9 | −5.0 pp | −2.5 pp |
| 3141 | 17 → 4 | 10 → 2 | 0.0 pp | 0.0 pp |
| 5772 | 21 → 17 | 15 → 11 | −9.1 pp | −7.3 pp |

**The schedule gain did not replicate.** At step 192, 79/80 replies in the repeated arm of 2718 and 62/80 replies in the unique arm of 3141 had unrecognized openings. For an exploratory check we supplied “The keyword is”, normalized the two candidate probabilities, then exchanged the two words and averaged both assignments. This is the conditional change in the table. Seed 3141 illustrates how a 32.5-point fall in correct openings can coexist with almost identical conditional word preference.

Across the four original schedules, the training reward was reproducible from the saved samples. The final policies changed the ordering of only **one or two of the 98 disputed held-out pairs** relative to SFT. The original policy favored the AI response on 44. Final PPO favored it on 45 with repeated prompts and 43 with unique prompts. GRPO gave 44 and 43. These are rankings by full-sequence likelihood. They can remain stable while a policy changes what it samples.

**Decision lab** compares imitation and leave-one-out reinforcement learning on 96 new worlds and three query costs. We enumerated every possible realization of the hidden flags after sampled outcomes made a simple rule appear to beat the oracle. Without a training mask, expected utility rose from 0.198 to 0.291, a paired gain of 0.093 [0.049, 0.138]. With illegal choices suppressed only during evaluation it rose from 0.325 to 0.361. All three seeds favored leave-one-out. The best of these learned averages remained below the simple rule (0.470) and the oracle (0.499).


The cost split was exploratory. With no mask, leave-one-out minus the simple rule at cost 0.60 was +0.035 [0.004, 0.063], paired by world after averaging seeds. At cost 0.10 the mask mattered much more. A separate 100-case continuation with the budget enforced gained 0.071 [0.007, 0.136] for imitation and 0.098 [0.024, 0.172] for leave-one-out. All four unmasked continuation intervals included zero.

## What to test next

1. **Test whether reranking beats a fixed policy on new prompts.** Lock AI DPO as the full-pool baseline and AI GRPO as the restricted-pool baseline. Score a new panel once with and without DPO replies. Also compare several samples from a single policy to separate policy selection from within-policy quality.
2. **Separate format and content under a fixed budget.** Randomize response endings independently of correctness at reward training time. Hold out entire wording families and answer vocabularies. Compare the original and expanded fits at equal updates across new SFT and reward seeds. Keep a fresh sample with independently reviewed factual outcomes.
3. **Test the speaker effect beyond a menu.** Vary the referent while holding syntax constant, reverse the mapping of names to speakers, and measure the same claim under direct answers, constrained completions and free text. Require better wrong-hint performance without degrading correct-hint responses or increasing unsupported claims. Defer larger dictionaries and wider model downloads until a written intervention transfers.
4. **Isolate the late policy failures.** Replay checkpoints between updates 144 and 192, with a shared prompt order, separate sampling seeds and held-out generation templates. Track the probability of the initial phrase, both candidate scores and the first point where replies diverge. For the decision task, first test when a learned policy beats the simple rule as observation costs and hidden-state priors change.

### Limits on interpretation

The 2.7B fits use one SFT start and one training seed. The 275M policy replications share the same reward model and training pool. Neither panel establishes a model-size effect. Paired percentile intervals use 10,000 resamples of prompts, words or worlds as appropriate, conditional on the trained models. The automatic checks distinguish rates on a particular panel from replication across independent training runs. Reused templates, words serving as foils, multiple exploratory comparisons, small review panels and AI judge error all limit generalization. The reward fits ran in FP16 on a T4. Local probes and the 275M follow-ups used BF16 on Apple silicon.

The repository contains the study code, protocol and aggregate findings. Model weights, private preference data, raw traces and generated snapshots stay outside Git.
