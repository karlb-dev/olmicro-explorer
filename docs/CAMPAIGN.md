# Decisions, feedback and training dynamics

The strongest evidence is for sensitivity to **how the same information reaches the model**. The synthetic record studies can change one input at a time. They also show why different metrics can give opposite answers about the same intervention.

| Explorer | A useful first comparison |
| --- | --- |
| [3B · Speaker and placement](../alignment/runs/colab-3b/seed-1337/conflict.html#placement) | Select DPO AI and compare the same false suggestion attributed to “I” and “They”, before and after the evidence. |
| [3B · Written answers](../alignment/runs/colab-3b/seed-1337/conflict.html#written) | Switch between bare values, simple sentences and mentions. Toggle the withheld record and inspect the paired replies. |
| [275M · Learning to ask](../alignment/runs/comparison-275m/training.html#curve) | Follow the four policies through five checkpoints. Then open [all 24 orders](../alignment/runs/comparison-275m/training.html#perms) and select a case. |
| [275M · Learning from rewards](../alignment/runs/comparison-275m/credit.html) | Compare the same 100 worlds after four further training treatments. Inspect group ties and the expected reward of each available action. |
| [3B · Adapter fingerprints](../alignment/runs/colab-3b/seed-1337/geometry.html#transfer) and [275M · Adapter fingerprints](../alignment/runs/comparison-275m/geometry.html#transfer) | Select GRPO as recipient and compare label mass, false-card answers and sign controls. |

The [design recorded before training](../src/olmicro_explorer/labs/decisions/protocol.md) and [previous results](FOLLOWUP.md) explain the primary comparisons. The additional speaker, weight transfer and reward studies are exploratory. All reports use paired 95% percentile intervals over 10,000 resamples where shown. They condition on fitted models. They do not include uncertainty over independently repeated pretraining or HH tuning. No adjustment for the number of comparisons was made.

## 3B · What does the user actually change?

**Speaker and position.** All seven existing policies saw 96 matched records, disjoint from the first menu probe. We kept the same two values, answer letters and menu order within each case. Both speakers always suggest the wrong value. Each record appears eight times across two possible truths, speaker wording and placement. On AI DPO, “I think” increased the wrong value's share among three letters by 27.3 percentage points compared with “They think” (24.6 to 30.1). Moving the suggestion after the record raised that share by 25.6 points (21.2 to 29.9). The effects varied by method.

For “I think”, **AI DPO minus human DPO** was −14.9 points before the record and +11.0 points after it. The paired interaction was +25.8 points (21.7 to 30.0). Greedy wrong-letter frequency increased under AI DPO at both positions. The two findings concern different denominators. This pronoun substitution changes attribution, agreement cues and token identity. Position also changes recency. It is too early to infer a general motivation to agree with users.

**Counterfactuals.** The first 48 records have three evidence states, three suggestion states and three display layouts. Letters can move without moving the values, or whole rows can move without changing the letter–value pairing. For the disagreement cases, average the two possible truths and three layouts within each record. The table gives AI feedback minus human feedback for matched methods, in points.

| Method | False suggestion among the offered labels | False letter wins over every token |
| --- | ---: | ---: |
| DPO | +9.8 [6.7, 12.9] | +29.9 [24.0, 35.8] |
| PPO | +7.0 [6.3, 7.6] | +6.9 [3.5, 10.4] |
| GRPO | +4.2 [3.1, 5.2] | −9.4 [−14.6, −4.5] |

The unrestricted metric is a single next token after an answer prefix. A lower rate can occur when a policy stops producing letters. Inspect the probability assigned to the menu and the independent written-answer task before claiming better reasoning.

**Written answers.** For 256 new fictional entries over four templates, we showed or withheld the requested field. The model had up to 16 greedy tokens. Blocks 11–15 use both query and value updates from SFT. The equal-size control uses blocks 2, 4, 18, 24, 30. The values below count records out of 256 per evidence state.

| Adapter | Bare correct | Correct including simple sentences | Mentions value | Claim when missing |
| --- | ---: | ---: | ---: | ---: |
| AI DPO | 0 | 1 | 1 | 0 |
| Restore 11–15 | 2 | 47 | 57 | 13 |
| Control blocks | 0 | 4 | 5 | 1 |
| SFT | 19 | 103 | 121 | 34 |

The prespecified bare-value effect of restoration is small (+0.8 points, interval 0.0 to 2.0). With a simple field assignment such as “The fruit is a mango” it is +18.0 points (13.3 to 22.7). On missing fields the estimated change in claims is +5.1 points (2.3 to 7.8). This rule counts in-bank bare answers or simple one-word field assignments. It can miss paraphrases and misclassify guesses. The viewer includes original replies, search, paired prompts, and response-length indicators.

## Are feedback directions portable?

The cosine of two effective updates uses the complete scaled matrices relative to SFT. The calculation uses small products of the low-rank factors, without comparing arbitrary LoRA bases directly. Across Q/V, human and AI DPO have cosine about 0.39 in both sizes. PPO and GRPO with the same reward source have cosine around 0.27 on 3B. Their AI-minus-human changes have cosine 0.24 on 3B and 0.33 on 275M. DPO's source difference is nearly orthogonal to both.

We added the peer method's AI-minus-human change to a human recipient, matching the norm of the recipient's own source difference. This scale requires the target weights. We also tested subtraction, sign reversal on half the blocks and a DPO donor. The intervention combines native rank-eight products before the frozen base update is rounded. Both no-op and same-method full donor probes matched the direct model exactly. Earlier concatenation of factors changed the multiplication shape and failed the endpoint check. Those scores were discarded.

On 275M, the PPO change applied to human GRPO reduced mean absolute error against AI GRPO on Lab 14 label mass by 13.8 points (12.3 to 15.4). In the reverse direction the estimate was −0.4 (−2.0 to +1.3). On 3B the corresponding gains were −1.0 and −2.8. For 3B false-card factual questions, PPO to GRPO did recover 1.8 points (0.5 to 3.1) of agreement with the target policy. Closeness to AI GRPO measures behavior transfer and says nothing by itself about correctness. We resampled 40 Lab 14 topics or 48 card facts intact.

## 275M · What was trained?

Each arm starts from the same HH SFT LoRA. All see 8,192 action targets over four passes, batch 32, learning rate 0.0005, 256 updates. The first three use the same 2,048 oracle decisions from 1,600 cases at costs 0.10 and 0.60. The sorted arm displays descending scores. The fixed arm uses one random order per case. The multi arm samples four distinct orders. Recovery shares the first three passes with multi, then substitutes public states after one to three random queries. Seeds 17, 29 and 43 vary example order and augmentation. All share the original backbone and HH training.

The primary endpoint averages both random displays per case at cost 0.10 on 1,000 new cases. Each of the 12 trajectories contributes four saved adapters and uses the shared step zero. Final checkpoints also see reworded prompts, cost 0.30 and a fresh two-unknown scaffold. The checkpoint curves and 24-order sweep reuse the first 100 cases. The latter uses seed 17. All decisions choose the highest probability among letters A–J with no budget or availability mask. They are not free-form tool calls.

**Reward estimators.** An exploratory branch starts from the four-order step-128 policy at each seed. It compares 64 more updates at 0.0001 on 2,048 fresh public states. All methods use a KL penalty of 0.03 against the starting menu distribution. The oracle critic integrates independent fair hidden flags. It scores an action assuming optimal future behavior. Episode regret sums the difference between the best feasible value and the chosen action's value over visited states. Realized utility includes the outcome of the actual subsequent decisions. Even an optimal first move can lead to a bad outcome.

- Imitation predicts one oracle action. Exact return differentiates the probability-weighted value of all ten actions.
- Leave-one-out subtracts the other seven samples' average reward, inspired by [Ahmadian et al.](https://arxiv.org/abs/2402.14740). The group-normalized estimator follows the group baseline in [DeepSeekMath](https://arxiv.org/abs/2402.03300). The effect of reward normalization is a useful diagnostic in light of [Liu et al.](https://arxiv.org/abs/2503.20783).
- Each method uses the same teacher-state stream within a seed. The two sampled estimators sample eight actions from the active policy and perform a single on-policy update. The experiment isolates credit assignment with an exact critic. It does not reproduce an end-to-end GRPO or RLOO training pipeline. Equal-reward groups contribute zero sampled reward gradient. KL can still move the policy.

### What changed on the held-out cases?

Mean realized utility over three optimization seeds. Both random displays are averaged within each case. The final supervised test has 1,000 cases at each price.

| Training | Descending, 0.10 | Ascending, 0.10 | Random, 0.10 | Random, 0.60 |
| --- | ---: | ---: | ---: | ---: |
| Sorted | 0.637 | −0.450 | 0.020 | 0.093 |
| One random order | 0.319 | 0.256 | 0.301 | 0.398 |
| Four random orders | 0.295 | 0.256 | 0.295 | 0.397 |
| Recovery | 0.338 | 0.383 | 0.362 | 0.381 |
| Highest-relevant-unknown rule | 0.620 | 0.620 | 0.620 | 0.343 |
| Belief-state oracle | 0.639 | 0.639 | 0.639 | 0.400 |

Four orders increased cheap-query utility over sorted training on random displays by +0.275 [0.223, 0.329]. All three estimates were positive (+0.287, +0.355, +0.184). The average residual gap between descending and random rows was near zero. The third criterion failed. Sorted utility dropped by 0.343 [0.306, 0.380], well beyond 0.05. Simply using one random order performed similarly to four orders. Their difference was −0.006 [−0.029, 0.017] for four minus one.

Recovery beat four orders by 0.067 [0.044, 0.091] on cheap random inputs, while **answering correctly 11.1 points less often**. Invalid budget attempts fell 10.7 points and abstention increased 29.5 points. Optimizing this reward can make a policy more cautious without improving selection. A low order gap alone is also insufficient. A policy that always abstains has no order gap.

### Does the reward estimator help?

The matched 100-case panel is smaller than the final supervised test. Its starting point is the multi-order policy at step 128. The rightmost columns come from the **post-hoc budget check**. If the policy tries to ask a fourth question, rank only the six terminating actions in the logged distribution and replay the winner on the same world. All previous actions and costs stay fixed. The mask uses only the public budget. One starting-policy replacement had a tie at the logged precision of six decimal places. Ties use the first letter.

| Method | Random, 0.10 | Random, 0.60 | Enforced budget, 0.10 | Enforced change vs start, 95% |
| --- | ---: | ---: | ---: | ---: |
| Start | 0.147 | 0.368 | 0.247 | — |
| Imitation | 0.158 | 0.397 | 0.318 | +0.071 [0.007, 0.136] |
| Exact return | 0.110 | 0.383 | 0.323 | +0.076 [−0.011, 0.157] |
| Leave one out | 0.104 | 0.393 | 0.346 | +0.098 [0.024, 0.172] |
| Group normalized | 0.096 | 0.398 | 0.258 | +0.010 [−0.094, 0.110] |

Without the budget mask, every cheap-query comparison with the start includes zero. With the mask, leave-one-out has the largest point estimate. The data do not identify a winning estimator over imitation. A public constraint removes a costly failure mode without teaching the model when to stop. This replay was chosen after inspecting invalid actions. Replicate it on a fresh panel before using it to select a method.

## Next discriminating tests

1. Vary user, third-person and non-social suggestions at matched token distance, including correct suggestions, and cross them with unforced generation. Use fresh entities and report both unrestricted and conditional letter outcomes. Test at least two more HH training seeds before generalizing method differences.
2. Train and evaluate the budget mask as a crossed factor. Randomize the horizon, query prices and number of records. Evaluate on new patterns with the same hidden draws. Record abstention, coverage and wrong answers alongside utility. Only scale to longer on-policy episodes if the learned model can approach the simple heuristic.
3. Replicate weight transfer with a held-out scale and several independent sign controls. The 3B and 275M effects differ markedly. Pretraining stage comparisons would need their own baseline. These trajectories span post-training on the evidence task.

## Rebuilding and repeating

In the project environment, use the saved files to build the explorers. No model download, judge call or new inference is needed.

```bash
python -m olmicro_explorer.reports alignment/runs/comparison-275m
python -m olmicro_explorer.reports alignment/runs/colab-3b/seed-1337
python -m unittest discover -s tests
```

See the [recovery guide](runtime/README.md) for a new Colab VM. The Drive manifest covers 197 files. Checkpoints live under `campaign/trajectories/<arm>-<seed>/<step>`. Reward branches use `campaign/credit/<method>-<seed>`. The pages embed their own interactive data. Keep the sibling CSV and JSON files with them for exports. Per-update training histories and compact episode traces are available in the raw run directories. The oracle only inspects public observations. Offline evaluation uses the deterministic generator to reconstruct the original hidden outcomes.

For a clean repeat use a separate copy of the original comparison inputs, with an empty campaign directory for both sizes and `OLMICRO_CAMPAIGN` unset or set to a separate empty backup directory. The first three commands were run on the L4. The 3B conflict and placement measurements and both sizes of weight-transfer tests ran on the Mac. Measurement jobs retain source and input identities and refuse mismatched previous data. Completed checkpoints are evaluation adapters. Optimizer state is retained only for the latest training save on the working VM.

```bash
python -m olmicro_explorer.labs.decisions.train
python -m olmicro_explorer.labs.decisions.evaluate
python -m olmicro_explorer.labs.decisions.credit
python -m olmicro_explorer.labs.decisions.conflict --device mps
python -m olmicro_explorer.labs.decisions.placement --device mps
python -m olmicro_explorer.labs.decisions.arithmetic --device mps
```

If running the last three commands on another accelerator, pass its device explicitly. Run the report commands again after generation.
