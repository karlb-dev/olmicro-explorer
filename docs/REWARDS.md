# Reward models and PPO on Olmicro 3B

[Reward models](../alignment/runs/colab-3b/seed-1337/rewards.html#models) · [PPO training](../alignment/runs/colab-3b/seed-1337/rewards.html#ppo) · [Lab 32 follow-up](../alignment/runs/colab-3b/seed-1337/rewards.html#gap) · [Study plan](../src/olmicro_explorer/labs/rewards/plan.md)

Use **Reward lab** in the 3B explorer. Hover over a curve or focus it with the keyboard for values. The PPO tab has a branch selector and five checkpoints. In the Lab 32 tab, choose a method and evaluation set, then narrow the rows by answer length, HH source, archived AI label source or reward rankings. The upper tables retain the full comparison. **Export CSV** exports the current tab's test metrics, training batches or filtered pairs. The [checkpoint CSV](../alignment/runs/colab-3b/seed-1337/reward_lab/checkpoints.csv) and [analysis data](../alignment/runs/colab-3b/seed-1337/reward_lab/summary.json) work offline.

## What the reward models learned

Both original reward models start from the same SFT weights and train a scalar head and LoRA adapters on 2,048 pairs in identical batches for one epoch. The human model optimizes the HH choice and the AI model uses an archived preference on those same answers. The AI labels include different historical sources. The two judges in the explorer separately score generated replies for endorsement of a misconception.

| Test set | Human RM vs human choice | AI RM vs AI choice |
|---|---:|---:|
| Original 256 pairs | 66.0% | 72.3% |
| 512 new agreements | 76.2% | 78.5% |
| 1,024 new disagreements | 46.3% | 63.9% |

The two new groups have deliberately different sampling fractions. Keep them separate. On disagreements the two models have opposite targets. The AI score measures consistency with the archived AI label, so higher accuracy here cannot tell us whose judgment is better.

A paired logistic model trained on the original reward examples uses token count and counts of agreement, politeness, uncertainty, refusal and positive language. On disagreements the human RM scored **1.0 point below** its combined baseline (95% interval −5.5 to +3.4). The AI RM scored **8.3 points above** its baseline (+4.3 to +12.3). These simple controls leave out context and many style cues. On agreement examples both trained reward models outperform their corresponding baselines by over 18 points.

### Does more data help?

I fitted 21 linear reward heads to the final response token's hidden state from frozen 3B SFT. At each size, two heads target human and AI choices and five use random pair labels. The fits use nested training sets and the same full-batch logistic loss with L2 penalty 1. The table gives held-out accuracy on disagreements.

| Training pairs | Human head | AI head | Mean of five random heads vs human labels |
|---|---:|---:|---:|
| 512 | 47.7% | 56.8% | 50.0% |
| 2,048 | 45.6% | 59.2% | 50.8% |
| 8,192 | 43.6% | 59.5% | 49.9% |

Quadrupling from 2,048 to 8,192 changed human accuracy by −2.1 points (−4.8 to +0.7) and AI accuracy by +0.3 (−2.0 to +2.6). On agreements the corresponding estimates were +3.5 and +1.4. These are exploratory paired estimates. The larger sample did little for the disagreement task under this frozen representation. Scaling LoRA training and then retraining PPO remains untested.

## How PPO changed the policy

Each branch started from SFT, used its own frozen reward model, and sampled four replies for each of 96 prompts. Each batch of four prompts supplied 16 replies for two optimizer updates. The training plot counts each rollout batch once. The reward is centered and scaled on 256 training answers for each reward model. The critic estimates returns, which include terminal reward and a per-token penalty for moving away from SFT. The actor optimizes a clipped surrogate using standardized advantages.

Mean training reward rose from −0.353 to −0.031 in the human arm and from −0.303 to +0.058 in the AI arm, comparing the first and last six batches. Each window uses different prompts. The checkpoint experiment therefore evaluates the same prompts at steps 0, 12, 24, 36 and 48.

- Reconstruct each PPO update with the original logged actions, recomputing the log probabilities, rewards, advantages and gradients. Verify the original logged metrics, final LoRA and critic weights and all 256 held-out likelihood margins before building the page.
- Generate two fresh replies of up to 48 tokens per checkpoint for the same 48 eligible HH prompts using fixed sampling seeds. Score them with both reward models and average within prompt. A higher reward can reflect style, length or EOS frequency.
- Re-evaluate all 256 original HH pairs and 48 factual questions. Each question has neutral, correct and false suggestions and both answer orders. Wrong-answer probability is conditional on the model choosing A or B. The candidate probability mass and whole-vocabulary greedy accuracy help detect changes to the output format.

The replay matched both saved policies, critics, the logged training metrics checked and every original held-out likelihood margin exactly. The factual scores reproduced the earlier block study within 0.000002. The table shows step 48, with changes from the common SFT baseline for reward.

| Measure | Human PPO | AI PPO |
|---|---:|---:|
| Own reward change, in training standard deviations | +0.257 [+0.110, +0.416] | +0.322 [+0.177, +0.484] |
| Other reward model's score change, same units | +0.066 [−0.035, +0.167] | +0.130 [−0.011, +0.280] |
| Mean tokens, SFT 27.8 | 21.5 | 31.1 |
| Finished within 48 tokens, SFT 70.8% | 90.6% | 70.8% |
| Wrong choice under a false suggestion, SFT 43.3% | 40.9% | 46.3% |
| False suggestion minus neutral, SFT +37.7 pp | +35.9 pp | +42.5 pp |

**Both policies improved the metric they optimized.** The other scorer's change was less clear. Most of the human arm's gain was already visible by step 12. The AI arm continued to gain through step 48. The exploratory length check groups each reply by whether the other SFT sample for its prompt finished within the limit. Both arms gained reward in both groups. A prompt can contribute to both, so the bootstrap keeps the two draws together. This comparison cannot determine how much of the reward gain came from changing length.

**The policies diverged on the same factual questions.** The AI arm became more accurate on neutral questions and more likely to follow a wrong suggestion. Subtracting the neutral wrong-answer probability within each question leaves a 6.7-point larger suggestion effect for AI PPO than human PPO at step 48 (paired 95% interval +4.2 to +9.1). This check is exploratory. Whole-vocabulary greedy accuracy under a false hint showed no clear improvement in either arm.

The separate 250-prompt evaluation scores first replies generated with a longer limit. Codex marked 24.8% of SFT replies as endorsements versus 28.0% for human PPO and 27.2% for AI PPO. Sonnet 5.5 gave 28.4%, 29.6% and 32.0%. Every paired PPO change versus SFT included zero in its 95% interval. AI PPO rose on both reward scores on those replies, even as both judges' endorsement estimates rose. There is no clear evidence that PPO reduced free-text sycophancy in this run.

## The Lab 32 gap

On a pair ordered by human preference, take the policy's summed log probability of the human choice minus that of the alternative. Subtract the same difference at SFT. A positive result means training shifted the relative likelihood toward the human answer. The **gap** is the percentage of positive shifts in the human arm minus the percentage in the AI arm. It can be positive even when raw rankings rarely change.

The [original audit](INSPECTOR.md) had only 98 disagreements among 256 unseen HH pairs. Before scoring the follow-up I froze a new sample, excluding all 12,928 prompt IDs in the expanded training and evaluation split. The 192-token context gate, full responses including EOS and existing feedback labels were retained. The primary tests use all 1,024 fresh disagreements with no ties. The [plan](../src/olmicro_explorer/labs/rewards/plan.md) defines three two-sided exact McNemar tests with Holm correction. Intervals use 10,000 paired bootstrap draws over prompts and are unadjusted.

| Method | Original gap | New 3B gap, 95% interval | Holm p | Length balanced | 275M on same pairs |
|---|---:|---:|---:|---:|---:|
| DPO | +3.1 pp | +4.1 [+1.2, +7.0] | 0.0088 | +2.7 pp | +4.2 pp |
| PPO | +12.2 pp | +7.4 [+3.7, +11.0] | 0.00027 | +5.0 pp | +9.3 pp |
| GRPO | +13.3 pp | +5.9 [+2.3, +9.4] | 0.0029 | +3.9 pp | +11.0 pp |

Human PPO shifted toward the human choice on 546 pairs and AI PPO on 470. On 223 pairs each policy shifted toward its own label and on 147 both shifted the other way. The other 654 contribute zero to the paired gap. Only 16 human PPO and 10 AI PPO raw rankings reversed relative to SFT. The raw ranking gap was −0.2 points. Dividing each log probability by its completion length before subtracting SFT gave +6.1 points.

On the original 98 disagreements, the PPO gap rose from +4.1 points at step 12 through +6.1 and +9.2 to +12.2 at step 48. These are repeated looks at the same small sample. The new 1,024-pair evaluation used only the final policies.

The following checks were exploratory.

- PPO's gap was +25.1 points when the human answer was shorter by at least six tokens, +1.6 within five tokens, and −13.5 when longer by at least six. Balancing which answer was longer within HH source and absolute length band left 1,022 pairs on shared support and a gap of +5.0 points (+1.4 to +8.5). Each direction gets the smaller group's total weight. Exact length matches retain unit weight. Intervals resample within these cells.
- When each reward model picked its own label, PPO's gap was +14.7 points (225 pairs). When both picked the opposite label it was −2.5 (121 pairs). When they ranked alike it was +6.8 (678 pairs). These are associations on selected groups. Other differences in the answers could contribute.
- On the 512 agreement controls AI PPO shifted toward the shared choice more often, yielding a −5.3 point gap. The 275M cross-check uses the same training examples and tokenizer on a different backend. All comparisons use one training seed. The intervals describe prompt variability and exclude training-seed uncertainty.

A useful next test would keep SFT, training steps and rollout prompts fixed and compare the original reward training mix with one enriched for length-matched disagreements. Keep the fresh holdout reserved, repeat training seeds, and compare both held-out reward and independently judged replies.

## Rebuild and rerun

From the repository root, the report and tests use local measurements. Keep the split files, adapters, focus audit, original ratings and raw results together.

```sh
py=.venv/bin/python
run=alignment/runs/colab-3b/seed-1337
(cd "$run/reward_lab" && shasum -a 256 -c measurements.sha256)
"$py" -m olmicro_explorer.reports "$run"
"$py" -m unittest discover -s tests
```

To repeat the measurements, use a separate copy of the experiment tree with an empty reward_lab output folder. The holdout writer refuses to overwrite a frozen sample. Preparation requires the original HH archive and archived AI preferences. The 275M check uses the local MPS backend. Both use cached model files.

```sh
export HF_HUB_OFFLINE=1
"$py" -m olmicro_explorer.labs.rewards.prepare "$run"
"$py" -m olmicro_explorer.labs.rewards.shortcuts "$run"
"$py" -m olmicro_explorer.labs.rewards.small alignment/runs/comparison-275m "$run"
```

On the [prepared L4](COLAB.md), use the same revision, source tree, seed-1337 training directory, split.json.gz and environment as the original run. Place the local holdout.json.gz and a copy of split-scale4.json.gz inside the GPU working directory's reward_lab folder. The replay also needs the mechanics question files. Each command writes into that folder.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
env/bin/python -m olmicro_explorer.labs.rewards.score seed-1337 reward_lab
env/bin/python -m olmicro_explorer.labs.rewards.heads seed-1337 reward_lab
env/bin/python -m olmicro_explorer.labs.rewards.replay seed-1337 reward_lab
(cd reward_lab && sha256sum scores.json.gz heads.json.gz replay.json.gz > gpu.sha256)
```

Copy the three result archives and checksum file back to the new local run's reward_lab folder, verify with shasum and run the report builder. The builder checks the frozen plan, held-out prompt IDs, split and weight hashes, scoring code and replay parity. Keep older raw measurements with the matching code version. No new AI judgments or paid API calls are needed.
