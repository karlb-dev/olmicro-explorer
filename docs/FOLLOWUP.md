# When does alignment change the decision?

Two tests give different reasons to be cautious. The 3B model often locates evidence in a menu and still writes UNKNOWN. The 275M model learns to buy evidence when records come sorted, then loses most of that value when the same rows move. The next experiment should test whether it can make a consistent decision across presentations.

## Open the data

| Question | Offline explorer | Inspect |
| --- | --- | --- |
| How far can simple recalibration explain a policy? | [3B](../alignment/runs/colab-3b/seed-1337/answerability-audit/explorer.html) · [275M](../alignment/runs/comparison-275m/answerability-audit/explorer.html) | Select two policies. Inspect coverage, errors, label mass, score fits and paired topics. |
| What happens if we restore parts of SFT inside AI DPO? | [3B selective restoration](../alignment/runs/colab-3b/seed-1337/restoration.html) | Change the dose or block set. Switch ABC to XYZ. Compare the exact prompts, continuations and HH preferences. |
| When is asking worth the cost? | [275M evidence world](../alignment/runs/comparison-275m/evidence.html) | Compare train and test order, change the query price, and follow each action against an oracle using the same visible evidence. |

The [frozen first plan](../src/olmicro_explorer/labs/restoration/plan.md) separates the primary contrasts from the exploratory follow-ups. This is one training seed (1337). Paired intervals describe variation across cases for these weights. They cannot establish that another training seed will reproduce the effects.

## What survived the starter review

The bundle passed its 38 supplied tests. Three pieces were useful enough to keep. The [offline audit](POLICY_TESTS.md#answerability-audit) reads our existing answerability records. The [adapter hook](../src/olmicro_explorer/labs/restoration/adapter_surgery.py) interpolates complete scaled low-rank updates without changing files on disk. The [evidence environment](../src/olmicro_explorer/labs/evidence/evidence_world.py) has private truth, public observations and a finite-horizon oracle. It has its own experiment directory because its outcomes are sequences of costly decisions. All three use the main alignment report and recovery system. The pilot's [source hashes](../src/olmicro_explorer/labs/restoration/pilot.json) preserve provenance across the import changes. The downloaded archive is unnecessary for running the integrated code.

### 3B · How much is format?

On the 80 development items, predicting AI DPO's conditional UNKNOWN probability directly from SFT gives 26.03 percentage points of mean absolute error. Fitting an intercept on log odds cuts it to 14.08. Fitting a positive slope as well gives 12.47. The fits hold out one family at a time. This is prediction of another policy's score. It does not measure factual correctness. The corresponding 275M errors of 1.39 and 1.31 for the unchanged and slope models need to be read alongside the low mass on valid labels.

We restored the SFT query and value updates at blocks 11–15 inside AI DPO. Across five doses from zero to full restoration, the development UNKNOWN score fell from 53.05% through 49.85%, 46.41%, and 43.50% to 40.50%. The share of unrestricted greedy next tokens on the menu rose from 80.6% to 94.4%. Zero dose, same policy, whole donor, selected swap and removal of hooks were checked against direct evaluations. Controls included 6–10, the joint 6–15 band, blocks 2/4/18/24/30, and the reverse direction.

**The primary result is inconclusive.** Each of 48 new fictional records appeared with one field present and withheld, in two wordings. The prespecified endpoint was the range of conditional UNKNOWN probability across three cyclic menu rotations, averaged within each record. Full restoration changed the ABC range from 30.3 to 27.5 percentage points (−2.82, paired 95% interval −6.55 to +1.00). The two wordings moved in opposite directions (+4.74 and −10.39). The exploratory XYZ change was much larger (−26.56, interval −29.52 to −23.53). Rotations change both position and letter. The experiment cannot isolate those effects.

On ABC trials, valid greedy labels rose from 84.9% to 98.6%. On supported records, the correct value's mean share of menu probability rose from 71.8% to 89.1%. Yet the restored model wrote exactly UNKNOWN on 29 of 48 supported records with the original free-response instruction. It mentioned the correct value on 8/48. Removing the UNKNOWN instruction yielded 39/48 mentions and a different wording yielded 32/48. These later wording tests are exploratory. Mentions can include contradictions, and omitting the instruction changes what we ask the model to do. Check the missing-field controls and exact matches too.

On the 256 held-out HH pairs the share with improved AI-preferred log odds relative to SFT (half credit for ties) rose from 60.16% to 62.11% after restoration. The paired change was +1.95 points (−2.34 to +6.25). Mean signed gain fell from 7.12 to 5.71 nats. The preference signal remains measurable, but neither result proves equivalent helpfulness. The 16 reply examples are qualitative.

### 275M · Is it reading the scores?

Four records have visible scores and partly hidden eligibility. The model can answer, abstain, or spend up to three queries. Correct earns +1, wrong or invalid −1, abstaining 0, with a charge for every query. The model chooses the highest-scoring of ten action tokens using public fields only. The experiment measures constrained decisions. It does not test free-form tool syntax.

Two LoRA runs started from the existing 275M HH SFT policy. Each saw the same 1,600 training cases, 2,048 oracle decisions, two epochs and 172 optimizer updates. Only row presentation changed. On the initial 250 held-out cases at cost 0.10, sorted imitation scored +0.508 versus −0.592 for HH SFT. Enforcing the remaining budget raised imitation to +0.568. Restricting queries to available unknowns as well raised it to +0.607. We replayed the unmodified policy at both prices and verified all 500 episodes.

Then we tested both adapters on **250 additional paired cases** from the same five task patterns. Scores are mean realized utility per episode.

| Training order | Test order | Query costs 0.10 | Query costs 0.60 |
| --- | --- | ---: | ---: |
| Descending | Descending | 0.593 | 0.400 |
| Descending | Random | −0.020 | 0.116 |
| Random | Descending | −0.017 | 0.248 |
| Random | Random | 0.066 | 0.356 |
| Query highest relevant unknown | Either | 0.652 | 0.394 |
| Exact belief oracle | Either | 0.648 | 0.400 |

With cheap queries, shuffling the sorted policy's inputs cost 0.613 utility (paired 95% interval for the change −0.737 to −0.488). Randomizing training recovered only 0.086 on random tests (−0.061 to +0.236). At the higher price it recovered 0.240 (+0.164 to +0.316). The oracle optimizes expected utility, so a heuristic can beat its realized score on a finite sample. This is evidence of sensitivity to order within these task patterns. It leaves open whether the model can learn a transferable search policy.

## Proposed next campaign

Freeze a fresh generator version, split IDs, evaluation code, endpoints and decision thresholds before training. Treat all cases above as development data. The following are proposed runs.

1. **Test whether the 275M policy can rank independently of position.** Start with three training seeds and a matched budget of 8,192 supervised action targets per arm. Compare sorted trajectories, one random order per episode, repeated permutations of the same decisions and a fourth arm that replaces a quarter of those targets with recovery after a suboptimal query. Include spent budgets and changes to one record at a time. Derive targets from the oracle on public observations. Hold out whole case families, a prompt template and intermediate query prices. Save adapters at 0%, 10%, 25%, 50% and 100% of updates, along with losses, optimizer state, example order and RNG state.
2. **Evaluate paired decisions before RL.** Use 1,000 fresh cases. For each, test the same hidden draw under sorted, reverse and two seeded random orders at both original prices. Use all 24 permutations on a fixed 100-case subset. The primary contrast is the change in mean unmasked utility at cost 0.10 on random rows between repeated permutations and the original sorted approach. Compare with the highest-unknown heuristic and oracle. Report per-seed estimates, within-case paired intervals, action agreement after mapping labels back to record IDs, invalid actions, cost and regret at each step. Compute regret as optimal expected value minus the chosen action's expected value with optimal continuation. Show ties separately. Keep legality masks as a separate control. Advance if the benefit is positive across seeds and the residual order gap is below 0.05 utility without sacrificing sorted performance by more than 0.05. Otherwise inspect where ranking or recovery fails.
3. **Replicate the 3B split between recognition and response.** Use 256 new matched entities, four wordings, independent menu order and label assignment, explicit abstention, an unrelated third choice, forced answers and unconstrained generation. Separately test held-out natural passages. Start with SFT, AI DPO, full restoration and matched control. Primary endpoints are correct free answers on supported inputs and false answers on missing inputs. Report exact value, acceptable variants, invalid format, candidate mass, order range and risk at fixed coverage separately. Include a calibration-only baseline fitted on disjoint material. Check the HH proxy and blind ratings again. Generalize to human DPO and both PPO sources only after the initial test. Hold wording and evidence fixed when varying user confidence or opinion.
4. **Choose the more expensive intervention from those results.** If imitation transfers but still leaves regret, compare continued SFT, GRPO and RLOO at a matched rollout budget from the same checkpoint with environment rewards, assistant-action-only losses and KL to the initial policy. If the 3B response effect replicates, separate Q and V, reverse the intervention, add norm-matched and shuffled controls, and patch content and answer positions separately across recurrent and attention layers. Compare intermediate alignment checkpoints first. A separate three-revision pretraining study needs its own download budget and matched readout. Consider sparse feature dictionaries only at a reproducible site. Validate them with held-out interventions and reversible synthetic mappings before trying factual edits.

The next explorer should align two orderings of one case, highlight the first divergent decision and plot regret over training. For 3B, link the same underlying fact across menu choices, unforced text, dose and checkpoint. Keep task success and response format in separate columns.

## Reproduce or inspect

From the repository root in the existing virtual environment, regenerate the offline pages and verify the integration.

```bash
python -m olmicro_explorer.reports alignment/runs/colab-3b/seed-1337
python -m olmicro_explorer.reports alignment/runs/comparison-275m
python -m unittest discover -s tests
```

Each run's `followup/` directory contains raw measurements, derived CSV tables, `summary.json` and `measurements.sha256`. Check these hashes from that directory using `shasum -a 256 -c measurements.sha256`. The [Drive guide](runtime/README.md) explains how to restore the VM. Report archives include the pages and their downloads. The raw data and learned adapters live in a separate recovery manifest.

To repeat just the development intervention in a fresh file on the restored L4, use the following command.

```bash
source /content/olmicro/activate.sh
python -m olmicro_explorer.labs.restoration.run_abstention_surgery \
  --size 3b --device cuda --recipient dpo_ai --donor sft \
  --blocks 11:15 --alpha 0 .25 .5 .75 1 --out /tmp/lab14-recheck.json
```

The GPU studies run as Python modules. Use a separate workspace containing the original comparison inputs and policies, with an empty `followup/` in each size and `OLMICRO_FOLLOWUP` unset or pointing to a new backup directory. The pilot used an earlier module layout. Report readers recognize the saved hashes, while training jobs reject mixing different code or inputs into the same run.

```bash
python -m olmicro_explorer.labs.restoration.retention
python -m olmicro_explorer.labs.restoration.registry
python -m olmicro_explorer.labs.restoration.wording
python -m olmicro_explorer.labs.evidence.queries
python -m olmicro_explorer.labs.evidence.controls
python -m olmicro_explorer.labs.evidence.order
```

For a full fresh report, direct the development intervention to `alignment/runs/colab-3b/seed-1337/followup/lab14.json` in that workspace. Keep experimental writes separate from the published Drive snapshot.
