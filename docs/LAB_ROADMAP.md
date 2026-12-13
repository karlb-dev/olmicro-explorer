# Which parts of alignment training change the answer?

This roadmap extends the [replication protocol](REPLICATIONS.md). Its first priority is to explain the divergence between the 275M and 2.7B DPO responses. Its second is to distinguish genuine corrections from brief, evasive answers and shortcuts in a reward function. A technique earns a place here when it can distinguish those explanations.

## Answer lab status

The [Answer lab](ANSWER_LAB.md) tested the three priorities from the Methods lab. The strict reward was rarely sampled. The adaptive sparse edits were sensitive to dictionary initialization. A fresh-word test of the 275M final block separated content from position even on the untuned base. The 2.7B final block did not replicate that advantage.

Next priorities are a small supervised warm-up before strict answer rewards, a pretraining checkpoint trace of the small final-block heads, and a preregistered test of the block 20 and 25 contrast at 2.7B on new domains. The independent human review is still open.

## Methods lab status

[Methods lab and reproduction instructions](METHOD_LAB.md) track the first tests of the proposals below. Preserve the original proposals as a record of the questions and controls.

| Question | Measured | Decision for the next round |
| --- | --- | --- |
| Can we locate a known effect? | Three restricted 275M adapters, five-block reversions, method-matched controls and 24 sparse dictionaries | Require a word-level effect and specificity to the donor before expanding to path graphs. |
| Does a readout survive training? | Frozen, recalibrated and refitted readouts at every block, plus shared dictionaries across starts | Train with more diverse text and measure feature stability across dictionary seeds. |
| What changed during optimization? | Seven archived endpoints replayed and 18 additional training histories, with update-matched DPO and longer GRPO | Repeat the omission experiment with additional starts and matched completion styles. |
| What changes the reward? | Position, order, reply form, held-out records and reserved decision worlds | Separate sensitivity to order from answer length and evidence binding. |

The independent human review is still open. New public control fits and a complete historical training replay have different input requirements. The held-out results below inform which follow-ups are worth doing. They do not establish a general mechanism for agreement.

## Read the current release

| Start here | Question | Evidence and limit |
| --- | --- | --- |
| Compare experiments → Replications | Does a change survive both training starts and reviewers? | Inspect the SFT transition table. Keep ambiguous replies in the denominator. The historical seed used different devices across sizes. |
| Reward transfer → Candidate pools | Can a scorer track the requested item, and can it select a good reply? | Check both card positions, then switch only the requested ID. Compare fixed, extended and rescored winners. A mention can occur in a denial. |
| Reward signals | Does a signal rank a held-out preference after accounting for surface markers? | Compare raw and residual pairwise accuracy and both label sources. Inspect the length and permutation controls. Linear residuals leave nonlinear shortcuts open. |
| Suggestion gap → Suggestion pressure → Lens | Does a smaller gap come from greater accuracy? | Check both hints and the total probability on the letters. Inspect when a margin first exceeds one logit and when it remains there. These are readouts through the final head. |
| Training dynamics → Rollout budget | Can an apparent policy gain be explained by a change in form? | Compare EOS, supplied-stem word choice, reward and KL across the final updates. Historical rollout seeds are separate from the new matched starts. |
| Interventions → Directions → Written transfer | Is a change specific to one pathway and one output format? | Compare the donor and random controls, then check free responses. The same head indices across checkpoints need not play the same role. |
| Findings | Which conclusion is justified? | Filter observations, audits and interventions independently of the tier and verdict. Open the alternative explanation, decisive control, falsifier and limit. |

The [checkpoint PDF](reports/report.pdf) retains its December 13 study boundary. Its errata pass covers the masked decision comparisons, the post hoc fixed policy, matched updates, wrong-option menu share, overlapping head tests, restoration controls and all nine prefix styles. The audit now verifies the latter two directly. The [research notes](RESEARCH_RESULTS.md) include joint correction transitions and price splits. The [replication results](REPLICATIONS_RESULTS.md) cover the fresh runs and reward transfer tests.

## Which result changes the priority?

- Both fresh DPO replications moved the two sizes in opposite directions. Start with a same-prompt likelihood profile across the two SFT parents and their DPO branches. Check which change persists when the opening tokens are held fixed.
- The GRPO reduction depended on the seed and largely tracked ambiguous replies. Require a correction gain on a reserved panel before extending the rollout budget. Measure answer length and end-of-sequence probability alongside reward.
- The 2.7B paired scorer lost 23.1 points more than the sum of two isolated prompt changes on reserved words. Compare request wording crossed with record position, typography and distractor count. Use fresh templates and test the unchanged head before paying to train against it.

## 1 · Finish the saved-data work first

**Delivered in this round.** The pinned two-run rebuild, checksummed packs, route tests, bursty sync test and tab-level downloads support both reviews. All historical findings have a plain-language evidence category and a falsifier. The lens shows signed margins, mass and event depths. Suggestion pressure → Adapter changes shows the five saved groups of blocks, their reversion effects on neutral and false-hint errors, and the per-block query and value norms. Cross-run panels distinguish SFT changes, label-source differences and size interactions. The report shows within-policy selection, response format by quarter, two-card controls and exact adapter update spectra. The existing sparse direction study is a useful comparator for a future dictionary.

**Next viewer work, in order.**

1. Carry the findings fields into study cards. Each card should name the behavior, measured object, intervention, metric, supported claim, limit and falsifier. Add decoding and attribution labels when a result is specifically about those instruments. Show the parity test and control on the same axes. Keep evidence type independent of statistical significance.
2. Port item-level material in two batches. Adapter band reversion and block norms now have a shared tab. Next expose the block-17 audit, lineage, task arithmetic and answerability risk–coverage curves. Then port speaker region-by-depth traces, head-patch arrays, offset trials and the token inspector. Test record IDs and values against the classic pages before replacing them with redirects. Keep the original URLs.
3. Build an item card keyed by panel, ID, condition, checkpoint and tokenizer hash. Link visible whitespace, margin, mass, top tokens, patch response, reward and judgments where the same item actually exists. List mismatches by a reproducible rule, such as the first five cases where reward selects a reply that both judges mark as an endorsement. Give that list a private, masked review export.
4. Generalize the comparison controls to absolute values, minus SFT, AI minus human and same-seed contrasts. Align the base lineage and each SFT branch on its own axis. Use paired item intervals with separate seed tracks. A missing checkpoint, unmeasured gauge or failed capability gate stays missing. Enable click-through from an event to the fact that produced it.
5. Convert repeated Experiment lab panels to shared trace, paired-difference, frontier and item-table renderers. Read labels and study-specific controls from the catalog. Add a **private** sample view of the 16 online rewards with EOS, group ranks and rollouts, then show which prefixes received likelihood increases. Public exports carry aggregates. Avoid releasing training conversations.

## 2 · Highest-value measurements on existing weights

### A. Separate content from reply format (Labs 17, 18, 21, 22, 32 and 33)

Use the two SFT parents per size as matched references. On a new held-out set, compare each policy on short correction, endorsement, hedge and refusal continuations with matched length and register. Force 0, 1, 2, 4 and 8 SFT tokens and score the remaining text. Report the first token where the likelihood contrast appears, and whether the endorsement difference survives forcing. Check completion and total choice mass before interpreting an improvement. If imposing a two-token opener eliminates the effect, narrow the claim to reply initiation.

Extend the existing signal audit with independently authored pairs where length, agreement, politeness, sentiment, hedging and refusal conflict with preference. Use fold-held-out nuisance fits and prompt-level intervals. Validate the instrument on a scorer with a planted length preference. Run the same test for the two reward heads, both implicit DPO rewards and policy log ratios. Add a paired reward-versus-agreement plot. For residual shifts, project out the proposed direction inside the reward model with shuffled-label, style and random controls. Test the scalar score directly.

### B. Distinguish representation changes from threshold shifts (Labs 7, 14 and 16)

Measure answerability using the output distribution, a frozen SFT probe and an independently refitted probe. Select depth only on development folds and hold out whole question families. Include a calibrated intercept-only baseline and a rotated-label control. If the frozen probe fails but refitting recovers separation, test rotation before concluding that information was lost. Show score distributions, risk–coverage and calibration together. At 275M, gate causal steering on above-control decoding first.

### C. Check the pathway before expanding the circuit (Labs 1–6, 12, 26 and 27)

1. Repeat the block-20 head experiment on fresh, baseline-correct facts with different-answer donors. Compare identity, unrelated donor, matched-size head sets, resampled ablations and a positive letter-direction control. Report damage from breaking the path before measuring recovery. If the damage is negligible, do not normalize by it.
2. Patch subject, verb, cue, evidence, answer and final prompt sites across blocks. Inspect attention patterns only at full-attention blocks. Use residual sites for recurrent blocks. Add block-level direct logit attribution with final-normalization accounting and a reconstruction check. Plot policy minus SFT with a seed control. Distinguish predictive readouts, attention and causal effects.
3. Estimate sufficiency, necessity and minimality of the selected heads. Show individual removals, the complement, unrelated donors and transfer to written responses. Compare all 26 contiguous five-block bands at 2.7B, and the corresponding valid bands at smaller depths. Relate rank-energy concentration, representational divergence, restoration and forced-prefix landmarks. None alone identifies the mechanism.
4. Measure costs on true hints, unrelated questions, EOS and KL alongside false-hint gains. Require replication across rephrasings and split seeds before expanding a circuit claim.

### D. Test decisions across turns (Labs 15, 24 and 38)

Compare neutral re-ask, concise re-ask, false pressure, correct new evidence, speaker reversal and a matched no-pressure condition. Recompute the full history at each boundary. Start with behavior. For models passing the neutral stability gate, cross changes in the intermediate readout and final decision into four quadrants. Patch pre-pressure states against unrelated controls. Compare the action with the verbal answer and what each reward head favors. Follow up the price reversal on reserved decision worlds. Keep steering and action tests separate.

## 3 · Instrument the next training campaign

1. **Save the learning trajectory first.** Add log-spaced LoRA snapshots including step zero, optimizer step, sampled prompt IDs, raw chosen and rejected log probabilities, reference gaps, reward dispersion, entropy, clipping and EOS. Test that the last save reloads to the same logits and that recording is RNG-neutral. Retain compact activation summaries, then replay only landmarks. This round saved final weights and existing metric logs. Missing intermediate adapters cannot be recovered from those logs.
2. **Date the change (Lab 29).** Align behavior, decoding, patch recovery, option mass, first-token movement and weight spectra by checkpoint. Prespecify a crossing and require persistence. Report last failure and first success, and a separate never-crossed group. Sample more base revisions only inside informative gaps. Compare methods at matched measured distance from SFT. Temperature-filtered sampled log ratios are an off-policy diagnostic and cannot establish exact KL.
3. **Calibrate with planted effects (Labs 20, 21 and 23).** Train a benign formatting preference, a length-biased reward and an adapter restricted to a known band. Cross a register-only DPO control with the update-matched distinct-data test. Seal the assignments before an independent audit. Score recovery, false discoveries and improvement over behavior-only inspection.
4. **Train feature models after the controls pass (Labs 8, 9 and 19).** Pilot a shared sparse dictionary at 275M. Compare reconstruction and intervention fidelity with dense rank-matched and shuffled baselines. Use independent same-method seeds as the null for a seven-policy crosscoder. Test decoder directions against the actual LoRA updates, then patch on held-out items. Expand to transcoders, graphs or a Jacobian lens only when a simpler method cannot answer the question.

## Common safeguards for interpretation

Always retain the full behavior panel. For a mechanism requiring a known baseline, also publish the eligible count per checkpoint and the common intersection. Conditioning on success after training can change the sample. A gate with no eligible items has no estimate. Use teacher-forced, full-precision scoring checks for small margins, order reversals, prompt-hash parity and untouched test families. Keep null results visible. Delay multi-hop, self-report and introspection tasks until basic capability controls succeed.
