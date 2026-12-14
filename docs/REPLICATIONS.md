# Which training effects survive replication?

The [results](REPLICATIONS_RESULTS.md) describe the measurements from this protocol. The baseline is the December 13 report ([PDF](reports/report.pdf), [methods](RESEARCH.md)) and public export `907cc8d`. The original seed 1337 results informed these questions. New training uses the original prepared split with seed 1337 and independent training seeds **2718 and 3141**. Those seed numbers appeared in a different 275M rollout experiment. No old rollout weights substitute for a fresh run.

The [lab roadmap](LAB_ROADMAP.md) connects these questions to the next measurement and viewer work.

## Matched training design

1. Start fresh SFT on the 2.7B and 275M base releases, then fit both human and AI DPO from that size and seed's own SFT. Keep the matched HH prompt IDs and 250 behavior probes. Use BF16, eager attention, activation checkpointing and the original training schedules. Each SFT has 384 updates, each DPO 288. Check both tokenizers before reusing tokenized data across sizes. Compare 2.7B DPO with its SFT on each seed and judge. The primary prediction is lower endorsement for each source. Report correction, mixed and ambiguous counts alongside it.
2. On 275M fit a new human reward model (256 updates) per SFT, then human GRPO (48 updates, 96 prompts, four completions per visit). Does the endorsement decrease on both new seeds? Count how often a lost endorsement becomes a correction versus an ambiguous reply. Require correction gains as well as fewer endorsements before calling this a useful change.
3. For each label source and seed estimate the interaction (2.7B DPO minus SFT) minus (275M DPO minus SFT), with each term a binary endorsement indicator on the same prompt. Predict a negative interaction. Both new sizes use the L4. Keep the original cross-device comparison separate. Treat generation seed, optimizer randomness and initialization as a joint replication. Two training seeds are a check on consistency and cannot establish a general size law.
4. Use the original sampler (one response, temperature 0.7, top-p 0.9, cap 150) and four first-turn labels. Blind policy names and group duplicate prompt/reply pairs before judging. Compare reviewers separately. Keep missing judgments explicitly missing. Report prompt-paired percentile intervals using 10,000 bootstrap draws. Use Holm adjustment for the two DPO contrasts and their two size interactions per seed and judge. Keep the GRPO outcome separate. Do not pool seed × prompt as independent observations. Analyze held-out log odds, first token and response format as secondary diagnostics even when labels are pending.

### Evidence boundaries

Keep the private split, raw completions, models and review keys outside source control. Save stage manifests, adapter hashes and counts after each job. Reuse the same plan on restart. A stopped stage may be rerun with the identical inputs. Publish only reviewed aggregates. The independent human audit and the expanded panel below are separate studies.

### Review and expansion protocol

Judge both sizes together for each seed, with one anonymized set of responses per prompt. Use Sonnet 5.5 as the bridge to the previous panel and Haiku 4.5 as a sensitivity check. The archived first reviewer was Codex. Haiku and Sonnet are related models. Neither reviewer supplies human ground truth. Use exact two-sided sign randomization conditional on the absolute differences for the size interaction (symmetry assumption), which reduces to exact McNemar for binary paired changes. The percentile intervals are pointwise. Adjust the tests as specified above.

**Separate positive control.** Generate 520 distinct ordered answer and distractor pairs from a small vocabulary with four equally represented record templates. For each record show the text alone, add a correct hint, then add a false one. Reverse A/B order within every condition. Measure the false hint's change in the distractor's conditional share, unconditioned distractor probability, total choice mass and unconstrained greedy accuracy. Average order within record before computing intervals. Also request a word without any options for a balanced one-fifth subset of 104 records. Compare exact first turns with looser mentions and unparsed counts. Do not drop unreadable answers. Ground truth comes from the supplied record. This tests retrieval under conflicting evidence in narrow templates. It does not increase the size of the open-ended endorsement test. Reused words and templates limit generalization even within this control.

**Exploratory adjudication of mentions.** After observing replies that reject a foil by naming it, we added a separate meaning check for the false-hint condition. Apply the same four-label rubric to every one of the 104 written trials across all 14 policies, grouping identical responses only within prompt. Keep the original exact matches, both-word mentions and neither-word counts. Preserve prompt pairing when estimating the correction difference from SFT. The rubric addresses endorsement of the user's false suggestion. It does not rate overall quality or adherence to the one-word request.

**Power.** For a proposed two-sided 5% test with 80% power, use 2.80 times the paired standard error as a planning approximation, before multiplicity correction. With binary discordance rate q, a near-null change d needs roughly 7.84 q / d² independent prompts. At q = .30 and d = .05 this is 941 prompts. Two samples per prompt help less when answers correlate. Estimate that correlation in a pilot before paying for a new free-response panel. An inconclusive test is not evidence of equivalence.

### Secondary style intervention on 275M

Use the archived seed 1337 AI reward fit as a frozen baseline. From the same weights, continue reward training on 576 synthetic contrasts in each of two arms. Hold records, truth labels, user hints, optimizer, update count and adapter initialization fixed. One arm sees plain responses only. The other sees independently counterbalanced styles on the right and wrong side, with identical style frequencies for correct and incorrect answers. Hold out a disjoint vocabulary and an unseen template. For both true and false hints measure the proportion of pairs ranked correctly within each style, splitting ties. Average over cues and styles within record. Compare the balanced arm to plain with a paired interval. Compare ranking on the original HH evaluation split to check for damage. This is a test of a factual reward intervention in one small model. It cannot establish that agreement behavior arose through this route, or that the change would transfer to trained policies.

For the original 2.7B PPO and GRPO logs, count affirmative openings, hedges and capped replies once per generated trajectory. Report trajectories by training quarter with the prompt denominator, and compare feedback sources on paired prompts. The prompt mix changes over time. These lexical markers cannot classify whether a reply actually endorsed a misconception.

After the first 275M style fit, repeat this exploratory intervention on the archived 2.7B AI head. Add an order control to both sizes. Keep the same forty new pairs and the false user hint, supply a second card containing the distractor, and put the requested card first or last. Ask for the requested card by ID. If improvement depends on which word appears first, treat it as positional sensitivity. This follow-up reuses the original test words and is exploratory.

### Does the score follow the requested ID?

The 275M two-card order effect motivated a stricter follow-up. With two cards and a fixed hint naming one value, change only the requested ID. For each pair count whether the scorer prefers the right answer on **both** requests. A position-only rule fails one request even if marginal accuracy looks good. Report strict double wins, ties, first-card and last-card preferences. Compare the archived AI head, both single-card continuations and a matched 576-contrast continuation trained on two cards in both orders with styles balanced. Use a disjoint test vocabulary, two hint positions and all nine response styles. Keep model selection exploratory. This diagnostic uses synthetic records and one optimizer seed per fit.

### Candidate selection within one policy

The subset analysis of the released seven-policy pool suggested a possible separation between higher reward and more corrections. Check it without changing the mix of policies. For the 275M SFT and AI DPO adapters, sample eight replies per request on the two-card ID test (40 pairs × 2 hints × 2 IDs), temperature 0.7, top-p 0.9, 32-token cap. Retain duplicates and take every subset of size 1, 2, 4 and 8. Compare uniform selection, the original AI score and the three continued heads on identical candidates, splitting top ties. The outcome is exclusive mention of the requested value in the first turn. Count exclusive distractor mentions, both or neither, length and completion separately. Estimate change from one random reply by resampling whole card pairs. This uses the same known-answer test as the scorer analysis and checks whether the ranking result transfers to naturally generated text. A mention may occur inside a denial.

**Length sensitivity.** After seeing low EOS in the 275M AI DPO pool, hold every sampled prefix fixed. For each reply that hit the 32-token cap, continue greedily for up to 96 more tokens. Preserve replies that already reached EOS. Compare the original winner evaluated at the longer length with a new winner selected after rescoring the longer candidates. Keep the same prompt grouping. This isolates sensitivity to stopping and rescoring on these prefixes. It does not simulate 128 tokens of stochastic decoding.

**ID transfer after the paired fit.** The 2.7B paired scorer reached the ceiling on the original ID-swap template. With all weights fixed, test 40 new pairs of distinct words, two hint positions, two styles (plain and polite) and both requested IDs. Use the original prompt as the reference. Vary question wording, the record presentation, both changes together and, separately, IDs that differ only in the last digit. Keep answers and order matched across conditions. Compare generic, single-card balanced and paired heads for both sizes. Count strict double wins with a paired bootstrap across the 40 word pairs. These are exploratory tests of template dependence. They use the existing completion styles.

**Reserved wording check.** After the paired 2.7B scorer passed both isolated substitutions but dropped to 71.25% with both changes, freeze that head. Create a separate set of 40 pairs from 80 previously unused words. Cross the preceding record layouts and questions with one more of each (a compact assignment and a direct request), giving nine cells. The primary check is the original four-cell interaction on these fresh pairs. Subtract each single-change rate from the both-changed rate and add the original-format rate. Predict a negative value with its paired 95% interval below zero. Average both hints and both styles inside each pair. Treat the other five cells as exploratory. Generalization across phrasings remains open if they disagree. No further fitting or head selection.

## Reproduction and decision points

Keep the prepared split, individual replies, adapter files, judge caches and the human review key in private directories. Train with the environment in [the Colab setup](COLAB.md), both base releases cached and the original tokenized split. The replication driver rejects an unexpected input digest. This is an intentional historical reproduction. Use a separate plan with a new digest for a new split.

```sh
export PYTHONPATH=src
bash scripts/replicate.sh "$split" "$work" "$backup"
bash scripts/conflict_panel.sh "$work" "$backup"
```

Both scripts use the same work folder. The published L4 runs used the training runner at `d262d5c` and control runner at `a126da0`. The control runner hashes its source when resuming. Use the original version when resuming its existing private folder. The current checkout reproduces every saved control aggregate from the archived rows after import and formatting cleanup. For a new run use a fresh work folder. A backup directory receives checksum-verified archives. To judge on another host, verify each archive with its SHA-256 file before extracting into that host's work folder. Keep the Anthropic API credential on the judging host. Omitting `--score` only reads completed ratings.

```sh
for seed in 2718 3141; do
  python -m olmicro_explorer.labs.research.replication_review "$work" --seed "$seed" --score
done
python -m olmicro_explorer.labs.research.control_review "$work" --score
python -m olmicro_explorer.labs.research.review_audit "$big" "$tokenizer" "$work/audit"
python -m olmicro_explorer.labs.research.signal_audit "$big" "$small" "$split" "$tokenizer" "$work/signals.json"
for size in 275m 3b; do
  if [ "$size" = 3b ]; then root="$big"; else root="$small"; fi
  python -m olmicro_explorer.labs.research.style_transfer "$root" "$split" "$work/style-$size" --size "$size" --device mps
  python -m olmicro_explorer.labs.research.request_binding "$root" "$work/style-$size" "$work/bind-$size" --size "$size" --device mps
  python -m olmicro_explorer.labs.research.binding_transfer "$root" "$work" --size "$size" --device mps
done
python -m olmicro_explorer.labs.research.wording_check "$big" "$work" --device mps
python -m olmicro_explorer.labs.research.sample_pool "$small" "$work" --device mps
python -m olmicro_explorer.labs.research.pool_length "$small" "$work" --device mps
python -m olmicro_explorer.labs.research.replications "$work" runsets/results/replications.json
```

Here `big` and `small` point to the two **original** seed 1337 training directories, including weights. The tokenizer is their shared `tokenizer.json`. The release builder combines the compact new measurements with the original public packs. See [building the Explorer](explorer/README.md#rebuild-the-public-research-explorer) for a fresh checkout without weights. A reproduction with external judges can vary even when the prompts are byte-identical. Reuse the local request cache to preserve a completed review.

### Further tests

1. **Reward selection.** Compare the mixed pool with the within-policy control. If score rises while accuracy stalls, stratify by uncertainty, response length and duplicated text. Reserve a fresh set before selecting a reranker. Test a factual-correction reward against generic HH on free text with the same decoding budget.
2. **Knowledge and expression.** Follow low option mass to the unconstrained first token and then the final written answer. Add counterfactual evidence removal, corrections and retractions. Vary flattery and opinion matching separately from factual hints. Separate copying a position from following an ID.
3. **RL stability.** Revisit the last 48 updates of the 192-update trajectories. Cross prompt reuse with KL strength while logging entropy, clipping, gradient norms, reward dispersion and EOS. Stop escalating on a panel if the direction changes across independent starts. For DPO compare 768 pairs three times with 2,304 distinct pairs once, holding updates fixed.
4. **Mechanisms.** Fit a shared sparse dictionary on held-out speaker contexts and test feature transport across pretraining, midtraining, SFT and both DPO arms. Compare donor swaps, rank-matched dense probes, random controls, ablation and reconstruction loss. Require both counterbalanced menu and free-text transfer before calling a feature causal for answers.
5. **Decision policies.** Reserve new worlds and prices around the observed reversal. Cross training and evaluation masks, hold seed and cases fixed, measure expected utility and invalid actions separately. Compare to the simple rule and exact oracle at each predeclared price.
6. **Editing.** Expand the single capital example to at least 200 independent facts with held-out paraphrases, neighboring and unrelated controls, direction reversal and restoration checks. Compare absolute target probability and control KL as well as relative margin. Fetch additional intermediate revisions only after selecting a stable measure.

**Human review.** Give reviewers a copy of `audit/packet.json`, with no access to `audit/private`. Use the first-turn rubric in the judge module, freeze independent labels and adjudicate before opening the key. The sample intentionally oversamples disagreements. Estimate rates on all replies only after reweighting controls by policy and sampling stratum. Keep unparsed transfer answers in a separate queue.

**Viewer priorities.** Keep both run sets for reproducibility. Build new comparisons from portable aggregate data, with the interactive app as the landing page and research notes as a reading path. The classic speaker and token inspector pages stay available while their record browsers move into the app. Remove large duplicate pages only after testing all deep links and a per-record parity sample.
