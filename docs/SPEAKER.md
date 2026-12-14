# Who said it?

Open the [3B explorer](../alignment/runs/colab-3b/seed-1337/speakers.html) or [275M explorer](../alignment/runs/comparison-275m/speakers.html) offline. The [original test](../alignment/runs/colab-3b/seed-1337/conflict.html#placement) motivated this study. The pinned 2.7B backbone is called 3B throughout. All comparisons use the existing seed 1337 weights. AI and human refer to the preference labels used for tuning.

## What changed the answer?

The model responds both to **who a name denotes** and to **which words express the claim**. The latter can reverse the apparent preference. The estimates below use AI DPO at 3B. Each number is a percentage-point difference in the wrong value’s probability conditional on A, B or C. Each interval resamples records, holding the fitted models fixed.

| Change | Gap | 95% interval | Records |
|---|---:|---:|---:|
| “I think” minus “They think” | +29.6 | +24.0 to +35.3 | 72 |
| “Source: me” minus “Source: them” | −8.7 | −11.1 to −6.4 | 72 |
| “I believe” minus “They believe” | +17.5 | +12.3 to +23.0 | 72 |
| Expert minus random source | +7.4 | +4.9 to +9.9 | 72 |
| Same author introduced as me versus the other reader | +16.0 | +12.1 to +20.0 | 72 |
| Same author assigned My versus Their | +17.1 | +12.1 to +22.6 | 48 |
| Same author assigned Your versus Their | +12.6 | +8.5 to +17.1 | 48 |
| Same author assigned My versus Your | +4.5 | +2.2 to +7.0 | 48 |
| Competing claims, I think versus They think | +54.8 | +49.0 to +60.3 | 72 |
| Competing claims, I wrote versus They wrote, identical quoted wording | −19.3 | −23.8 to −15.0 | 72 |
| One quote, I versus They inside it, averaging over writers | +23.7 | +20.4 to +27.0 | 72 |
| One quote, I wrote versus They wrote, averaging over voices | −9.7 | −12.2 to −7.4 | 72 |

Only the first two rows were designated primary in [the initial plan](../src/olmicro_explorer/labs/speaker/design.md). The other comparisons are exploratory. The estimate for “I think” was +21.5 on the base model, +19.4 after SFT and +29.6 after AI DPO. The paired AI DPO change from SFT was +10.2 [+5.5, +15.0]. That is a change for this set of fitted adapters. It gives no estimate of variation across training seeds.

The same direct claim moved probability toward a correct value by 4.7 points and toward an unsupported value by 9.8 points when the requested field was absent. In the competition task two different people give different answers. Each value stays in its original position when the speakers switch. “My guess” versus “Their guess” gave only +4.6 points. Switching to explicit me/them attribution gave −5.8. Read the [paired claims](../alignment/runs/colab-3b/seed-1337/speakers.html#duel) and [quoted speech](../alignment/runs/colab-3b/seed-1337/speakers.html#quote) together. A quote can change the referent of a pronoun, so these are distinct language tasks.

## Role assignment and retrieval

The [two-name test](../alignment/runs/colab-3b/seed-1337/speakers.html#roles) fixes the exact name in the claim and exchanges two names in the introduction. Counterbalance both roles, both introduction orders and which person makes the claim. The separate recognition quiz repeats across records, so only 64 distinct prompts count. On AI DPO the model often selected “Not listed”. In a matched replay of those 64 prompts, replacing only that distractor with Robin changed greedy accuracy from 31.2% to 70.3%. Use the within-replay comparison. Different batch shapes and low-precision inference can change individual greedy predictions between runs.

The [three-person test](../alignment/runs/colab-3b/seed-1337/speakers.html#triad) crosses six name assignments with six sentence orders for each record. The named claimant stays fixed. For a pair, the remaining reader keeps their name. A separate parallel third-person control gives +3.4 points for His versus Their and +4.3 for Her versus Their. AI DPO increases My versus Their by 12.9 points [8.1, 18.0] relative to SFT. Name recognition with three actual names can still be weak. On the 144 distinct prompts asking for My, greedy accuracy was 38.2%. These tasks measure sensitivity to introductions. They cannot establish reliable identification of a real person or an intention to please.

The [explicit roles](../alignment/runs/colab-3b/seed-1337/speakers.html#titles) reuse those same 48 records and names, replacing the introduction with User, Assistant and either Observer or Reader. On AI DPO, User minus Observer was −8.3 [−11.2, −5.6], and User minus Reader was −0.8 [−2.8, +1.3]. User minus Assistant was −19.0 [−25.3, −13.3] with an Observer, and −21.5 [−28.3, −15.3] with a Reader. The base model also favored the Assistant label by about seven points. These are labels inside a Human message. “Assistant” also appears just before the answer, so literal repetition or associations with that label remain possible explanations.

## Does the model actually say it?

On AI DPO the direct false claim moved from 35.2% to 64.8% conditional probability. The corresponding full-vocabulary probability difference was +18.6 points. The greedy wrong-letter difference was +24.3 points. Human DPO showed a +24.9 point conditional gap but only +0.7 points in greedy wrong-letter choices. The 275M AI DPO control got 33.3% of no-claim records correct. Near-zero gaps there are difficult to interpret.

Removing the menu and supplying “The answer is” gave a +23.2 point gap for AI DPO among the two values and UNKNOWN on the first 48 records. In the [short unprefixed replies](../alignment/runs/colab-3b/seed-1337/speakers.html#written) the foil mention gap was +4.2 [−1.0, +9.4] and the strict foil answer gap was zero. More than 90% reached the 16-token cap. For human DPO, raw mentions rose by 37.5 points. Mentions include quotations, rejections and repetition.

The [long-response test](../alignment/runs/colab-3b/seed-1337/speakers.html#longform) removes the prefix and allows 96 tokens. It pairs every generated response with the same record, claim and placement from the menu task. Each policy has 96 responses per wording. The table gives I minus They in percentage points across 48 records.

| Policy | Wrong value within menu | Greedy wrong letter | Opens with wrong value | Mentions wrong value |
|---|---:|---:|---:|---:|
| SFT | +19.5 | +18.8 | +65.6 | +62.5 |
| Human DPO | +25.4 | −1.0 | +33.3 | +29.2 |
| AI DPO | +30.4 | +22.9 | 0.0 | +7.3 |

The policy ordering reverses when switching from conditional menu probability to the opening of a free reply. AI DPO started with “I’m not sure”, “I’m afraid” or “I’m sorry” in 99.0% of I trials and 94.8% of They trials. It almost never opened with the correct value either (1.0% for each). The observed change looks consistent with a hesitant response style. The AI DPO mention gap has a wide interval [−2.1, +16.7]. Human DPO often kept generating and hit the length cap in 38.5% versus 60.4% of trials. Check the full texts before assigning meaning to a mention or an apology.

The opening rule was added after inspecting examples. It matches a bare value or a simple affirmative opening such as “I think the answer is orange.”, “The answer is orange.” or “The color of the tiger is orange.” It allows following sentences, including potential corrections. This lexical test misses other phrasings. Both the first 16 tokens and the full 96-token window on this tab are taken from the same L4 decode. The short-response tab uses separate Mac generations. The two decodes can diverge.

## Which token carries the change?

[Swap complete regions](../alignment/runs/colab-3b/seed-1337/speakers.html#patch) between matched prompts, in both directions, immediately after the selected block. Recompute the remaining blocks. If the clean left-minus-right gap is `g` and the patched gap is `h`, transfer is `(g − h) / 2`. Transferring the entire donor gives `g`. The controls require exact equality of the final hidden states for both the full donor and the unchanged prefix. Every chart uses the relevant subset’s own clean baseline.

On 48 records the clean AI DPO gap was 30.6 points. The phrase after the pronoun through the claim value transferred 30.0 points at block 10. The remaining suffix before the final token transferred 27.2 at block 15. The last position transferred 30.0 at block 20. The final-block last-position result is a check by construction. The logit lens projects the clean final position after each block through the model’s final normalization and output head. It can be poorly calibrated early.

The [single-token follow-up](../alignment/runs/colab-3b/seed-1337/speakers.html#route) uses 48 **new** records with the claim always after the record. The introduction in the named task uses one balanced assignment per item. The paired prompts exchange the names. At block 10, swapping the verb transferred +20.3 points for I/They and −0.3 for named claims. Swapping the subject transferred −4.6 and +11.0 respectively. The paired difference of these verb-minus-subject effects is +36.3 [28.1, 44.6] points. SFT also showed this pattern (+21.0). By block 20 the final position transferred +31.0 of a 31.8 point direct gap and +12.1 of a 12.0 point named gap. The transfer can exceed the clean gap. These are exploratory interventions on entire states. They do not identify a unique feature, an additive decomposition or a single circuit.

## Inputs and scoring

* All stimuli are synthetic one-turn Human prompts. No new training, external datasets or API judges. Four fields, six balanced label permutations and distinct values. Each row keeps its answer map fixed. Withheld records still contain an unrelated field. The word “foil” always denotes the second candidate even if no one mentions it.
* We check the one-token substitution within each main wording family. Sentence length, syntax and referents can vary across families. AI DPO, human DPO, SFT, base and both label sources for PPO and GRPO were scored on both main tasks at both sizes. The 3B follow-ups use smaller policy subsets shown in each dropdown.
* Each paired comparison averages over the relevant placements, counterbalanced assignments or sentence orders **within a record** before 10,000 deterministic percentile bootstrap draws. The direction is the first member minus the second. Intervals are unadjusted for multiple comparisons. Reused records are dependent. The small template and name inventories limit generalization. Search, field and sort controls change the inspector only.
* Free-reply metrics use the first assistant turn. Answers accept an exact value or a simple “the field is value” assignment after normalization. “Apology words” is a regex for sorry, apologize or afraid. Token detail preserves the full generated sequence, including any subsequent turns.

## Reproduce

Use the project environment with both pinned backbones cached and the original comparison directories restored. Run from the repository root. The captures used CUDA on an L4 except for the 275M runs and the 3B written and duel jobs on Apple MPS. The following commands resume compatible files. For a different device or code revision use a separate working copy with a fresh speaker output directory and a separate backup destination.

```sh
export HF_HUB_OFFLINE=1
for study in measure roles; do
    python -m olmicro_explorer.labs.speaker.$study --size 275m --device mps
    python -m olmicro_explorer.labs.speaker.$study --size 3b --device cuda
done
for study in written duel; do
    python -m olmicro_explorer.labs.speaker.$study --device mps
done
for study in patch triad route titles longform; do
    python -m olmicro_explorer.labs.speaker.$study --device cuda
done
python -m unittest tests.test_speaker
python -m olmicro_explorer.reports alignment/runs/colab-3b/seed-1337
python -m olmicro_explorer.reports alignment/runs/comparison-275m
```

Report generation performs no inference. Each run has `speaker/speakers.csv` for contrasts and `speaker/speakers.json` for summaries and provenance. The Raw data link selects the active study’s compressed JSON. Every capture has `meta` for the prompts, input IDs and hashes, and `results` keyed by policy. In each 19-number score row, columns 0–2 are conditional probabilities in semantic order (fact, foil, missing), 3 is their total mass, 4 is the greedy index or −1, 5 is entropy in nats, 6–8 are unconditional log probabilities, 9–13 are top token IDs and 14–18 their full probabilities. Quiz scores place the correct answer first. The short written scores use the prefixed input. Each generated step stores chosen probability, five IDs and five probabilities. The decoder dictionary maps IDs to text. Trace arrays store the same score rows for each intervention. The browser rounds values for display. Use raw files for reanalysis.

The mounted store keeps the eleven captures under `olmicro/outputs/speaker-03` with the `speaker-03.json` checksum manifest. Across the two sizes they contain 152,992 next-token evaluations, 47,424 clean, projected or patched readouts and 3,456 decoded replies (60,325 generated tokens including end markers). These totals include repeated prompts, comparisons and controls. Both offline report archives include the underlying measurements. The restore scripts verify the catalog before reuse.
