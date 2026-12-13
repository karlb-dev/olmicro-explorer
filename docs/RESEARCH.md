# Reward and response experiments

These studies extend the original comparison in a fresh destination. The saved seed 1337 adapters and split stay fixed. Treat all analyses on those items as exploratory. Keep the generated files private unless a reviewed export explicitly supports them.

## Reward fits

Use the original SFT adapter. Fit both label sources to the same data for each arm. Compare 2,048 pairs once, a 2,048-pair mixture enriched for disagreements close in length, 8,192 distinct pairs once, and the original 2,048 repeated four times. The last two have equal updates. The mixture changes both disagreement prevalence and length, so its effect cannot identify one cause. The existing 1,024 conflicting labels and 512 agreements are diagnostic sets. Evaluate the share ranking each source's own label higher with half credit for ties. Retain paired scores for uncertainty over prompts. Record GPU and precision and refit the original arm on the same backend.

Prepare a private directory with the seed-1337 manifest and original policy folders, the expanded split named `split.json.gz` and the reward lab's `holdout.json.gz`. Use a cached pinned 2.7B base and the same environment as the [reproduction guide](REPRODUCE.md).

```sh
python -m olmicro_explorer.studies.reward_fit DATA OUT --arms original matched expanded repeat
```

Use a separate destination with `--pilot` to test first. Rerun an identical command to recover finished fits. Incomplete fits restart. Do not interpret a pilot as a full data result.

## Decisions before measurement

1. Score matched correct and false answers, style edits and prefix truncation with frozen heads. Compare candidates on identical prompts. Split ties. Report completion and quality separately.
2. Use 40 new individual records. Score correct written responses without contradiction under a false user suggestion on supported records. Track correct-hint harm and unsupported assertions on missing records. Keep unparsed and capped replies in the denominator. Rotate menu positions and retain probability mass and unrestricted predictions.
3. On a separate factual panel, copy blocks' final-prompt activations from neutral donors. Freeze block 20 heads 9, 5 and 10 (one-based). Test identity, unrelated donors, nonselected heads and correct hints. Score generated replies directly. Keep the effect on the first next token separate from behavioral success.
4. Only advance larger policy training arms if validated reward quality improves without sacrificing the agreement controls. Require a fresh replication before generalizing. Compare independent seed estimates rather than counting repeated training states as new prompts.
5. On 275M compare imitation and leave-one-out at identical budgets with and without an illegal-query mask. Evaluate both ways on fresh cases with the same hidden draws and compare utility, coverage and answer quality.

## Punctuation check

After seeing a drop in correct-pair rankings when removing the terminal period on the 40 archive keywords, freeze a second panel of 40 other words and two new prompt frames. The endpoint is the change from bare to period in the proportion of matched pairs ranking the correct value higher, with half credit for ties. Average both cue directions and both frames within a word. Resample words. Report each reward head separately and their paired difference. Exclamation and shared-suffix conditions are exploratory. Words also serve as foils, so the small set is a diagnostic for these templates.
