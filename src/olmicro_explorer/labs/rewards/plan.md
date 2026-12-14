# Reward study plan

Use the existing seed 1337 3B weights. Hold out a separate sample of 1,024 pairs with conflicting human and AI labels and 512 agreement controls, randomly drawn within stratum from the same verified sources. Exclude all prompt IDs in the expanded split, including the original evaluation and every training arm. Preserve the 192-token gate. Seed 321337. Neither model scores nor domain enter selection. Never pool these two strata to estimate population accuracy.

Primary outcome on the fresh disagreements, separately for DPO, PPO and GRPO, is the difference in fractions shifting toward the human choice under human versus AI training, as in the original 98 pairs. Score the signed change in summed completion log likelihood ratio relative to SFT, including EOS. Exclude pairs with an exact zero in either margin from this paired contrast. Test aligned versus reversed discordances using the two-sided exact McNemar test with Holm adjustment for these three fresh contrasts. Use paired percentile intervals over prompts. This is replication over examples, with the same trained policies.

Secondary checks include agreement controls, domain, length, length-normalized margins, raw likelihood, response style, reward model rankings, and cases where reward models make opposing predictions. These are exploratory. Show ties and small cells. No new labels, no outcome-dependent model selection.

Compare saved reward models and frozen SFT readouts trained on nested subsets of the reward pool. Reconstruct PPO updates from logged trajectories, frozen SFT and fitted rewards. Evaluate fixed prompts along the way, check parity with the original policies and distinguish sampled rewards from answer quality. Do not use new evaluation prompts to train anything.
