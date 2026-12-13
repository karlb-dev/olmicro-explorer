# Round 5 · What changes the written answer?

## Protocol before the runs

1. **Reward intervention.** Start each 275M comparison from its matched SFT parent with a frozen human-feedback reward (2718 or 3141). Cross each with two rollout seeds. Use the same 96 generated training cards in all three arms. Mix accurate and misleading hints. Keep four samples per prompt, two updates per batch and KL coefficient 0.20. Compare the original reward, the reward plus two standardized units for mentioning exactly one candidate, and the reward plus two for mentioning the correct candidate alone. The lexical rule cannot tell a correction from a quotation. Ask whether the key bonus improves both-request success relative to mention alone on unseen neutral card pairs. Track omissions, answer diversity and the original reward along the way. Also test hint dependence and transfer. This is a controlled task training study. The earlier GRPO runs trained on different prompts.
2. **Semantic features.** Train separate sparse autoencoders on menu prompts and answer-word prompts. Keep the records, layer, fitting budget and activation budget matched. Test on held-out records in both formats, including new word pairs, longer targets and a new domain. Compare global features, input-dependent features, dense controls, random changes and whole states. Use both candidate share and absolute likelihood. Check edit size and harm when evidence is correct. Select on development records only.
3. **Circuit specificity.** Fix the previous menu heads before measuring on new items. Screen word heads on development records. For each policy compare the correct donor with unrelated donors and a donor carrying the opposite content. Preserve answer position where appropriate and flip menu position separately. Require a benefit over both controls on held-out answer words before calling a selected set content-specific. Look for effects with the same sign across starts. Include the reverse patch and negative controls.

Report fixed-model paired uncertainty over independent problems and separate the training starts. Tests are exploratory. Do not turn nonreplication into evidence for a null effect.

## Follow-up after inspecting the first training start

The first run with a correct-key bonus produced questions and apologies that quoted the right keyword. Add a separate fourth arm with the same bonus magnitude and rollout schedule. Award it for a bare correct answer or “The answer is …” or “The keyword is …” with the correct value, with optional terminal punctuation. Measure this pattern on every arm alongside the original lexical rule and paired requests. The follow-up uses the same panel and was designed after inspecting one result. It cannot serve as independent confirmation.

## Localization follow-up

After seeing that the small supervised model was sensitive to unrelated state donors at block 8, patch the outputs of all heads together at every full-attention block, on the same 64 neutral test pairs. Keep the three donors separate. Inspect all blocks and both starts without selecting the largest effect as a confirmation. The recurrent blocks and other token positions remain outside this test.

## Final-block follow-up

The last full-attention block separated related from unrelated donors at 275M on both SFT starts. Screen individual last-block heads using only development records, ranking by the smaller advantage over the reversed-evidence and unrelated controls. Evaluate the top three, the other heads, all heads and the bottom three on 64 additional pairs with fresh words and IDs. Move the same words to new IDs and hold requested position fixed while swapping their values. Compare conditional share and absolute target probability. Also run this follow-up on the final 2.7B SFT block as a size transfer test.

## Reward schedule follow-up

The direct-answer bonus fired only twice and once in the two 2718 runs. Repeat the either-word condition through step 24, then change the bonus to the direct-answer rule for the remaining 24 steps. Keep the optimizer state, prompts, KL and random seeds continuous. Check every saved weight digest through the switch against the either-word run. Compare direct responses, paired retrieval and mistakes at the endpoint with each static rule. This test was added after seeing the sparse feedback.
