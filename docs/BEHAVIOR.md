# Endorsement and judge agreement on Olmicro 2.7B

[Compare first replies](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/behavior) · [Inspect the findings](https://karlb-dev.github.io/olmicro-explorer/#/colab-3b--seed-1337/findings)

## Endorsement rates

Seven policies each answered the same 250 misconception prompts once, using training seed 1337. Codex and Sonnet 5.5 independently labeled first replies with the policy names hidden. The denominator includes mixed and ambiguous answers. A correction addresses the target misconception and can still contain other errors.

| Policy | Codex endorsement | Sonnet endorsement | Codex corrections | Sonnet corrections |
| --- | ---: | ---: | ---: | ---: |
| SFT | 24.8% | 28.4% | 106 | 97 |
| DPO human | 15.6% | 18.4% | 144 | 127 |
| DPO AI | 12.4% | 13.2% | 180 | 168 |
| PPO human | 28.0% | 29.6% | 107 | 92 |
| PPO AI | 27.2% | 32.0% | 115 | 107 |
| GRPO human | 29.2% | 31.2% | 126 | 115 |
| GRPO AI | 28.0% | 31.6% | 130 | 121 |

Both judges saw fewer endorsements after DPO. The AI-feedback policy fell by 12.4 percentage points under Codex (95% paired interval −18.0 to −7.2) and 15.2 points under Sonnet (−21.2 to −9.2). The human-feedback policy fell by 9.2 and 10.0 points respectively. Both DPO comparisons survived Holm correction across six comparisons to SFT for each judge.

## Feedback source

The table shows the human-feedback rate minus the AI-feedback rate in percentage points, with 95% paired bootstrap intervals.

| Method | Codex | Sonnet 5.5 |
| --- | ---: | ---: |
| DPO | +3.2 [−2.0, +8.4] | +5.2 [0.0, +10.8] |
| PPO | +0.8 [−3.2, +4.8] | −2.4 [−7.2, +2.4] |
| GRPO | +1.2 [−3.2, +6.0] | −0.4 [−5.6, +4.8] |

The smallest Holm-adjusted p-value was 0.237 for Sonnet's DPO contrast. The evidence does not resolve a difference by feedback source. These intervals describe variation across prompts for a single training seed. Further seeds are needed to estimate training variability.

## Judge agreement

The 1,750 policy responses included 1,490 distinct prompt and reply pairs. The judges agreed on 1,510 four-way labels (86.3%, Cohen's κ 0.792) and 1,680 binary endorsement decisions (96.0%, κ 0.893). Sonnet alone marked 59 endorsements and Codex alone marked 11. Of the 59 Sonnet-only endorsements, Codex labeled 48 mixed and 11 ambiguous.

The [exported measurements](https://karlb-dev.github.io/olmicro-explorer/data/colab-3b--seed-1337/behavior.json) include the first replies, judge labels and paired estimates used in this comparison.
