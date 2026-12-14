"""Olmicro Explorer: post-training experiments on small Olmicro models and the app that explains them.

models      frozen backbone, LoRA adapters, batched scoring and activation hooks
data        HH preference data, the matched corpus and frozen splits
training    SFT, DPO, reward models, PPO and GRPO
evaluation  held-out accuracy, probes, first-token shifts and reward cross-checks
review      blind reviews, a second LLM judge and agreement
reports     offline pages for a saved run
labs        follow-up experiments, one folder per question
explorer    the app: live server, static export and web UI
runtime     Colab and Drive support
files       digests, JSON, gzip JSON and CSV shared by every lab
stats       paired bootstrap estimates
"""
