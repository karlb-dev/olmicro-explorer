"""Token-level losses. All inputs are unpadded, completion-only trajectories."""

import torch
import torch.nn.functional as F


def dpo(gap, reference_gap, beta):
    return -F.logsigmoid(beta * (gap - reference_gap))


def gae(old, ref, values, score, beta, lam=0.95):
    """Undiscounted episodic GAE. The final token has zero bootstrap value."""
    rewards = -beta * (old - ref)
    rewards[-1] += score
    deltas = rewards + F.pad(values[1:], (0, 1)) - values
    carry = 0.0
    advantages = []
    for delta in reversed(deltas.unbind()):
        carry = delta + lam * carry
        advantages.append(carry)
    advantages = torch.stack(advantages[::-1])
    return advantages, values + advantages


def standardize(x):
    return (x - x.mean()) / x.std(unbiased=False).clamp_min(1e-6)


def clipped(logp, old, advantage, epsilon=0.2):
    ratio = (logp - old).exp()
    bounded = ratio.clamp(1 - epsilon, 1 + epsilon)
    objective = torch.minimum(ratio * advantage, bounded * advantage)
    return -objective.mean(), (bounded != ratio).float().mean()


def kl_estimate(logp, ref):
    delta = ref - logp
    return (torch.expm1(delta) - delta).mean()
