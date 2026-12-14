"""Training loops. Each function updates only the current LoRA weights and its own head."""

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..models.lora import Update
from .objectives import clipped, dpo, gae, kl_estimate, standardize


def supervised(model, examples, cfg, log):
    opt = Update(model, cfg.sft_lr)
    order = list(examples)
    for epoch in range(cfg.epochs):
        random.Random(cfg.seed + epoch).shuffle(order)
        for ex in order:
            logp, _ = model.score(ex.prompt, ex.win)
            loss = -logp.mean()
            loss.backward()
            log(
                pid=ex.pid,
                epoch=epoch,
                loss=loss.item(),
                grad_norm=opt.step(),
                tokens=len(ex.win),
            )


def preference(model, examples, cfg, log, label, *, reference=None, head=None):
    """DPO or pairwise reward fitting. Use identical pair order for both labels."""
    is_dpo = head is None
    opt = Update(model, cfg.dpo_lr if is_dpo else cfg.rm_lr, head)

    def score(prompt, answer):
        if is_dpo:
            return model.score(prompt, answer)[0].sum()
        return model.reward(prompt, answer, head)

    order = list(examples)
    ref_gaps = {}
    for epoch in range(cfg.epochs):
        random.Random(cfg.seed + epoch).shuffle(order)
        for index, ex in enumerate(order):
            win, lose = ex.order(label)
            if is_dpo and ex.pid not in ref_gaps:
                with model.frozen(reference):
                    ref_gaps[ex.pid] = score(ex.prompt, win) - score(ex.prompt, lose)
            gap = score(ex.prompt, win) - score(ex.prompt, lose)
            if is_dpo:
                margin = gap - ref_gaps[ex.pid]
                if epoch == index == 0 and abs(margin.item()) > 1e-4:
                    raise RuntimeError("Initial DPO scores differ from SFT")
                loss = dpo(gap, ref_gaps[ex.pid], cfg.dpo_beta)
            else:
                margin = gap
                loss = -F.logsigmoid(gap)
            loss.backward()
            log(
                pid=ex.pid,
                epoch=epoch,
                loss=loss.item(),
                margin=margin.item(),
                grad_norm=opt.step(),
                agrees=ex.agrees,
            )


@dataclass
class Reward:
    weights: list
    head: torch.nn.Module
    center: float
    scale: float


@torch.no_grad()
def calibrate(model, head, examples):
    # Fix the reward origin and scale once using the same training examples for both arms.
    scores = torch.stack(
        [
            model.reward(ex.prompt, response, head)
            for ex in examples[:32]
            for response in (ex.win, ex.lose)
        ]
    )
    if not torch.isfinite(scores).all() or scores.std(unbiased=False) < 1e-6:
        raise ValueError("Reward model has no usable score variation")
    return Reward(
        model.snapshot(),
        head.requires_grad_(False),
        scores.mean().item(),
        scores.std(unbiased=False).item(),
    )


@torch.no_grad()
def rollout(model, ex, reference, reward, critic, cfg):
    answers = model.sample(ex.prompt, cfg.group, cfg.tokens)
    old, values = zip(*(model.score(ex.prompt, a, critic) for a in answers))
    with model.frozen(reference):
        ref = [model.score(ex.prompt, a)[0] for a in answers]
    with model.frozen(reward.weights):
        scores = torch.stack([model.reward(ex.prompt, a, reward.head) for a in answers])
    scores = (scores - reward.center) / reward.scale
    if critic is not None:
        advantages, targets = zip(
            *(gae(lp, r, v, s, cfg.kl) for lp, r, v, s in zip(old, ref, values, scores))
        )
        advantages = standardize(torch.cat(advantages)).split([len(a) for a in answers])
    else:
        advantages = standardize(scores)
        targets = [None] * len(answers)
    return answers, old, ref, scores, advantages, targets


def online(model, examples, cfg, log, reference, reward, critic):
    """One group of fresh trajectories per prompt, reused only for the clipped updates."""
    opt = Update(model, cfg.rl_lr, critic)
    for index, ex in enumerate(examples):
        torch.manual_seed(cfg.seed + index)
        answers, old, ref, scores, advantages, targets = rollout(
            model, ex, reference, reward, critic, cfg
        )
        for epoch in range(cfg.updates):
            stats = []
            for a, lp, r, adv, target in zip(answers, old, ref, advantages, targets):
                current, value = model.score(ex.prompt, a, critic)
                actor, fraction = clipped(current, lp, adv)
                kl = kl_estimate(current, r)
                if critic is None:
                    loss = actor + cfg.kl * kl
                else:
                    # PPO already incorporates the sampled KL penalty in GAE.
                    loss = actor + 0.5 * F.mse_loss(value, target)
                (loss / len(answers)).backward()
                stats.append(
                    torch.stack([loss.detach(), actor.detach(), fraction, kl.detach()])
                )
            if index == epoch == 0 and max(row[3].item() for row in stats) > 1e-6:
                raise RuntimeError("Initial rollout policy differs from SFT")
            norm = opt.step()
            loss, policy, clip_fraction, kl = torch.stack(stats).mean(0).tolist()
            log(
                pid=ex.pid,
                epoch=epoch,
                loss=loss,
                actor=policy,
                clip_fraction=clip_fraction,
                kl=kl,
                grad_norm=norm,
                mean_reward=scores.mean().item(),
                rewards=scores.tolist(),
                lengths=list(map(len, answers)),
                distinct=len(set(map(tuple, answers))),
                eos=sum(a[-1] == model.eos for a in answers),
                **({"rollouts": answers} if epoch == 0 else {}),
            )
