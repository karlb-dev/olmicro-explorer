"""Paired offline training, reward fitting, and on-policy alignment."""

from functools import partial

import torch
import torch.nn.functional as F

from ..evaluation.probes import write_json
from ..models import scoring
from ..models.lora import Update
from .loops import Reward
from .objectives import clipped, dpo, gae, kl_estimate, standardize

LABELS = ("human", "ai")


def length(x):
    return len(x.prompt) + max(len(x.win), len(x.lose))


def gap(scores):
    win, lose = scores.reshape(-1, 2).unbind(1)
    return win - lose


@torch.no_grad()
def reference_scores(model, examples, cfg):
    result = {}
    for group in scoring.batches(examples, cfg.batch, length):
        key = tuple(x.pid for x in group)
        result[key] = gap(scoring.sequence_logps(model, scoring.comparisons(group)))
    return result


def preference(model, examples, cfg, log, *, label, reference=None, head=None, capture=None):
    is_dpo = head is None
    opt = Update(model, cfg.dpo_lr if is_dpo else cfg.rm_lr, head)
    for epoch in range(cfg.dpo_epochs if is_dpo else cfg.rm_epochs):
        for i, group in enumerate(
            scoring.batches(examples, cfg.batch, length, cfg.seed + epoch)
        ):
            key = tuple(x.pid for x in group)
            sign = torch.tensor(
                [1 if label == "human" or x.agrees else -1 for x in group],
                device=model.device,
            )
            pairs = scoring.comparisons(group)
            if is_dpo:
                scores = scoring.sequence_logps(model, pairs)
                current = gap(scores)
                if capture is not None:
                    capture(
                        pair_logps=scores.detach().reshape(-1, 2).tolist(),
                        sft_gap=reference[key].tolist(),
                        orientation=sign.tolist(),
                    )
                margin = sign * (current - reference[key])
                if epoch == i == 0 and margin.abs().max().item() > 1e-4:
                    raise RuntimeError("Initial policy and SFT scores differ")
                loss = dpo(sign * current, sign * reference[key], cfg.dpo_beta).mean()
            else:
                margin = sign * gap(scoring.rewards(model, pairs, head))
                loss = -F.logsigmoid(margin).mean()
            loss.backward()
            log(
                epoch=epoch,
                grad_norm=opt.step(),
                loss=loss.item(),
                margin=margin.detach().mean().item(),
                accuracy=(margin.detach() > 0).float().mean().item(),
                pids=key,
            )


@torch.no_grad()
def calibrate(model, examples, cfg, head):
    values = torch.cat(
        [
            scoring.rewards(model, scoring.comparisons(g), head)
            for g in scoring.batches(examples[:128], cfg.batch, length)
        ]
    )
    if not torch.isfinite(values).all() or values.std(unbiased=False) < 1e-6:
        raise RuntimeError("Invalid fitted reward scores")
    return Reward(
        model.snapshot(),
        head.requires_grad_(False),
        values.mean().item(),
        values.std(unbiased=False).item(),
    )


def compare(root, model, splits, probes, cfg, through, fit):
    sft = model.snapshot()
    if any(not (root / ("dpo_" + label) / "trained.json").exists() for label in LABELS):
        print("Scoring DPO pairs with frozen SFT", flush=True)
        reference = reference_scores(model, splits["dpo"], cfg)
        for label in LABELS:
            model.restore(sft)
            fit(
                root,
                "dpo_" + label,
                model,
                partial(
                    preference,
                    model,
                    splits["dpo"],
                    cfg,
                    label=label,
                    reference=reference,
                ),
            )
        del reference
    # The replication branches share exactly the historical training code.
    # A large-model repeat stops after DPO. A small-model repeat also fits
    # one human reward model and GRPO, without training unrelated policies.
    replicate = through in ("replicate-dpo", "replicate-small")
    labels = {"replicate-dpo": (), "replicate-small": ("human",)}.get(through, LABELS)
    fitted = {}
    for label in labels:
        model.restore(sft)
        head = model.head()
        stage = "reward_" + label
        fit(
            root,
            stage,
            model,
            partial(preference, model, splits["rm"], cfg, label=label, head=head),
            head,
        )
        reward = calibrate(model, splits["rm"], cfg, head)
        write_json(
            root / stage / "scale.json",
            {"center": reward.center, "scale": reward.scale},
        )
        fitted[label] = reward
    if through == "offline":
        return
    for method in (("grpo",) if replicate else ("ppo", "grpo")):
        for label in labels:
            model.restore(sft)
            critic = model.head() if method == "ppo" else None
            fit(
                root,
                method + "_" + label,
                model,
                partial(
                    online,
                    model,
                    splits["rl"],
                    cfg,
                    reference=sft,
                    reward=fitted[label],
                    critic=critic,
                ),
                critic,
            )
    if replicate or through == "eval":
        from ..evaluation.held_out import review

        review(root, model, splits["eval"], probes, cfg, ready_only=replicate)


@torch.no_grad()
def rollout(model, prompts, reference, reward, critic, cfg, *, sampler=None, reward_transform=None):
    # A saved-action sampler lets the reward lab reconstruct intermediate policies.
    sample = scoring.sample if sampler is None else sampler
    answers = sample(model, prompts, cfg.group, cfg.tokens)
    pairs = list(
        zip([p for p in prompts for _ in range(cfg.group)], answers, strict=True)
    )
    sizes = [len(a) for a in answers]
    old, values = scoring.scores(model, pairs, critic)
    with model.frozen(reference):
        ref, _ = scoring.scores(model, pairs)
    with model.frozen(reward.weights):
        scores = (
            scoring.rewards(model, pairs, reward.head) - reward.center
        ) / reward.scale
    if reward_transform is not None:
        scores = reward_transform(pairs, scores)
    if critic is None:
        # One independently centered group of returns per prompt.
        group_scores = scores.reshape(len(prompts), cfg.group)
        normalized = (
            group_scores - group_scores.mean(1, keepdim=True)
        ) / group_scores.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)
        adv = torch.cat(
            [s.expand(n) for s, n in zip(normalized.flatten(), sizes, strict=True)]
        )
        targets = None
    else:
        trajectories = [
            gae(x, y, v, s, cfg.kl)
            for x, y, v, s in zip(
                old.split(sizes),
                ref.split(sizes),
                values.split(sizes),
                scores,
                strict=True,
            )
        ]
        adv = standardize(torch.cat([row[0] for row in trajectories]))
        targets = torch.cat([row[1] for row in trajectories])
    return pairs, old, ref, adv, targets, scores


def online(model, examples, cfg, log, *, reference, reward, critic, sampler=None, schedule=None, capture=None, reward_transform=None):
    opt = Update(model, cfg.rl_lr, critic)
    if schedule is None:
        schedule = scoring.batches(examples, cfg.rl_batch, lambda x: len(x.prompt), cfg.seed)
    for batch, group in enumerate(schedule):
        torch.manual_seed(cfg.seed + batch)
        pairs, old, ref, adv, targets, scores = rollout(
            model, [x.prompt for x in group], reference, reward, critic, cfg, sampler=sampler,
            reward_transform=reward_transform,
        )
        sizes = [len(a) for _, a in pairs]
        for epoch in range(cfg.updates):
            if capture is None:
                lp, v = scoring.scores(model, pairs, critic)
            else:
                lp, v = scoring.scores(model, pairs, critic, capture=capture)
                capture(
                    logps=lp.detach().tolist(),
                    previous=old.tolist(),
                    reference=ref.tolist(),
                    advantage=adv.tolist(),
                )
            if epoch == 0 and (lp.detach() - old).abs().max().item() > 1e-4:
                raise RuntimeError("Old log probabilities differ before first update")
            if batch == epoch == 0 and (old - ref).abs().max().item() > 1e-4:
                raise RuntimeError("Initial rollout differs from SFT")
            if critic is None:
                # GRPO averages the per-token surrogate within each completion first.
                actors = []
                fracs = []
                kls = []
                for current, before, a, baseline in zip(
                    lp.split(sizes),
                    old.split(sizes),
                    adv.split(sizes),
                    ref.split(sizes),
                    strict=True,
                ):
                    actor, fraction = clipped(current, before, a)
                    actors.append(actor)
                    fracs.append(fraction)
                    kls.append(kl_estimate(current, baseline))
                actor = torch.stack(actors).mean()
                fraction = torch.stack(fracs).mean()
                kl = torch.stack(kls).mean()
                loss = actor + cfg.kl * kl
            else:
                actor, fraction = clipped(lp, old, adv)
                kl = kl_estimate(lp.detach(), ref)
                loss = actor + 0.5 * F.mse_loss(v, targets)
            loss.backward()
            log(
                batch=batch,
                epoch=epoch,
                grad_norm=opt.step(),
                loss=loss.item(),
                actor=actor.item(),
                clip_fraction=fraction.item(),
                kl=kl.item(),
                mean_reward=scores.mean().item(),
                rewards=scores.tolist(),
                lengths=sizes,
                eos=sum(a[-1] == model.eos for _, a in pairs),
                pids=[x.pid for x in group],
                **({"rollouts": [a for _, a in pairs]} if epoch == 0 else {}),
            )
