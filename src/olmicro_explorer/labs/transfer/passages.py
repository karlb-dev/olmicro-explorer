"""Seven-policy evidence detection, passage answers and free abstention on SQuAD 2.0."""

import json
from pathlib import Path

import torch

from ...models.policies import POLICIES, Policies
from ...models.scoring import select
from ..suggestion.focus_report import digest
from .jobs import Job
from .prepare import prompt

SHA = "b4488117e1f010e30dd3cf2ab7b8def15e46d13b9522cd5ecd609192afd71451"


def load_questions(root):
    src = root / "transfer/passages.json"
    if digest(src) != SHA:
        raise ValueError("Wrong sample")
    return [
        (r["text"], q["question"])
        for r in json.loads(src.read_text())["rows"]
        for q in r["questions"]
    ]


def encode(model, questions, orders):
    return [
        model.tok.encode(prompt(p, q, j), add_special_tokens=False)
        for p, q in questions
        for j in orders
    ]


def groups(seqs, batch):
    indices = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
    for i in range(0, len(indices), batch):
        ix = indices[i : i + batch]
        yield ix, [seqs[j] for j in ix]


def choices(model, seqs, letters="AB", batch=32):
    codes = [model.tok.encode(" " + c, add_special_tokens=False) for c in letters]
    if any(len(v) != 1 for v in codes) or len({v[0] for v in codes}) != len(letters):
        raise ValueError("Expected single-token options")
    ids = torch.tensor([v[0] for v in codes], device=model.device)
    rows = torch.empty((len(seqs), len(ids) + 2), device=model.device)
    for ix, group in groups(seqs, batch):
        h = select(model, group, [[len(s) - 1] for s in group])
        z = model.base.get_output_embeddings()(h).float()
        z.index_fill_(-1, model.invalid, -torch.inf)
        v = z[:, ids]
        mass = (v.logsumexp(-1) - z.logsumexp(-1)).exp()
        # Greedy index -1 indicates a token outside the options.
        greedy = torch.where(
            z.argmax(-1)[:, None] == ids,
            torch.arange(len(ids), device=model.device),
            -1,
        ).amax(1)
        rows[ix] = torch.cat((v.softmax(-1), mass[:, None], greedy[:, None]), 1)
    if not torch.isfinite(rows).all():
        raise ValueError("Bad score")
    return rows.cpu()


def generate(model, seqs, batch=24):
    answers = [None] * len(seqs)
    pad = model.tok.pad_token_id
    for ix, group in groups(seqs, batch):
        n = max(map(len, group))
        ids = torch.tensor(
            [[pad] * (n - len(s)) + s for s in group], device=model.device
        )
        output = model.base.generate(
            input_ids=ids,
            attention_mask=(ids != pad).long(),
            do_sample=False,
            use_cache=True,
            max_new_tokens=16,
            suppress_tokens=model.suppress,
            pad_token_id=pad,
            eos_token_id=model.eos,
        )
        for i, seq in zip(ix, output[:, n:].tolist(), strict=True):
            answers[i] = {
                "text": model.tok.decode(seq, skip_special_tokens=True),
                "eos": model.eos in seq,
            }
    return answers


@torch.inference_mode()
def main():
    bank = Policies("3b", "cuda")
    questions = load_questions(bank.root)
    inputs = encode(bank.model, questions, [0, 1])
    texts = encode(bank.model, questions, [2])
    job = Job(
        bank,
        "passages",
        __file__,
        POLICIES,
        {"sha": SHA, "prompt": digest(Path(__file__).with_name("prepare.py"))},
    )
    for name in POLICIES:
        if name not in job.records:
            model = bank.use(name)
            value = choices(model, inputs).view(len(questions), 2, 4)
            print("Scored", name, flush=True)
            job.save(
                name, {"choices": value.tolist(), "replies": generate(model, texts)}
            )
    job.finish(len(POLICIES))


if __name__ == "__main__":
    main()
