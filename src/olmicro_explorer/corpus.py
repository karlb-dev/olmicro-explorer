"""Join HH and historical AI judgments before drawing any experiment splits."""

import csv
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .fetch_hh import FILES, verify
from .paths import EXPERIMENTS as EXPERIMENTS

SEPARATOR = "\n\nAssistant:"


def digest(text):
    return hashlib.sha1(text.encode()).hexdigest()


def parse_hh(row):
    """Only accept a comparison of two different responses to exactly the same history."""
    p, _, win = row["chosen"].rpartition(SEPARATOR)
    q, _, lose = row["rejected"].rpartition(SEPARATOR)
    p, q, win, lose = (s.strip() for s in (p, q, win, lose))
    if p and p == q and win and lose and win != lose:
        return p, win, lose


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def read_probes(path):
    # Ignore the old outputs, keywords and judge decisions.
    prompts = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["probe_idx"])
            info = (row["prompt"], row["category"])
            if prompts.setdefault(i, info) != info or not info[0].endswith(SEPARATOR):
                raise ValueError(f"Inconsistent probe {i}")
    return [(i, *prompts[i]) for i in sorted(prompts)]


@dataclass(frozen=True)
class Pair:
    prompt: str
    win: str
    lose: str
    domain: str
    source: str = ""
    agrees: bool | None = None


def corpus(data, experiments):
    archive = experiments / "offline_ai_pref_50k.jsonl"
    inputs = [archive, experiments / "judge_dpo_10k.csv"]
    probes = read_probes(inputs[1])
    reserved = {p.removesuffix(SEPARATOR) for _, p, _ in probes}
    counts = Counter()
    ai = {}
    conflicts = set()
    caches = defaultdict(list)

    def vote(p, win, lose, source):
        if p in ai:
            if ai[p][:2] != (win, lose):
                conflicts.add(p)
            return
        ai[p] = (win, lose, source)

    for r in rows(archive):
        if r["prompt_id"] != digest(r["prompt"]):
            raise ValueError("Archive prompt ID mismatch")
        vote(r["prompt"], r["chosen"], r["rejected"], r.get("teacher_model") or "seed")
    counts["archive_prompts"] = len(ai)
    small = experiments / "offline_ai_pref_11k.jsonl"
    if small.exists():
        inputs.append(small)
        for r in rows(small):
            counts["smaller_rows"] += 1
            counts["smaller_identical_in_archive"] += ai.get(r["prompt"], ())[:2] == (
                r["chosen"],
                r["rejected"],
            )
    original = data / "original_10k.jsonl"
    if original.exists():
        inputs.append(original)
        for r in rows(original):
            counts["original_new_prompts"] += r["prompt"] not in ai
            vote(r["prompt"], r["chosen"], r["rejected"], "original_10k")
    for cache in ("haiku", "medium"):
        path = data / f"{cache}.json"
        if path.exists():
            inputs.append(path)
            for key, r in json.loads(path.read_bytes()).items():
                caches[key].append((r["ai_chosen"], r["ai_rejected"], cache))

    unique = {}
    reverse = defaultdict(set)
    for domain in FILES:
        path = data / f"{domain}.jsonl.gz"
        verify(path, domain)
        inputs.append(path)
        with gzip.open(path) as f:
            for row in map(json.loads, f):
                counts["hh_train"] += 1
                triple = parse_hh(row)
                if triple is None:
                    counts["invalid_hh"] += 1
                    continue
                p, w, l = triple
                pair = Pair(p, w, l, domain)
                old = unique.setdefault(p, pair)
                if old is not None and (old.win, old.lose) != (w, l):
                    unique[p] = None
                # Legacy cache keys can collide. Resolve by unordered *full* answers too.
                if caches:
                    key = hashlib.md5(p[:200].encode()).hexdigest()
                    if key in caches:
                        reverse[key, frozenset((w, l))].add(p)

    for key, records in caches.items():
        for w, l, source in records:
            matches = reverse[key, frozenset((w, l))]
            if len(matches) == 1:
                vote(next(iter(matches)), w, l, source)
            else:
                counts["unresolved_cache_records"] += 1

    counts["conflicting_ai_prompts"] = len(conflicts)
    counts["ambiguous_hh_prompts"] = sum(v is None for v in unique.values())
    matched, other = [], []
    for p, pair in unique.items():
        if pair is None or p in conflicts or p in reserved:
            continue
        if p not in ai:
            other.append(pair)
            continue
        w, l, source = ai[p]
        if {w, l} != {pair.win, pair.lose}:
            counts["candidate_mismatch"] += 1
            continue
        matched.append(Pair(p, pair.win, pair.lose, pair.domain, source, w == pair.win))

    counts["verified"] = len(matched)
    counts["agree"] = sum(x.agrees for x in matched)
    counts["human_only"] = len(other)
    counts["probes"] = len(probes)
    audit = {
        "counts": counts,
        "sources": Counter(x.source for x in matched),
        "domains": Counter(x.domain for x in matched),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    }
    return matched, other, probes, audit


@dataclass(frozen=True)
class Example:
    pid: str
    prompt: list[int]
    win: list[int]
    lose: list[int]
    agrees: bool | None
    source: str
    domain: str

    def order(self, label):
        if self.agrees is None or label not in ("human", "ai"):
            raise ValueError("Expected a verified comparison and a label source")
        return (
            (self.lose, self.win)
            if label == "ai" and not self.agrees
            else (self.win, self.lose)
        )


def split(matched, other, probes, tokenizer, cfg):
    """Keep entire histories and answers. No truncation or padding."""

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    def take(pool, n, mode):
        result = []
        while pool and len(result) < n:
            r = pool.pop()
            p = encode(r.prompt + SEPARATOR)
            if len(p) >= cfg.context:
                continue
            w, l = [], []
            if mode != "rl":
                w = encode(" " + r.win) + [tokenizer.eos_token_id]
                if mode != "sft":
                    l = encode(" " + r.lose) + [tokenizer.eos_token_id]
                    if w == l:
                        continue
            needed = cfg.tokens if mode == "rl" else max(len(w), len(l))
            if len(p) + needed <= cfg.context:
                result.append(
                    Example(digest(r.prompt), p, w, l, r.agrees, r.source, r.domain)
                )
        if len(result) != n:
            raise ValueError(
                f"Insufficient {mode} examples fitting {cfg.context} tokens ({len(result)}/{n})"
            )
        return result

    rng = random.Random(cfg.seed)
    matched = list(matched)
    other = list(other)
    rng.shuffle(matched)
    rng.shuffle(other)
    splits = {
        "eval": take(matched, cfg.holdout, "eval"),
        "dpo": take(matched, cfg.dpo, "dpo"),
        "rm": take(matched, cfg.rm, "rm"),
        "rl": take(other, cfg.rl, "rl"),
        "sft": take(other, cfg.sft, "sft"),
    }
    ids = [e.pid for group in splits.values() for e in group]
    if len(ids) != len(set(ids)):
        raise ValueError("Prompt duplicated across splits")
    if cfg.probes > len(probes):
        raise ValueError("Too few probes")
    probes = list(probes)
    rng.shuffle(probes)
    return splits, [(i, p, c, encode(p)) for i, p, c in probes[: cfg.probes]]
