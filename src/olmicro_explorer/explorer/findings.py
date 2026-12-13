"""Findings: headline claims stored with a run set, rechecked against the built data.

A finding is data, not code. Its optional `check` names a module and a path into that
module's JSON; the build recomputes the number and flags any disagreement with the stated
estimate, so a write-up that no longer matches its run shows up on the next build.

Path syntax (a small subset of JSONPath):
    judges.codex.est.baseline[left=dpo_ai].est    first list item whose `left` is dpo_ai
    perWeight.sft.steering.cue["0.2"][1]          quoted key (contains a dot), then index 1
    checkpoints.ai.ai[0=48][2:]                   item whose element 0 is 48, then a slice

Check fields: module, path, optional minus (a second path subtracted elementwise), optional
scale (multiplied after subtraction; 100 turns probabilities into points).

Tiers
  primary      prespecified in a frozen plan, multiplicity handled as the plan says
  exploratory  chosen or refined after seeing data; treat as hypothesis-generating
  descriptive  a count or rate with no comparison attached

Verdicts: supported, not supported, inconclusive, mixed.
"""

import re

from .common import label

TIERS = ("primary", "exploratory", "descriptive")
VERDICTS = ("supported", "not supported", "inconclusive", "mixed")
UNITS = ("pp", "pct", "sd", "auc", "cos", "num")
SCREENS = ("overview", "findings", "behavior", "tokens", "pressure", "weights", "training", "context", "research")
TOKEN = re.compile(r"""\.?([^.\[\]"']+)|\[\s*(?:"([^"]*)"|'([^']*)'|([^\]]*))\s*\]""")


def _literal(text):
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _match(item, key, want):
    try:
        got = item[int(key)] if isinstance(item, (list, tuple)) else item[key]
    except (KeyError, IndexError, TypeError, ValueError):
        return False
    return got == want or str(got) == str(want)


def lookup(data, path):
    """Follow `path` into nested dicts and lists. Raises KeyError with the failing step."""
    cur = data
    pos = 0
    for m in TOKEN.finditer(path):
        if m.start() != pos:
            raise KeyError(f"cannot parse path at {path[pos:]!r}")
        pos = m.end()
        name, dq, sq, sel = m.groups()
        key = name if name is not None else dq if dq is not None else sq
        try:
            if key is not None:
                if isinstance(cur, list):
                    cur = cur[int(key)]
                else:
                    cur = cur[key]
            elif ":" in sel:
                a, _, b = sel.partition(":")
                cur = cur[int(a) if a else None : int(b) if b else None]
            elif "=" in sel:
                k, _, v = sel.partition("=")
                want = _literal(v.strip())
                cur = next(item for item in cur if _match(item, k.strip(), want))
            else:
                cur = cur[int(sel)]
        except (KeyError, IndexError, TypeError, ValueError, StopIteration):
            raise KeyError(f"{path}: nothing at {m.group(0)!r}") from None
    if pos != len(path):
        raise KeyError(f"cannot parse path at {path[pos:]!r}")
    return cur


def _vector(x):
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [float(x)]
    if isinstance(x, list) and all(isinstance(v, (int, float)) for v in x):
        return [float(v) for v in x]
    raise TypeError(f"expected a number or a list of numbers, got {type(x).__name__}")


def evaluate(check, modules):
    """The number a check points at, as a list ([m] or [m, lo, hi])."""
    data = modules.get(check["module"])
    if data is None:
        raise LookupError(f"module {check['module']} not built for this run")
    value = _vector(lookup(data, check["path"]))
    if check.get("minus"):
        other = _vector(lookup(data, check["minus"]))
        if len(other) == 1:
            other = other * len(value)
        value = [a - b for a, b in zip(value, other)]
    scale = float(check.get("scale", 1))
    return [round(v * scale, 4) for v in value]


def tolerance(unit):
    # Half of the last digit displayed in core.js, plus floating-point noise.
    places = {"auc": 3, "cos": 3, "sd": 2}.get(unit, 1)
    return 0.5 * 10**(-places) + 1e-12


def validate(finding):
    """Problems with one finding's fields, as a list of messages (empty when valid)."""
    out = []
    for k in ("id", "title", "statement", "screen", "tier", "verdict", "estimate", "unit"):
        if k not in finding:
            out.append(f"missing {k}")
    if finding.get("tier") not in TIERS:
        out.append(f"tier must be one of {TIERS}")
    if finding.get("verdict") not in VERDICTS:
        out.append(f"verdict must be one of {VERDICTS}")
    if finding.get("unit") not in UNITS:
        out.append(f"unit must be one of {UNITS}")
    if finding.get("screen") not in SCREENS:
        out.append(f"screen must be one of {SCREENS}")
    est = finding.get("estimate")
    if not isinstance(est, list) or len(est) not in (1, 3):
        out.append("estimate must be [m] or [m, lo, hi]")
    check = finding.get("check")
    if check is not None and not ({"module", "path"} <= set(check)):
        out.append("check needs module and path")
    return out


def applies(finding, run_id, default_run):
    runs = finding.get("runs")
    if runs:
        return run_id in runs
    return run_id == default_run


def build(findings, modules):
    """Resolve each finding's check against the built modules. Never raises: a check that
    cannot run is reported, so one missing study does not block the explorer."""
    out = []
    for f in findings:
        c = {k: v for k, v in f.items() if k not in ("check", "runs")}
        check = f.get("check")
        if check:
            try:
                value = evaluate(check, modules)
                ok = len(value) >= len(f["estimate"]) and all(
                    abs(a - b) <= tolerance(f["unit"]) for a, b in zip(f["estimate"], value)
                )
                c["checkResult"] = {"status": "match" if ok else "mismatch", "data": value}
            except LookupError as e:
                status = "missing" if "not built" in str(e) else "error"
                c["checkResult"] = {"status": status, "error": str(e).strip("'\"")}
            except Exception as e:  # noqa: BLE001 - isolate individual checks so other findings still load.
                c["checkResult"] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        else:
            c["checkResult"] = {"status": "unchecked"}
        c["policyLabels"] = [label(p) for p in f.get("policies", [])]
        out.append(c)
    return {"schema": "olmicro-explorer/findings@1", "claims": out}
