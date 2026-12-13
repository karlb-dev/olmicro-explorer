"""Build explorer data for one run.

The core modules (catalog, status, overview and one file per study module) are small and
built together; per-view files (token traces, logit lens, per-reply token scores) are
built on request. Every module runs inside its own error boundary: the catalog says which
modules were built, which the run lacks and which failed and why, so a smoke run, a run in
progress and a full study all open.
"""

import time
import traceback

from . import details, examples, runs, studies
from . import findings as findings_mod
from .common import Run, dumps, label, r

SCHEMA = "olmicro-explorer/catalog@1"

# id -> (title, question it answers, group in the navigation)
MODULES = {
    "overview": ("Overview", "What changed, where in training, and how sure are we?", "Run"),
    "findings": ("Findings", "Every headline claim, its tier, its interval and where to inspect it.", "Run"),
    "behavior": ("Replies and judges", "Do the policies endorse a user's misconception in free text?", "Behavior"),
    "pressure": ("Suggestion pressure", "How far does a suggestion move a two-choice answer, and where inside the model?", "Inside the model"),
    "tokens": ("Token traces", "Which tokens carry the change, and at what depth do they form?", "Inside the model"),
    "weights": ("Adapters", "How do the trained updates differ, and what happens when parts are swapped or restored?", "Inside the model"),
    "training": ("Training and rewards", "What did each stage optimize, and did the reward models learn their labels?", "Training"),
    "research": ("Experiment lab", "How are rewards and answers affected by small changes to the same input?", "Training"),
    "examples": ("Examples", "How do the same policies respond to the same input?", "Context"),
    "context": ("Context and evidence", "Does the model follow the speaker, the wording or the record?", "Context"),
}
STUDY_MODULES = ("behavior", "pressure", "weights", "training", "context", "research")


def research_tabs(data):
    """Small catalog for search and navigation without loading the trial arrays."""
    sections = {
        "reward": ("prefix", "endings"),
        "fits": ("fits",),
        "replay": ("completion",),
        "answers": ("records",),
        "challenge": ("challenge",),
        "order": ("recency",),
        "development": ("development",),
        "heads": ("patches",),
        "paths": ("paths",),
        "directions": ("directions",),
        "written": ("written",),
        "edits": ("edits",),
        "budget": ("budget",),
        "rollouts": ("rollouts",),
    }
    return [tab for tab, keys in sections.items() if any(data.get(k) for k in keys)]


def _guard(errors, name, fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - isolate failures at the module boundary.
        errors[name] = f"{type(e).__name__}: {e}"
        errors.setdefault("_trace", {})[name] = traceback.format_exc(limit=4)
        return None


def lazy_files(core):
    """Names of the per-view files this run can provide."""
    names = []
    if core.get("tokens-index"):
        names.append("behavior-tokens")
        names += [f"tokens-{p['id']}" for p in core["tokens-index"]["prompts"]]
    if core.get("pressure"):
        names += [f"lens-{w}" for w in core["pressure"]["weights"]]
    return names


def build_core(root, rid=None, rel=None, claims=None, *, include_jobs=True):
    """All small modules for a run: {file stem: object}. Never raises for a study."""
    t0 = time.time()
    run = Run(root)
    errors = {}
    built = {}
    for name in STUDY_MODULES:
        built[name] = _guard(errors, name, lambda name=name: getattr(studies, name)(run))
    _guard(errors, "link", lambda: studies.link(built))
    out = {name: obj for name, obj in built.items() if obj is not None}
    out["tokens-index"] = _guard(errors, "tokens", lambda: studies.token_index(run))
    out["overview"] = _guard(errors, "overview", lambda: studies.overview(run, built))
    out["status"] = _guard(
        errors, "status", lambda: runs.status(run.root, rid, rel, include_jobs=include_jobs)
    )
    found = None
    if claims:
        found = _guard(errors, "findings", lambda: findings_mod.build(claims, out))
        if found:
            out["findings"] = found
    out = {k: v for k, v in out.items() if v is not None}
    sets = _guard(errors, "examples", lambda: examples.build(run, out)) or []
    traces = errors.pop("_trace", {})
    present = {
        "overview": "overview" in out,
        "findings": bool(found and found["claims"]),
        "behavior": "behavior" in out,
        "pressure": "pressure" in out,
        "tokens": "tokens-index" in out,
        "weights": "weights" in out,
        "training": "training" in out,
        "research": "research" in out,
        "context": "context" in out,
        "examples": bool(sets),
    }
    meta = (out.get("overview") or {}).get("modules", {})
    tabs = research_tabs(out.get("research", {}))
    if "research" in out:
        meta["research"] = {"count": str(len(tabs)), "text": "Interactive experiments"}
    if sets:
        meta["examples"] = {"count": f"{sum(s['count'] for s in sets):,}", "text": "Individual prompts and responses"}
    files = {
        "overview": ["overview"],
        "findings": ["findings"],
        "behavior": ["behavior", "behavior-tokens"] if "tokens-index" in out else ["behavior"],
        "pressure": ["pressure"] + [f"lens-{w}" for w in (out.get("pressure") or {}).get("weights", [])],
        "tokens": ["tokens-index"] + [f"tokens-{p['id']}" for p in (out.get("tokens-index") or {}).get("prompts", [])],
        "weights": ["weights"],
        "training": ["training"],
        "research": ["research"],
        "context": ["context"],
        "examples": [s["file"] for s in sets],
    }
    catalog = {
        "schema": SCHEMA,
        "examples": sets,
        "studies": details.library(details.available(run.root)),
        "experiments": tabs,
        "run": {
            "id": rid,
            "rel": rel,
            "model": run.manifest.get("model"),
            "seed": run.config.get("seed"),
            "size": run.size,
            "policies": run.policies,
            "policyLabels": {p: label(p) for p in run.policies},
        },
        "modules": [
            {
                "id": k,
                "title": v[0],
                "question": v[1],
                "group": v[2],
                "state": "built" if present[k] else ("failed" if k in errors or (k == "tokens" and "tokens" in errors) else "missing"),
                "error": errors.get(k),
                "meta": meta.get(k),
                "files": files[k] if present[k] else [],
            }
            for k, v in MODULES.items()
        ],
        "errors": errors,
        "warnings": run.warnings,
        "traces": traces,
        "seconds": round(time.time() - t0, 2),
    }
    out["catalog"] = catalog
    out["_run"] = run  # kept for lazy builds; never serialized
    return out


def build_lazy(core, name):
    """One per-view file, or None if the run cannot provide it."""
    run = core["_run"]
    if name == "behavior-tokens":
        return studies.behavior_tokens(run)
    if name.startswith("tokens-"):
        pid = name[len("tokens-") :]
        ids = {str(p["id"]): p["id"] for p in (core.get("tokens-index") or {}).get("prompts", [])}
        return studies.token_prompt(run, ids[pid]) if pid in ids else None
    if name.startswith("lens-"):
        w = name[len("lens-") :]
        if w in (core.get("pressure") or {}).get("weights", []):
            return studies.pressure_lens(run, w)
    return None


def all_files(core):
    """Every file stem a full export of this run writes."""
    return [k for k in core if not k.startswith("_")] + lazy_files(core)


def serialize(obj):
    return dumps(r(obj, 6))
