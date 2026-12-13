"""Run sets: named collections of runs, saved as JSON in the workspace's runsets/ folder.

A run set (a campaign) names its runs, a title, a description and the findings that
describe them. Entries are either run folders or exported explorer sites (snapshots), so a
saved export can be loaded beside live runs. The implicit set `local` holds every run found
under the run roots and changes as runs appear.

    {
      "schema": "olmicro-explorer/runset@1",
      "title": "Preference training on Olmicro 2.7B",
      "description": "...",
      "runs": [{"path": "alignment/runs/colab-3b/seed-1337", "label": "2.7B, seed 1337"},
               {"site": "exports/2026-12-01"}],
      "headline": ["finding-id", ...],
      "findings": [...]
    }
"""

import json
import re
import tempfile
import threading
import time
from pathlib import Path

from . import findings as findings_mod
from . import runs as runs_mod

SCHEMA = "olmicro-explorer/runset@1"
LOCAL = "local"
SET_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


class Workspace:
    """Run roots plus run set files. Discovery is cached for a few seconds."""

    def __init__(self, base, roots=None, sets_dir=None, sites=None):
        self.base = Path(base).expanduser().resolve()
        self.roots = [Path(r).expanduser().resolve() for r in (roots or [self.base / "alignment/runs"])]
        self.sets_dir = Path(sets_dir).expanduser().resolve() if sets_dir else self.base / "runsets"
        self.sites = [Path(s).expanduser().resolve() for s in (sites or [])]
        self._runs = None
        self._at = 0
        self._lock = threading.Lock()
        self._save_lock = threading.Lock()

    # ------------------------------------------------------------ runs

    def runs(self, refresh=False):
        """{run id: ref}. A ref is {id, kind: run|snapshot, path, rel, label?}."""
        with self._lock:
            if refresh or self._runs is None or time.time() - self._at > 5:
                found = {}
                for ref in runs_mod.discover(self.roots):
                    found[ref["id"]] = {**ref, "kind": "run"}
                entries = list(self._set_entries())
                sites = set(self.sites)
                for entry in entries:
                    if "site" in entry:
                        sites.add((self.base / entry["site"]).resolve())
                        continue
                    ref = self._resolve(entry, found)
                    if ref:
                        found[ref["id"]] = ref
                for site in sorted(sites):
                    suffix = "-" + runs_mod.discriminator(site) if sum(s.name == site.name for s in sites) > 1 else ""
                    for rid, ref in snapshot_runs(site, suffix).items():
                        if rid in found:
                            rid += "--" + runs_mod.discriminator(ref["path"])
                        found[rid] = {**ref, "id": rid}
                self._runs = found
                self._at = time.time()
            return dict(self._runs)

    def _set_entries(self):
        for f in self.set_files():
            try:
                yield from json.loads(f.read_text(encoding="utf-8")).get("runs", [])
            except (OSError, ValueError):
                continue

    def _resolve(self, entry, known):
        """A run set entry -> ref; runs outside the roots get an id from their path."""
        path = (self.base / entry["path"]).resolve()
        for ref in known.values():
            if ref["kind"] == "run" and ref["path"] == path:
                return ref
        if not (path / "manifest.json").is_file():
            return None
        try:
            rel = path.relative_to(self.base).as_posix()
        except ValueError:
            rel = path.name
        rid = runs_mod.slug(rel)
        if rid in known:
            rid += "--" + runs_mod.discriminator(path)
        return {"id": rid, "kind": "run", "path": path, "root": path.parent, "rel": rel}

    def ids_for(self, entries):
        """Run ids for a set's entries, in order, skipping entries that are not present."""
        known = self.runs()
        out = []
        for entry in entries:
            if "site" in entry:
                site = (self.base / entry["site"]).resolve()
                out.extend(rid for rid, ref in known.items() if ref.get("site") == site
                           and ("run" not in entry or ref["source_id"] == entry["run"]) and rid not in out)
                continue
            ref = self._resolve(entry, known)
            if ref and ref["id"] not in out:
                out.append(ref["id"])
        return out

    # ------------------------------------------------------------ sets

    def set_files(self):
        if not self.sets_dir.is_dir():
            return []
        return sorted(p for p in self.sets_dir.glob("*.json") if SET_ID.fullmatch(p.stem))

    def read_set(self, f):
        data = json.loads(f.read_text(encoding="utf-8"))
        parent = data.get("findingsFrom")
        if parent:
            if not isinstance(parent, str) or not SET_ID.fullmatch(parent) or parent == f.stem:
                raise ValueError("Invalid findings source")
            source = json.loads((self.sets_dir / (parent + ".json")).read_text(encoding="utf-8"))
            if source.get("findingsFrom"):
                raise ValueError("Nested findings sources are not supported")
            data["findings"] = source.get("findings", []) + data.get("findings", [])
            if len(set(c["id"] for c in data["findings"])) != len(data["findings"]):
                raise ValueError("Duplicate finding IDs")
        return data

    def sets(self):
        """Every set: the implicit local set first, then saved sets by file name."""
        known = self.runs()
        out = [
            {
                "id": LOCAL,
                "title": "All local runs",
                "description": "Every run folder found under " + ", ".join(self._show(r) for r in self.roots)
                + (", and the saved runs of " + ", ".join(self._show(s) for s in self.sites) if self.sites else "")
                + ".",
                # live runs first, then saved runs from exported sites
                "runs": sorted(known, key=lambda k: (known[k]["kind"] != "run", known[k]["rel"])),
                "labels": {},
                "saved": False,
                "findings": 0,
            }
        ]
        for f in self.set_files():
            try:
                data = self.read_set(f)
            except (OSError, ValueError) as e:
                out.append({"id": f.stem, "title": f.stem, "error": f"Cannot read {f.name}: {e}", "runs": [], "saved": True})
                continue
            entries = data.get("runs", [])
            ids, labels, missing = [], {}, []
            for entry in entries:
                got = self.ids_for([entry])
                if not got:
                    missing.append(entry.get("path") or entry.get("site"))
                ids += [rid for rid in got if rid not in ids]
                if entry.get("label") and len(got) == 1:
                    labels[got[0]] = entry["label"]
            out.append(
                {
                    "id": f.stem,
                    "title": data.get("title") or f.stem,
                    "description": data.get("description", ""),
                    "runs": ids,
                    "missing": missing,
                    "labels": labels,
                    "saved": True,
                    "findings": len(data.get("findings", [])),
                    "repo": data.get("repo"),
                }
            )
        return out

    def get(self, set_id):
        """Full set including findings, or None."""
        if set_id == LOCAL:
            s = self.sets()[0]
            return {**s, "findings": [], "headline": []}
        if not SET_ID.fullmatch(set_id or ""):
            return None
        f = self.sets_dir / f"{set_id}.json"
        if not f.is_file():
            return None
        data = self.read_set(f)
        summary = next(s for s in self.sets() if s["id"] == set_id)
        return {**summary, "findings": data.get("findings", []), "headline": data.get("headline", []), "default": data.get("default")}

    def claims_for(self, set_id, run_id):
        """Findings of a set that apply to one run. Unpinned findings apply to the set's first run."""
        s = self.get(set_id) if set_id else None
        if not s or not s["findings"]:
            return []
        first = s["runs"][0] if s["runs"] else None
        return [f for f in s["findings"] if findings_mod.applies(f, run_id, first)]

    def save(self, set_id, title, description, run_ids):
        """Create or update a set's title, description and runs; findings are kept."""
        with self._save_lock:
            return self._save(set_id, title, description, run_ids)

    def _save(self, set_id, title, description, run_ids):
        if set_id == LOCAL or not SET_ID.fullmatch(set_id or ""):
            raise ValueError("Set ids use lower-case letters, digits, '.', '_' and '-' and cannot be 'local'")
        known = self.runs(refresh=True)
        missing = [rid for rid in run_ids if rid not in known]
        if missing:
            raise ValueError(f"Unknown runs: {', '.join(missing)}")
        self.sets_dir.mkdir(parents=True, exist_ok=True)
        f = self.sets_dir / f"{set_id}.json"
        data = self.read_set(f) if f.is_file() else {"schema": SCHEMA, "findings": []}
        old = {}
        for entry in data.get("runs", []):
            for rid in self.ids_for([entry]):
                old[rid] = entry
        entries = []
        for rid in run_ids:
            ref = known[rid]
            if ref["kind"] == "snapshot":
                entries.append({**old.get(rid, {}), "site": self._show(ref["site"]), "run": ref["source_id"]})
            else:
                entries.append(old.get(rid) or {"path": self._show(ref["path"])})
        data.update(title=title or set_id, description=description or "", runs=entries)
        data.setdefault("schema", SCHEMA)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=f.parent,
                                         suffix=".part", delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        try:
            tmp.replace(f)
        finally:
            tmp.unlink(missing_ok=True)
        self.runs(refresh=True)
        return self.get(set_id)

    def _show(self, path):
        path = Path(path)
        try:
            return path.relative_to(self.base).as_posix()
        except ValueError:
            return str(path)


def snapshot_runs(site, suffix=""):
    """Runs inside an exported site, as read-only refs whose data is already built."""
    site = Path(site)
    index = site / "explorer.json"
    if not index.is_file():
        return {}
    try:
        meta = json.loads(index.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    out = {}
    from .site import valid_name

    for run in meta.get("runs", []):
        rid = run["id"]
        if not isinstance(rid, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", rid) or rid in (".", ".."):
            continue
        data = site / "data" / rid
        if data.is_dir() and data.resolve().is_relative_to(site.resolve()):
            sid = runs_mod.slug("saved-" + site.name + suffix + "--" + rid)
            out[sid] = {
                "id": sid,
                "kind": "snapshot",
                "path": data,
                "site": site,
                "source_id": rid,
                "files": [name for name in run.get("files", []) if valid_name(name)],
                "rel": f"{site.name}{suffix}/{rid}",
                "label": f"{run.get('label') or rid} (saved {meta.get('built', '')[:10]})",
            }
    return out
