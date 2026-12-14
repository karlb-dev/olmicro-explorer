"""olexp: the Olmicro Explorer app.

    olexp serve                       live explorer for every run under alignment/runs
    olexp serve --root ~/Drive/olmicro/outputs --open
    olexp status                      what each run holds and is doing
    olexp sets                        run sets in runsets/
    olexp findings olmicro-2.7b       recheck a set's findings against its runs
    olexp export olmicro-2.7b site/   static site with embedded data (Pages or file://)
    olexp check site/                 validate an exported site
    olexp build RUN OUT               one run's data folder
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

from ..data.paths import WORKSPACE
from .workspace import Workspace


def _workspace(args):
    roots = args.root or None
    return Workspace(args.workspace, roots=roots, sets_dir=args.sets, sites=args.site)


def _ago(t):
    if not t:
        return "—"
    s = max(0, datetime.datetime.now().timestamp() - t)
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= n:
            return f"{int(s // n)}{unit} ago"
    return f"{int(s)}s ago"


def cmd_status(args):
    from .server import Explorer

    ex = Explorer(_workspace(args))
    rows = []
    for rid in ex.ws.runs():
        st = ex.status(rid)
        stages = st.get("stages") or []
        done = sum(s["state"] == "done" for s in stages)
        running = next((s for s in stages if s["state"] == "running"), None)
        what = f"{running['label']} step {running['steps']}" + (f"/{running['total']}" if running.get("total") else "") if running else ""
        rows.append((rid, st.get("size") or "", st.get("phase", ""), f"{done}/{len(stages)}" if stages else "—", ", ".join(st.get("studies") or []) or "—", _ago(st.get("updated")), what))
    if args.json:
        print(json.dumps([ex.status(rid) for rid in ex.ws.runs()], indent=2, default=str))
        return
    widths = [max(len(str(r[i])) for r in rows + [("Run", "Size", "Phase", "Stages", "Studies", "Updated", "")]) for i in range(7)]
    head = ("Run", "Size", "Phase", "Stages", "Studies", "Updated", "Now")
    print("  ".join(h.ljust(w) for h, w in zip(head, widths)))
    for r in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))


def cmd_sets(args):
    ws = _workspace(args)
    for s in ws.sets():
        extra = f"  {s['findings']} findings" if s.get("findings") else ""
        missing = f"  ({len(s['missing'])} missing)" if s.get("missing") else ""
        print(f"{s['id']:24} {len(s['runs']):3} runs{extra}{missing}  {s['title']}")


def cmd_findings(args):
    from . import build

    ws = _workspace(args)
    s = ws.get(args.set)
    if s is None:
        sys.exit(f"No run set {args.set!r}")
    if not s["runs"] or s.get("missing"):
        sys.exit("Cannot recheck findings with missing runs. Check the workspace and run set paths.")
    bad = 0
    for claim in s["findings"]:
        if set(claim.get("runs") or []) - set(s["runs"]):
            print(f"  {claim.get('id')}: unknown target run")
            bad += 1
    for rid in s["runs"]:
        claims = ws.claims_for(args.set, rid)
        if not claims:
            continue
        ref = ws.runs()[rid]
        if ref["kind"] == "snapshot":
            from .findings import build as check_claims

            modules = {f.stem: json.loads(f.read_text()) for f in ref["path"].glob("*.json")}
            rows = check_claims(claims, modules)["claims"]
        else:
            core = build.build_core(ref["path"], rid, ref["rel"], claims)
            rows = core.get("findings", {}).get("claims", [])
        if len(rows) != len(claims):
            print(f"  {rid}: failed to build all findings")
            bad += 1
        counts = {}
        for c in rows:
            st = c["checkResult"]["status"]
            counts[st] = counts.get(st, 0) + 1
            if st not in ("match", "unchecked"):
                bad += 1
                print(f"  {rid} {c['id']}: {st} stated {c['estimate']} data {c['checkResult'].get('data') or c['checkResult'].get('error')}")
        print(f"{rid}: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    sys.exit(1 if bad else 0)


def cmd_serve(args):
    from .server import serve

    ws = _workspace(args)
    path = f"#/set/{args.set}" if args.set else ""
    serve(ws, args.host, args.port, args.open, path)


def cmd_export(args):
    from .export import export

    ws = _workspace(args)
    export(ws, args.set, args.out, only=set(args.run) if args.run else None)


def cmd_check(args):
    from .site import check

    try:
        check(args.directory)
    except ValueError as e:
        sys.exit(str(e))


def cmd_build(args):
    from .export import build_run

    claims = None
    if args.set:
        ws = _workspace(args)
        claims = [f for f in (ws.get(args.set) or {}).get("findings", [])]
    build_run(args.run, args.out, claims)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="olexp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Keep options on both sides of the subcommand. Merge repeatable paths.
    shared = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    shared.add_argument("--workspace", type=Path, help="workspace holding alignment/ and runsets/")
    shared.add_argument("--root", type=Path, action="append", help="search root for runs (repeatable)")
    shared.add_argument("--site", type=Path, action="append", help="exported site to load (repeatable)")
    shared.add_argument("--sets", type=Path, help="run set folder")
    parser.add_argument("--workspace", type=Path, default=WORKSPACE, help="workspace holding alignment/ and runsets/ (%(default)s)")
    parser.add_argument("--sets", type=Path, help="run set folder (default: WORKSPACE/runsets)")
    parser.add_argument("--root", dest="roots_before", type=Path, action="append", help="search root for runs (repeatable)")
    parser.add_argument("--site", dest="sites_before", type=Path, action="append", help="exported site to load (repeatable)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", parents=[shared], help="live explorer on this machine")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (%(default)s)")
    p.add_argument("--port", type=int, default=8765, help="port to listen on (%(default)s)")
    p.add_argument("--set", help="run set to open first")
    p.add_argument("--open", action="store_true", help="open a browser tab")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("status", parents=[shared], help="state of every run")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("sets", parents=[shared], help="list run sets")
    p.set_defaults(fn=cmd_sets)

    p = sub.add_parser("findings", parents=[shared], help="recheck a run set's findings; exit 1 on a mismatch")
    p.add_argument("set", help="run set id")
    p.set_defaults(fn=cmd_findings)

    p = sub.add_parser("export", parents=[shared], help="static site for one run set")
    p.add_argument("set", help="run set id")
    p.add_argument("out", type=Path, help="new site folder")
    p.add_argument("--run", action="append", help="export only these run ids (repeatable)")
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("check", help="validate an exported site")
    p.add_argument("directory", type=Path, help="exported site folder")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("build", parents=[shared], help="write one run's data folder")
    p.add_argument("run", type=Path, help="run folder")
    p.add_argument("out", type=Path, help="data folder to write")
    p.add_argument("--set", help="include this set's findings")
    p.set_defaults(fn=cmd_build)

    args = parser.parse_args(argv)
    args.root = (args.roots_before or []) + getattr(args, "root", [])
    args.site = (args.sites_before or []) + getattr(args, "site", [])
    args.fn(args)


if __name__ == "__main__":
    main()
