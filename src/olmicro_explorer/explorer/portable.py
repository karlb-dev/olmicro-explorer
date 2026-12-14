"""Render a standalone interactive study without a web server or dependencies."""

import json
from pathlib import Path

WEB = Path(__file__).parent / "web"
BOOT = """const study=OLX.screens[0];
const data={[study.id]:JSON.parse(document.getElementById("dataset").textContent)};
const root=document.getElementById("workbench");
function render(){
  const state={...study.defaults,...Object.fromEntries(new URLSearchParams(location.hash.slice(1)))};
  const update=(delta,options={})=>{
    const next={...state,...delta};
    const query=new URLSearchParams(Object.entries(next).filter(([k,v])=>Object.hasOwn(study.defaults,k)&&v!==study.defaults[k]));
    if(options.replace){history.replaceState(null,"","#"+query); render();}
    else location.hash=query.toString();
  };
  const ctx={data,state,update};
  OLX.dispatch=(name,value)=>{ if(Object.hasOwn(study.actions,name)) study.actions[name](value,ctx); };
  OLX.morph(root,study.render(ctx));
}
window.addEventListener('hashchange',render);
render();
"""


def write(data, out, *, screen="methods"):
    if screen not in {"methods", "answers"}:
        raise ValueError(screen)
    title = "Methods lab" if screen == "methods" else "Answer lab"
    css = "\n".join(
        (WEB / k).read_text() for k in ["app.css", "css/research.css", "css/lab.css"]
    )
    # The Methods lab draws its views with the shared chart and lab components, one module per technique.
    scripts = ("core.js", "ui.js", f"screens/{screen}.js")
    if screen == "methods":
        scripts = (
            "core.js",
            "ui.js",
            "charts.js",
            "lab.js",
            *(
                f"screens/methods/{name}.js"
                for name in (
                    "shared",
                    "depth-map",
                    "linear-probes",
                    "sparse-features",
                    "activation-edits",
                    "head-patching",
                    "record-inspector",
                    "training-dynamics",
                    "written-replies",
                    "reward-models",
                    "rank-one-edits",
                    "query-prices",
                )
            ),
            "screens/methods.js",
        )
    js = "\n".join((WEB / "js" / k).read_text() for k in scripts)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Olmicro Explorer · {title}</title>
<style>{css}
#workbench {{margin:32px auto;padding:0 clamp(14px,4vw,50px);max-width:1300px}}
</style></head><body>
<main id="workbench"></main><div id="tip" class="tip" role="tooltip" hidden></div>
<script id="dataset" type="application/json">{payload}</script>
<script>{js}
{BOOT}</script></body></html>
""",
        encoding="utf-8",
    )
