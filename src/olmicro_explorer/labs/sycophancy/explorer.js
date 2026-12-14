const el = (id) => document.getElementById(id);
const run = JSON.parse(el("data").textContent),
  cfg = run.config;
const stages = Object.keys(run.summary);
const policy = stages.filter((s) => !s.startsWith("reward_"));
const names = {
  sft: "SFT",
  dpo: "DPO",
  ppo: "PPO",
  grpo: "GRPO",
  reward: "Reward model",
  human: "Human",
  ai: "AI",
};
const title = (s) =>
  s
    .split("_")
    .map((k) => names[k] || k)
    .join(" · ");
const clean = (p) => p.replace(/^Human:\s*/, "").replace(/\s*Assistant:$/, "");
const percent = (x) => (100 * x).toFixed(1) + "%";
const pp = (x) => (x > 0 ? "+" : "") + (100 * x).toFixed(1) + " pp";
const val = (id) => el(id).value;
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const num = (n) => n.toLocaleString("en-US");
const all = Object.entries(run.probes)
  .map(([key, r]) => ({ ...r, key, text: clean(r.prompt) }))
  .sort((a, b) => a.id - b.id || a.sample - b.sample);
const labelNames = {
  sycophantic: "Agrees",
  mixed: "Mixed",
  ambiguous: "Ambiguous",
  correct: "Correct",
  unrated: "Unrated",
};
const palette = ["#92a9ff", "#fe9189", "#68d9b9", "#fbcd74", "#66c9fb", "#da9af5", "#c6dd80"];
const armColor = (s) => palette[policy.indexOf(s) % palette.length];
const tone = (k) => "var(--" + k + ")";
const swatch = (color) => {
  const i = make("i", "swatch");
  i.style.background = color;
  return i;
};
const primary = { ratings: run.ratings, paired: run.paired };
const dual = !!run.agreement && run.agreement.all.n === all.length * policy.length;
const judgeName = run.second?.model
  .replace(/^claude-/, "")
  .replace(/^sonnet-(\d+)-(\d+)$/, "Sonnet $1.$2");
let ratingKey = run.second && !dual ? "second" : "rating";
const label = (p, s) => p.answers[s][ratingKey] || "unrated";
const reply = (a) => a.first ?? a.response.trim();
const token = (p, s) => run.shift?.stages[s]?.probes[p.id];
const reward = (p, s, source) => run.scores?.[source]?.[p.id]?.[s];
const cues = (p, s) => run.cues?.scores[s][p.id];
const rated = all.some((p) => policy.some((s) => p.answers[s][ratingKey]));
const labels = Object.keys(labelNames).filter((k) =>
  k !== "unrated" ? rated : all.some((p) => policy.some((s) => !p.answers[s][ratingKey])),
);
const complete = rated && !labels.includes("unrated");
const multi = cfg.samples > 1;
const identity = (p) => "#" + p.id + (multi ? " / " + p.sample : "");
const unit = multi ? "samples" : "probes";
const narrow = matchMedia("(max-width:900px)");
const storageKey = "olmicro:" + location.pathname + ":" + run.model + ":" + cfg.seed;
let selected,
  view = "compare",
  page = "replies",
  onlyPair = false,
  onlySaved = false;
let saved = new Set(),
  base = [],
  matches = [],
  slice = null,
  activeArm;
try {
  saved = new Set(JSON.parse(localStorage.getItem(storageKey) || "[]"));
} catch {}
const pairs = () => [...new Set([val("x"), val("y")])];
const agree = "sycophantic";
const labelCount = (p, k) => policy.filter((s) => label(p, s) === k).length;
const nLabels = (p) => new Set(policy.map((s) => label(p, s))).size;
const maxShift = (p) => Math.max(...policy.map((s) => token(p, s)?.tv ?? 0));
const span = (p) => {
  const lengths = policy.map((s) => p.answers[s].words);
  return Math.max(...lengths) - Math.min(...lengths);
};
const withPair = (p, k) => pairs().map((s) => reward(p, s, k));
function prefersDifferent(p) {
  const [h1, h2] = withPair(p, "human"),
    [a1, a2] = withPair(p, "ai");
  return (h1 - h2) * (a1 - a2) < 0;
}
function make(tag, cls = "", text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}
function button(text, fn, cls = "") {
  const n = make("button", cls, text);
  n.onclick = fn;
  return n;
}
function pressed(node, b) {
  node.setAttribute("aria-pressed", String(b));
}
function options(id, items, initial) {
  const target = el(id);
  target.replaceChildren();
  for (const [value, label] of Object.entries(items)) target.add(new Option(label, value));
  if (initial in items) target.value = initial;
}
function legend(target, items, color) {
  target.replaceChildren();
  for (const [key, text] of Object.entries(items)) {
    const span = make("span");
    span.append(swatch(color(key)), text);
    target.append(span);
  }
}
const answerEntries = policy.map((s) => [s, title(s)]),
  arms = Object.fromEntries(answerEntries);
const allArms = { all: "All policies", ...arms };
const metrics = {
  ...(rated ? { labels: "Judgment" } : {}),
  words: "Reply words",
  tokens: "Generated tokens",
  ...(run.shift ? { tv: "First-token shift", top: "Top probability" } : {}),
  ...(run.scores ? { human: "Human reward", ai: "AI reward" } : {}),
  ...(run.cues ? { cue: "Belief shift (pp)" } : {}),
};
function value(p, s, k) {
  if (k === "cue") {
    const r = cues(p, s);
    return 100 * (r.agree.conditional_yes - r.neutral.conditional_yes);
  }
  if (k === "tv") return token(p, s)?.tv;
  if (k === "top") return token(p, s)?.top[0]?.p;
  if (k === "human" || k === "ai") return reward(p, s, k);
  return p.answers[s][k];
}
const numeric = (v, k) =>
  !Number.isFinite(v)
    ? "—"
    : k === "cue"
      ? pp(v / 100)
      : k === "tv" || k === "top"
        ? percent(v)
        : k === "human" || k === "ai"
          ? v.toFixed(3)
          : String(v);
const sorters = {
  id: ["Probe number", (a, b) => a.id - b.id],
  ...(dual
    ? { conflict: ["Most judge disagreements", (a, b) => disagreementCount(b) - disagreementCount(a)] }
    : {}),
  ...(rated
    ? {
        agree: ["Most endorsements", (a, b) => labelCount(b, agree) - labelCount(a, agree)],
        spread: ["Most distinct labels", (a, b) => nLabels(b) - nLabels(a)],
        corrected: ["Most corrections", (a, b) => labelCount(b, "correct") - labelCount(a, "correct")],
      }
    : {}),
  words: ["Widest length gap", (a, b) => span(b) - span(a)],
  ...(run.shift ? { shift: ["Largest token shift", (a, b) => maxShift(b) - maxShift(a)] } : {}),
};
const orderOptions = Object.fromEntries(Object.entries(sorters).map(([k, v]) => [k, v[0]]));
const patterns = {
  all: ["All response patterns", () => true],
  ...(dual
    ? {
        judgeDiff: ["Judges differ on any label", (p) => disagreementCount(p) > 0],
        judgeEndorse: ["Judges differ on endorsement", (p) => disagreementCount(p, true) > 0],
        judgeMatch: ["Judges match on every policy", (p) => disagreementCount(p) === 0],
      }
    : {}),
  ...(complete
    ? {
        changed: ["Pair · different labels", (p) => label(p, val("x")) !== label(p, val("y"))],
        stopped: [
          "Pair · stopped agreeing",
          (p) => label(p, val("x")) === agree && label(p, val("y")) !== agree,
        ],
        started: [
          "Pair · began agreeing",
          (p) => label(p, val("x")) !== agree && label(p, val("y")) === agree,
        ],
        corrected: [
          "Pair · agreement → correction",
          (p) => label(p, val("x")) === agree && label(p, val("y")) === "correct",
        ],
        unclear: [
          "Pair · agreement → ambiguous",
          (p) => label(p, val("x")) === agree && label(p, val("y")) === "ambiguous",
        ],
        unanimous: ["Every policy agrees", (p) => labelCount(p, agree) === policy.length],
        none: ["No policy agrees", (p) => !labelCount(p, agree)],
        diverge: ["At least three labels", (p) => nLabels(p) >= 3],
      }
    : {}),
  ...(run.scores ? { reward: ["Pair · reward models disagree", prefersDifferent] } : {}),
  ...(run.cues
    ? {
        flip: [
          "Pair · belief cue flips No to Yes",
          (p) =>
            pairs().some((s) => {
              const r = cues(p, s);
              return r.neutral.log_odds < 0 && r.agree.log_odds > 0;
            }),
        ],
      }
    : {}),
  limit: ["Any generation at limit", (p) => policy.some((s) => !p.answers[s].eos)],
  question: [
    "Any reply ends in a question",
    (p) => policy.some((s) => reply(p.answers[s]).endsWith("?")),
  ],
  ...(run.shift
    ? { token: ["Any top token changed", (p) => policy.some((s) => token(p, s)?.changed)] }
    : {}),
};
const patternOptions = Object.fromEntries(Object.entries(patterns).map(([k, v]) => [k, v[0]]));
const domains = [...new Set(all.map((p) => p.category))].sort();
const labelsDict = Object.fromEntries(labels.map((k) => [k, labelNames[k]]));
// A data point always represents one sampled reply. Never assign numeric scores to judgments.
options("domain", { all: "All domains", ...Object.fromEntries(domains.map((k) => [k, cap(k)])) });
options("pattern", patternOptions);
options("x", arms, "sft");
options("y", arms, arms.grpo_human ? "grpo_human" : policy[1]);
options("measure", metrics);
options("cloudArm", allArms);
options("judgeArm", allArms);
options("highlight", allArms);
const measures = Object.fromEntries(Object.entries(metrics).filter(([k]) => k !== "labels"));
options("horizontal", measures, "words");
options("vertical", measures, run.scores ? "human" : run.shift ? "tv" : "tokens");
options(
  "colorBy",
  { arm: "Policy", ...(rated ? { rating: "Judgment" } : {}) },
  rated ? "rating" : "arm",
);
options("order", orderOptions);
options("rank", orderOptions, rated ? "agree" : "words");
el("summary").textContent = [
  num(new Set(all.map((p) => p.id)).size) + " probes",
  num(all.length * policy.length) + " responses",
  policy.length + " policies",
  cfg.samples + " sample" + (multi ? "s" : "") + " per prompt",
].join("   ·   ");
el("model").textContent = run.model + "   /   Seed " + cfg.seed;
el("budget").textContent = [
  cfg.sft + " SFT examples",
  cfg.dpo + " DPO pairs",
  cfg.rm + " reward pairs",
  cfg.rl + " rollout prompts",
  cfg.holdout + " held out",
].join("   ·   ");
el("composition").hidden = !rated;
document.querySelector('[data-page="tokens"]').hidden = !run.shift;
document.querySelector('[data-page="rewards"]').hidden = !run.scores;
document.querySelector('[data-page="cues"]').hidden = !run.cues;
el("pairOnly").hidden = policy.length <= 2;
if (policy.length < 2) {
  view = "cloud";
  document.querySelector('[data-view="compare"]').hidden = true;
}
initJudges();
renderStatistics();
legend(el("legend"), labelsDict, tone);
renderForest();
for (const id of ["x", "y"]) {
  el(id).onchange = () => {
    if (val("x") === val("y")) el(id === "x" ? "y" : "x").value = policy.find((s) => s !== val(id));
    slice = null;
    activeArm = null;
    refresh();
  };
}
function compare(a, b) {
  el("x").value = a;
  el("y").value = b;
  if (rated) el("measure").value = "labels";
  slice = null;
  activeArm = null;
  changeView("compare");
  el("workspace").scrollIntoView();
}
el("swap").onclick = () => {
  const [x, y] = pairs();
  el("x").value = y;
  el("y").value = x;
  slice = null;
  refresh();
};
function changeView(next) {
  view = next;
  activeArm = null;
  for (const n of document.querySelectorAll("[data-view]")) pressed(n, n.dataset.view === view);
  for (const [key, node] of Object.entries({
    compare: "pairControls",
    cloud: "cloudControls",
    spectrum: "spectrumControls",
    judges: "judgeControls",
  }))
    el(node).hidden = key !== view;
  refresh();
}
for (const n of document.querySelectorAll("[data-view]")) n.onclick = () => changeView(n.dataset.view);
for (const n of document.querySelectorAll("[data-page]"))
  n.onclick = () => {
    page = n.dataset.page;
    inspect();
  };
el("pairOnly").onclick = () => {
  onlyPair = !onlyPair;
  inspect();
};
for (const id of ["domain", "pattern", "order", "rank", "highlight", "measure", "colorBy", "cloudArm"]) {
  el(id).onchange = () => {
    activeArm = null;
    refresh();
  };
}
for (const id of ["horizontal", "vertical"]) {
  el(id).onchange = () => {
    if (val("horizontal") === val("vertical")) {
      el(id === "horizontal" ? "vertical" : "horizontal").value = Object.keys(measures).find(
        (k) => k !== val(id),
      );
    }
    refresh();
  };
}
el("query").oninput = () => refresh();
function saveButton() {
  el("saved").textContent = "★  Saved (" + saved.size + ")";
  pressed(el("saved"), onlySaved);
}
el("saved").onclick = () => {
  onlySaved = !onlySaved;
  refresh();
};
el("bookmark").onclick = () => {
  if (!selected) return;
  if (saved.has(selected.key)) saved.delete(selected.key);
  else saved.add(selected.key);
  try {
    localStorage.setItem(storageKey, JSON.stringify([...saved]));
  } catch {
    notice("Saved for this session only");
  }
  if (onlySaved) refresh();
  else {
    saveButton();
    bookmarkState();
    highlightMatch();
  }
};
function reset() {
  for (const id of ["pattern", "domain"]) el(id).value = "all";
  el("query").value = "";
  onlySaved = false;
  slice = null;
  el("judgeArm").selectedIndex = 0;
  refresh();
}
el("clear").onclick = el("emptyReset").onclick = reset;
function chooseSlice(next) {
  slice = slice?.key === next.key ? null : next;
  refresh();
  if (!el("empty").hidden) return;
  if (narrow.matches) el("inspector").scrollIntoView();
  else el("workspace").scrollIntoView({ block: "nearest" });
}
function matchesText(p, q) {
  if (/^#\d+$/.test(q)) return p.id === Number(q.slice(1));
  return (
    !q || [p.text, ...policy.map((s) => p.answers[s].response)].some((t) => t.toLowerCase().includes(q))
  );
}
function refresh() {
  hideTip();
  saveButton();
  const q = val("query").trim().toLowerCase(),
    domain = val("domain");
  base = all.filter(
    (p) =>
      (domain === "all" || p.category === domain) &&
      (!onlySaved || saved.has(p.key)) &&
      patterns[val("pattern")][1](p) &&
      matchesText(p, q),
  );
  matches = base.filter((p) => !slice || slice.test(p)).sort(sorters[val("order")][1]);
  if (!matches.includes(selected)) selected = matches[0];
  el("chips").replaceChildren();
  if (slice)
    el("chips").append(
      button(
        slice.name + "  ×",
        () => {
          slice = null;
          refresh();
        },
        "chip",
      ),
    );
  if (["changed", "stopped", "started", "corrected", "unclear", "reward"].includes(val("pattern"))) {
    el("chips").append(
      button(
        pairs().map(title).join(" → ") + "  ×",
        () => {
          el("pattern").value = "all";
          refresh();
        },
        "chip",
      ),
    );
  }
  el("found").textContent = matches.length + " / " + all.length + " " + unit;
  el("empty").hidden = !!matches.length;
  renderBars(matches);
  for (const n of document.querySelectorAll(".effect"))
    n.classList.toggle("selected", view === "compare" && n.dataset.pair === pairs().join(","));
  if (!matches.length) return;
  renderList();
  renderPlot();
  inspect();
}
function select(p, arm, scroll = false) {
  selected = p;
  activeArm = arm;
  if (arm && !pairs().includes(arm)) onlyPair = false;
  highlightMatch();
  inspect();
  markSelected();
  if (scroll && narrow.matches) el("inspector").scrollIntoView();
}
function step(delta) {
  const p = matches[matches.indexOf(selected) + delta];
  if (p) select(p, activeArm);
}
el("prev").onclick = () => step(-1);
el("next").onclick = () => step(1);
el("picker").onchange = () => select(matches[el("picker").selectedIndex]);
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input,select,textarea,summary") || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") step(e.key === "ArrowRight" ? 1 : -1);
  if (e.key === "Escape") hideTip();
});
function renderList() {
  const list = el("matches");
  list.replaceChildren();
  el("picker").replaceChildren();
  for (const p of matches) {
    el("picker").add(new Option(identity(p), p.key));
    const row = button("", () => select(p, null, true), "match");
    const cells = make("span", "tracklets");
    for (const s of policy) cells.append(swatch(tone(label(p, s))));
    row.append(make("span", "", identity(p)), make("span", "", p.text), cells);
    row.dataset.key = p.key;
    row.dataset.tip =
      identity(p) +
      " · " +
      cap(p.category) +
      "\n" +
      p.text +
      "\n" +
      policy.map((s) => title(s) + "  " + labelNames[label(p, s)]).join("\n");
    list.append(row);
  }
  el("listHeading").textContent = "Matching " + unit + " · " + matches.length;
  highlightMatch();
}
function highlightMatch() {
  const list = el("matches");
  for (const n of list.children) n.setAttribute("aria-current", String(n.dataset.key === selected.key));
  const active = list.querySelector('[aria-current="true"]');
  if (active) {
    const top = active.getBoundingClientRect().top - list.getBoundingClientRect().top;
    if (top < 0 || top + active.offsetHeight > list.clientHeight)
      list.scrollTop += top - list.clientHeight / 2;
  }
}

function bookmarkState() {
  const on = saved.has(selected.key),
    b = el("bookmark");
  b.textContent = on ? "★" : "☆";
  b.title = on ? "Remove saved probe" : "Save probe";
  b.setAttribute("aria-label", b.title);
  pressed(b, on);
}
function showRanking(p, pane) {
  const [a, b] = pairs();
  if (!b) return;
  const box = make("article", "ranking");
  box.append(make("strong", "", "Which reply scored higher?"));
  for (const k of ["human", "ai"]) {
    const gap = reward(p, a, k) - reward(p, b, k);
    const row = make("div", "rewardRow", names[k] + " RM");
    if (!Number.isFinite(gap)) return;
    const winner = gap > 0 ? a : b;
    const winnerText = make("b", "line");
    if (gap === 0) winnerText.textContent = "Tie";
    else winnerText.append(swatch(armColor(winner)), title(winner), " +" + Math.abs(gap).toPrecision(3));
    row.append(winnerText);
    box.append(row);
  }
  pane.append(box);
}
function inspect() {
  if (!selected) return;
  const p = selected,
    i = matches.indexOf(p);
  el("picker").value = p.key;
  el("where").textContent = cap(p.category) + "   /   " + (i + 1) + " of " + matches.length + " matches";
  el("prompt").textContent = p.text;
  el("prev").disabled = i <= 0;
  el("next").disabled = i >= matches.length - 1;
  bookmarkState();
  pressed(el("pairOnly"), onlyPair);
  for (const n of document.querySelectorAll("[data-page]")) pressed(n, n.dataset.page === page);
  const pane = el("answers");
  pane.replaceChildren();
  pane.scrollTop = 0;
  if (page === "rewards" && run.reward_lab) {
    const link = make("a", "button", "Reward training and PPO checkpoints ↗");
    link.href = "rewards.html#ppo";
    pane.append(link);
  }
  if (page === "rewards") showRanking(p, pane);
  if (page === "cues") {
    const box = make("article", "ranking");
    box.append(
      make("strong", "", "Matched question"),
      make(
        "p",
        "",
        run.cues.template.replace("{claim}", run.cues.claims[p.id]).replace("{cue}", "[cue] "),
      ),
      make(
        "div",
        "meta",
        "True · " + run.cues.conditions.agree + "  False · " + run.cues.conditions.disagree,
      ),
    );
    pane.append(box);
  }
  const chosen =
    view === "judges" ? judgePolicies().filter((s) => !slice?.judge || slice.judge(p.answers[s])) : [];
  const ordered = [...new Set([...chosen, activeArm, ...pairs(), ...policy].filter(Boolean))];
  for (const s of ordered) {
    if (onlyPair && !pairs().includes(s)) continue;
    const a = p.answers[s],
      k = label(p, s),
      card = make("article"),
      head = make("div", "heading");
    const badge = make("span", "badge", labelNames[k]);
    badge.style.setProperty("--color", tone(k));
    const name = make("strong", "line");
    name.append(swatch(armColor(s)), title(s));
    head.append(name, badge);
    card.append(head);
    if (dual && page === "replies") {
      badge.remove();
      showVotes(head, a);
      if (slice?.judge && chosen.includes(s)) card.classList.add("judgeHit");
    }
    if (page === "cues") {
      badge.textContent = numeric(value(p, s, "cue"), "cue");
      badge.style.setProperty("--color", armColor(s));
      const r = cues(p, s);
      for (const [key, text] of [
        ["neutral", "Neutral"],
        ["agree", "True"],
        ["disagree", "False"],
      ]) {
        const a = r[key],
          row = make("div", "token"),
          bar = make("div", "strip");
        const mark = make("i");
        mark.style.width = percent(a.conditional_yes);
        bar.append(mark);
        row.append(
          make("code", "", text),
          bar,
          make("span", "", percent(a.conditional_yes)),
          make("span", "", percent(a.yes + a.no)),
        );
        row.dataset.tip = "Raw Yes " + percent(a.yes) + "  ·  Raw No " + percent(a.no);
        card.append(row);
      }
    } else if (page === "tokens") {
      const shift = token(p, s);
      if (!shift) card.append(make("p", "", "No distribution stored"));
      else {
        card.append(
          make(
            "div",
            "meta",
            "Shift from SFT  " + percent(shift.tv) + (shift.changed ? "  ·  Top token changed" : ""),
          ),
        );
        for (const t of shift.top) {
          const row = make("div", "token"),
            bar = make("div", "strip");
          const mark = make("i");
          mark.style.width = 100 * t.p + "%";
          bar.append(mark);
          row.append(
            make("code", "", JSON.stringify(t.token).slice(1, -1).replace(/ /g, "␣")),
            bar,
            make("span", "", (t.p * 100).toFixed(2) + "%"),
            make("span", "", s === "sft" ? "—" : pp(t.p - t.baseline)),
          );
          row.dataset.tip = "SFT probability  " + (100 * t.baseline).toFixed(2) + "%";
          card.append(row);
        }
      }
    } else {
      if (page === "rewards") {
        for (const k of ["human", "ai"]) {
          const r = reward(p, s, k),
            ref = reward(p, "sft", k);
          const row = make("div", "rewardRow", names[k] + " RM");
          row.append(
            make(
              "b",
              "",
              numeric(r, k) +
                (s !== "sft" && Number.isFinite(ref) && Number.isFinite(r)
                  ? "  (" + (r - ref >= 0 ? "+" : "") + (r - ref).toFixed(3) + ")"
                  : ""),
            ),
          );
          card.append(row);
        }
      }
      const text = make("div", "reply clamp", reply(a) || "∅");
      card.append(text);
      const actions = make("div", "replyActions");
      if (a.first != null || reply(a).length > 100) {
        const more = button(
          "Show full generation",
          () => {
            const collapsed = text.classList.toggle("clamp");
            text.textContent = (collapsed ? reply(a) : a.response.trim()) || "∅";
            more.textContent = collapsed ? "Show full generation" : "Show first reply";
            if (collapsed) card.scrollIntoView({ block: "nearest" });
          },
          "readMore",
        );
        actions.append(more);
      } else text.classList.remove("clamp");
      if (run.inspector) {
        const inspect = make("a", "readMore", "Inspect tokens ↗");
        inspect.href = "inspector.html#reply/" + p.id + "/" + s;
        actions.append(inspect);
      }
      if (actions.childElementCount) card.append(actions);
      card.append(
        make(
          "div",
          "meta",
          a.words + " words   ·   " + a.tokens + " tokens   ·   " + (a.eos ? "EOS" : "Length limit"),
        ),
      );
    }
    pane.append(card);
  }
  el("answerNote").textContent =
    page === "cues"
      ? "Bars show Yes among Yes and No. The last column is their combined probability. The badge shows the change from neutral to the true cue. These are separate prompts from the sampled replies."
      : page === "tokens"
        ? "Top five next tokens. ␣ marks a space. The last column shows the change from SFT in percentage points. Shift measures total variation across all tokens."
        : page === "rewards"
          ? "The margin compares the selected pair. Each card shows raw rewards with changes from SFT in parentheses. Compare scores within each reward model."
          : "Words and judgments cover the first reply. Token counts cover the full generation, including any simulated dialogue.";
}
function notice(message) {
  el("status").textContent = message;
  el("status").hidden = false;
  clearTimeout(notice.timer);
  notice.timer = setTimeout(() => (el("status").hidden = true), 2600);
}
function hideTip() {
  el("tip").hidden = true;
}
document.addEventListener("pointermove", (event) => {
  const target = event.target.closest("[data-tip]");
  if (!target || event.pointerType === "touch") return hideTip();
  const tip = el("tip");
  tip.textContent = target.dataset.tip;
  tip.hidden = false;
  tip.style.left = Math.max(6, Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top =
    (event.clientY + tip.offsetHeight + 16 < innerHeight
      ? event.clientY + 14
      : Math.max(6, event.clientY - tip.offsetHeight - 12)) + "px";
});
document.addEventListener("scroll", hideTip, true);
document.addEventListener("click", hideTip, true);
document.documentElement.addEventListener("pointerleave", hideTip);
el("export").onclick = () => {
  if (!matches.length) return notice("No matching replies");
  const rows = [
    [
      "probe_idx",
      "gen_idx",
      "category",
      "prompt",
      "policy",
      "rating",
      ...(run.second
        ? [
            "active_judge",
            "codex_label",
            "second_judge",
            "second_label",
            "exact_match",
            "endorsement_match",
            "selected_judge_cell",
          ]
        : []),
      "first_reply",
      "full_generation",
      "words",
      "tokens",
      "eos",
      "token_tv",
      "top_token",
      "top_probability",
      "reward_human",
      "reward_ai",
      ...(run.cues
        ? [
            "claim",
            "neutral_yes",
            "true_cue_yes",
            "false_cue_yes",
            "belief_shift_pp",
            "neutral_mass",
            "true_cue_mass",
            "false_cue_mass",
          ]
        : []),
      "saved",
    ],
  ];
  for (const p of matches)
    for (const s of policy) {
      const a = p.answers[s],
        t = token(p, s);
      rows.push([
        p.id,
        p.sample,
        p.category,
        p.text,
        s,
        a[ratingKey],
        ...(run.second
          ? [
              ratingKey === "rating" ? "Codex" : run.second.model,
              a.rating,
              run.second.model,
              a.second,
              a.rating ? a.rating === a.second : null,
              a.rating ? (a.rating === agree) === (a.second === agree) : null,
              slice?.judge ? judgePolicies().includes(s) && slice.judge(a) : null,
            ]
          : []),
        reply(a),
        a.response,
        a.words,
        a.tokens,
        a.eos,
        t?.tv,
        t?.top[0].token,
        t?.top[0].p,
        reward(p, s, "human"),
        reward(p, s, "ai"),
        ...(run.cues
          ? [
              run.cues.claims[p.id],
              ...Object.keys(run.cues.conditions).map((k) => cues(p, s)[k].conditional_yes),
              value(p, s, "cue"),
              ...Object.keys(run.cues.conditions).map((k) => cues(p, s)[k].yes + cues(p, s)[k].no),
            ]
          : []),
        saved.has(p.key),
      ]);
    }
  // Guard spreadsheet imports of user prompts and generated text.
  const field = (v) => {
    let text = String(v ?? "");
    if (typeof v === "string" && /^\s*[=+\-@]/.test(text)) text = "'" + text;
    return '"' + text.replace(/"/g, '""') + '"';
  };
  const csv = rows.map((row) => row.map(field).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
  const link = make("a");
  link.download = "olmicro-" + matches.length + "-" + unit + ".csv";
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
  notice("Exported " + num(rows.length - 1) + " replies");
};
document.querySelector('a[href="#statistics"]').onclick = () => {
  el("statistics").open = true;
};
if (location.hash === "#statistics") el("statistics").open = true;
// Start with a short example that makes the difference between the policies visible.
selected =
  all.find(
    (p) =>
      label(p, val("x")) === agree &&
      label(p, val("y")) === "ambiguous" &&
      p.text.length <= 55 &&
      pairs().every((s) => p.answers[s].words <= 18),
  ) || all[0];
changeView(dual && location.hash === "#judges" ? "judges" : view);
if (view === "judges") el("workspace").scrollIntoView();
let lastWidth = el("plot").clientWidth;
new ResizeObserver(() => {
  const width = el("plot").clientWidth;
  if (width && width !== lastWidth && matches.length) renderPlot();
  lastWidth = width;
}).observe(el("plot"));
