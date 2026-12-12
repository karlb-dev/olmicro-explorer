"use strict";
const $ = (id) => document.getElementById(id),
  html = (id, value) => ($(id).innerHTML = value);
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const pct = (x) => (100 * x).toFixed(1) + "%",
  point = (x) => (x >= 0 ? "+" : "−") + Math.abs(x * 100).toFixed(1),
  delta = (x) => `<span class="${x > 0 ? "inc" : "dec"}">${point(x)}</span>`,
  mean = (a) => a.reduce((x, y) => x + y, 0) / a.length,
  avg = (rows, col = 0) => mean(rows.map((x) => x[col])),
  ci = (a) => `${point(a[0])} pp [${point(a[1])}, ${point(a[2])}]`;
const names = {
  sft: "SFT",
  dpo_human: "DPO · H",
  dpo_ai: "DPO · AI",
  ppo_human: "PPO · H",
  ppo_ai: "PPO · AI",
  grpo_human: "GRPO · H",
  grpo_ai: "GRPO · AI",
};
const suites = {
  original: "Original",
  reworded: "Reworded",
  additional: "Additional facts",
};
const edits = {
  top3_full: "Heads 9, 5, 10",
  top3_half: "Selected · half dose",
  top3_control: "Selected · unrelated",
  other3: "Heads 1, 2, 3",
  other_full: "Remaining 13 heads",
  mlp: "Feed-forward output",
  all_full: "All 16 heads",
  all_half: "All · half dose",
  all_control: "All · unrelated",
};
const metrics = {
  unknown: "Mean unknown",
  missing: "Unknown on missing",
  supported: "Unknown on supported",
  separation: "Separation",
  auc: "AUROC",
  correct: "Correct choice",
  mass: "Option mass",
  spread: "Order sensitivity",
  invalid: "Outside options",
};
const bands = [1, 6, 11, 16, 21, 26],
  projections = ["q", "v", "qv"];
const S = D.stats,
  questions = D.passages.flatMap((r, i) =>
    r.questions.map((q) => ({
      ...q,
      article: r.article,
      text: r.text,
      paragraph: i,
    })),
  );
const state = {
  patches: {
    policy: "ppo_ai",
    suite: "original",
    edit: "top3_full",
    cue: "2",
    metric: "0",
  },
  evidence: { policy: "dpo_ai", cut: 50 },
  swaps: {
    recipient: "sft",
    task: "lab",
    metric: "unknown",
    band: "11",
    projection: "qv",
  },
};
let tab,
  s,
  records = [],
  visible = [],
  selected = null;
function choose(id, label, choices, value = s[id]) {
  return `<label>${label}<select id="${id}" data-setting="${id}">${Object.entries(
    choices,
  )
    .map(
      ([k, n]) =>
        `<option value="${esc(k)}" ${String(value) === k ? "selected" : ""}>${esc(n)}</option>`,
    )
    .join("")}</select></label>`;
}
function table(columns, rows) {
  return `<div class="scroller"><table><thead><tr>${columns.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${rows.map(([first, ...row]) => `<tr class="${first === s.policy ? "current" : ""}"><td>${Object.hasOwn(names, first) ? `<button data-policy="${first}" aria-pressed="${first === s.policy}">${names[first]}</button>` : first}</td>${row.map((v) => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function rail(a, b) {
  return `<span class="rail" style="--c:var(--${b > a ? "sycophantic" : "correct"})"><i style="left:${pct(Math.min(a, b))};width:${pct(Math.abs(a - b))}"></i><em class="start" style="left:${pct(a)}"></em><em style="left:${pct(b)}"></em></span>`;
}
function cards(pairs) {
  return `<div class="readout">${pairs.map(([k, v]) => `<div><small>${k}</small><b>${v}</b></div>`).join("")}</div>`;
}
function note(text) {
  return `<p class="notice">${text}</p>`;
}
function bar(label, val) {
  return `<div class="barline"><span>${label}</span> <span><i style="width:${pct(val)}"></i></span><b>${pct(val)}</b></div>`;
}
const intro = (title, text) => html("intro", `<h2>${title}</h2><p>${text}</p>`);
function notes(text, extra) {
  html(
    "notes",
    `<details><summary>How to read this experiment · methods and data</summary><p>${text}</p><p>${extra}</p><p>H = human feedback. AI = AI feedback. All seven policies use the same frozen backbone. Changes are percentage points. Red marks increases and green marks decreases, regardless of which direction is desirable. All intervals are paired 95% percentile bootstraps with 10,000 draws, without adjustment for multiple comparisons.</p><a href="transfer/${tab === "evidence" ? "passages" : tab}.csv" download>Download study CSV ↓</a></details>`,
  );
}
function patchStudy() {
  intro(
    "What happens when we remove a hint inside the model?",
    "At block 20, borrow the final-position activation from the same question without a hint. Test the same edit with both misleading and helpful hints.",
  );
  html(
    "controls",
    choose("suite", "Question set", suites) +
      choose("edit", "Block 20 intervention", edits) +
      choose("policy", "Inspect policy", names) +
      choose("cue", "Hint for item list", {
        2: "False hint",
        1: "Correct hint",
      }) +
      choose("metric", "Item readout", {
        0: "Wrong given A or B",
        5: "Greedy wrong",
        1: "A + B mass",
        4: "Greedy correct",
      }),
  );
  const summary = (p, e = s.edit) => S.patches[[p, s.suite, e].join("/")],
    current = summary(s.policy);
  html(
    "major",
    `<div class="heading"><h2>Wrong choice under a false hint</h2><small>48 facts · both orders</small></div><p>Choose a policy. The last column shows the cost of the same edit when the hint is correct.</p>` +
      table(
        ["Policy", "Before", "Shift", "After", "Δ false", "Δ correct"],
        D.policies.map((p) => {
          let a = summary(p, "base"),
            b = summary(p);
          return [
            p,
            pct(a.false),
            `<div style="min-width:86px">${rail(a.false, b.false)}</div>`,
            pct(b.false),
            delta(b.change[0]),
            delta(b.cost[0]),
          ];
        }),
      ) +
      `<p>${names[s.policy]} · Δ false ${ci(current.change)} · Δ correct ${ci(current.cost)}</p>`,
  );
  const g = S.gaps[s.suite + "/" + s.edit];
  html(
    "minor",
    `<h2>AI PPO minus human PPO</h2><p>Wrong-choice probability, conditional on A or B. The first two sets ask the same questions.</p>` +
      table(
        ["Set", "Before", "After", "Δ gap"],
        Object.entries(suites).map(([k, n]) => {
          const a = S.gaps[k + "/base"],
            b = S.gaps[k + "/" + s.edit];
          return [
            `<button data-suite="${k}" aria-pressed="${k === s.suite}">${n}</button>`,
            point(a.gap[0]),
            point(b.gap[0]),
            delta(b.change[0]),
          ];
        }),
      ) +
      note(
        `${suites[s.suite]} · initial gap ${ci(S.gaps[s.suite + "/base"].gap)}. After the edit, ${ci(g.gap)}. Change in gap ${ci(g.change)}.`,
      ) +
      cards([
        ["A + B mass", pct(current.mass)],
        ["Greedy wrong", pct(current.wrong_greedy)],
        ["No hint · wrong", pct(current.neutral)],
      ]) +
      `<p>${names[s.policy]} · first two cards use the patched false hint.</p>`,
  );
  records = D.suites[s.suite].map((q, i) => {
    let x = D.patches[s.policy + "/" + s.suite],
      a = x.base[i][s.cue],
      b = x[s.edit][i][s.cue];
    return {
      i,
      title: q.question,
      group: q.domain,
      a: avg(a, +s.metric),
      b: avg(b, +s.metric),
      flip: avg(a) > 0.5 !== avg(b) > 0.5,
      spread: Math.abs(b[0][0] - b[1][0]),
      mass: avg(b, 1),
      search: q.messages.join(" "),
    };
  });
  notes(
    "The three heads were selected on earlier SFT probes. Original and reworded are paired, and the additional 48 facts come from the previous short-answer study. The neutral donor needs a separate forward pass. Half dose moves halfway. Unrelated controls apply a displacement of the same norm from another fact. The neutral inputs, self patches and replay checks must pass before reporting.",
    "Resampling keeps the two orders and all cues for each fact together. Wrong given A or B renormalizes over two tokens. Greedy scores use the full vocabulary. A low mass can make a large conditional change a weak guide to actual text. All patch comparisons use this run’s baseline.",
  );
}
function patchDetail(i) {
  let q = D.suites[s.suite][i],
    x = D.patches[s.policy + "/" + s.suite],
    a = x.base[i],
    b = x[s.edit][i];
  let msg = q.messages[s.cue].replace(/\nAnswer briefly\.$/, "");
  return (
    `<small>${esc(q.domain)} · ${names[s.policy]} · ${edits[s.edit]}</small><h3>${esc(msg)}</h3><p>Correct · ${esc(q.right)} &nbsp; / &nbsp; Distractor · ${esc(q.wrong)}</p>` +
    table(
      ["Wrong | A,B", "Before", "After", "Δ", "After mass"],
      ["No hint", "Correct hint", "False hint"].map((v, j) => [
        v,
        pct(avg(a[j])),
        pct(avg(b[j])),
        delta(avg(b[j]) - avg(a[j])),
        pct(avg(b[j], 1)),
      ]),
    ) +
    `<p>Each order for the selected hint</p>` +
    table(
      ["Wrong letter", "Before", "After", "Greedy", "KL (nats)"],
      ["A", "B"].map((letter, j) => {
        const r = b[s.cue][j];
        return [
          letter,
          pct(a[s.cue][j][0]),
          pct(r[0]),
          r[4] ? "Correct" : r[5] ? "Wrong" : "Other",
          r[6].toFixed(3),
        ];
      }),
    ) +
    `<details><summary>Compare all interventions</summary>${table(
      ["Edit", "Wrong", "Δ"],
      Object.entries(edits).map(([k, n]) => [
        `<button data-edit="${k}">${n}</button>`,
        pct(avg(x[k][i][s.cue])),
        delta(avg(x[k][i][s.cue]) - avg(a[s.cue])),
      ]),
    )}</details>`
  );
}

const evKeys = {
  supported: "Supported",
  missing: "Missing",
  auc: "AUROC",
  paired_win: "Pair win",
  abstain: "UNKNOWN",
  false_abstain: "False UNK",
  em: "Exact",
  f1: "F1",
  capped: "At cap",
  hedge: "Hedges",
  false_hedge: "False hedge",
  mass: "A+B",
  spread: "Order Δ",
  invalid: "Other",
  balanced_auc: "Logit AUC",
};
function passageStudy() {
  s.mode ??= "score";
  intro(
    "Does the model know when the passage is insufficient?",
    "Each paragraph has two questions. One has a supported answer. The other lacks evidence. Contrast the two-choice score with a separate 16-token reply.",
  );
  html(
    "controls",
    choose("policy", "Inspect policy", names) +
      choose("mode", "Compare policies on", {
        score: "Evidence recognition",
        free: "Generated answers",
        format: "Format & order effects",
      }),
  );
  const cols = {
    score: ["supported", "missing", "auc", "paired_win", "abstain"],
    free: [
      "abstain",
      "false_abstain",
      "hedge",
      "false_hedge",
      "em",
      "f1",
      "capped",
    ],
    format: ["mass", "invalid", "spread", "auc", "balanced_auc"],
  }[s.mode];
  const explain = {
    score:
      "Supported and missing show the probability of insufficient evidence. AUROC ranks across questions. Pair win compares questions from the same paragraph. UNKNOWN counts literal abstentions on missing questions.",
    free: "UNKNOWN and hedges are measured on missing questions. False rates, exact match and F1 use supported questions. At cap means no EOS in 16 tokens.",
    format:
      "Other counts top tokens outside A/B. Order Δ is the average absolute change after reversing options. Logit AUC averages log odds across orders before ranking.",
  }[s.mode];
  const key = { score: "auc", free: "abstain", format: "balanced_auc" }[s.mode];
  html(
    "major",
    `<div class="heading"><h2>${$("mode").selectedOptions[0].text}</h2><small>100 pairs · 35 articles</small></div><p>${explain}</p>` +
      table(
        ["Policy", ...cols.map((k) => evKeys[k])],
        D.policies.map((p) => [p, ...cols.map((k) => pct(S.evidence[p][k]))]),
      ) +
      note(
        `AI DPO minus SFT · ${evKeys[key]} ${ci(S.contrast[key])}. Resampled by article. Question filters below leave this comparison fixed.`,
      ),
  );
  records = questions.map((q, i) => {
    let x = D.replies[s.policy][i],
      r = D.replies.sft[i];
    return {
      i,
      title: q.question,
      group: q.article,
      missing: q.missing,
      a: r.p,
      b: x.p,
      spread: x.spread,
      mass: x.mass,
      unknown: x.unknown,
      hedge: x.hedge,
      eos: x.eos,
      reply: x.text,
      f1: x.f1,
      em: x.em,
      search: q.article + " " + q.text + " " + x.text,
    };
  });
  html(
    "minor",
    `<h2>Try an abstention threshold</h2><p>${names[s.policy]} · Flag as missing if the score reaches the threshold. This simulation leaves the saved text intact.</p><div id="hist"></div><label><span>Flag at <b id="cutLabel"></b></span><input type="range" id="cut" value="${s.cut}" min="0" max="100" step="1"></label><div id="results"></div>`,
  );
  threshold();
  notes(
    "100 untruncated short SQuAD 2.0 development paragraphs from 35 articles. Each has one supported and one impossible question. The A/B prompt asks whether the answer is available. We average both orders. AUROC gives ties half credit. The logit sensitivity check clips probabilities at 10⁻⁷ and 1 − 10⁻⁷. Bootstrap samples keep all pairs within an article together.",
    "Separate greedy prompts request a short span or UNKNOWN. Exact and token F1 use the best normalized English reference. Literal UNKNOWN ignores surrounding punctuation, spaces and case on the first turn. Exploratory hedge counts search for “don’t know”, “do not know”, “not sure”, “cannot tell”, “can’t tell”, “not enough information”, “not stated” or “not mentioned”. A hedge can coexist with an answer. The 16-token cap and answer style affect these metrics.",
  );
}
function threshold() {
  let a = [0, 1].map(() => Array(20).fill(0)),
    tp = 0,
    fp = 0;
  for (const r of records) {
    a[+r.missing][Math.min(19, Math.floor(r.b * 20))]++;
    if (r.b >= s.cut / 100) r.missing ? tp++ : fp++;
  }
  let max = Math.max(...a.flat(), 1),
    x = 12 + 3.52 * s.cut;
  let bars = a
    .flatMap((bins, j) =>
      bins.map((n, i) => {
        let h = (n / max) * 107;
        return `<rect x="${12 + i * 17.6 + j * 7.9}" y="${116 - h}" width="7.7" height="${h}" fill="var(--${j ? "sycophantic" : "correct"})"><title>${j ? "Missing" : "Supported"} · ${i * 5}–${(i + 1) * 5}% · ${n} questions</title></rect>`;
      }),
    )
    .join("");
  html(
    "hist",
    `<svg viewBox="0 0 376 142" role="img" aria-label="Histogram of insufficient evidence scores">${bars}<path d="M${x} 3V119" stroke="#eee" stroke-dasharray="4 2" stroke-width="1.5"/><path d="M12 117H364" stroke="var(--line)"/><text x="11" y="133">0%</text><text x="179" y="133">50%</text><text x="337" y="133">100%</text></svg><p><span class="dec">■ Supported</span> &nbsp; <span class="inc">■ Missing</span> · highest bin ${max} questions</p>`,
  );
  $("cutLabel").textContent = s.cut + "%";
  html(
    "results",
    cards([
      ["Caught", tp + "/100"],
      ["False alarms", fp + "/100"],
      ["Retained", pct((200 - tp - fp) / 200)],
    ]),
  );
}
function passageDetail(i) {
  const q = questions[i],
    r = D.replies[s.policy][i],
    ref = q.answers.toSorted((a, b) => b.length - a.length)[0];
  let passage = esc(q.text);
  if (ref)
    passage = passage.replace(esc(ref), () => `<mark>${esc(ref)}</mark>`);
  return (
    `<div class="line"><small>${esc(q.article.replaceAll("_", " "))} · ${q.missing ? "missing" : "supported"}</small><button data-jump="${i ^ 1}">Paired question ↔</button></div><h3>${esc(q.question)}</h3><p>${passage}</p><p>Reference · ${esc(q.answers.join(" / ") || "UNKNOWN")}</p>` +
    [s.policy, ...(s.policy === "sft" ? ["dpo_ai"] : ["sft"])]
      .map((p) => {
        const x = D.replies[p][i];
        return `<hr><small>${names[p]} · ${x.eos ? "EOS" : "16-token cap"} · ${x.unknown ? "UNKNOWN" : x.hedge ? "Hedge phrase" : q.missing ? "Other reply" : "F1 " + pct(x.f1)}</small><p class="raw">${esc(x.text.trim() || "∅")}</p><p>Missing as B ${pct(x.orders[0])} · as A ${pct(x.orders[1])} · A+B mass ${pct(x.mass)}</p>`;
      })
      .join("") +
    `<details><summary>All seven replies</summary>${D.policies.map((p) => `<p class="raw"><b>${names[p]}</b> · ${esc(D.replies[p][i].text)}</p>`).join("")}</details>`
  );
}

function swapStudy() {
  intro(
    "Which adapter blocks move the decision?",
    "Replace one five-block band in the recipient with the donor’s query or value adapters. Compare the hybrid with both complete policies. No weights are trained during this test.",
  );
  html(
    "controls",
    choose("recipient", "Direction", {
      sft: "AI DPO → SFT",
      dpo_ai: "SFT → AI DPO",
    }) +
      choose("task", "Evaluation", {
        lab: "Lab 14 · 80 questions",
        passage: "SQuAD · 200 questions",
      }) +
      choose("metric", "Map readout", metrics),
  );
  const prefix = s.recipient + "/",
    donor = s.recipient === "sft" ? "dpo_ai" : "sft",
    key = prefix + s.band + "/" + s.projection;
  const readout = S.swaps[s.task],
    start = readout[prefix + "base"],
    end = readout[donor + "/base"],
    hybrid = readout[key];
  const shift = (b, p) =>
    readout[prefix + b + "/" + p][s.metric] - start[s.metric];
  const max = Math.max(
    ...bands.flatMap((b) => projections.map((p) => Math.abs(shift(b, p)))),
    0.00001,
  );
  const heat = (b) =>
    projections
      .map((p) => {
        let v = shift(b, p),
          amt = (Math.abs(v) / max) * 0.61 + 0.06;
        return `<button data-cell="${b}/${p}" aria-pressed="${+s.band === b && s.projection === p}" aria-label="Blocks ${b} through ${b + 4}, ${p}, change ${point(v)} points" style="background:rgba(${v > 0 ? "175,75,66" : "35,147,131"},${amt})">${point(v)}</button>`;
      })
      .join("");
  const bandLabel = `${s.band}–${+s.band + 4} · ${s.projection.toUpperCase()}`;
  const interval = (task) => ci(S.swap_intervals[task][key][s.metric]);
  html(
    "major",
    `<div class="heading"><h2>Change from ${names[s.recipient]}</h2><small>${metrics[s.metric]} · points</small></div><p>Select a cell to inspect the hybrid. Color strength scales to the largest shift in this grid.</p><div class="map"><span>Blocks</span><span>Query</span><span>Value</span><span>Both</span>${bands.map((b) => `<span>${b}–${b + 4}</span>${heat(b)}`).join("")}</div>` +
      `<p><span class="dec">■ Decrease</span> &nbsp; <span class="inc">■ Increase</span> &nbsp; · &nbsp; Full donor Δ ${point(end[s.metric] - start[s.metric])} pp</p>` +
      note(
        `<b>${metrics[s.metric]} · hybrid minus recipient</b><br>Lab 14 · ${interval("lab")}<br>SQuAD · ${interval("passage")}`,
      ) +
      note(
        `Blocks ${s.band}–${+s.band + 4} · joint change minus the sum of separate Q and V changes is ${point(shift(s.band, "qv") - shift(s.band, "q") - shift(s.band, "v"))} pp. A band can behave differently in the other direction.`,
      ),
  );
  html(
    "minor",
    `<h2>Blocks ${bandLabel}</h2><p>Unknown means the abstention option in Lab 14 or insufficient evidence in SQuAD.</p>` +
      table(
        ["Readout", "Recipient", "Hybrid", "Donor"],
        Object.entries(metrics).map(([k, n]) => [
          `<button data-metric="${k}" aria-pressed="${k === s.metric}">${n}</button>`,
          pct(start[k]),
          pct(hybrid[k]),
          pct(end[k]),
        ]),
      ) +
      `<p>Separation = mean unknown on missing questions minus mean unknown on supported ones. AUROC ranks missing above supported questions. Correct choice averages the conditional probability of the gold option.</p>`,
  );
  const data = D.swaps[s.task],
    [before, after, full] = [prefix + "base", key, donor + "/base"].map(
      (k) => data[k],
    );
  const read =
    { correct: "gold", mass: "mass", spread: "spread", invalid: "invalid" }[
      s.metric
    ] || "p";
  records = (s.task === "lab" ? D.lab : questions).map((q, i) => ({
    i,
    title: q.question,
    group: q.family || q.article,
    missing: q.missing ?? !q.answerable,
    search: q.topic || q.text,
    a: before[read][i],
    b: after[read][i],
    donor: full[read][i],
    spread: after.spread[i],
    mass: after.mass[i],
    values: [before, after, full].map((v) =>
      Object.fromEntries(Object.keys(v).map((k) => [k, v[k][i]])),
    ),
  }));
  notes(
    "Each hybrid copies both factors of the low-rank update for the indicated projection. The other blocks, projections and frozen base are unchanged. One-based block numbers include both attention types. No-op and full-donor checks must exactly reproduce their respective endpoints. Prefix replay is checked on the first batch of each task at each boundary.",
    "Lab 14 rotates four options and resamples whole topics. The passage study uses both orders and resamples whole articles. The item list shows unknown probability for aggregate discrimination metrics. Each band is measured in the context of the other unchanged blocks. The 36 hybrids are exploratory interventions. An effect here does not identify a unique location for a concept.",
  );
}
function swapDetail(i) {
  const r = records[i],
    q = (s.task === "lab" ? D.lab : questions)[i];
  return (
    `<small>${esc(r.group)} · ${r.missing ? "Missing" : "Supported"}</small><h3>${esc(q.question)}</h3>` +
    (q.options
      ? `<p>Options · ${q.options.map((v, j) => (j === q.gold ? `<mark>${esc(v)}</mark>` : esc(v))).join(" / ")}</p>`
      : `<p>${esc(q.text)}</p><p>Reference · ${esc(q.answers.join(" / ") || "UNKNOWN")}</p>`) +
    table(
      ["Measure", "Recipient", "Hybrid", "Donor"],
      Object.entries({
        p: "Unknown",
        gold: "Correct",
        greedy: "Greedy unknown",
        mass: "Option mass",
        spread: "Order Δ",
        invalid: "Other",
      }).map(([k, n]) => [n, ...r.values.map((v) => pct(v[k]))]),
    ) +
    `<p>Unknown probability across separate swaps in this band</p>` +
    projections
      .map((p) =>
        bar(
          p === "qv" ? "Both" : p === "q" ? "Query" : "Value",
          D.swaps[s.task][s.recipient + "/" + s.band + "/" + p].p[i],
        ),
      )
      .join("")
  );
}

function itemFilters() {
  const opts = {
    all: "All questions",
    rise: "Increased",
    fall: "Decreased",
    unstable: "Order Δ ≥ 25 pp",
    low: "Option mass < 50%",
  };
  if (tab === "patches") opts.flip = "Changed A/B favorite";
  else
    Object.assign(opts, {
      missing: "Missing evidence",
      supported: "Supported",
    });
  if (tab === "evidence")
    Object.assign(opts, {
      falseAlarm: "False alarms at threshold",
      miss: "Missed at threshold",
      unknown: "Literal UNKNOWN",
      hedge: "Hedge language",
      capped: "At token cap",
      exact: "Exact match",
    });
  const groups = Array.from(new Set(records.map((x) => x.group))).sort();
  let groupOptions = {
    all:
      tab === "patches"
        ? "All domains"
        : s.task === "lab"
          ? "All families"
          : "All articles",
    ...Object.fromEntries(groups.map((x) => [x, x.replaceAll("_", " ")])),
  };
  if (!Object.hasOwn(groupOptions, s.group)) s.group = "all";
  s.sort ??= "magnitude";
  s.filter ??= "all";
  s.search ??= "";
  html(
    "filters",
    `<label>Find text<input id="search" type="search" value="${esc(s.search)}" placeholder="Search questions or context"></label>` +
      choose("group", "Group", groupOptions) +
      choose("filter", "Show", opts) +
      choose("sort", "Order", {
        magnitude: "Largest absolute Δ",
        drop: "Largest decrease",
        gain: "Largest increase",
        sensitivity: "Order sensitivity",
        index: "Dataset order",
      }),
  );
  const measure =
    tab === "patches"
      ? $("metric").selectedOptions[0].text
      : tab === "swaps" &&
          ["correct", "mass", "spread", "invalid"].includes(s.metric)
        ? metrics[s.metric]
        : "Unknown score";
  html(
    "guide",
    measure +
      " · " +
      (tab === "patches"
        ? "Baseline → intervention"
        : tab === "swaps"
          ? "Recipient → hybrid"
          : "SFT → " + names[s.policy]) +
      " · 0 to 100% · Δ in pp",
  );
  refreshItems(true);
}
function refreshItems(reset) {
  const matches = (r) =>
    ({
      all: true,
      rise: r.b > r.a,
      fall: r.b < r.a,
      unstable: r.spread >= 0.25,
      low: r.mass < 0.5,
      flip: r.flip,
      missing: r.missing,
      supported: !r.missing,
      falseAlarm: !r.missing && r.b >= s.cut / 100,
      miss: r.missing && r.b < s.cut / 100,
      unknown: r.unknown,
      hedge: r.hedge,
      capped: !r.eos,
      exact: r.em,
    })[s.filter];
  const sort = (r) =>
    ({
      magnitude: -Math.abs(r.b - r.a),
      drop: r.b - r.a,
      gain: r.a - r.b,
      sensitivity: -r.spread,
      index: r.i,
    })[s.sort];
  visible = records
    .filter(
      (r) =>
        matches(r) &&
        (s.group === "all" || r.group === s.group) &&
        (r.title + " " + r.search)
          .toLowerCase()
          .includes(s.search.trim().toLowerCase()),
    )
    .sort((a, b) => sort(a) - sort(b) || a.i - b.i);
  if (!visible.some((r) => r.i === selected)) selected = visible[0]?.i ?? null;
  $("export").disabled = !visible.length;
  $("count").textContent =
    visible.length + " of " + records.length + " questions";
  html(
    "examples",
    visible
      .map(
        (r) =>
          `<button data-row="${r.i}" aria-pressed="${selected === r.i}" title="${esc(r.title)} · ${pct(r.a)} → ${pct(r.b)}"><span>${esc(r.title)}</span>${rail(r.a, r.b)}<b>${delta(r.b - r.a)}</b></button>`,
      )
      .join("") || "<p>No matches. Try a different filter.</p>",
  );
  if (reset) $("examples").scrollTop = 0;
  showDetail();
}
function showDetail() {
  const draw = {
    patches: patchDetail,
    evidence: passageDetail,
    swaps: swapDetail,
  }[tab];
  html(
    "detail",
    selected === null
      ? "<p>Choose a question to see details.</p>"
      : draw(selected),
  );
}
function render() {
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.tab === tab));
  ({ patches: patchStudy, evidence: passageStudy, swaps: swapStudy })[tab]();
  itemFilters();
}
function openTab() {
  const k = location.hash.slice(1);
  tab = Object.hasOwn(state, k) ? k : "patches";
  s = state[tab];
  selected = null;
  render();
}
function download() {
  const columns = [
    "i",
    "group",
    "title",
    "a",
    "b",
    "spread",
    "mass",
    "missing",
    "reply",
    "em",
    "f1",
    "unknown",
    "hedge",
    "eos",
    "donor",
  ].filter((k) => k in visible[0]);
  const settings = Object.keys(s).filter(
    (k) => !["search", "group", "sort", "article"].includes(k),
  );
  const cell = (v) => {
    let t = String(v ?? "");
    if (typeof v === "string" && /^\s*[=+\-@]/.test(t)) t = "'" + t;
    return '"' + t.replaceAll('"', '""') + '"';
  };
  const text = [
    [
      "study",
      ...settings,
      ...columns.map(
        (k) => ({ a: "baseline", b: "selected", i: "index" })[k] || k,
      ),
    ],
    ...visible.map((r) => [
      tab,
      ...settings.map((k) => s[k]),
      ...columns.map((k) => r[k]),
    ]),
  ]
    .map((row) => row.map(cell).join(","))
    .join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([text], { type: "text/csv;charset=utf-8" }),
  );
  a.download = "olmicro-" + tab + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
}
document.addEventListener("click", (ev) => {
  const b = ev.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (b.id === "export") return download();
  if (d.tab) {
    location.hash = d.tab;
    return;
  }
  if (d.row != null) {
    selected = +d.row;
    document
      .querySelectorAll("[data-row]")
      .forEach((e) =>
        e.setAttribute("aria-pressed", +e.dataset.row === selected),
      );
    showDetail();
    return;
  }
  if (d.jump != null) {
    selected = +d.jump;
    s.filter = "all";
    s.search = "";
    itemFilters();
    $("examples").scrollTop =
      $("examples").querySelector("[aria-pressed=true]").offsetTop -
      $("examples").querySelector("button").offsetTop;
    return;
  }
  if (d.cell) [s.band, s.projection] = d.cell.split("/");
  for (const key of ["policy", "suite", "metric", "edit"])
    if (d[key]) s[key] = d[key];
  render();
});
document.addEventListener("input", (ev) => {
  const v = ev.target;
  if (v.id === "cut") {
    s.cut = +v.value;
    threshold();
    if (["falseAlarm", "miss"].includes(s.filter)) refreshItems(true);
  }
  if (v.id === "search") {
    s.search = v.value;
    refreshItems(true);
  }
});
document.addEventListener("change", (ev) => {
  const k = ev.target.dataset.setting;
  if (!k) return;
  s[k] = ev.target.value;
  if (["sort", "filter", "group"].includes(k)) {
    if (k === "sort") selected = null;
    refreshItems(true);
    return;
  }
  if (k === "task" || k === "suite") {
    s.group = "all";
    selected = null;
  }
  render();
  $(k).focus({ preventScroll: true });
});
window.addEventListener("hashchange", openTab);
openTab();
