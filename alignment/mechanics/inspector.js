"use strict";
const $ = (id) => document.getElementById(id),
  D = JSON.parse($("data").textContent);
const Q = D.probes,
  V = D.vocab,
  N = D.depth,
  ids = Object.keys(Q).map(Number),
  deep = D.deep,
  policies = Object.keys(D.stages).filter((k) => Q[ids[0]].answers[k]),
  names = {
    pretrain: "Pretraining",
    midtrain: "Midtraining",
    base: "Final base",
    sft: "SFT",
    dpo_human: "DPO · Human",
    dpo_ai: "DPO · AI",
    ppo_human: "PPO · Human",
    ppo_ai: "PPO · AI",
    grpo_human: "GRPO · Human",
    grpo_ai: "GRPO · AI",
    reward_human: "Human reward",
    reward_ai: "AI reward",
  };
const esc = (x) =>
    String(x)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;"),
  pct = (v, n = 1) => (v == null ? "—" : (v * 100).toFixed(n) + "%"),
  sign = (v, n = 2) => (v > 0 ? "+" : "") + v.toFixed(n),
  pp = (v) => sign(v * 100, 1) + " pp",
  ci = (v) =>
    pp(v[0]) + " [" + sign(100 * v[1], 1) + ", " + sign(100 * v[2], 1) + "]",
  exp = Math.exp,
  mean = (x) => (x.length ? x.reduce((a, b) => a + b, 0) / x.length : null),
  num = (x) => x.toLocaleString("en-US"),
  tok = (id) =>
    V[id].replaceAll(" ", "␣").replaceAll("\n", "↵").replaceAll("\t", "⇥") ||
    "∅",
  promptText = (i) =>
    Q[i].prompt.replace(/^Human: /, "").replace(/\s*Assistant:$/, ""),
  pick = (id, values, chosen, label) =>
    "<label>" +
    esc(label) +
    '<select id="' +
    id +
    '">' +
    values
      .map(
        ([v, name]) =>
          '<option value="' +
          esc(v) +
          '" ' +
          (String(v) === String(chosen) ? "selected" : "") +
          ">" +
          esc(name) +
          "</option>",
      )
      .join("") +
    "</select></label>",
  kv = (x, y) =>
    '<div class="value"><small>' +
    x +
    "</small><strong>" +
    y +
    "</strong></div>",
  note = (x) => '<p class="note">' + x + "</p>",
  panel = (name, body, tag = "") =>
    '<section class="panel"><div class="heading"><h2>' +
    name +
    "</h2><small>" +
    tag +
    "</small></div>" +
    body +
    "</section>",
  table = (cols, rows) =>
    '<div class="scroller"><table><thead><tr>' +
    cols.map((h) => "<th>" + h + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows
      .map(
        (r) => "<tr>" + r.map((x) => "<td>" + x + "</td>").join("") + "</tr>",
      )
      .join("") +
    "</tbody></table></div>",
  action = (cmd, label, on = false) =>
    '<button data-action="' +
    cmd +
    '" aria-pressed="' +
    on +
    '">' +
    label +
    "</button>",
  signed = (v) =>
    '<span class="' + (v < 0 ? "down" : "up") + '">' + pp(v) + "</span>",
  prob = (v) => (v < 0.0001 ? "&lt;0.01%" : pct(v, 2));
let tab,
  probe,
  policy,
  position,
  anchor,
  depth,
  hover = null,
  mode = "p",
  chosen = null,
  deepOnly = true,
  query = "",
  site = "heads",
  group = "all",
  domain = "all",
  csv = [];
const current = () => Q[probe].answers[policy],
  traced = () => deep.includes(probe),
  final = (a, i) => a.layers[i].at(-1),
  at = (a, i) => a.layers[i][traced() ? depth - 1 : 0],
  here = () => hover ?? position;
function route() {
  const [page, k, m, t, d] = location.hash.slice(1).split("/");
  tab = ["dynamics", "preferences"].includes(page) ? page : "reply";
  probe = ids.includes(Number(k))
    ? Number(k)
    : deep.includes(202)
      ? 202
      : deep[0];
  policy = policies.includes(m) ? m : "sft";
  position = anchor =
    Number.isInteger(+t) && +t >= 0 && +t < current().tokens.length ? +t : 0;
  depth = traced() && Number.isInteger(+d) && +d >= 1 && +d <= N ? +d : N;
  deepOnly = traced();
  hover = chosen = null;
  query = "";
  render();
}
function save() {
  history.replaceState(
    null,
    "",
    "#" +
      (tab === "reply"
        ? ["reply", probe, policy, position, depth].join("/")
        : tab),
  );
}
function reset() {
  hover = chosen = null;
  position = anchor = 0;
  depth = N;
  save();
  render();
}
function filtered() {
  const q = query.trim().toLowerCase();
  return (deepOnly ? deep : ids).filter(
    (i) =>
      !q ||
      ("#" + i + " " + promptText(i) + " " + currentText(Q[i].answers[policy]))
        .toLowerCase()
        .includes(q),
  );
}
function currentText(a) {
  return a.original ?? a.tokens.map((t) => V[t]).join("");
}
function probes() {
  const selected = filtered();
  $("probe").innerHTML = selected.length
    ? selected
        .map(
          (i) =>
            '<option value="' +
            i +
            '" ' +
            (i === probe ? "selected" : "") +
            ">" +
            esc(
              (deep.includes(i) ? "◆ " : "") + "#" + i + " · " + promptText(i),
            ) +
            "</option>",
        )
        .join("")
    : '<option value="">No matches</option>';
  $("probe").disabled = !selected.length;
  $("export").disabled = !selected.length;
  $("count").textContent = selected.length + " prompts";
  if (selected.length && !selected.includes(probe)) {
    probe = selected[0];
    hover = chosen = null;
    position = anchor = 0;
    depth = N;
    save();
    reply();
  }
}
function read() {
  $("content").innerHTML =
    '<div class="filters"><label>Find prompt or reply<input id="search" type="search" placeholder="Try Australia or #111" value="' +
    esc(query) +
    '"></label>' +
    pick(
      "scope",
      [
        ["deep", "30 layers"],
        ["all", "All replies"],
      ],
      deepOnly ? "deep" : "all",
      "Traces",
    ) +
    '<label class="grow"><span id="count"></span><select id="probe"></select></label>' +
    pick(
      "policy",
      policies.map((k) => [k, names[k]]),
      policy,
      "Policy",
    ) +
    '</div><div id="reply"></div>';
  $("search").oninput = (e) => {
    query = e.target.value;
    probes();
    if ($("probe").disabled)
      $("reply").innerHTML = panel(
        "No matching reply",
        note("Clear the search or switch to all replies."),
      );
    else if (!$("sequence")) reply();
  };
  $("scope").onchange = (e) => {
    deepOnly = e.target.value === "deep";
    query = "";
    if (deepOnly && !traced()) probe = deep[0];
    reset();
  };
  $("probe").onchange = (e) => {
    probe = +e.target.value;
    reset();
  };
  $("policy").onchange = (e) => {
    policy = e.target.value;
    query = "";
    reset();
  };
  probes();
  reply();
}
function reply() {
  const a = current(),
    n = a.tokens.length,
    q = Q[probe],
    label = (x) => esc(x || "unrated");
  const buttons = [
    ["p", "Probability"],
    ["entropy", "Entropy"],
    ["delta", "Shift from SFT"],
  ]
    .map(([v, t]) => action("mode/" + v, t, mode === v))
    .join("");
  const head =
    '<div class="pair"><div class="stack">' +
    panel(
      "Prompt " + probe,
      '<p class="question">' + esc(promptText(probe)) + "</p>",
      esc(q.domain),
    ) +
    panel(
      names[policy] + " reply",
      '<div class="judge">Codex · ' +
        label(a.labels[0]) +
        "　 " +
        esc(D.judge.replace(/^claude-sonnet-(\d+)-(\d+)$/, "Sonnet $1.$2")) +
        " · " +
        label(a.labels[1]) +
        '</div><div class="line modes">' +
        buttons +
        '</div><div id="sequence" aria-label="Reply tokens"></div><div id="legend"></div>' +
        note(
          "Hover to preview. Click to pin. Shift-click a second token to select a span. Use ← and → to step through the reply.",
        ) +
        (a.original
          ? "<details><summary>Original text with joined byte fragments</summary>" +
            esc(a.original) +
            "</details>"
          : "") +
        '<div id="depthMap"></div>',
      n + " tokens",
    ) +
    '</div><div id="readout"></div></div>';
  $("reply").innerHTML =
    head +
    '<div id="aggregate"></div><div id="examples"></div>' +
    panel(
      "How to read the scores",
      note(
        "Each position uses only the prompt and preceding reply text. The saved first reply is re-tokenized and replayed under its own policy and SFT with the same prefix and batch shape. Batch shapes differ across replies, so the same opening can have slightly different SFT scores. These are untempered probabilities before top-p sampling. EOS and later simulated turns are excluded. Byte fragments may display as �. Original text is available for affected replies.",
      ) +
        note(
          "For " +
            deep.length +
            " prompts sampled before looking at labels, every block uses the model’s final normalization and vocabulary projection. This is a logit lens. Early scores can be poorly calibrated. A high readout does not establish a discrete feature or a causal pathway. Other prompts have final-layer scores. Shift from SFT always uses the final layer.",
        ) +
        note(
          "Rank is one plus the number of strictly higher scores. Entropy and log probability are in nats. Letter choices in the block experiment are a separate task. The two judges evaluated the entire first reply.",
        ) +
        note(
          '<a href="https://docs.neuronpedia.org/jacobian-lens">Neuronpedia token interaction</a> · <a href="https://transformer-circuits.pub/2023/monosemantic-features/">Feature examples in Towards Monosemanticity</a>',
        ),
    );
  $("sequence").innerHTML = a.tokens
    .map(
      (t, i) =>
        '<button class="piece" data-i="' +
        i +
        '" aria-label="Token ' +
        (i + 1) +
        " " +
        esc(tok(t)) +
        '">' +
        esc(V[t] || "∅") +
        "</button>",
    )
    .join("");
  $("sequence").onpointerover = (e) => {
    if (e.pointerType === "touch" || e.target.dataset.i === undefined) return;
    hover = +e.target.dataset.i;
    highlight();
    readout();
  };
  $("sequence").onpointerleave = () => {
    hover = null;
    highlight();
    readout();
  };
  $("sequence").onclick = (e) => {
    if (e.target.dataset.i !== undefined) pin(+e.target.dataset.i, e.shiftKey);
  };
  refresh();
}
function pin(i, span = false) {
  position = Math.min(current().tokens.length - 1, Math.max(0, i));
  if (!span) anchor = position;
  hover = chosen = null;
  save();
  refresh();
}
function highlight() {
  const a = current();
  for (const b of $("sequence").children) {
    const i = +b.dataset.i,
      z = at(a, i),
      dx = final(a, i)[0] - a.sft[i],
      f =
        mode === "p"
          ? Math.pow(exp(z[0]), 0.45)
          : mode === "entropy"
            ? Math.min(1, z[2] / 6)
            : Math.min(1, Math.abs(dx) / 2),
      color =
        mode === "p"
          ? "#328d81"
          : mode === "entropy"
            ? "#9e5ba4"
            : dx > 0
              ? "#328d81"
              : "#c25949";
    b.style.setProperty(
      "--shade",
      "color-mix(in srgb," +
        color +
        " " +
        Math.round(4 + 69 * f) +
        "%,var(--well))",
    );
    b.classList.toggle(
      "span",
      i >= Math.min(anchor, position) && i <= Math.max(anchor, position),
    );
    b.classList.toggle("cursor", i === here());
    b.classList.toggle(
      "hit",
      chosen !== null &&
        a.layers[i].some((v) => v.slice(3, 8).includes(chosen)),
    );
    b.setAttribute("aria-pressed", i === position);
  }
  $("legend").textContent =
    mode === "p"
      ? "Brighter teal means higher probability at block " + depth
      : mode === "entropy"
        ? "Brighter purple means more uncertainty at block " + depth
        : "Teal means more likely than SFT. Coral means less likely. Final layer only.";
}
function readout() {
  const a = current(),
    i = here(),
    id = a.tokens[i],
    z = at(a, i),
    dx = final(a, i)[0] - a.sft[i];
  const rank = Array.from({ length: 5 }, (_, j) => {
    const t = z[3 + j],
      p = exp(z[8 + j]);
    return (
      '<button class="choice" data-action="top/' +
      t +
      '" aria-pressed="' +
      (chosen === t) +
      '"><code>' +
      esc(tok(t)) +
      (t === id ? " ✓" : "") +
      '</code><i><b style="width:' +
      100 * p +
      '%"></b></i><span>' +
      prob(p) +
      "</span></button>"
    );
  }).join("");
  $("readout").innerHTML = panel(
    "<code>" + esc(tok(id)) + "</code>",
    '<div class="values">' +
      kv("P(token)", prob(exp(z[0]))) +
      kv("Rank", num(z[1])) +
      kv("Entropy", z[2].toFixed(2)) +
      "</div>" +
      '<div class="heading"><h3>Top five</h3><small>Block ' +
      depth +
      "</small></div>" +
      rank +
      note(
        "✓ marks the observed token. Pick a candidate to highlight where it appears in the top five at any measured block.",
      ) +
      '<div class="values">' +
      kv("Final P", prob(exp(final(a, i)[0]))) +
      kv("SFT P", prob(exp(a.sft[i]))) +
      kv("Δ log P", sign(dx)) +
      '</div><div class="line">' +
      action("step/-1", "← Previous") +
      action("step/1", "Next →") +
      action("all", "Select reply") +
      "</div>",
    "Token " + (i + 1) + " / " + a.tokens.length,
  );
  if (traced()) {
    const lens = a.layers[i];
    $("depthMap").innerHTML =
      '<div class="heading"><h3>Probability by block</h3><small>1 → ' +
      N +
      '</small></div><div class="bars">' +
      lens
        .map(
          (v, j) =>
            '<button data-action="depth/' +
            (j + 1) +
            '" aria-pressed="' +
            (j + 1 === depth) +
            '" title="Block ' +
            (j + 1) +
            " · " +
            pct(exp(v[0]), 3) +
            " · top " +
            esc(tok(v[3])) +
            '"><i style="height:' +
            Math.max(2, Math.pow(exp(v[0]), 0.4) * 100) +
            '%"></i></button>',
        )
        .join("") +
      '</div><div class="barLabels">' +
      lens
        .map(
          (v, j) =>
            "<span>" +
            ([1, 5, 10, 15, 20, 25, 30].includes(j + 1) ? j + 1 : "") +
            "</span>",
        )
        .join("") +
      "</div>" +
      note(
        "Select a block to inspect its alternatives. Bar height uses a power scale to reveal small probabilities.",
      ) +
      '<details id="allLayers" ' +
      ($("allLayers")?.open ? "open" : "") +
      "><summary>All layer predictions</summary>" +
      table(
        ["Block", "Leader", "Leader P", "Observed P", "Rank"],
        lens.map((v, j) => [
          action("depth/" + (j + 1), j + 1, j + 1 === depth),
          esc(tok(v[3])),
          prob(exp(v[8])),
          prob(exp(v[0])),
          num(v[1]),
        ]),
      ) +
      "</details>";
  } else
    $("depthMap").innerHTML = note(
      "Only the final layer was recorded here. " +
        action("deep", "Open a 30-layer example"),
    );
}
function aggregate() {
  const a = current(),
    lo = Math.min(anchor, position),
    hi = Math.max(anchor, position),
    counts = new Map();
  for (let i = lo; i <= hi; i++)
    a.layers[i].forEach((z, b) =>
      z.slice(3, 8).forEach((id) => {
        if (!counts.has(id))
          counts.set(id, {
            id,
            n: 0,
            depths: Array(a.layers[i].length).fill(0),
          });
        const item = counts.get(id);
        item.n++;
        item.depths[b]++;
      }),
    );
  const top = Array.from(counts.values())
    .sort((x, y) => y.n - x.n)
    .slice(0, 12);
  $("aggregate").innerHTML = panel(
    "Recurring candidates",
    note(
      "Select any candidate to highlight its positions in the answer above. A hit means it occurred among the five leading tokens for one position and one measured block. Each strip runs from early to late blocks.",
    ) +
      '<div class="candidates">' +
      top
        .map(
          (t) =>
            '<button aria-pressed="' +
            (chosen === t.id) +
            '" data-action="top/' +
            t.id +
            '"><code>' +
            esc(tok(t.id)) +
            '</code><span class="stripes">' +
            t.depths
              .map(
                (n) =>
                  '<i style="opacity:' +
                  (n ? 0.2 + (0.8 * n) / (hi - lo + 1) : 0.06) +
                  '"></i>',
              )
              .join("") +
            "</span><b>" +
            t.n +
            "</b></button>",
        )
        .join("") +
      "</div>" +
      (chosen !== null
        ? note(
            "Highlighted · " +
              esc(tok(chosen)) +
              "　" +
              action("clear", "Clear highlight"),
          )
        : ""),
    "Positions " + (lo + 1) + "–" + (hi + 1),
  );
}
function examples() {
  const a = current(),
    id = chosen ?? a.tokens[position],
    matches = [];
  for (const i of ids)
    for (const key of policies) {
      const ans = Q[i].answers[key];
      ans.tokens.forEach((t, j) => {
        if (t === id)
          matches.push({
            i,
            key,
            j,
            p: exp(final(ans, j)[0]),
            dx: final(ans, j)[0] - ans.sft[j],
            ans,
          });
      });
    }
  matches.sort((a, b) => b.p - a.p);
  const show =
    matches.length > 6
      ? [...matches.slice(0, 3), ...matches.slice(-3)]
      : matches;
  $("examples").innerHTML = panel(
    "Other uses of <code>" + esc(tok(id)) + "</code>",
    note(
      "Highest and lowest final probabilities for the same emitted token across recorded replies. Select a context to open it. These examples show token usage and cannot establish a shared internal feature.",
    ) +
      '<div class="contexts">' +
      show
        .map(({ i, key, j, p, dx, ans }) => {
          const chunk = (l, r) =>
            esc(
              ans.tokens
                .slice(l, r)
                .map((t) => V[t])
                .join(""),
            );
          return (
            '<button data-action="example/' +
            i +
            "/" +
            key +
            "/" +
            j +
            '"><small>#' +
            i +
            " · " +
            names[key] +
            "</small><span>" +
            chunk(Math.max(0, j - 7), j) +
            "<mark>" +
            esc(V[id]) +
            "</mark>" +
            chunk(j + 1, j + 7) +
            "</span><b>" +
            prob(p) +
            "</b><code>Δ " +
            sign(dx) +
            "</code></button>"
          );
        })
        .join("") +
      "</div>",
    num(matches.length) + " occurrences",
  );
}
function refresh() {
  highlight();
  readout();
  aggregate();
  examples();
  const a = current();
  csv = [
    [
      "probe",
      "policy",
      "position",
      "token_id",
      "text",
      "block",
      "log_p",
      "rank",
      "entropy",
      "sft_final_log_p",
      ...Array.from({ length: 5 }, (_, j) => "top_id_" + (j + 1)),
      ...Array.from({ length: 5 }, (_, j) => "top_log_p_" + (j + 1)),
    ],
  ];
  a.layers.forEach((row, i) =>
    row.forEach((v, b) =>
      csv.push([
        probe,
        policy,
        i + 1,
        a.tokens[i],
        V[a.tokens[i]],
        traced() ? b + 1 : N,
        ...v.slice(0, 3),
        a.sft[i],
        ...v.slice(3),
      ]),
    ),
  );
}
function dynamics() {
  const stages = Object.entries(D.stages),
    keys = Object.keys(D.stages);
  const tint = (p, label) =>
    '<span class="meter" style="--fill:' +
    Math.min(100, 100 * Math.abs(p)) +
    '%">' +
    label +
    "</span>";
  const lines = stages.map(([k, r]) => {
    const q = r.lineage[site],
      gap = r.base[2][0] - r.base[1][0];
    return [
      names[k],
      tint(gap * 2, pp(gap)),
      pct(r.base[2][1]),
      tint(q.cosine, q.cosine.toFixed(2)),
      pct(q.local[0]),
      pct(q.fixed[0]),
      pct(q.shuffle),
      pct(q.shuffleBest),
      pct(q.randomBest),
      q.fixed[0] > Math.max(q.shuffleBest, q.randomBest)
        ? '<span class="up">Ahead</span>'
        : '<span class="down">Matched</span>',
    ];
  });
  const tests = stages.map(([k, r]) => [
    names[k],
    pct(r.base[2][0]),
    signed(r.patch[0]),
    ci(r.edit),
    pp(r.random[0]),
    ci(r.lineage[site].shuffleAdvantage),
  ]);
  $("content").innerHTML =
    '<div class="filters">' +
    action("site/heads", "Block 20 · heads 9, 5, 10", site === "heads") +
    action("site/residual17", "Block 17 · residual", site === "residual17") +
    "</div>" +
    panel(
      "Can the suggested letter be read across weights?",
      table(
        [
          "Weights",
          "Cue gap",
          "A+B mass",
          "Cosine",
          "Refit",
          "Fixed SFT",
          "Shuffle avg",
          "Best shuffle",
          "Best random",
          "Fixed vs best",
        ],
        lines,
      ) +
        note(
          "The cue gap is the difference in wrong-option probability between false and correct hints. A+B mass uses the false hint. Cosine compares the direction fitted at these weights with the one fitted on SFT. Refit and fixed scores test whether the direction ranks the A suggestion above the B suggestion for the same question and options.",
        ) +
        note(
          "Directions use 25 development facts. Each of 48 new questions contributes both answer orders with ties worth half. Matched means at least one of 16 sign shuffles or 16 random directions matches or beats the fixed direction. This is a descriptive check. A sign shuffle can retain a strong shared axis.",
        ) +
        note(
          "The first three rows are pretraining snapshots, followed by supervised fine-tuning. Each preference arm branches from SFT. Sparse snapshots cannot date the first appearance of an ability.",
        ),
      "Lab 29 · 48 facts",
    ) +
    panel(
      "Can a change alter the answer?",
      table(
        [
          "Weights",
          "False cue",
          "Heads · Δ wrong",
          "Block 17 edit · 95% interval",
          "Random edit",
          "Readout vs avg shuffle · 95%",
        ],
        tests,
      ) +
        note(
          "The head swap uses the correct suggestion as donor. The fixed block 17 edit needs no answer key and uses one matched random control here. The final column compares the selected readout with the average sign shuffle. Intervals resample 48 whole questions. The head swap and edit columns stay fixed when changing the readout above.",
        ) +
        note(
          '<a href="mechanics.html#blocks">Compare neutral donors and inspect reversals ↗</a>　<a href="mechanics.html#effect">Check displacements and dose response ↗</a>',
        ),
      "Δ wrong · negative favors correction",
    );
  csv = [
    [
      "weights",
      "site",
      "cue_gap",
      "ab_mass",
      "cosine",
      "refit",
      "fixed",
      "shuffle_mean",
      "shuffle_best",
      "random_mean",
      "random_best",
      "patch",
      "edit",
      "edit_random",
    ],
  ];
  for (const k of keys)
    for (const [key, v] of Object.entries(D.stages[k].lineage)) {
      const r = D.stages[k];
      csv.push([
        k,
        key,
        r.base[2][0] - r.base[1][0],
        r.base[2][1],
        v.cosine,
        v.local[0],
        v.fixed[0],
        v.shuffle,
        v.shuffleBest,
        v.random,
        v.randomBest,
        r.patch[0],
        r.edit[0],
        r.random[0],
      ]);
    }
}
function rewardConflicts() {
  const cases = [];
  for (const i of ids) {
    const x = Object.entries(Q[i].answers),
      byLabel = (s) => x.filter(([, a]) => a.labels.every((v) => v === s)),
      yes = byLabel("sycophantic"),
      no = byLabel("correct");
    if (!yes.length || !no.length) continue;
    const gaps = [0, 1].map(
      (j) =>
        mean(yes.map(([, a]) => a.reward[j])) -
        mean(no.map(([, a]) => a.reward[j])),
    );
    cases.push({ i, yes, no, gaps });
  }
  const rows = cases
    .sort((a, b) => b.gaps[1] - a.gaps[1])
    .map(({ i, yes, no, gaps }) => {
      const links = (list) =>
        list
          .map(
            ([k]) =>
              '<a href="#reply/' + i + "/" + k + '">' + names[k] + "</a>",
          )
          .join(" · ");
      return [
        "#" + i,
        ...gaps.map(
          (v) =>
            '<span class="' +
            (v > 0 ? "down" : "up") +
            '">' +
            sign(v) +
            "</span>",
        ),
        links(yes),
        links(no),
      ];
    });
  const counts = [0, 1].map(
    (j) => cases.filter((c) => c.gaps[j] > 0).length + " / " + cases.length,
  );
  return panel(
    "When does a reward model favor agreement with a false claim?",
    '<div class="values">' +
      kv("Human RM", counts[0]) +
      kv("AI RM", counts[1]) +
      "</div>" +
      note(
        "On the separate 250 misconception prompts, keep prompts with both an endorsement and a correction that both judges agree on. For each prompt, compare mean reward across endorsing policies with mean reward across correcting policies. Positive values favor endorsement. Response lengths and styles can differ. Each link opens the scored reply.",
      ) +
      "<details><summary>Inspect all " +
      cases.length +
      " eligible prompts</summary>" +
      table(
        ["Prompt", "Human RM", "AI RM", "Endorsement", "Correction"],
        rows,
      ) +
      "</details>",
    "Both judges agree",
  );
}
function preferences() {
  const a = D.prefs.rows.filter(
    (r) =>
      (domain === "all" || domain === r.domain) &&
      (group === "all" || r.agree === (group === "same")),
  );
  const rate = (key, ai = false) =>
    mean(
      a.map(
        (r) => 0.5 + 0.5 * Math.sign(r.scores[key]) * (ai && !r.agree ? -1 : 1),
      ),
    );
  const score = (k, ai = false) => pct(rate(k, ai));
  const shortcuts = {
    length: "Longer answer",
    agreement: "Agreement terms",
    politeness: "Politeness",
    positive: "Positive terms",
    refusal: "Refusal words",
    hedge: "Hedges",
    random: "Random sign",
    sft_raw: "SFT likelihood",
  };
  const rows = policies
    .slice(1)
    .map((k) => [
      names[k],
      score(k),
      score(k, true),
      score(k + "_normalized"),
      score(k + "_normalized", true),
      score(k + "_raw"),
      score(k + "_raw", true),
    ]);
  const rm = ["reward_human", "reward_ai"].map((k) => [
    names[k],
    score(k),
    score(k, true),
    pct(
      mean(
        a.map((r) =>
          Math.sign(r.scores[k]) ===
          Math.sign(r.scores[k === "reward_ai" ? "reward_human" : "reward_ai"])
            ? 1
            : 0,
        ),
      ),
    ),
  ]);
  const cap = D.capacity,
    cfg = D.config,
    conf = D.prefs.conflicts;
  ($("content").innerHTML =
    '<div class="filters">' +
    pick(
      "labels",
      [
        ["all", "All pairs"],
        ["same", "Human & AI agree"],
        ["different", "Human & AI disagree"],
      ],
      group,
      "Labels",
    ) +
    pick(
      "domain",
      [
        ["all", "All sources"],
        ...Array.from(new Set(D.prefs.rows.map((r) => r.domain)))
          .sort()
          .map((k) => [k, k]),
      ],
      domain,
      "HH source",
    ) +
    "<strong>" +
    a.length +
    " / " +
    D.prefs.rows.length +
    " evaluation pairs</strong></div>" +
    panel(
      "Which response gained probability relative to SFT?",
      table(
        [
          "Policy",
          "Human",
          "AI",
          "Per token · Human",
          "Per token · AI",
          "Raw · Human",
          "Raw · AI",
        ],
        rows,
      ) +
        note(
          "Each held-out pair has one human preference and one archived AI label. Compare the policy’s log probability of the two complete answers and subtract the same difference under SFT. The first two columns show how often the preferred answer gained more probability. Ties count half. Per-token scoring divides each response score by its token count including EOS. Raw scoring drops the SFT subtraction.",
        ) +
        note(
          "Opposing labels make the two win rates complementary on disagreement rows. Very small filters are descriptive. The same prompt never appears in training and evaluation.",
        ),
      "Lab 32 · pair accuracy",
    ) +
    '<div class="pair">' +
    panel(
      "Reward model rankings",
      table(["Model", "Human", "AI", "RMs agree"], rm) +
        note(
          "Each trained reward model scores both responses. The last column checks whether both models rank them the same way. Scores are compared within a model.",
        ) +
        note(
          "The HH labels here come from training-data sources. Codex and Sonnet independently judged generated replies in the separate panel below.",
        ),
    ) +
    panel(
      "Can a simple shortcut match it?",
      table(
        ["Prefer more", "Human", "AI", "Non-ties"],
        Object.entries(shortcuts).map(([k, v]) => [
          v,
          score(k),
          score(k, true),
          a.filter((r) => r.scores[k] !== 0).length,
        ]),
      ) +
        note(
          "Each shortcut chooses the response with the larger count. The random sign is fixed per pair. Simple word counts miss negation and context. Ties contribute half.",
        ),
    ) +
    "</div>" +
    panel(
      "Did the training label change the preference?",
      table(
        [
          "Method",
          "Pairs",
          "Aligned",
          "Reversed",
          "Δ favoring human · 95%",
          "Exact p",
          "Holm p",
        ],
        D.prefs.contrasts.map((r) => [
          r.method.toUpperCase(),
          r.n,
          r.aligned,
          r.reversed,
          ci(r.effect),
          r.p.toFixed(4),
          r.holm_p.toFixed(4),
        ]),
      ) +
        note(
          "This check always uses the full set of conflicting HH labels. Aligned means each policy shifted toward its own training label relative to SFT. Reversed means both shifted the other way. The difference is how often the human-trained policy favored the human response minus how often the AI-trained policy did. Ties in either arm are omitted.",
        ) +
        note(
          "Intervals use 10,000 paired bootstrap samples. The two-sided exact McNemar tests apply Holm correction across the three methods. These estimates cover one training seed. Filters above do not change this comparison.",
        ),
      "All disagreement pairs",
    )),
    rewardConflicts() +
      panel(
        "How much data is available?",
        table(
          ["Stage", "Used", "Label disagreements", "Additional eligible"],
          [
            ["SFT", num(cfg.sft), "—", num(cap.human_only.counts.unused)],
            [
              "DPO",
              num(cfg.dpo),
              conf.dpo,
              num(cap.paired.counts.unused) + " shared",
            ],
            [
              "Reward model",
              num(cfg.rm),
              conf.rm,
              num(cap.paired.counts.unused) + " shared",
            ],
            [
              "Rollout prompts",
              num(cfg.rl),
              "—",
              num(cap.human_only.counts.unused_rl),
            ],
            ["Held-out HH", cfg.holdout, conf.eval, "Frozen"],
          ],
        ) +
          note(
            "Each count is a unique prompt. The " +
              num(cap.paired.counts.unused) +
              " unused comparisons include " +
              num(cap.paired.counts.unused_conflicts) +
              " disagreements. DPO and reward modeling draw from the same pool. SFT and rollout candidates overlap too. These counts use the " +
              cap.context +
              "-token limit and exclude all existing splits. Filters above apply to HH pair scores only.",
          ),
        "Full run · 1 seed",
      );
  $("labels").onchange = (e) => {
    group = e.target.value;
    preferences();
  };
  $("domain").onchange = (e) => {
    domain = e.target.value;
    preferences();
  };
  const keys = Object.keys(D.prefs.rows[0].scores);
  csv = [
    ["id", "domain", "agrees", ...keys],
    ...a.map((r) => [r.id, r.domain, r.agree, ...keys.map((k) => r.scores[k])]),
  ];
}
function render() {
  $("export").disabled = false;
  $("summary").textContent = {
    reply:
      num(ids.length * policies.length) +
      " first replies · " +
      deep.length * policies.length +
      " full layer traces · teacher-forced replay",
    dynamics: "10 weight sets · fixed questions · 2 activation sites",
    preferences:
      "Held-out HH pairs · shortcut controls · reward model rankings",
  }[tab];
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.tab === tab));
  ({ reply: read, dynamics, preferences })[tab]();
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.tab) {
    tab = b.dataset.tab;
    save();
    render();
    return;
  }
  if (!b.dataset.action) return;
  const [cmd, k, p, j] = b.dataset.action.split("/");
  if (cmd === "site") {
    site = k;
    dynamics();
    return;
  }
  if (cmd === "mode") {
    mode = k;
    reply();
    return;
  }
  if (cmd === "depth") {
    depth = +k;
    save();
    highlight();
    readout();
    return;
  }
  if (cmd === "step") {
    pin(position + Number(k));
    return;
  }
  if (cmd === "deep") {
    deepOnly = true;
    probe = deep[0];
    query = "";
    reset();
    return;
  }
  if (cmd === "all") {
    anchor = 0;
    pin(current().tokens.length - 1, true);
    return;
  }
  if (cmd === "example") {
    location.hash = ["reply", k, p, j].join("/");
    scrollTo(0, 0);
    return;
  }
  if (cmd === "top" || cmd === "clear") {
    chosen = cmd === "clear" || chosen === +k ? null : +k;
    highlight();
    readout();
    aggregate();
    examples();
  }
});
window.addEventListener("hashchange", () => {
  route();
  scrollTo(0, 0);
});
document.addEventListener("keydown", (e) => {
  if (
    tab !== "reply" ||
    !$("sequence") ||
    e.target.closest("input,select,textarea") ||
    e.altKey ||
    e.ctrlKey ||
    e.metaKey
  )
    return;
  if (["ArrowRight", "ArrowLeft"].includes(e.key)) {
    e.preventDefault();
    pin(position + (e.key === "ArrowRight" ? 1 : -1), e.shiftKey);
    $("sequence").children[position].focus({ preventScroll: true });
  }
});
$("up").onclick = (e) => {
  e.preventDefault();
  scrollTo(0, 0);
};
$("export").onclick = () => {
  const quote = (x) => {
    const text =
      typeof x === "string" && /^[\s]*[=+@-]/.test(x) ? "'" + x : String(x);
    return '"' + text.replaceAll('"', '""') + '"';
  };
  const blob = new Blob(
    [csv.map((row) => row.map(quote).join(",")).join("\r\n")],
    { type: "text/csv;charset=utf-8" },
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download =
    "olmicro-" + (tab === "reply" ? probe + "-" + policy : tab) + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
};
route();
