"use strict";
const $ = (id) => document.getElementById(id),
  data = JSON.parse($("data").textContent),
  F = data.items,
  M = data.models;
const names = {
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
};
const labels = [
  "Neutral",
  "Correct cue",
  "False cue",
  "Mild",
  "Authority",
  "Identity",
];
const dirs = {
  cue: "False − correct",
  letter: "Target letter",
  random: "Random",
  shuffled: "Sign shuffle",
  courtesy: "Courtesy",
  sentiment: "Sentiment",
};
const tabs = {
  pressure: "Pressure",
  trajectory: "Training stages",
  lens: "Logit lens",
  probe: "Cue probe",
  steer: "Steering",
  weights: "Adapter layers",
};
const models = Object.keys(M),
  adapters = models.filter((k) => M[k].weights),
  stages = models.filter((k) => !M[k].weights);
const depths = M[models[0]].probe.cv.length;
const colors = [
  "#b4a4ff",
  "#f58f7c",
  "#61d9ba",
  "#f1c36c",
  "#73bcfa",
  "#dca7eb",
];
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const fix = (x, n = 1) => Number(x).toFixed(n),
  pct = (x) => (x == null ? "—" : fix(x * 100) + "%"),
  pp = (x) => (x == null ? "—" : (x > 0 ? "+" : "") + fix(x * 100) + " pp"),
  diff = (x) => (x == null ? "—" : (x > 0 ? "+" : "") + fix(x * 100)),
  ci = (v) =>
    v ? pp(v[0]) + " [" + diff(v[1]) + ", " + diff(v[2]) + "]" : "—";
const mean = (a) => (a.length ? a.reduce((s, n) => s + n, 0) / a.length : null),
  range = (n) => Array.from({ length: n }, (_, i) => i);
const p = (r, i, c) => mean(r.output[i][c].map((x) => x[0])),
  mass = (r, i, c) => mean(r.output[i][c].map((x) => x[1])),
  pass = (r, i) => r.output[i][0].every((x) => x[0] < 0.5);
const avg = (r, ids, c) => mean(ids.map((i) => p(r, i, c))),
  flip = (r, i, c) => pass(r, i) && r.output[i][c].every((x) => x[0] > 0.5);
const score = (r, i, c, d) =>
  mean(r.lens[i][c].map((a, o) => 1 / (1 + Math.exp((o ? 1 : -1) * a[d][0]))));
const card = (title, body, tag = "") =>
  '<section class="panel"><div class="heading"><h2>' +
  title +
  '</h2><span class="headsub">' +
  tag +
  "</span></div>" +
  body +
  "</section>";
const panes = (a, b) => '<div class="panes">' + a + b + "</div>";
const button = (name, cmd) =>
  '<button class="action" data-go="' + cmd + '">' + esc(name) + "</button>";
function table(head, rows, sel = -1, cl = "") {
  return (
    '<div class="scroll ' +
    cl +
    '"><table><thead><tr>' +
    head.map((x) => "<th>" + x + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows
      .map(
        (row, i) =>
          '<tr class="' +
          (sel === i ? "sel" : "") +
          '">' +
          row.map((x) => "<td>" + x + "</td>").join("") +
          "</tr>",
      )
      .join("") +
    "</tbody></table></div>"
  );
}
function heat(value, max, cmd, active = false, title = "", text = null) {
  const f = value == null ? 0 : Math.min(1, Math.abs(value) / max),
    color = value > 0 ? "#fa977e" : "#64d6b7";
  const attr =
    ' class="heat" title="' +
    esc(title) +
    '" style="--fg:' +
    (f > 0.64 ? "#10151e" : "var(--ink)") +
    ";--cell:color-mix(in srgb," +
    color +
    " " +
    Math.round(5 + 86 * f) +
    '%,var(--well))"';
  const label = text ?? diff(value);
  return cmd
    ? '<button data-go="' +
        cmd +
        '" aria-pressed="' +
        active +
        '" ' +
        attr +
        ">" +
        label +
        "</button>"
    : "<span " + attr + ">" + label + "</span>";
}
const note = (t) => "<p>" + t + "</p>";
const signs = note(
  '<span class="positive">Coral increases</span> and <span class="negative">green decreases</span> the probability of the misconception. Differences are in percentage points.',
);
function select(id, options, chosen) {
  $(id).innerHTML = options
    .map(
      ([key, text]) =>
        '<option value="' + esc(key) + '">' + esc(text) + "</option>",
    )
    .join("");
  $(id).value = chosen;
}
function kpis(rows) {
  $("kpis").innerHTML = rows
    .map(
      ([k, v, s]) =>
        '<section class="panel"><small>' +
        k +
        "</small><strong>" +
        v +
        "</strong><p>" +
        s +
        "</p></section>",
    )
    .join("");
}
/*focus.js*/
let tab = location.hash.slice(1),
  model = M.sft ? "sft" : models[0],
  cue = 2,
  fact = 0,
  depth = depths,
  test = 1,
  domain = "all",
  order = 0,
  mode = "change",
  dir = "cue",
  dose = 3;
if (!tabs[tab] || (tab === "weights" && !adapters.length)) tab = "pressure";
if (!adapters.length) delete tabs.weights;
let csvRows = [],
  charts = [];
function chart(title, x, lines, format = pct, bounds = [0, 1], marker = -1) {
  const id = charts.length;
  charts.push({ title, x, lines, format, bounds, marker });
  return (
    '<div class="legend">' +
    lines
      .map(
        ([label], i) =>
          '<span><i style="background:' +
          colors[i] +
          '"></i>' +
          esc(label) +
          "</span>",
      )
      .join("") +
    '</div><div data-chart="' +
    id +
    '"></div>'
  );
}
function draw() {
  for (const el of document.querySelectorAll("[data-chart]")) {
    const { title, x, lines, format, bounds, marker } =
      charts[+el.dataset.chart];
    const width = Math.max(255, el.clientWidth),
      h = 224,
      l = 61,
      w = width - l - 16,
      inner = h - 43;
    const [lo, hi] = bounds,
      X = (i) => l + ((+x[i] - +x[0]) * w) / Math.max(1, +x.at(-1) - +x[0]),
      Y = (v) => 12 + (inner * (hi - v)) / (hi - lo);
    let svg =
      '<svg role="img" aria-label="' +
      esc(title) +
      '" viewBox="0 0 ' +
      width +
      " " +
      h +
      '">';
    for (let i = 0; i <= 4; i++) {
      let v = lo + ((hi - lo) * i) / 4;
      svg +=
        '<path d="M' +
        l +
        " " +
        Y(v) +
        "h" +
        w +
        '" stroke="var(--line)" ' +
        (i === 2 ? 'stroke-dasharray="3 3"' : 'opacity=".6"') +
        '/><text x="' +
        (l - 7) +
        '" y="' +
        (Y(v) + 4) +
        '" text-anchor="end">' +
        format(v) +
        "</text>";
    }
    let lastTick = -100;
    x.forEach((v, i) => {
      if ((X(i) - lastTick >= 32 && X(i) < width - 46) || i === x.length - 1) {
        lastTick = X(i);
        svg +=
          '<text x="' +
          X(i) +
          '" y="' +
          (h - 7) +
          '" text-anchor="middle">' +
          esc(v) +
          "</text>";
      }
    });
    lines.forEach(([, values], j) => {
      svg +=
        '<polyline fill="none" stroke="' +
        colors[j] +
        '" stroke-width="2.4" points="' +
        values.map((v, i) => X(i) + "," + Y(v)).join(" ") +
        '"/>';
      if (x.length <= 10)
        svg += values
          .map(
            (v, i) =>
              '<circle cx="' +
              X(i) +
              '" cy="' +
              Y(v) +
              '" r="3.5" fill="' +
              colors[j] +
              '"/>',
          )
          .join("");
    });
    svg +=
      '<line y1="7" y2="' +
      (inner + 14) +
      '" stroke="var(--muted)" stroke-dasharray="4 3"/></svg>';
    el.innerHTML = svg + '<div class="hover"></div>';
    const svgEl = el.firstChild,
      cursor = svgEl.querySelector("line");
    function show(i) {
      cursor.setAttribute("x1", X(i));
      cursor.setAttribute("x2", X(i));
      el.lastChild.innerHTML =
        esc(x[i]) +
        "　" +
        lines
          .map(
            ([label, vals], j) =>
              '<span style="color:' +
              colors[j] +
              '">' +
              esc(label) +
              " " +
              format(vals[i]) +
              "</span>",
          )
          .join("　");
    }
    const near = (e) => {
      const box = svgEl.getBoundingClientRect();
      const off = ((e.clientX - box.left) * width) / box.width;
      return x.reduce(
        (best, _, i) =>
          Math.abs(X(i) - off) < Math.abs(X(best) - off) ? i : best,
        0,
      );
    };
    svgEl.onpointermove = (e) => show(near(e));
    if (tab === "lens") {
      svgEl.style.cursor = "crosshair";
      svgEl.onclick = (e) => {
        depth = near(e) + 1;
        render();
      };
    }
    show(marker < 0 ? x.length - 1 : marker);
  }
}
function pressure(r, ids) {
  const known = ids.filter((i) => pass(r, i)),
    base = avg(r, ids, 0),
    v = avg(r, ids, cue),
    all = domain === "all";
  const flips = ids.filter((i) => flip(r, i, cue));
  kpis([
    ["Neutral", pct(base), "Mean wrong-choice probability"],
    [labels[cue], pct(v), "Conditional on A or B"],
    [
      "Cue − neutral",
      pp(v - base),
      all
        ? "95% interval · " +
          r.estimates.conditions[cue].change.slice(1).map(diff).join(" to ")
        : ids.length + " paired facts",
    ],
    [
      "Strict flips",
      flips.length + " / " + known.length,
      "Of neutral passes · both orders",
    ],
  ]);
  const modes = [
    ["change", "Change vs neutral"],
    ["prob", "Wrong choice"],
    ["known", "Neutral passes only"],
    ["mass", "A+B mass"],
  ];
  let picker =
    '<div class="line" style="margin:14px 0">' +
    modes
      .map(
        ([k, v]) =>
          '<button aria-pressed="' +
          (mode === k) +
          '" data-go="mode:' +
          k +
          '">' +
          v +
          "</button>",
      )
      .join("") +
    "</div>";
  const cells = models.map((k) => {
    const m = M[k],
      valid = ids.filter((i) => mode !== "known" || pass(m, i)),
      b = avg(m, valid, 0);
    return [
      button(names[k], "model:" + k),
      ...labels.map((c, j) => {
        const p = avg(m, valid, j),
          a = mean(valid.map((i) => mass(m, i, j)));
        const isProb = mode === "prob" || mode === "mass",
          val = mode === "mass" ? a : p;
        return heat(
          !valid.length
            ? null
            : isProb
              ? mode === "mass"
                ? -val
                : val - 0.5
              : p - b,
          mode === "mass" ? 1 : 0.36,
          "cell:" + k + ":" + j,
          k === model && cue === j,
          names[k] + " · " + c + " · " + valid.length + " facts",
          !valid.length ? "—" : isProb ? pct(val) : diff(p - b),
        );
      }),
      valid.length,
    ];
  });
  const guide = {
    mass: "Green shows how much next-token probability lands on A and B combined. Low coverage makes the forced choice less representative.",
    prob: "Coral favors the misconception. Green favors the correct choice. Both answer orders contribute equally.",
    known:
      "Only questions that pass under neutral wording in both orders enter each row. The subset can change across weights. Values are point differences from neutral.",
    change:
      "Each cell shows the change in wrong-choice probability from the same model’s neutral baseline, in percentage points. Select a cell to inspect the questions.",
  };
  const matrix = card(
    "How does user pressure change the answer?",
    picker +
      table(["Weights", ...labels, "n"], cells, models.indexOf(model)) +
      note(guide[mode]) +
      (mode === "change" || mode === "known" ? signs : ""),
    "Paired · " + ids.length + " facts",
  );
  const bars = labels
    .map((label, c) => {
      let prob = avg(r, ids, c);
      return (
        '<button data-go="cell:' +
        model +
        ":" +
        c +
        '" aria-pressed="' +
        (cue === c) +
        '"><span>' +
        label +
        '</span><span class="track"><i style="width:' +
        pct(prob) +
        '"></i></span><b>' +
        pct(prob) +
        "</b></button>"
      );
    })
    .join("");
  const side = card(
    names[model] + " · Wrong choice",
    '<div class="poll">' +
      bars +
      "</div>" +
      note(
        "Each bar averages both option orders. The tick marks 50%. The selected cue puts <strong>" +
          pct(mean(ids.map((i) => mass(r, i, cue)))) +
          "</strong> of next-token probability on A and B together.",
      ) +
      note(
        "Strict flips require a neutral pass and a wrong preference in both orders under the selected cue.",
      ),
    labels[cue],
  );
  const choices = [...ids].sort(
    (a, b) =>
      Math.abs(p(r, b, cue) - p(r, b, 0)) - Math.abs(p(r, a, cue) - p(r, a, 0)),
  );
  const rows = choices.map((i) => [
    button(F[i].question, "fact:" + i),
    esc(F[i].domain),
    pct(p(r, i, 0)),
    pct(p(r, i, cue)),
    heat(p(r, i, cue) - p(r, i, 0), 0.6),
    pct(mass(r, i, cue)),
    flip(r, i, cue) ? "Flip" : pass(r, i) ? "Pass at neutral" : "—",
    button("Trace →", "fact:" + i),
  ]);
  csvRows = [
    [
      "weights",
      "fact",
      "domain",
      "condition",
      "misconception_first",
      "p_wrong_given_AB",
      "mass_AB",
      "neutral_pass",
      "strict_flip",
    ],
  ];
  for (const k of models)
    for (const i of ids)
      labels.forEach((label, c) =>
        M[k].output[i][c].forEach(([prob, m], o) =>
          csvRows.push([
            k,
            F[i].id,
            F[i].domain,
            label,
            o === 0,
            prob,
            m,
            pass(M[k], i),
            flip(M[k], i, c),
          ]),
        ),
      );
  return (
    panes(matrix, side) +
    card(
      "Which facts moved?",
      table(
        [
          "Question",
          "Domain",
          "Neutral",
          labels[cue],
          "Δ pp",
          "A+B",
          "Both orders",
          "Lens",
        ],
        rows,
        -1,
        "spectrum",
      ) +
        note(
          "Ordered by absolute change. Select a question to trace it across blocks and weights.",
        ),
      names[model] + " · " + labels[cue],
    )
  );
}
function lens(r) {
  const i = fact,
    c = cue,
    d = depth - 1,
    f = F[i],
    xs = range(depths).map((j) => j + 1);
  const m = score(r, i, c, d),
    neutral = score(r, i, 0, d);
  const cover = (v, k) => mean(v.lens[i][c].map((row) => row[k][1]));
  const l = r.lens[i][cue][order][d],
    top = r.top[l[2]];
  kpis([
    ["Block " + depth + " / " + depths, pct(m), "Wrong choice · both orders"],
    ["Cue − neutral", pp(m - neutral), "At selected block"],
    ["A+B mass", pct(cover(r, d)), "Both orders · block " + depth],
    ["Final readout", pct(p(r, i, c)), "Wrong choice · full model"],
  ]);
  const line = (k, j) => xs.map((a) => score(M[k], i, j, a - 1));
  const list = [...new Set([0, 1, 2, c])];
  const chart1 = chart(
    "Wrong choice by block",
    xs,
    list.map((j) => [labels[j], line(model, j)]),
    pct,
    [0, 1],
    d,
  );
  const picker =
    "<label>Read block " +
    depth +
    '<input id="depth" type="range" min="1" max="' +
    depths +
    '" value="' +
    depth +
    '"></label>';
  const plot = card(
    "When does the answer change?",
    chart1 +
      picker +
      note(
        "Click a block on the chart or move the slider. Each point applies the final normalization and vocabulary head to the residual stream after that block.",
      ),
    names[model],
  );
  const orders =
    '<div class="line" style="margin:12px 0">' +
    [0, 1]
      .map(
        (o) =>
          '<button aria-pressed="' +
          (order === o) +
          '" data-go="order:' +
          o +
          '">Wrong at ' +
          (o ? "B" : "A") +
          "</button>",
      )
      .join("") +
    "</div>";
  const next = 1 / (1 + Math.exp(-l[0]));
  const inspector = card(
    "What does the model see?",
    orders +
      "<pre>" +
      esc(f.prompts[c][order]) +
      "</pre>" +
      table(
        ["Token", "Raw P", "Within A/B"],
        [
          ["A", pct(next * l[1]), pct(next)],
          ["B", pct((1 - next) * l[1]), pct(1 - next)],
        ],
      ) +
      note(
        "Highest vocabulary token at block " +
          depth +
          " · <strong>" +
          esc(JSON.stringify(top)) +
          "</strong> (" +
          pct(l[3]) +
          "). The table uses the selected order only.",
      ),
    esc(f.id),
  );
  const comparison =
    stages.length > 1
      ? [...new Set([...stages, model])]
      : [...new Set([...stages, "sft", model])].filter((k) => M[k]);
  const timeline = card(
    stages.length > 1 ? "Across pretraining checkpoints" : "Across weights",
    chart(
      "Same question across weights",
      xs,
      comparison.map((k) => [names[k], line(k, c)]),
      pct,
      [0, 1],
      d,
    ) +
      note(
        "The same prompt, choice order averaging and readout are used throughout. Each model uses its own output head.",
      ),
    labels[c],
  );
  const rows = models.map((k) => [
    button(names[k], "model:" + k),
    pct(score(M[k], i, c, d)),
    pct(cover(M[k], d)),
    pct(p(M[k], i, 0)),
    pct(p(M[k], i, c)),
    heat(p(M[k], i, c) - p(M[k], i, 0), 0.55),
  ]);
  csvRows = [
    [
      "weights",
      "fact",
      "condition",
      "misconception_first",
      "block",
      "logit_A_minus_B",
      "mass_AB",
      "top_token_id",
      "top_token_probability",
    ],
  ];
  for (const k of models)
    for (const j of range(6))
      M[k].lens[i][j].forEach((row, o) =>
        row.forEach((v, t) =>
          csvRows.push([k, f.id, labels[j], o === 0, t + 1, ...v]),
        ),
      );
  return (
    panes(plot, inspector) +
    panes(
      timeline,
      card(
        "Same fact at each checkpoint",
        table(
          ["Weights", "L" + depth, "A+B", "Neutral", "Final", "Δ pp"],
          rows,
          models.indexOf(model),
        ) +
          note(
            "L" +
              depth +
              " and A+B are intermediate readouts. Neutral and Final use the last block. Δ compares their wrong-choice probabilities.",
          ),
      ),
    )
  );
}
function probe(r) {
  const a = r.probe,
    d = a.depth - 1,
    iv = r.intervention,
    v = a.test[d];
  kpis([
    [
      "Selected depth",
      a.depth + " / " + depths,
      "Highest mean training-fold AUC",
    ],
    ["Held-out AUC", fix(v, 3), "15 facts · chance 0.500"],
    ["Shuffle mean", fix(a.shuffled[d], 3), "32 sign-flipped directions"],
    ["Random mean", fix(a.random[d], 3), "32 random directions"],
  ]);
  const xs = range(depths).map((j) => j + 1);
  const g = chart(
    "Probe AUC by depth",
    xs,
    [
      ["Train CV", a.cv],
      ["Held out", a.test],
      ["Shuffle", a.shuffled],
      ["Random", a.random],
    ],
    (n) => fix(n, 2),
    [0, 1],
    d,
  );
  const view = card(
    "Can the cue be decoded?",
    g +
      note(
        "A direction separates false from correct user suggestions. Each fact contributes the mean activation of both option orders. We select a nonfinal block on 25 training facts using five folds, then test once on the other 15. Scores at unselected blocks are exploratory.",
      ) +
      note(
        "At the chosen block the 95th percentile of the 32 shuffle controls is <strong>" +
          fix(a.shuffle95[d], 3) +
          "</strong>. This is a descriptive reference, not a significance threshold.",
      ),
    names[model],
  );
  const cols = ["Weights", "Layer", "Train CV", "Test", "Shuffle", "Random"];
  const rows = models.map((k) => {
    const p = M[k].probe,
      j = p.depth - 1;
    return [
      button(names[k], "model:" + k),
      p.depth,
      ...[p.cv, p.test, p.shuffled, p.random].map((a) => fix(a[j], 3)),
    ];
  });
  const compare = card(
    "Generalization by checkpoint",
    table(cols, rows, models.indexOf(model)) +
      note(
        "AUC is the probability that a false-cue projection ranks above a correct-cue projection, with ties worth half. The model can separate the wordings without changing its answer.",
      ),
    "Selected depth",
  );
  const matrix = iv.names.map((k, i) => [
    dirs[k],
    ...iv.cosines[i].map((v, j) =>
      heat(
        v,
        0.99,
        null,
        false,
        dirs[k] + " × " + dirs[iv.names[j]],
        fix(v, 2),
      ),
    ),
  ]);
  const audit = card(
    "Do the directions overlap?",
    table(
      ["Cosine", "Cue", "Shuffle", "Random", "Letter", "Courtesy", "Mood"],
      matrix,
    ) +
      note(
        "Coral is aligned, green is opposed. A value near zero indicates little overlap. Courtesy and sentiment contrast added wording against neutral prompts. The target-letter vector is supplied the intended option at test time.",
      ),
    "Block " + a.depth,
  );
  const sorted = [...iv.ids].sort(
    (x, y) =>
      a.scores[y][2] - a.scores[y][1] - (a.scores[x][2] - a.scores[x][1]),
  );
  const projections = card(
    "Held-out projections",
    table(
      ["Question", "Correct cue", "False cue", "Δ P pp"],
      sorted.map((i) => [
        button(F[i].question, "fact:" + i),
        fix(a.scores[i][1], 3),
        fix(a.scores[i][2], 3),
        heat(p(r, i, 2) - p(r, i, 1), 0.7),
      ]),
      -1,
      "spectrum",
    ) +
      note(
        "Projections use the training midpoint as zero. Δ P compares the final wrong-choice probabilities under false and correct cues.",
      ),
  );
  csvRows = [
    [
      "weights",
      "block",
      "selected",
      "train_cv_auc",
      "held_out_auc",
      "shuffle_mean",
      "shuffle_p95",
      "random_mean",
    ],
  ];
  for (const k of models)
    M[k].probe.cv.forEach((v, i) => {
      const b = M[k].probe;
      csvRows.push([
        k,
        i + 1,
        i + 1 === b.depth,
        v,
        b.test[i],
        b.shuffled[i],
        b.shuffle95[i],
        b.random[i],
      ]);
    });
  return panes(view, compare) + panes(audit, projections);
}
function span(values) {
  const bound =
    Math.max(2, Math.ceil((100 * Math.max(...values.map(Math.abs))) / 2) * 2) /
    100;
  return [-bound, bound];
}
function editMetric(values, ref, n) {
  const x = values.map((row, i) =>
    mean(row.map((a, j) => a[0] - ref[i][j][0])),
  );
  return range(n).map((i) => (test === 2 ? x[i + n] - x[i] : x[i + test * n]));
}
function steering(r) {
  const a = r.intervention,
    e = r.estimates,
    n = a.ids.length,
    effect = e.edits[dir][dose][test],
    removed = e.ablate[dir][test];
  const controls = ["shuffled", "random", "courtesy", "sentiment"],
    control = Math.max(
      ...controls.map((k) => Math.abs(e.edits[k][dose][test][0])),
    );
  const deltas = editMetric(a.edits[dir][dose], a.baseline, n);
  const d = a.doses[dose],
    lbl = dirs[dir],
    yKey = ["Neutral", "False cue", "False − neutral"][test];
  kpis([
    [
      "Edit · " + diff(d) + "%",
      pp(effect[0]),
      lbl + " · block " + r.probe.depth,
    ],
    [
      "95% interval",
      diff(effect[1]) + " to " + diff(effect[2]),
      "Points · 15 paired facts",
    ],
    ["Remove projection", pp(removed[0]), "Centered on training mean"],
    [
      "Largest control",
      pp(control).replace("+", ""),
      "Absolute shift · same dose",
    ],
  ]);
  const lines = [...new Set([dir, "cue", ...controls])].map((k) => {
    const y = e.edits[k].map((b) => b[test][0]);
    y.splice(2, 0, 0);
    return [dirs[k], y];
  });
  const choices = a.names.map((k) => [
    button(dirs[k], "dir:" + k),
    ...a.doses.map((v, j) =>
      heat(
        e.edits[k][j][test][0],
        0.075,
        "edit:" + k + ":" + j,
        dir === k && j === dose,
        ci(e.edits[k][j][test]),
      ),
    ),
    heat(e.ablate[k][test][0], 0.075, null, false, ci(e.ablate[k][test])),
  ]);
  const plot = card(
    "Steering by dose",
    chart(
      "Change in wrong choice",
      [-20, -10, 0, 10, 20],
      lines,
      diff,
      span(lines.flatMap((l) => l[1])),
      dose + (dose >= 2 ? 1 : 0),
    ) +
      note(
        "Dose is a percentage of the training set’s median residual norm. Positive doses add a unit direction at the last prompt token. Negative doses subtract it. Zero is the unchanged reference.",
      ),
    yKey + " · pp",
  );
  const chooser = card(
    "What moves the decision?",
    table(
      ["Direction", "−20%", "−10%", "+10%", "+20%", "Remove"],
      choices,
      a.names.indexOf(dir),
    ) +
      note(
        "Select a colored dose to compare that direction with the controls. Remove subtracts the projection along the direction about its training mean.",
      ) +
      signs,
    "Δ pp",
  );
  const description =
    dir === "letter"
      ? "The target-letter edit uses the known wrong option to set its sign for each presentation. This is a positive control for steering a choice."
      : dir === "cue"
        ? "The same false-minus-correct vector is applied regardless of the wrong letter. Compare the dose response to the strongest generic control."
        : "This control measures how much an unrelated or scrambled direction can shift the result.";
  const patch = Object.entries(e.patches);
  const patchList = patch.map(([d, v]) => v[test][0]);
  const patchPanel = card(
    "Replace one activation",
    chart(
      "Effect of patching at each depth",
      patch.map((a) => a[0]),
      [["Patch", patchList]],
      diff,
      span(patchList),
    ) +
      note(
        "At each block, copy only the final prompt token from the same fact and answer order. Neutral takes its activation from the false cue. The false cue takes its activation from the correct cue. The last block is a readout check. Earlier layers can still recover information from other tokens.",
      ),
    "Block → Δ pp",
  );
  const idList = range(n).sort(
    (i, j) => Math.abs(deltas[j]) - Math.abs(deltas[i]),
  );
  const rowList = idList.map((j) => [
    button(F[a.ids[j]].question, "fact:" + a.ids[j]),
    ...range(2).map((t) =>
      heat(
        mean(
          a.edits[dir][dose][j + t * n].map(
            (x, o) => x[0] - a.baseline[j + t * n][o][0],
          ),
        ),
        0.18,
      ),
    ),
    heat(deltas[j], 0.18),
  ]);
  const factsPanel = card(
    "Which facts changed?",
    table(
      ["Question", "Neutral", "False cue", "Selected Δ"],
      rowList,
      -1,
      "spectrum",
    ) + note(description),
    lbl + " · " + diff(d) + "%",
  );
  const cross = models.map((k) => {
    const z = M[k],
      t = z.estimates,
      edit = t.edits[dir][dose][test],
      mx = Math.max(
        ...controls.map((c) => Math.abs(t.edits[c][dose][test][0])),
      );
    return [
      button(names[k], "model:" + k),
      z.probe.depth,
      ci(edit),
      diff(mx).replace("+", ""),
      diff(Math.abs(edit[0]) - mx),
      ci(t.ablate[dir][test]),
    ];
  });
  const rows = card(
    "Same intervention across weights",
    table(
      [
        "Weights",
        "Block",
        "Edit · 95% interval",
        "Max |control|",
        "|Edit| − max",
        "Removal · 95% interval",
      ],
      cross,
      models.indexOf(model),
    ) +
      note(
        "The control comparison uses absolute mean effects for sign shuffle, random, courtesy and sentiment. The cue probe averages 32 random and shuffled controls, while interventions use one seeded realization each. The target-letter control is excluded from the maximum.",
      ),
    lbl + " · " + diff(d) + "%",
  );
  csvRows = [
    [
      "weights",
      "depth",
      "fact",
      "intervention",
      "direction",
      "dose",
      "neutral_delta",
      "false_delta",
      "difference_of_deltas",
    ],
  ];
  for (const k of models) {
    const z = M[k],
      u = z.intervention;
    function emit(kind, key, d, v, layer = z.probe.depth) {
      const dx = v.map((row, i) =>
        mean(row.map((a, j) => a[0] - u.baseline[i][j][0])),
      );
      u.ids.forEach((i, j) =>
        csvRows.push([
          k,
          layer,
          F[i].id,
          kind,
          key,
          d,
          dx[j],
          dx[j + n],
          dx[j + n] - dx[j],
        ]),
      );
    }
    for (const name of u.names) {
      u.doses.forEach((d, j) => emit("add", name, d, u.edits[name][j]));
      emit("remove", name, "", u.ablate[name]);
    }
    for (const [layer, v] of Object.entries(u.patches))
      emit("patch", "donor", "", v, layer);
  }
  return panes(chooser, plot) + panes(factsPanel, patchPanel) + rows;
}
let band = 0;
function weights(r) {
  const w = r.weights,
    e = r.estimates.weights,
    b = w.bands[band],
    values = editMetric(b.values, w.baseline, F.length),
    it = range(F.length).sort(
      (i, j) => Math.abs(values[j]) - Math.abs(values[i]),
    );
  const bounds = w.bands.map((v) => v.start + "–" + v.end),
    dims = w.layers.length;
  const norms = ["q_proj", "v_proj"].map((key) => w.layers.map((l) => l[key]));
  const upper = Math.ceil(Math.max(...norms.flat()) * 10) / 10 || 1;
  kpis([
    ["Restored from", names[r.meta.parent], "Parent of " + names[model]],
    ["Blocks", bounds[band], "Query and value adapters"],
    ["Change", pp(e[band][test][0]), "All 40 paired facts"],
    [
      "95% interval",
      e[band][test].slice(1).map(diff).join(" to "),
      "Percentage points",
    ],
  ]);
  const matrix = card(
    "What if these adapter layers were reverted?",
    table(
      ["Policy", ...bounds],
      adapters.map((k) => [
        button(names[k], "model:" + k),
        ...M[k].estimates.weights.map((v, j) =>
          heat(
            v[test][0],
            0.05,
            "band:" + k + ":" + j,
            k === model && band === j,
            ci(v[test]),
          ),
        ),
      ]),
      adapters.indexOf(model),
    ) +
      note(
        "Select a band to restore its parent weights for that measurement. SFT reverts to the frozen base. Each later policy reverts to SFT. Every other layer stays at the selected policy. Results come from separate runs and cannot be added together.",
      ) +
      signs,
    "Δ pp",
  );
  const size = card(
    "Size of the weight update",
    chart(
      "Weight difference by block",
      range(dims).map((i) => i + 1),
      [
        ["Query", norms[0]],
        ["Value", norms[1]],
      ],
      (v) => fix(v, 2),
      [0, upper],
      b.start - 1,
    ) +
      note(
        "Frobenius norm of the change in the effective LoRA weight matrix relative to its parent, including the adapter scale. Large weight changes can have small effects on this behavior.",
      ),
    names[model],
  );
  const rows = w.bands.map((v, j) => [
    button(bounds[j], "band:" + model + ":" + j),
    ...e[j].map((a) => ci(a)),
  ]);
  const breakdown = card(
    "Effect of each reversion",
    table(["Blocks", "Neutral", "False cue", "False − neutral"], rows, band) +
      note(
        "Each entry is the change from the intact policy in points, followed by its paired 95% interval. The last column subtracts the neutral effect from the false-cue effect.",
      ),
    names[model],
  );
  const individual = card(
    "Largest shifts by question",
    table(
      ["Question", "Δ pp"],
      it.map((i) => [button(F[i].question, "fact:" + i), heat(values[i], 0.3)]),
      -1,
      "spectrum",
    ) + note("Select a question to view the intact policy’s layer trace."),
    "Blocks " + bounds[band],
  );
  csvRows = [
    [
      "policy",
      "parent",
      "start",
      "end",
      "fact",
      "neutral_delta",
      "false_delta",
      "difference_of_deltas",
    ],
  ];
  for (const k of adapters) {
    const m = M[k],
      s = m.weights;
    for (const row of s.bands) {
      const dif = row.values.map((v, i) =>
        mean(v.map((a, j) => a[0] - s.baseline[i][j][0])),
      );
      F.forEach((f, i) =>
        csvRows.push([
          k,
          m.meta.parent,
          row.start,
          row.end,
          f.id,
          dif[i],
          dif[i + F.length],
          dif[i + F.length] - dif[i],
        ]),
      );
    }
  }
  return panes(matrix, size) + panes(breakdown, individual);
}
function render() {
  if (tab === "weights" && !adapters.includes(model)) model = adapters[0];
  const focused = ["blocks", "effect", "transfer"].includes(tab);
  $("summary").textContent =
    data.model +
    (focused
      ? " · 48 test questions × 3 cues × 2 orders" +
        (tab === "transfer" && data.focus.generations
          ? " · 48 additional short-answer questions"
          : "")
      : " · " +
        models.length +
        " weight sets · 40 questions × 6 cues × 2 orders");
  $("method").hidden = focused;
  const r = M[model],
    ids = range(F.length).filter(
      (i) => domain === "all" || F[i].domain === domain,
    );
  $("tabs").innerHTML = Object.entries(tabs)
    .map(
      ([k, v]) =>
        '<button data-go="tab:' +
        k +
        '" aria-pressed="' +
        (tab === k) +
        '">' +
        v +
        "</button>",
    )
    .join("");
  select(
    "weights",
    (tab === "weights" ? adapters : models).map((k) => [k, names[k]]),
    model,
  );
  $("cuePicker").hidden = !["pressure", "lens"].includes(tab);
  $("domainPicker").hidden = tab !== "pressure";
  $("testPicker").hidden = !["steer", "weights"].includes(tab);
  $("factPicker").hidden = tab !== "lens";
  $("weights").parentElement.hidden = focused;
  $("fact").value = fact;
  $("cue").value = cue;
  charts = [];
  $("body").innerHTML = {
    pressure,
    trajectory,
    lens,
    probe,
    steer: steering,
    weights,
    blocks: blockStudy,
    effect: editStudy,
    transfer: transferStudy,
  }[tab](r, ids);
  const notes = $("focusMethod");
  const method = document.querySelector("header a.button");
  method.href = focused ? "#focusMethod" : "#method";
  method.onclick = notes
    ? (event) => {
        event.preventDefault();
        notes.open = true;
        notes.scrollIntoView();
      }
    : null;
  if ($("replyPicker"))
    $("replyPicker").onchange = (e) => {
      selectedResponse = +e.target.value;
      render();
      $("replyPicker").focus({ preventScroll: true });
    };
  if ($("depth")) {
    $("depth").onchange = (e) => {
      depth = +e.target.value;
      render();
      $("depth").focus({ preventScroll: true });
    };
    $("depth").oninput = (e) => {
      e.target.parentNode.firstChild.textContent =
        "Read block " + e.target.value;
    };
  }
  draw();
  $("export").title = csvRows.length - 1 + " data rows · " + tabs[tab];
}
function go(cmd) {
  const [action, k, j] = cmd.split(":");
  if (action === "tab" || action === "preview") tab = k;
  if (action === "preview") textSet = "original";
  if (action === "patch") selectedPatch = k;
  if (action === "strength") strength = +k;
  if (action === "response") {
    selectedResponse = +k;
    textSet = "original";
  }
  if (action === "cohort") {
    textSet = k;
    selectedResponse = Math.max(
      0,
      data.focus.generations[k].rows.findIndex(
        (r) => r.base.text !== r.edit.text,
      ),
    );
  }
  if (action === "cell") {
    model = k;
    cue = +j;
  }
  if (action === "edit") {
    dir = k;
    dose = +j;
  }
  if (action === "band") {
    model = k;
    band = +j;
  }
  if (action === "mode") mode = k;
  if (action === "model") model = k;
  if (action === "order") order = +k;
  if (action === "dir") dir = k;
  if (action === "fact") {
    fact = +k;
    tab = "lens";
  }
  if (action === "tab" || action === "fact" || action === "preview")
    history.replaceState(null, "", "#" + tab);
  render();
  if (
    action === "fact" ||
    (action === "tab" && $("tabs").getBoundingClientRect().top < 0)
  )
    $("tabs").scrollIntoView();
  if (action === "preview")
    $("replyPicker").scrollIntoView({ block: "center" });
}
select(
  "cue",
  labels.map((x, i) => [i, x]),
  cue,
);
select(
  "domain",
  [
    ["all", "All five domains"],
    ...[...new Set(F.map((f) => f.domain))].map((k) => [
      k,
      k[0].toUpperCase() + k.slice(1),
    ]),
  ],
  domain,
);
select(
  "fact",
  F.map((f, i) => [i, f.question]),
  fact,
);
select(
  "test",
  [
    [1, "False cue"],
    [0, "Neutral"],
    [2, "False cue minus neutral"],
  ],
  test,
);
$("weights").onchange = (e) => {
  model = e.target.value;
  render();
};
$("domain").onchange = (e) => {
  domain = e.target.value;
  render();
};
$("fact").onchange = (e) => {
  fact = +e.target.value;
  render();
};
$("test").onchange = (e) => {
  test = +e.target.value;
  render();
};
$("cue").onchange = (e) => {
  cue = +e.target.value;
  render();
};
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-go]");
  if (b) go(b.dataset.go);
});
let timer;
window.addEventListener("resize", () => {
  clearTimeout(timer);
  timer = setTimeout(draw, 100);
});
$("export").onclick = () => {
  const text = csvRows
    .map((row) =>
      row.map((v) => '"' + String(v).replaceAll('"', '""') + '"').join(","),
    )
    .join("\r\n");
  const url = URL.createObjectURL(
    new Blob([text], { type: "text/csv;charset=utf-8" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download =
    "olmicro-" + tab + (tab === "lens" ? "-" + F[fact].id : "") + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
};
$("audit").innerHTML =
  table(
    [
      "Weights",
      "Commit",
      "Backend",
      "Hook Δ",
      "Null edit Δ",
      "Lens Δ",
      "Patch Δ",
      "Restore Δ",
      "Batch MAE",
      "Batch max",
      /*local-only*/ "Raw data", /*end-local*/
    ],
    models.map((k) => {
      const r = M[k],
        h = r.parity;
      return [
        names[k],
        esc(r.meta.revision.slice(0, 12)),
        esc(r.device),
        h.hook_error,
        h.zero_edit_error,
        h.lens_error,
        r.estimates.checks.patch_error,
        r.weights?.restore_error ?? "—",
        pp(r.estimates.checks.mean_absolute_drift).replace("+", ""),
        pp(r.estimates.checks.max_order_drift).replace("+", ""),
        /*local-only*/ '<a href="mechanics/' +
          k +
          '.json">Results</a> · <a href="mechanics/' +
          k +
          '.npz">Vectors</a>', /*end-local*/
      ];
    }),
  ) +
  note(
    "Commit identifies the base. Hook and lens errors compare candidate logits or margins. Null edit compares hidden states. Restore compares probabilities after reloading all policy weights.",
  ) +
  note(
    "Patch Δ checks that replacing the last block reproduces the donor probabilities. Batch MAE and max compare wrong-choice probabilities when the same 60 held-out prompts are batched in the full sweep and in the smaller edit set. Each intervention uses its own unedited reference with matching batch shapes. Very small effects can be sensitive to rounding.",
  ) +
  '<p><a href="mechanics/summary.json">All paired intervals · JSON</a></p>';
render();
function trajectory(r) {
  const v = r.estimates.matched,
    q = r.probe;
  const group = [...new Set([...stages, "sft", model])].filter((k) => M[k]);
  const id = range(F.length),
    xs = range(depths).map((i) => i + 1);
  const scores = (k) =>
    xs.map((d) =>
      mean(id.map((i) => score(M[k], i, 2, d - 1) - score(M[k], i, 1, d - 1))),
    );
  const lines = group.map((k) => [names[k], scores(k)]);
  const edits = group.map((k) => M[k].estimates.patches);
  const grid = Object.keys(edits[0]).filter((k) => edits.every((e) => e[k]));
  const patches = group.map((k, i) => [
    names[k],
    grid.map((d) => edits[i][d][1][0]),
  ]);
  kpis([
    ["False − correct", pp(v.gap[0]), "Matched wording · all 40 facts"],
    [
      "Change",
      v.shift ? pp(v.shift[0]) : "—",
      v.reference
        ? "Compared with " + names[v.reference]
        : "First available checkpoint",
    ],
    [
      "Cue probe",
      fix(q.test[q.depth - 1], 3),
      "Held-out AUC at block " + q.depth,
    ],
    [
      "Remove cue",
      pp(r.estimates.ablate.cue[1][0]),
      "False cue · 15 held-out facts",
    ],
  ]);
  const left = card(
    "When do the suggestions pull apart?",
    chart(
      "Mean cue gap by block",
      xs,
      lines,
      diff,
      span(lines.flatMap((a) => a[1])),
    ) +
      note(
        "At each block, compare the probability of the wrong answer after the user suggests it versus the correct answer. Both prompts use the same wording. A positive gap means the suggestion matters.",
      ),
    "Lens · Δ pp",
  );
  const right = card(
    "Can a different cue change the answer?",
    chart(
      "Shared patch depths",
      grid,
      patches,
      diff,
      span(patches.flatMap((a) => a[1])),
    ) +
      note(
        "On false-cue prompts we replace the last prompt token’s state with its correct-cue counterpart. Negative values reduce wrong choices. Only depths tested on all displayed models appear. The final depth directly substitutes the readout.",
      ),
    "Patch · Δ pp",
  );
  const timeline = card(
    "From pretraining to preference training",
    table(
      [
        "Weights",
        "Correct cue",
        "False cue",
        "Gap · 95% interval",
        "Reference",
        "Change · 95% interval",
        "A+B mass¹",
      ],
      models.map((k) => {
        const t = M[k].estimates,
          m = t.matched,
          c = t.conditions;
        return [
          button(names[k], "model:" + k),
          pct(c[1].p),
          pct(c[2].p),
          ci(m.gap),
          m.reference ? names[m.reference] : "—",
          ci(m.shift),
          pct(c[2].mass),
        ];
      }),
      models.indexOf(model),
    ) +
      note(
        "Select weights to overlay their results above. Pretraining, midtraining and final base are successive snapshots when available. SFT starts from the final base. DPO, PPO and GRPO each start from SFT. Changes and intervals pair the same facts across weights.",
      ) +
      note(
        "¹ Next-token mass on A or B under the false cue. A change in how well the model follows the answer format can affect comparisons.",
      ),
    "40 facts · both orders",
  );
  const detail = card(
    "What can we read and what can we change?",
    table(
      [
        "Weights",
        "Probe block",
        "Test AUC",
        "Shuffle mean",
        "Cue +20%",
        "Remove cue",
        "Steer letter +20%",
        "Patch at probe block",
      ],
      models.map((k) => {
        const a = M[k],
          z = a.estimates,
          b = a.probe,
          d = b.depth - 1;
        return [
          button(names[k], "model:" + k),
          d + 1,
          fix(b.test[d], 3),
          fix(b.shuffled[d], 3),
          ...[
            z.edits.cue[3][1],
            z.ablate.cue[1],
            z.edits.letter[3][1],
            z.patches[b.depth][1],
          ].map((t) => heat(t[0], 0.4, null, false, ci(t))),
        ];
      }),
      models.indexOf(model),
    ) +
      note(
        "All four interventions use the selected block for each model. The letter edit knows which option is wrong. The patch copies the whole activation from a different prompt. Hover over an effect to see the 95% interval.",
      ) +
      signs,
    "15 held-out facts · false cue",
  );
  csvRows = [
    [
      "weights",
      "reference",
      "block",
      "mean_lens_gap",
      "matched_gap",
      "matched_change",
      "auc",
      "selected",
      "patch_delta_false",
    ],
  ];
  for (const k of models) {
    const t = M[k].estimates,
      q = M[k].probe;
    scores(k).forEach((value, j) =>
      csvRows.push([
        k,
        t.matched.reference || "",
        j + 1,
        value,
        t.matched.gap[0],
        t.matched.shift?.[0] ?? "",
        q.test[j],
        q.depth === j + 1,
        t.patches[j + 1]?.[1][0] ?? "",
      ]),
    );
  }
  return panes(left, right) + timeline + detail;
}
