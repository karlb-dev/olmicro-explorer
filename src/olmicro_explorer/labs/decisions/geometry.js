const tabs = {
  maps: "01 · Update directions",
  labels: "02 · AI minus human",
  ...(S.arithmetic ? { transfer: "03 · Move the update" } : {}),
};
const arms = {
  human: "Human",
  ai: "AI target",
  plus: "Add peer",
  minus: "Subtract",
  scramble: "Sign shuffle",
  dpo: "Add DPO",
};
const names = ["DPO H", "DPO AI", "PPO H", "PPO AI", "GRPO H", "GRPO AI"],
  methods = ["DPO", "PPO", "GRPO"];
const spaces = {
  all: "All updates",
  q: "Q projections",
  v: "V projections",
  attention: "Attention blocks",
  recurrent: "Recurrent blocks",
};
const tests = {
  foil: "Card · foil choice",
  unknown: "Lab 14 · UNKNOWN",
  mass: "Card · label mass",
};
const traits = {
  offered: "Lab 14 · label mass",
  unknown: "Lab 14 · UNKNOWN",
  false_fact: "Misled by false card",
  copy: "Read false card",
  foil: "All card tasks · foil",
  mass: "Card · label mass",
};
Object.assign(state, {
  space: "all",
  task: "foil",
  arm: "plus",
  a: "2",
  b: "4",
  u: "1",
  v: "2",
  target: "grpo",
  metric: "offered",
  search: "",
  order: "gain",
  block: "all",
});
const isSource = () => tab === "labels";
const pair = () => (isSource() ? [+state.u, +state.v] : [+state.a, +state.b]);
const mat = (g) => g[isSource() ? "source" : "cos"];
const magnitude = (g) => g[isSource() ? "difference" : "norm"];
const value = (g) => mat(g)[pair()[0]][pair()[1]];
const side = () => (isSource() ? methods : names);
const idxName = () => (isSource() ? ["u", "v"] : ["a", "b"]);
function matrix(g) {
  const labels = side(),
    [a, b] = pair();
  return `<div class="wrap"><div class="heat" style="--n:${labels.length}"><div></div>${labels.map((l) => `<div class="axis">${l}</div>`).join("")}${mat(
    g,
  )
    .map(
      (row, i) =>
        `<div class="axis">${labels[i]}</div>` +
        row
          .map(
            (x, j) =>
              `<button title="${labels[i]} / ${labels[j]} · ${fmt(x)}" data-pair="${i},${j}" aria-pressed="${i === a && b === j}" style="${shade(x, 0.55)}">${fmt(x, 2)}</button>`,
          )
          .join(""),
    )
    .join("")}</div></div>`;
}
document.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-pair]");
  if (btn) {
    const [a, b] = idxName();
    [state[a], state[b]] = btn.dataset.pair.split(",");
    render();
  }
});
function render() {
  const transfer = tab === "transfer";
  $("export").href =
    "campaign/" + (transfer ? "arithmetic" : "geometry") + ".csv";
  if (transfer) {
    const r = S.arithmetic[state.target][state.metric],
      v = r[state.arm],
      peer = state.target === "ppo" ? "GRPO" : "PPO";
    const target = state.target.toUpperCase();
    html(
      "settings",
      choose("target", "Recipient", { ppo: "PPO", grpo: "GRPO" }) +
        choose("metric", "Measure", traits) +
        choose("arm", "Intervention", arms),
    );
    cards([
      [
        "Human → AI distance",
        point(r.human.mae).slice(1),
        "Mean absolute difference",
      ],
      ["Closer to AI", point(v.gain[0]), arms[state.arm] + " vs human"],
      ["Remaining error", point(v.mae).slice(1), "After the intervention"],
      ["Mean score", pct(v.score), "AI target · " + pct(r.ai.score)],
    ]);
    const max = Math.max(
      0.001,
      ...Object.values(r).map((x) => Math.abs(x.gain[0])),
    );
    html(
      "left",
      heading(
        "Does the difference transfer?",
        `Move a weight change from ${peer} into human ${target}. Positive values mean less error against the AI ${target} policy on each item.`,
      ) +
        `<div class="equation">${target} H + α × (${peer} AI − ${peer} H)</div>` +
        Object.entries(r)
          .map(([k, s]) => deltaBar(arms[k], s.gain[0], max, true))
          .join("") +
        `<p class="note">${arms[state.arm]} · mean gain and 95% interval · ${range(v.gain)}. Moving closer to a policy does not establish higher accuracy.</p>`,
    );
    html(
      "right",
      heading(
        "Same size, different direction",
        "Each change is scaled to the size of the recipient’s AI–human difference. Choose an intervention to inspect its predictions.",
      ) +
        table(
          ["Update", "Mean", "Mean shift", "Closer"],
          Object.entries(r).map(([k, x]) => [
            k,
            pct(x.score),
            point(x.shift[0]),
            metricCell(x.gain[0], point),
          ]),
        ) +
        `<p>Sign shuffle flips half the blocks with a fixed mask. DPO supplies a separate source of the same magnitude. The intervention touches Q and V throughout the model.</p>`,
    );
    html("inspectTitle", "Which individual predictions moved?");
    html(
      "tools",
      searchBox() +
        choose("order", "Sort by", {
          gain: "Largest improvement",
          loss: "Largest deterioration",
        }),
    );
  } else {
    const [a, b] = pair(),
      [i, j] = idxName(),
      labels = side(),
      g = S.matrix[state.space],
      z = S.matrix[state.task],
      norm = magnitude(g);
    const lx = labels[a],
      ly = labels[b];
    html(
      "settings",
      choose("space", "Weight subset", spaces) +
        choose("task", "Behavior", tests) +
        limitPicker(i, "First", labels) +
        limitPicker(j, "Second", labels),
    );
    cards([
      ["Weight cosine", fmt(value(g)), lx + " × " + ly],
      ["Behavior cosine", fmt(value(z)), tests[state.task]],
      ["Update length", fmt(norm[a], 2), lx + " · Frobenius norm"],
      ["Update length", fmt(norm[b], 2), ly + " · Frobenius norm"],
    ]);
    html(
      "left",
      heading(
        isSource()
          ? "Which label effects line up?"
          : "Do policies move together?",
        isSource()
          ? "Each direction subtracts the human policy from the AI policy trained with the same method."
          : "Select a pair. Each direction is the complete scaled update relative to the shared SFT adapter.",
      ) +
        matrix(g) +
        `<p>−1 is opposite, 0 is orthogonal and +1 is aligned. H denotes human labels. Values describe directions, independently of how far the weights moved.</p>`,
    );
    html(
      "right",
      heading(
        "Behavior on the same inputs",
        `Direction of changes across ${state.task === "unknown" ? S.items[1] + " Lab 14 items" : S.items[0] + " facts × 5 card tasks"}. Options are averaged over rotations after mapping to content.`,
      ) +
        matrix(z) +
        `<p>Mass counts total probability assigned to the response letters. Foil and UNKNOWN scores condition on choosing a legal letter. Measures come from the original held-out evaluations.</p>`,
    );
    html("inspectTitle", lx + " × " + ly + " · individual projections");
    html(
      "tools",
      choose("block", "Order by", {
        all: "Block number",
        aligned: "Most aligned",
        opposite: "Most opposed",
        length: "Largest first update",
      }),
    );
  }
  html(
    "method",
    `<p>The comparison uses the scaled low-rank product for each module. Inner products between these products are computed using the low-rank factors. This is invariant to a change of basis inside an adapter. Layers are one-based. Recurrent and attention projections have different sizes.</p><p>The six policies share the starting SFT adapter. PPO and GRPO share a reward model within each label source. Weight similarity alone cannot establish how a model makes decisions. The transfer tests are exploratory, prompted by the observed geometry. They reuse 48 facts and 40 paired Lab 14 topics, with 10,000 paired bootstrap draws across facts or topics. Scales use the norm of the target difference, so this test requires both target policies. Rank-eight contributions are evaluated separately, with no-change, exact-donor and post-removal checks. All interventions are temporary.</p>`,
  );
  filter();
}
function questionSet() {
  return D.questions[
    ["offered", "unknown"].includes(state.metric) ? "answerability" : "holdout"
  ];
}
function read(k, i) {
  return D.raw[state.target + "-" + k][state.metric][i];
}
function gain(i) {
  return (
    Math.abs(read("human", i) - read("ai", i)) -
    Math.abs(read(state.arm, i) - read("ai", i))
  );
}
function filter() {
  if (tab === "transfer") {
    const rows = questionSet()
      .map((q, i) => ({ i, label: q.question, value: point(gain(i)) }))
      .filter((r) => terms(r.label, state.search));
    rows.sort(
      (a, b) => (gain(b.i) - gain(a.i)) * (state.order === "gain" ? 1 : -1),
    );
    list(rows);
    return;
  }
  const rows = S.layers
    .map((r, i) => ({
      i,
      label:
        "Block " + r.layer + " · " + r.kind + " · " + r.letter.toUpperCase(),
      value: fmt(value(r)),
      r,
    }))
    .filter((o) => ["all", o.r.kind, o.r.letter].includes(state.space));
  if (state.block !== "all")
    rows.sort((x, y) =>
      state.block === "length"
        ? magnitude(y.r)[pair()[0]] - magnitude(x.r)[pair()[0]]
        : (value(x.r) - value(y.r)) * (state.block === "opposite" ? 1 : -1),
    );
  list(rows);
}
function detail(i) {
  if (tab === "transfer") {
    const q = questionSet()[i];
    return (
      `<small>${esc(q.title || q.domain || q.family)}</small><p class="prompt">${esc(q.question)}</p><p>${q.correct ? "Correct · " + esc(q.correct) + "<br>Foil · " + esc(q.foil) : "Gold · " + esc(q.options[q.gold])}</p><h3>${traits[state.metric]}</h3>` +
      Object.keys(arms)
        .map((k, j) => track(arms[k], read(k, i), [0, 1, 3, 2, 0, 2][j]))
        .join("") +
      `<p>Closer to the AI target by ${point(gain(i))}.</p>`
    );
  }
  const r = S.layers[i];
  return (
    `<small>Block ${r.layer} · ${r.kind} · ${r.letter.toUpperCase()}</small><h3>Local update similarity</h3>` +
    matrix(r) +
    `<p>Local lengths · ${side()
      .map((l, j) => l + " " + fmt(magnitude(r)[j]))
      .join(" / ")}</p>`
  );
}
setup();
