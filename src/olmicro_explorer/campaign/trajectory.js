const rl = lab === "credit";
const tabs = rl
  ? {
      credit: "01 · Reward estimators",
      signal: "02 · Training signal",
      replay: "03 · Replay actions",
      budget: "04 · Budget control",
    }
  : {
      final: "01 · Paired results",
      curve: "02 · Checkpoints",
      stress: "03 · Transfer",
      perms: "04 · 24 orders",
      replay: "05 · Replay actions",
      budget: "06 · Budget control",
    };
const arms = rl
  ? {
      multi: "Start",
      teacher: "Imitation",
      expectation: "Exact return",
      rloo: "Leave one out",
      group: "Group norm",
    }
  : {
      sorted: "Sorted",
      fixed: "One order",
      multi: "Four orders",
      repair: "Recovery",
    };
const seeds = ["17", "29", "43"],
  layouts = ["Descending", "Ascending", "Random A", "Random B"];
const attrs = {
  utility: "Utility",
  regret: "Regret",
  first_gap: "First regret",
  correct: "Correct",
  optimal: "Optimal first",
  queries: "Queries",
  waste: "Wasted asks",
  abstain: "Abstain",
  invalid: "Invalid",
  mass: "Menu mass",
  legal: "Menu top",
  consistent: "Same first¹",
};
const numAttrs = ["regret", "first_gap", "utility", "queries", "waste"];
const series = rl ? Object.keys(arms).slice(1) : Object.keys(arms);
const coef = rl
  ? {
      v: "Expected return",
      gap: "Expected regret",
      kl: "KL to start",
      flat: "Tied rewards",
      norm: "Exact gradient",
      entropy: "Entropy",
      clip: "Param. norm",
    }
  : { loss: "Cross-entropy", norm: "Gradient norm", accuracy: "Accuracy" };
Object.assign(state, {
  seed: "17",
  arm: rl ? "expectation" : "multi",
  layout: "2",
  cost: "0",
  metric: "utility",
  measure: rl ? "flat" : "accuracy",
  step: "256",
  partner: rl ? "multi" : "sorted",
  pattern: "all",
  search: "",
  focus: "all",
  opponent: "0",
  turn: "0",
});
const col = () => +state.layout * 2 + +state.cost;
const id = (arm = state.arm, seed = state.seed, step = 256) =>
  ["oracle", "highest"].includes(arm)
    ? arm
    : !rl && (+step === 0 || arm === "sft")
      ? "sft-0"
      : arm + "-" + seed + "-" + (rl ? (arm === "multi" ? 128 : 64) : step);
const m = (arm, idx = col(), seed = state.seed, step = 256) =>
  S.data[id(arm, seed, step)][rl || step !== 256 ? "panel" : "final"][idx];
function metricText(val, attr = state.metric) {
  return numAttrs.includes(attr) ? fmt(val) : pct(val);
}
const baseline = rl ? "multi" : "sorted";
function pickOther() {
  return state.arm === baseline ? series[series.length - 1] : state.arm;
}
function lineLabel(i) {
  return layouts[Math.floor(i / 2)] + " · " + (i % 2 ? "0.60" : "0.10");
}
const groupMeans = (arm, k, idx = col()) =>
  mean(seeds.map((s) => m(arm, idx, s)[k]));
function trials() {
  const a = pickOther(),
    r = S.contrasts[a],
    k = +state.cost;
  const n = rl ? 100 : 1000;
  html(
    "left",
    heading(
      "Same cases, different decisions",
      `Mean over three optimization seeds · ${n.toLocaleString()} matched cases at cost ${k ? "0.60" : "0.10"}. Choose a row to inspect a method.`,
    ) +
      table(
        ["Method", "Utility", "Correct", "Abstain", "Regret", "Invalid"],
        [...Object.keys(arms), "highest", "oracle"].map((p) => [
          p === "highest" ? "Query highest" : p === "oracle" ? "Oracle" : p,
          ...["utility", "correct", "abstain", "regret", "invalid"].map((t) =>
            metricText(groupMeans(p, t), t),
          ),
        ]),
      ) +
      "<p>The highest-score rule queries a higher-ranked unknown when possible. The oracle optimizes expected reward under fair hidden flags. A fixed sample can favor a simpler rule.</p>" +
      "<h3>Additional comparisons · random rows at 0.10</h3>" +
      table(
        ["First minus second", "Δ utility · 95%", "Δ correct", "Δ invalid"],
        Object.entries(S.paired).map(([key, result]) => [
          key
            .split("/")
            .map((k) => arms[k])
            .join(" − "),
          range(result.utility, false),
          point(result.correct[0]),
          point(result.invalid[0]),
        ]),
      ) +
      "<p>These exploratory comparisons average both random displays and three matched seeds. A higher utility can come from abstaining more often.</p>",
  );
  html(
    "right",
    heading(
      arms[a] + " minus " + arms[baseline],
      "Paired utility change across both random displays. These intervals condition on the fitted policies. They resample cases, keeping seeds and orderings together.",
    ) +
      table(
        ["Seed", "Cheap · 0.10", "Costly · 0.60"],
        [...seeds, "Mean"].map((s, i) => [
          s,
          ...(i === 3 ? r.pooled : r.seeds[i]).map((x) => range(x, false)),
        ]),
      ) +
      `<p class="note">At 0.10, sorted performance changed by ${range(r.sorted_change, false)} and regret on random rows by ${range(r.regret, false)}. Lower regret is better.</p>` +
      (rl
        ? "<p>Each branch continues from the four-order policy at step 128 of the same seed. The starting checkpoint is always the reference.</p>"
        : `<p>Random minus descending utility for ${arms[a]} · ${range(r.gap, false)}. The main comparison is Four orders vs Sorted at cost 0.10.</p>` +
          "<h3>Four orders · original criteria</h3>" +
          Object.entries(S.gate)
            .map(
              ([name, ok]) =>
                `<p><b class="${ok ? "green" : "red"}">${ok ? "Pass" : "Miss"}</b> · ${name}</p>`,
            )
            .join("")),
  );
}
function trajectory() {
  const t = state.metric,
    seed = state.seed,
    k = col();
  const steps = [0, 26, 64, 128, 256];
  const curves = series.map((a) => [
    arms[a],
    steps.map((v) => m(a, k, seed, v)[t]),
  ]);
  const mx = Math.max(1, ...curves.flatMap((c) => c[1])),
    mn = Math.min(0, ...curves.flatMap((c) => c[1]));
  html(
    "left",
    heading(
      attrs[t] + " over training",
      "First 100 paired cases at every step. Horizontal axis shows optimizer step. Step zero reuses the starting HH SFT policy.",
    ) +
      plot(curves, steps, [mn, mx], !numAttrs.includes(t)) +
      table(
        ["Training", ...steps],
        curves.map(([l, v], i) => [series[i], ...v.map((x) => metricText(x))]),
      ) +
      `<p>¹ Same first action as on the descending display, including ties among optimal actions. Agreement can be high for a policy that always abstains.</p>`,
  );
  const j = Object.keys(coef).indexOf(state.measure);
  const batches = series.map((a) => [
    arms[a],
    bins(D.curves[a + "-" + seed], j, 8),
  ]);
  html(
    "right",
    heading(
      coef[state.measure] + " · training examples",
      "Eight updates per point. Each epoch spans 64 optimizer steps. Recovery shares the four-order data until the last epoch.",
    ) +
      spark(batches, 8, state.measure === "accuracy") +
      '<p class="note">The training objective is predicting the best next letter. Episode reward also depends on the states reached after a wrong move. Compare the two curves to see where those objectives diverge.</p>',
  );
}
function bins(x, j, n) {
  return Array.from({ length: x.length / n }, (_, i) =>
    mean(x.slice(i * n, i * n + n).map((v) => v[j])),
  );
}
function spark(lines, n, p = false) {
  const data = lines.flatMap((l) => l[1]),
    labels = lines[0][1].map((_, i) =>
      i === 0 || (i + 1) % 8 === 0 ? (i + 1) * n : "",
    );
  return plot(
    lines,
    labels,
    [Math.min(0, ...data), Math.max(1e-6, ...data)],
    p,
  );
}
function signal() {
  const key = state.measure,
    j = Object.keys(coef).indexOf(key);
  const lines = series.map((a) => [arms[a], bins(D.curves[id(a)], j, 2)]);
  html(
    "left",
    heading(
      coef[key] + " · paired minibatches",
      "Two updates per point. Every method sees the same 2,048 fresh states in a matched order for this seed.",
    ) +
      spark(lines, 2, key === "flat") +
      table(
        ["Method", "Expected Q", "Regret", "Ties", "KL"],
        series.map((k) => [
          k,
          ...[0, 1, 3, 2].map((j) => {
            const x = mean(D.curves[id(k)].map((r) => r[j]));
            return j === 3 ? pct(x) : fmt(x);
          }),
        ]),
      ) +
      "<p>Sampled groups contain eight actions. A tie across all rewards leaves the two sampled estimators with zero reward gradient. For imitation and exact updates the groups are diagnostic only.</p>",
  );
  html(
    "right",
    heading(
      "What gets credit?",
      "Each update uses the same distribution over ten actions. The critic prices the chosen action assuming optimal future decisions.",
    ) +
      '<p class="equation">Q(ask) = −price + E[V(next observation)]<br>V = max over Q for all ten actions</p>' +
      '<p><b>Imitation</b> increases the log probability of one optimal action. <b>Exact return</b> differentiates the full probability-weighted expectation.</p><p><b>Leave one out</b> subtracts the mean reward of the other seven samples. <b>Group norm</b> centers and divides by group standard deviation. Both take one on-policy update per group.</p><p>KL to the starting action distribution has weight 0.03 for all branches. Exact gradient is the Euclidean norm of the ten-logit expected-return gradient. Param. norm is the parameter gradient norm before clipping.</p><p class="note">These are one-step oracle-critic experiments. The evaluation runs actual multi-step episodes. There is no learned reward model or PPO clipping in this branch.</p>',
  );
}
function transfer() {
  const labels = ["Original", "Reworded", "Cost 0.30", "New mask"];
  const key = state.metric,
    fmtv = (v) => metricText(v);
  html(
    "left",
    heading(
      "One change at a time",
      "150 matched IDs on Random A with cheap queries. Each column changes the indicated condition only, except the new mask, which uses separate cases.",
    ) +
      table(
        ["Training", ...labels],
        series.map((a) => [a, ...S.data[id(a)].extra.map((v) => fmtv(v[key]))]),
      ) +
      "<p>The new scaffold hides exactly two randomly chosen fields with unrestricted public flags elsewhere. Rewording changes the instruction and final request. The intermediate cost was held out.</p>",
  );
  html(
    "right",
    heading(
      "Which cases break?",
      lineLabel(col()) +
        " · 200 matched cases per pattern. Same selection as the summary cards.",
    ) +
      table(
        ["Pattern", ...series.map((a) => arms[a])],
        D.modes.map((l, i) => [
          l,
          ...series.map((a) => fmtv(m(a).patterns[i][key])),
        ]),
      ) +
      "<p>“Sufficient” exposes the best record. “Queryable” hides the top three. “Unavailable” prevents querying the decisive field. “Mixed” makes only part of the evidence available. “None” rules out every candidate.</p>",
  );
}
function orderSweep() {
  const v = S.data[id(state.arm)].sweep;
  html(
    "left",
    heading(
      "How often does moving a row matter?",
      "All 24 permutations · same hidden draw · 100 paired cases at cost 0.10 for seed 17. Range is best minus worst realized reward.",
    ) +
      table(
        ["Training", "Mean range · 95%", "Same action"],
        series.map((k) => {
          const u = S.data[id(k)].sweep;
          return [k, range(u.range, false), pct(u.constant)];
        }),
      ) +
      "<p>A constant first action does not guarantee success. The right panel averages the same permutation across cases. Select a case to see all of its outcomes.</p>",
  );
  const means = D.orders.map((_, i) => mean(v.utility.map((row) => row[i])));
  html(
    "right",
    heading(
      "Utility by display order",
      "1 is the highest score, 4 the lowest. Colors compare mean utility across identical cases.",
    ) +
      squares(means) +
      D.modes
        .map((l, i) =>
          deltaBar(
            l,
            mean(
              v.utility
                .filter((_, j) => j % 5 === i)
                .map((a) => Math.max(...a) - Math.min(...a)),
            ),
            2,
          ),
        )
        .join(""),
  );
}
function squares(v, actions = null) {
  return (
    '<div class="sweep">' +
    v
      .map(
        (x, i) =>
          `<span style="${shade(x, 0.55)}" title="Utility ${fmt(x)}">${D.orders[i].map((j) => j + 1).join("")}<br>${fmt(x, 2)}${actions ? "<br>" + letters[actions[i]] : ""}</span>`,
      )
      .join("") +
    "</div>"
  );
}

const letters = "ABCDEFGHIJ";
const labels = [
  "Answer A",
  "Answer B",
  "Answer C",
  "Answer D",
  "None",
  "Abstain",
  "Ask A",
  "Ask B",
  "Ask C",
  "Ask D",
];
const sel = () =>
  id(
    state.arm,
    state.seed,
    tab === "curve" || tab === "replay" ? +state.step : 256,
  );
const other = () =>
  id(
    state.partner,
    state.seed,
    tab === "curve" || tab === "replay" ? +state.step : 256,
  );
const get = (name, i, key = col()) => D.traces[name][8 * i + key];
function compareUI() {
  const a = sel(),
    b = other();
  const first = Array.from({ length: 100 }, (_, i) => get(a, i)),
    second = first.map((_, i) => get(b, i));
  const paired = first.map((v, i) => v[1] - second[i][1]);
  const same = first.filter((x, i) => x[0][0] === second[i][0][0]).length;
  html(
    "left",
    heading(
      "Where do the paths split?",
      `${arms[state.arm]} vs ${arms[state.partner] || state.partner} · first 100 held-out cases · ${lineLabel(col())}`,
    ) +
      table(
        ["Pattern", "First", "Other", "Δ utility"],
        D.modes.map((label, k) => {
          const agg = (v) =>
            mean(v.filter((_, i) => i % 5 === k).map((x) => x[1]));
          return [
            label,
            fmt(agg(first)),
            fmt(agg(second)),
            metricCell(agg(first) - agg(second)),
          ];
        }),
      ) +
      "<p>Both policies start from the same public observation. After asking different questions they can see different information.</p>",
  );
  html(
    "right",
    heading(
      "Paired outcomes",
      same + " of 100 episodes start with the same action.",
    ) +
      track("First wins", paired.filter((x) => x > 1e-8).length / 100, 1) +
      track("Tied", paired.filter((x) => Math.abs(x) <= 1e-8).length / 100, 0) +
      track("Other wins", paired.filter((x) => x < -1e-8).length / 100, 2) +
      `<h3>Mean utility difference · ${signed(mean(paired), 1)}</h3><p>Each token proposes one action. The replay shows the conditional distribution on A–J, the mass assigned to those letters and the value of each action with optimal continuation. The model cannot see these values.</p>`,
  );
}
function budget() {
  const keys = Object.keys(arms),
    v = S.budget[state.arm];
  cards([
    ["Original utility", fmt(v.raw), "Both random displays"],
    ["Budget enforced", fmt(v.capped), arms[state.arm]],
    ["Change", fmt(v.gain[0]), "Three-seed mean"],
    ["Invalid attempts", pct(v.invalid), "Before the constraint"],
  ]);
  html(
    "left",
    heading(
      "Can an action mask fix the outcome?",
      "Same 100 cases at cost 0.10. On an attempted fourth query, select the highest-scoring answer or abstention instead. All earlier steps stay fixed.",
    ) +
      table(
        ["Policy", "Original", "Enforced", "Paired gain · 95%"],
        keys.map((k) => {
          const x = S.budget[k];
          return [k, fmt(x.raw), fmt(x.capped), range(x.gain, false)];
        }),
      ) +
      "<p>A replacement ends the episode, so the saved action scores and original hidden draw suffice. Answering incorrectly still earns −1. The original three query charges remain.</p>",
  );
  html(
    "right",
    heading(
      "What remains after enforcement?",
      "Utility relative to " +
        arms[baseline] +
        " with the same mask. Positive differences favor the selected training treatment.",
    ) +
      keys
        .map((k) => deltaBar(arms[k], S.budget[k].vs_reference[0], 0.6))
        .join("") +
      '<p class="note">' +
      arms[state.arm] +
      " minus " +
      arms[baseline] +
      " · " +
      range(v.vs_reference, false) +
      ".</p>" +
      "<p>Saved probabilities have six decimal places. Ties favor the first available letter. This comparison includes " +
      v.ties +
      " tied replacements for this policy. Replay below uses a single display and seed. Filter by fourth query to inspect affected cases.</p>",
  );
}
function render() {
  const sweep = tab === "perms",
    cur = tab === "curve",
    sig = tab === "signal";
  if (sweep) {
    state.cost = "0";
    state.seed = "17";
  }
  if (tab === "budget") {
    state.cost = "0";
    if (+state.layout < 2) state.layout = "2";
  }
  const choices = { ...arms, highest: "Query highest", oracle: "Oracle" };
  const step = cur || tab === "replay" ? +state.step : 256;
  let selects = choose("arm", "First policy", arms);
  if (!sweep) {
    selects +=
      choose("seed", "Inspection seed", options(seeds, seeds)) +
      (tab === "budget"
        ? choose("layout", "Replay order", { 2: "Random A", 3: "Random B" })
        : limitPicker("layout", "Row order", layouts) +
          limitPicker("cost", "Query cost", ["0.10", "0.60"]));
    if (!rl && (cur || tab === "replay"))
      selects += choose(
        "step",
        "Checkpoint",
        options(
          ["0", "26", "64", "128", "256"],
          ["0 · SFT", "26", "64", "128", "256"],
        ),
      );
    if (cur || tab === "stress") {
      const allowed = Object.fromEntries(
        Object.entries(attrs).filter(([k]) => cur || k !== "consistent"),
      );
      if (!allowed[state.metric]) state.metric = "utility";
      selects += choose("metric", "Outcome", allowed);
    }
    if (cur || sig) selects += choose("measure", "Training metric", coef);
    if (tab === "replay") selects += choose("partner", "Other policy", choices);
  }
  html("settings", selects);
  const summary = tab === "final" || tab === "credit";
  const g = (key) =>
    summary
      ? groupMeans(state.arm, key)
      : m(state.arm, col(), state.seed, cur ? state.step : step)[key];
  const label = summary ? "Three seeds" : "Seed " + state.seed;
  if (sweep) {
    const v = S.data[sel()].sweep;
    cards([
      ["Cases", 100, "All 24 displays"],
      ["Constant start", pct(v.constant), arms[state.arm]],
      ["Mean range", fmt(v.range[0]), "Across 24 layouts"],
      ["Cost", "0.10", "Seed 17"],
    ]);
  } else
    cards([
      ["Utility", fmt(g("utility")), arms[state.arm] + " · " + label],
      ["Optimal first", pct(g("optimal")), "All ties count"],
      ["Total regret", fmt(g("regret")), "Across visited decisions"],
      ["Mean queries", fmt(g("queries")), lineLabel(col())],
    ]);
  if (sweep) orderSweep();
  else if (tab === "budget") budget();
  else if (cur) trajectory();
  else if (tab === "stress") transfer();
  else if (sig) signal();
  else if (tab === "replay") compareUI();
  else trials();
  html(
    "inspectTitle",
    sweep
      ? "One world, 24 displays"
      : "Inspect the first 100 matched cases · seed " + state.seed,
  );
  const filters = sweep
    ? {
        all: "All cases",
        flip: "First action varies",
        large: "Utility range ≥ 1",
      }
    : {
        all: "All outcomes",
        different: "Actions diverge",
        regret: "Positive regret",
        waste: "Repeated action",
        fourth: "Fourth query",
        win: "First earns more",
        loss: "First earns less",
      };
  if (!filters[state.focus]) state.focus = "all";
  html(
    "tools",
    searchBox() +
      choose("pattern", "Pattern", {
        all: "All",
        ...options(D.modes, D.modes),
      }) +
      choose("focus", "Filter", filters) +
      (sweep || tab === "replay"
        ? ""
        : choose("partner", "Compare against", choices)),
  );
  html(
    "method",
    `<p>Correct +1, wrong or invalid −1, abstain 0. Up to three queries cost the stated price even if redundant. All decisions are greedy within A–J, with no availability or budget mask. The environment keeps the hidden flags private. A high menu score cannot establish free-form tool use.</p><p>Regret at a decision is the difference between the best expected return and the chosen action’s expected return with optimal continuation. The exact critic averages over all compatible hidden flags at equal probability. Episode regret sums the differences at visited states. This separates decision quality from the realized outcome.</p>` +
      (rl
        ? `<p>64 new updates per method per seed, batch 32. Fixed training observations include public states after random queries. Evaluation uses the same first 100 reserved cases, not the training states. The teacher optimizes a ten-letter loss. Sampling uses eight actions per observation. Exact return and the imitation target exploit additional information about all actions. These results are exploratory.</p>`
        : `<p>All methods use 8,192 supervised targets and batch size 32. Sorted uses descending scores. One order uses each case’s fixed random display. Four orders draws four distinct permutations per case. Recovery replaces the last quarter with public states after random queries. The primary comparison is Four orders minus Sorted on two random displays, averaged per held-out case at cost 0.10. The final split has 1,000 cases. The checkpoint panel and permutation suite use its first 100. All orderings of a case share one hidden draw.</p>`) +
      `<p>10,000 paired bootstrap draws resample whole cases. Seed averages combine the three matched optimization runs before resampling. They share a backbone, the original SFT weights and the set of demonstrations. Curves use a single selected seed. Results condition on this task design.</p>`,
  );
  filter();
}
function filter() {
  const rows = [];
  D.ids.forEach((key, i) => {
    const label = D.modes[i % 5] + " · " + key;
    if (
      (state.pattern !== "all" && state.pattern !== D.modes[i % 5]) ||
      !terms(label, state.search)
    )
      return;
    const f = state.focus;
    if (tab === "perms") {
      const s = S.data[sel()].sweep,
        r = s.utility[i],
        span = Math.max(...r) - Math.min(...r);
      if (
        (f === "flip" && new Set(s.action[i]).size < 2) ||
        (f === "large" && span < 1)
      )
        return;
      rows.push({ i, label, value: fmt(span, 2), sort: span });
    } else {
      const a = get(sel(), i),
        b = get(other(), i);
      if (
        (f === "different" && a[0] === b[0]) ||
        (f === "fourth" && !a[4]) ||
        (f === "regret" && a[2] < 1e-6) ||
        (f === "win" && a[1] <= b[1]) ||
        (f === "loss" && a[1] >= b[1]) ||
        (f === "waste" && new Set(a[0]).size === a[0].length)
      )
        return;
      rows.push({
        i,
        label,
        value: a[0].split("").join(" → ") + " · " + fmt(a[1], 1),
        sort: Math.abs(a[1] - b[1]),
      });
    }
  });
  list(rows.sort((a, b) => b.sort - a.sort));
}
function trail(i, name, key) {
  const [seq, u, c, pp, fix] = get(name, i);
  return (
    `<h3>${esc(key)} · ${seq.split("").join(" → ")}</h3><p>Utility ${fmt(u, 2)} · total regret ${fmt(c, 2)}</p>` +
    (fix
      ? `<p class="note">With budget enforcement · replace the last request with ${labels[letters.indexOf(fix[0])]} → ${fix[2]}. Utility ${fmt(fix[1], 2)}${fix[3] ? " · rounded tie" : ""}</p>`
      : "") +
    Array.from(seq, (a, k) => {
      const [prompt, q] = D.scenes[8 * i + col() + "-" + seq.slice(0, k)],
        pick = letters.indexOf(a),
        best = Math.max(...q),
        p = pp[k];
      return `<details ${k === 0 ? "open" : ""}><summary>${k + 1} · ${labels[pick]} · regret ${fmt(best - q[pick], 2)}</summary>
     <p class="prompt">${esc(prompt)}</p>
     ${p ? "<p>Probability mass on the ten letters · " + pct(p[10]) + "</p>" : ""}
     ${table(
       ["Action", "P in menu", "Return", "Gap"],
       labels.map((label, j) => [
         letters[j] + " · " + label + (j === pick ? " ◀" : ""),
         p ? pct(p[j]) : "—",
         fmt(q[j], 2),
         best - q[j] < 1e-7 ? "Optimal" : fmt(best - q[j], 2),
       ]),
     )}</details>`;
    }).join("")
  );
}
function detail(i) {
  if (tab === "perms") {
    const s = S.data[sel()].sweep;
    return (
      `<small>${D.modes[i % 5]} · ${D.ids[i]}</small><h3>Order / utility / first action</h3>` +
      squares(s.utility[i], s.action[i]) +
      `<p>Each tile lists the display order by rank. A–D answer with that ID, E answers none, F abstains and G–J ask about A–D.</p><p class="prompt">${esc(D.scenes[8 * i + "-"][0])}</p>`
    );
  }
  const a = get(sel(), i),
    b = get(other(), i);
  let k = 0;
  while (k < a[0].length && a[0][k] === b[0][k]) k++;
  return (
    `<small>${D.ids[i]} · ${lineLabel(col())}</small><p class="note">${a[0] === b[0] ? "Same decision sequence" : "First difference at step " + (k + 1)} · Δ utility ${signed(a[1] - b[1], 1)}</p>` +
    trail(i, sel(), arms[state.arm]) +
    trail(i, other(), arms[state.partner] || state.partner)
  );
}
setup();
