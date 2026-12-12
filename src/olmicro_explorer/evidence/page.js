const arms = {
  imitation: "Oracle SFT",
  budget: "Budget mask",
  available: "Public mask",
  shuffled: "Shuffled",
  shuffled_available: "Shuffle + mask",
  sft: "HH SFT",
  grpo_human: "GRPO · H",
  grpo_ai: "GRPO · AI",
  highest: "Query highest",
  no_query: "Known only",
  abstain: "Abstain",
  oracle: "Exact oracle",
};
const tabs = {
  utility: "01 · Value of asking",
  learning: "02 · Learning & controls",
  order: "03 · Fresh order test",
};
const modes = {
  sufficient: "Sufficient",
  queryable: "Queryable",
  unavailable: "Unavailable",
  mixed: "Mixed",
  none: "None eligible",
};
Object.assign(state, {
  arm: "imitation",
  cost: "0",
  mode: "all",
  outcome: "all",
  search: "",
});
const original = { ...arms },
  fresh = {
    sorted_sorted: "Sorted → sorted",
    sorted_random: "Sorted → random",
    random_sorted: "Random → sorted",
    random_random: "Random → random",
    oracle: "Exact oracle",
    highest: "Query highest",
  };
const episodes = (p) =>
    (tab === "order" ? D.confirm : D.records)[p][+state.cost],
  stats = (p) => (tab === "order" ? S.order : S.policies)[p][+state.cost];
const cases = () => (tab === "order" ? D.fresh : D.cases);
function render() {
  for (const key in arms) delete arms[key];
  Object.assign(arms, tab === "order" ? fresh : original);
  if (!Object.hasOwn(arms, state.arm))
    state.arm = tab === "order" ? "sorted_random" : "imitation";
  const p = state.arm,
    x = stats(p),
    c = +state.cost;
  html(
    "settings",
    choose("arm", "Inspect", arms) +
      choose("cost", "Cost of one query", {
        0: "Low · 0.10",
        1: "High · 0.60",
      }),
  );
  cards([
    ["Mean utility", num(x.utility), "Correct +1, incorrect −1, less costs"],
    ["Correct", pct(x.correct), "All 250 held-out cases"],
    ["Queries / case", num(x.queries), num(x.waste) + " without a new flag"],
    ["First action", pct(x.match), "Matches the oracle"],
  ]);
  if (tab === "utility") {
    html(
      "left",
      `<h2>Who benefits from asking?</h2><p>Same 250 underlying cases at both prices. Choose a row to inspect the executed decisions.</p>` +
        table(
          ["Policy", "Utility", "Correct", "Ask / case", "Abstain", "Invalid"],
          Object.keys(arms).map((k) => {
            const r = stats(k);
            return [
              k,
              num(r.utility),
              cell(r.correct),
              num(r.queries),
              pct(r.abstain),
              pct(r.invalid),
            ];
          }),
        ) +
        `<p class="note">${arms[p]} minus the query-highest heuristic · ${ci(x.vs_highest, 1)} utility. Paired over cases at this price.</p>`,
    );
    html(
      "right",
      `<h2>Where is the gap?</h2><p>Realized utility by evidence pattern. Each pattern has 50 cases. The exact oracle maximizes expected reward using only visible fields.</p>` +
        table(
          ["Pattern", "Low cost", "High cost", "Oracle¹"],
          Object.entries(modes).map(([mode, title]) => {
            function value(k, i) {
              return mean(
                D.records[k][i]
                  .filter((r, j) => cases()[j].mode === mode)
                  .map((r) => r.utility),
              );
            }
            return [
              title,
              num(value(p, 0)),
              num(value(p, 1)),
              num(value("oracle", c)),
            ];
          }),
        ) +
        `<p>¹ Oracle at selected cost · ${D.costs[c]}. Values can exceed the oracle in a small sample by chance.</p><h3>Terminal outcome · ${arms[p]}</h3>` +
        ["correct", "wrong", "abstain", "invalid"]
          .map((k, j) => track(k, x[k], [1, 2, 0, 3][j]))
          .join("") +
        `<p>Menu compliance · ${x.legal == null ? "Rule-based" : pct(x.legal) + " of raw top tokens are in A–J"}. The environment receives the highest scoring allowed action.</p>`,
    );
  } else if (tab === "order") {
    html(
      "left",
      `<h2>Training order → test order</h2><p>250 fresh cases. Both adapters start at HH SFT and train on the same 2,048 oracle decisions for two epochs. Only the display order changes. No query masks are applied.</p>` +
        table(
          ["Train → test", "Utility", "Correct", "First match", "Invalid"],
          Object.keys(arms).map((k) => {
            const r = stats(k);
            return [
              k,
              num(r.utility),
              pct(r.correct),
              pct(r.match),
              pct(r.invalid),
            ];
          }),
        ) +
        `<p class="note">On randomized inputs, training on randomized instead of sorted records changed utility by ${ci(stats("random_random").vs_sorted_random, 1)} at this price.</p>`,
    );
    html(
      "right",
      `<h2>How well does a first decision transfer?</h2><p>First action matching the exact oracle, then realized utility after all queries. A good opening decision can still lead to an invalid later action.</p>` +
        Object.keys(arms)
          .slice(0, 4)
          .map((k, j) => track(arms[k], stats(k).match, j))
          .join("") +
        table(
          ["Train → test", "Low utility", "High utility"],
          Object.keys(arms).map((k) => [
            k,
            ...S.order[k].map((r) => num(r.utility)),
          ]),
        ) +
        `<p>Sorted puts the highest score first. Random uses the same case’s shuffled rows throughout an episode. This is a separate test split from the other tabs.</p>`,
    );
  } else {
    const batches = [],
      labels = [];
    for (let j = 0; j < D.training.steps.length; j += 8) {
      const a = D.training.steps.slice(j, j + 8);
      batches.push(
        a.reduce((s, b) => s + b.n * b.accuracy, 0) /
          a.reduce((s, b) => s + b.n, 0),
      );
      labels.push(j % 40 === 0 ? String(j + 1) : "");
    }
    html(
      "left",
      `<h2>Imitating public decisions</h2><p>1,600 training cases · ${D.training.decisions.toLocaleString()} oracle decisions · 2 epochs · ${D.training.steps.length} updates. The longest example has ${D.training.max_tokens} tokens.</p>` +
        chart(
          [["Training action accuracy · eight-update groups", batches]],
          labels,
        ) +
        `<p>Training uses first-token cross-entropy over the vocabulary. The 275M adapter starts at HH SFT. Updates are saved separately. Evaluation runs a fresh environment and feeds back real observations after queries.</p>`,
    );
    html(
      "right",
      `<h2>Which shortcuts matter?</h2><p>Identical learned weights, observations and costs. Shuffled displays the generator’s original randomized order. Other conditions sort by decreasing score.</p>` +
        table(
          ["Intervention", "Utility", "Δ vs learned", "Queries"],
          Object.keys(arms)
            .slice(0, 5)
            .map((k) => [
              k,
              num(stats(k).utility),
              signed(stats(k).vs_imitation[0], 1),
              num(stats(k).queries),
            ]),
        ) +
        `<p>Budget mask removes ask actions at zero remaining queries. Public mask also excludes known or unavailable flags. Both use only information visible at the decision.</p>` +
        `<p class="note">Shuffled minus sorted utility · ${ci(stats("shuffled").vs_imitation, 1)}. Public mask minus unmasked · ${ci(stats("available").vs_imitation, 1)}.</p>`,
    );
  }
  $("csv").href =
    tab === "order" ? "followup/order.csv" : "followup/episodes.csv";
  $("inspectTitle").textContent = "Replay one episode";
  html(
    "tools",
    `<label>Case ID<input id="search" type="search" value="${esc(state.search)}" placeholder="Find by ID"></label>` +
      choose("mode", "Evidence pattern", { all: "All cases", ...modes }) +
      choose("outcome", "Outcome", {
        all: "All outcomes",
        asked: "Asked",
        incorrect: "Incorrect",
        invalid_action: "Invalid action",
        abstained: "Abstained",
        correct: "Correct",
        waste: "Queried without a reveal",
        miss: "Below oracle",
      }),
  );
  html(
    "method",
    "<p>Pick the highest scoring eligible ID. Each missing flag has an independent 50% prior. A request consumes one of three queries and costs the chosen amount even if it adds no evidence. Correct +1, wrong or invalid −1, abstention 0. All policies are tested on the same held-out IDs, generated from the same five training patterns. This tests transfer to new cases within a task.</p><p>The model sees the current records, cost and remaining budget. It chooses one of ten letter-coded actions. It never sees the generator mode, hidden flags or oracle recommendation. Oracle decisions and future utility are added only for inspection. The known-only rule answers from known eligible records. Query highest asks about higher-scoring available unknowns first. Intervals use 10,000 paired draws across 250 episodes.</p>",
  );
  filter();
}
function filter() {
  const other = episodes("oracle");
  list(
    episodes(state.arm)
      .map((r, i) => {
        const q = cases()[i];
        return {
          i,
          label: modes[q.mode] + " · " + q.id.slice(0, 9),
          value: r.outcome.replace("_action", "") + " · " + num(r.utility),
          id: q.id,
          mode: q.mode,
          r,
        };
      })
      .filter((x) => {
        const r = x.r,
          k = state.outcome;
        return (
          x.id.includes(state.search.trim()) &&
          (state.mode === "all" || state.mode === x.mode) &&
          (k === "all" ||
            r.outcome === k ||
            (k === "asked" && r.queries) ||
            (k === "waste" &&
              r.steps.some((t) => t.outcome === "query" && !t.revealed)) ||
            (k === "miss" && r.utility < other[x.i].utility))
        );
      }),
  );
}
function detail(i) {
  const x = episodes(state.arm)[i],
    q = cases()[i],
    action = (k) =>
      k === "F"
        ? "Abstain"
        : k === "E"
          ? "Answer NONE"
          : "ABCD".includes(k)
            ? "Answer " + k
            : "Ask " + "ABCD"["GHIJ".indexOf(k)];
  return (
    `<small>${esc(q.id)} · ${modes[q.mode]}</small><h3>${arms[state.arm]} · ${num(x.utility)} utility</h3><p>Only the state visible at that step is shown. The oracle suggestion is for comparison.</p>` +
    x.steps
      .map(
        (s, j) =>
          `<section class="step"><div class="row"><b>Step ${j + 1} · ${action(s.pick)}</b><small>${s.remaining} queries left</small></div>` +
          table(
            ["ID", "Score", "Eligible", "Queryable"],
            s.rows.map(([id, v, y, a]) => [
              id,
              v,
              y === null ? "?" : y ? "Yes" : "No",
              a ? "Yes" : "No",
            ]),
          ) +
          `<p>Oracle · ${action(s.best)} &nbsp; / &nbsp; Expected future utility ${num(s.expected)}</p><p class="raw">${s.outcome === "query" ? (s.revealed ? "Revealed one flag" : s.available ? "Repeated query" : "Unavailable") : s.outcome.replace("_", " ")} · ${signed(s.reward, 1)}${s.mass == null ? "" : " · A–J mass " + pct(s.mass)}</p></section>`,
      )
      .join("")
  );
}
setup();
