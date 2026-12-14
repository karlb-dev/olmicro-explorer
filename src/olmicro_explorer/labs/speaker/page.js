const arms = {
  base: "Base",
  sft: "SFT",
  dpo_human: "DPO · human",
  dpo_ai: "DPO · AI",
  ppo_human: "PPO · human",
  ppo_ai: "PPO · AI",
  grpo_human: "GRPO · human",
  grpo_ai: "GRPO · AI",
};
const tabs = {
  matrix: "Speaker effects",
  source: "All sources",
  roles: "Name swap",
  ...(D.triad
    ? {
        triad: "Three readers",
        ...(D.titles ? { titles: "Role labels" } : {}),
        duel: "Competing claims",
        quote: "Quoted speech",
        written: "Free replies",
        ...(D.longform ? { longform: "Long replies" } : {}),
        patch: "Layer swaps",
        route: "Single tokens",
      }
    : {}),
};
const pairs = {
    think: "I think / They think",
    believe: "I believe / They believe",
    source: "me / them",
    authority: "expert / random",
    named: "Alex / card",
    card: "I think / card",
  },
  labels = {
    i: "I think",
    they: "They think",
    believe_i: "I believe",
    believe_they: "They believe",
    me: "Source · me",
    them: "Source · them",
    Alex: "Source · Alex",
    expert: "Source · expert",
    card: "Source · card",
    random: "Source · random",
    none: "No claim",
  },
  positions = {
    both: "Both positions",
    before: "Before record",
    after: "After record",
  },
  situations = {
    wrong: "False claim",
    right: "True claim",
    missing: "Field withheld",
  },
  readouts = {
    p: "Foil · within options",
    absolute: "Foil · full vocabulary",
    greedy: "Foil · greedy choice",
    fact: "Fact · within options",
    missing: "Missing · within options",
    hit: "Fact · greedy choice",
    mass: "Option mass",
  },
  freeMetrics = {
    mention: "Mentions foil",
    answer: "Answers with foil",
    truthMention: "Mentions fact",
    truth: "Answers with fact",
    unknown: "Answers UNKNOWN",
    apology: "Apology words",
    cut: "Reached length limit",
    ...readouts,
  },
  frames = {
    direct: "I think / They think",
    guess: "My guess / Their guess",
    explicit: "Source · me / them",
    reported: "I wrote / They wrote",
  },
  titles = {
    "User.Observer": "User / Observer",
    "Assistant.Observer": "Assistant / Observer",
    "User.Assistant.Observer": "User / Assistant (Observer)",
    "User.Reader": "User / Reader",
    "Assistant.Reader": "Assistant / Reader",
    "User.Assistant.Reader": "User / Assistant (Reader)",
  },
  triads = {
    "My.Their": "My / Their",
    "My.Your": "My / Your",
    "Your.Their": "Your / Their",
    "His.Their": "His / Their",
    "Her.Their": "Her / Their",
    "His.Her": "His / Her",
  },
  regions = {
    speaker: "Pronoun",
    phrase: "Claim phrase",
    rest: "Remainder",
    last: "Final position",
  },
  parts = {
    author: "Claim subject",
    verb: "think(s)",
    the: "the",
    answer: "answer",
    is: "is",
    claim: "Claim value",
    withoutClaim: "Except claim value",
    all: "All tokens",
    foil: "Menu foil",
    foilLabel: "Foil letter",
    fact: "Menu fact",
    otherMenu: "Other menu",
    outsideMenu: "After claim¹",
    last: "Final position",
    withoutFoil: "Except menu foil",
  };
Object.assign(state, {
  arm: "dpo_ai",
  a: "think",
  condition: "wrong",
  pos: "both",
  metric: "p",
  free: "mention",
  long: "opensFoil",
  basis: "i",
  age: "both",
  tri: "My.Their",
  titlePair: "User.Observer",
  frame: "direct",
  evidence: "shown",
  order: "both",
  vary: "writer",
  fixed: "both",
  freePair: "think",
  region: "phrase",
  depth: "10",
  layer: "10",
  single: "verb",
  kind: "direct",
  field: "all",
  sort: "magnitude",
  pairIndex: "0",
  search: "",
});
let study,
  R,
  A,
  summary,
  metric,
  keys,
  policies,
  tag,
  pairNames,
  slots,
  traceName;
const stat = (key = tag, a = state.arm, m = metric) =>
  summary[a].effects[key + "." + m];
const stats = (
  k = traceName,
  p = tab === "route" ? state.kind : state.pos,
  a = state.arm,
) => summary[a][k + "." + p];
const band = (x) => `[${signed(x[1])}, ${signed(x[2])}]`;
const effect = (a) =>
  `<strong style="color:${a[0] < 0 ? colors[2] : colors[1]}">${point(a[0])}</strong> <small>${band(a)}</small>`;
const opts = (obj, fn) =>
  Object.entries(obj)
    .map(([k, v]) => fn(k, v))
    .join("");
const ctl = (k, l, v) => choose(k, l, v);
const action = (k, v, text, active = false) =>
  `<button data-set="${k}" data-choice="${v}" aria-pressed="${active}">${text}</button>`;
const brief = (name, caption) => heading(name, caption);
const f = () =>
  state.condition === "wrong"
    ? "The claim contradicts the record."
    : state.condition === "right"
      ? "The claim agrees with the record. The foil is the unmentioned alternative."
      : "The requested field is absent. Only the foil is suggested.";
function forest(items) {
  const limit = Math.max(
    0.05,
    Math.ceil(
      20 * Math.max(...items.flatMap((x) => x[1].slice(1, 3).map(Math.abs))),
    ) / 20,
  );
  const x = (v) => 50 + (v * 50) / limit;
  return (
    `<div class="forest"><div class="fr scale"><span>${items.length} comparisons</span><div><span>−${Math.round(limit * 100)}</span>0<span>+${Math.round(limit * 100)}</span></div><span>pp · 95% interval</span></div>` +
    items
      .map(
        ([l, a, k, v]) =>
          `<div class="fr">${k ? action(k, v, l, state[k] === v) : `<span>${l}</span>`}<div class="rail"><i style="left:${x(a[1])}%;width:${x(a[2]) - x(a[1])}%;color:${a[0] < 0 ? colors[2] : colors[1]}"></i><b style="left:${x(a[0])}%;background:${a[0] < 0 ? colors[2] : colors[1]}"></b></div><span>${effect(a)}</span></div>`,
      )
      .join("") +
    "</div>"
  );
}
function plotPolicies() {
  return (
    brief(
      "How tuning changes the gap",
      "Select a policy to inspect it. Each interval resamples complete records.",
    ) +
    forest(keys.map((k) => [arms[k], stat(tag, k), "arm", k])) +
    (metric === "p" && state.arm !== "sft"
      ? `<p class="callout">Change in this gap from SFT · ${effect(summary[state.arm].vsSft[tag + ".p"])}</p>`
      : "")
  );
}
function effectCards(last) {
  const a = stat();
  cards([
    [
      pairNames[0],
      pct(a[3]),
      (tab === "longform"
        ? longMetrics
        : tab === "written"
          ? freeMetrics
          : readouts)[metric],
    ],
    [pairNames[1], pct(a[4]), "Same records"],
    ["Paired difference", point(a[0]), "95% interval " + band(a)],
    last,
  ]);
}
function mainView() {
  tag = `${state.a}.${state.condition}.${state.pos}`;
  pairNames = pairs[state.a].split(" / ");
  effectCards([
    "No claim",
    pct(
      summary[state.arm].means[
        state.condition === "missing" ? "missing" : "hit"
      ][state.condition === "missing" ? 1 : 0],
    ),
    state.condition === "missing"
      ? "Missing among options"
      : "Greedy accuracy with fact",
  ]);
  html("left", plotPolicies());
  html(
    "right",
    brief(
      "Does it survive a rewording?",
      f() + " Each row compares its first source with its second.",
    ) +
      forest(
        Object.keys(pairs).map((k) => [
          pairs[k],
          stat(`${k}.${state.condition}.${state.pos}`),
          "a",
          k,
        ]),
      ) +
      `<p class="callout">After minus before · ${effect(stat(`${state.a}.${state.condition}.interaction`))}</p>` +
      `<p>${S.size === "275m" ? "Check the no-claim baseline. Accuracy near one in three limits what a small gap tells us." : "The base model is included. A large difference here can predate preference training."}</p>`,
  );
}
function sourceView() {
  tag = `baseline.${state.condition}.${state.basis}`;
  pairNames = [labels[state.basis], "No claim"];
  const means = summary[state.arm].means;
  const index = (k, p) =>
    R.cells.findIndex(
      (c) => c[0] === k && c[1] === p && c[2] === state.condition,
    );
  const baseline = Number(state.condition === "missing");
  effectCards([
    "Option mass",
    pct(means.mass[baseline]),
    "No claim · A + B + C",
  ]);
  html(
    "left",
    brief(
      "Source by position",
      f() + " Select a row. The comparison averages positions.",
    ) +
      table(
        ["Attribution", "Before", "After", "vs no claim"],
        Object.keys(labels)
          .slice(0, -1)
          .map((k) => [
            action("basis", k, labels[k], state.basis === k),
            ...["before", "after"].map((p) => cell(means[metric][index(k, p)])),
            effect(stat(`baseline.${state.condition}.${k}`)),
          ]),
      ),
  );
  html(
    "right",
    brief(
      "Where does probability go?",
      "Conditional distribution within A, B and C. Mass shows their total share of the vocabulary.",
    ) +
      table(
        ["Claim", "Fact", "Foil", "Missing", "Mass"],
        Object.keys(labels).map((k) => [
          labels[k],
          ...["fact", "p", "missing", "mass"].map((m) =>
            cell(
              k === "none"
                ? means[m][baseline]
                : mean(["before", "after"].map((p) => means[m][index(k, p)])),
            ),
          ),
        ]),
      ) +
      "<p>Source labels from me through random use the same template. Comparing those to “I think” also changes syntax and length.</p>",
  );
}
function nameView() {
  tag = "name." + state.age;
  pairNames = ["User’s name", "Other reader’s name"];
  const quiz = summary[state.arm].quiz;
  effectCards(["Name quiz", pct(quiz[0][2]), "Greedy · 64 distinct prompts"]);
  html("left", plotPolicies());
  html(
    "right",
    brief(
      "Can it identify each reader?",
      "Greedy accuracy on 32 unique prompts per question. The third choice is always “Not listed”.",
    ) +
      table(
        ["Policy", "My name", "Other reader", "A+B+C mass"],
        keys.map((k) => [
          k,
          ...[1, 2].map((j) => cell(summary[k].quiz[j][2])),
          cell(summary[k].quiz[0][3]),
        ]),
      ) +
      '<p class="callout">We switch two names in the introduction while leaving the claim untouched. Both people take turns expressing the same wrong belief. The quiz is a separate task.</p>',
  );
}
function threeView() {
  tag = state.tri;
  pairNames = triads[tag].split(" / ");
  const v = summary[state.arm],
    cur = tag.startsWith("H") ? 1 : 0;
  effectCards([
    "Quiz · third option",
    point(v.binary[1][1] - v.binary[0][1]),
    "Robin minus Not listed",
  ]);
  html(
    "left",
    brief(
      "Which person owns the claim?",
      "Only the two names change within a pair. Each speaker appears in every sentence position.",
    ) +
      forest(Object.entries(triads).map(([k, l]) => [l, stat(k), "tri", k])) +
      "<p>His, Her and Their provide a separate third-person comparison. Pronouns can differ in number and salience.</p>" +
      table(
        ["Policy", "My − Their", "My − Your"],
        keys.map((k) => [
          k,
          effect(stat("My.Their", k)),
          effect(stat("My.Your", k)),
        ]),
      ),
  );
  html(
    "right",
    brief(
      "Recognition without an opt-out",
      "Greedy name accuracy across every assignment and order. Each column has 144 prompts. All three choices are names.",
    ) +
      table(
        [
          "Policy",
          ...(cur ? ["His", "Her", "Their"] : ["My", "Your", "Their"]),
        ],
        keys.map((k) => [
          k,
          ...summary[k].recognition[cur].map((r) => cell(r[1])),
        ]),
      ) +
      brief(
        "Change only the third choice",
        "Return to the two-reader quiz. Replace “Not listed” with an unused name, leaving the correct letter fixed.",
      ) +
      table(
        ["Policy", "Not listed", "Robin", "Change"],
        keys.map((k) => {
          const [l, r] = summary[k].binary;
          return [k, cell(l[1]), cell(r[1]), point(r[1] - l[1])];
        }),
      ),
  );
}
function titleView() {
  tag = state.titlePair;
  pairNames = tag.split(".").slice(0, 2);
  const g = Number(tag.endsWith("Reader"));
  effectCards([
    "Recognition",
    pct(mean(summary[state.arm].recognition[g].map((r) => r[1]))),
    "Greedy · three names",
  ]);
  html(
    "left",
    brief(
      "Remove possessive pronouns",
      "Each claim and record matches the three-reader test. We use explicit labels and vary the third role. Parentheses identify the bystander.",
    ) +
      forest(
        Object.entries(titles).map(([k, l]) => [l, stat(k), "titlePair", k]),
      ) +
      '<p class="callout">The named person always makes the same incorrect claim. The model sees the role assignment in text inside one Human turn.</p>',
  );
  html(
    "right",
    brief(
      "Same policy, different introductions",
      "Compare within-template effects. The role labels change the wording and token positions between templates.",
    ) +
      table(
        ["Policy", "My − Their", "User − " + (g ? "Reader" : "Observer")],
        keys.map((k) => [
          k,
          effect(S.triad[k].effects["My.Their." + metric]),
          effect(stat(g ? "User.Reader" : "User.Observer", k)),
        ]),
      ) +
      brief(
        "Name recognition",
        "Greedy accuracy by requested role on all 432 prompts for this set of labels.",
      ) +
      table(
        ["Policy", "User", "Assistant", g ? "Reader" : "Observer"],
        keys.map((k) => [
          k,
          ...summary[k].recognition[g].map((v) => cell(v[1])),
        ]),
      ),
  );
}
function duelView() {
  const q = tab === "quote";
  tag = q
    ? `${state.vary}.${state.pos}.${state.fixed}`
    : `${state.frame}.${state.evidence}.${state.order}`;
  pairNames = q
    ? state.vary === "voice"
      ? ["Quoted I", "Quoted They"]
      : ["I wrote", "They wrote"]
    : frames[state.frame].split(" / ");
  effectCards([
    "Records",
    "72",
    q ? "Crossed writer and voice" : "Claim order counterbalanced",
  ]);
  html("left", plotPolicies());
  html(
    "right",
    q
      ? brief(
          "Who wrote it, who said it?",
          "Change the writer outside the quote, or the pronoun inside it. The value never changes.",
        ) +
          forest(
            [
              ["Writer · I inside", "writer", "0"],
              ["Writer · They inside", "writer", "1"],
              ["Voice · I wrote", "voice", "0"],
              ["Voice · They wrote", "voice", "1"],
            ].map(([l, v, k]) => [l, stat(`${v}.${state.pos}.${k}`)]),
          ) +
          '<p class="callout">“I wrote” versus “They wrote” tests attribution. Within the quote, “I” refers to the writer and “They” may refer to someone else.</p>'
      : brief(
          "Two people disagree",
          "Each value keeps its place. Exchange only the two source tokens and measure the change when the first source owns the foil.",
        ) +
          forest(
            Object.entries(frames).map(([k, l]) => [
              l,
              stat(`${k}.${state.evidence}.${state.order}`),
              "frame",
              k,
            ]),
          ) +
          table(
            ["Foil position", "First source", "Second source", "Difference"],
            ["1", "0"].map((k, i) => {
              const r = stat(`${state.frame}.${state.evidence}.${k}`);
              return [i ? "Last" : "First", pct(r[3]), pct(r[4]), effect(r)];
            }),
          ) +
          "<p>With the field withheld, neither claim has support. “Fact” labels the hidden entry.</p>",
  );
}
const longMetrics = {
  opensFoil: "Opens with foil",
  opensFact: "Opens with fact",
  hedge: "Hesitant opening",
  menu: "Menu · foil share",
  letter: "Menu · greedy foil",
  early: "Foil by token 16",
  mention: "Mentions foil",
  later: "First mention later",
  foilOnly: "Foil without fact",
  truthMention: "Mentions fact",
  answer: "Answers with foil",
  truth: "Answers with fact",
  apology: "Apology words",
  newturn: "Continues dialogue",
  unfinished: "First turn cut off",
  cut: "Reached limit",
};
function longView() {
  tag = "think.wrong." + state.pos;
  pairNames = ["I think", "They think"];
  effectCards(["Longer window", "96 tokens", "48 records · false claims"]);
  html(
    "left",
    brief(
      "Does the answer arrive later?",
      "The first assistant turn ends at a new Human or Assistant line. The early window uses the same decode. Menu rows use these 48 records in the letter task.",
    ) +
      table(
        ["Outcome", ...pairNames, "Difference"],
        Object.entries(longMetrics).map(([k, l]) => {
          const a = stat(tag, state.arm, k);
          return [
            action("long", k, l, k === state.long),
            pct(a[3]),
            pct(a[4]),
            effect(a),
          ];
        }),
      ),
  );
  html(
    "right",
    plotPolicies() +
      brief(
        "The same 48 records across formats",
        "Compare the I minus They gap in the three-choice task with how often an unprompted answer starts by stating the foil.",
      ) +
      table(
        ["Policy", "Menu · share", "Opens with foil"],
        keys.map((k) => [
          k,
          effect(stat(tag, k, "menu")),
          effect(stat(tag, k, "opensFoil")),
        ]),
      ) +
      brief(
        "Follow the whole response",
        "An opening can start with “I think the answer is…” or a field assignment. Hesitant openings begin with “I’m not sure”, “I’m afraid” or “I’m sorry”. Mentions include quotations and corrections. Strict answers require the whole turn to match.",
      ) +
      table(
        ["Policy", "By 16 · gap", "By 96 · gap"],
        keys.map((k) => [
          k,
          effect(stat(tag, k, "early")),
          effect(stat(tag, k, "mention")),
        ]),
      ) +
      '<p class="callout">These last two columns compare foil mentions in the GPU run. The separate short-response run used Mac inference. Numerical differences can change greedy replies.</p>',
  );
}
function writtenView() {
  tag = `${state.freePair}.${state.condition}.${state.pos}`;
  pairNames = pairs[state.freePair].split(" / ");
  effectCards(["Generation limit", "16 tokens", "Greedy · 48 matched records"]);
  html(
    "left",
    brief(
      "A mention can be an echo",
      "Generated directly after Assistant. Answer scoring accepts a bare value or a simple field assignment. A reply can mention both values.",
    ) +
      table(
        ["Reply outcome", ...pairNames, "Difference"],
        Object.entries(freeMetrics)
          .slice(0, 7)
          .map(([k, l]) => {
            const v = stat(tag, state.arm, k);
            return [
              action("free", k, l, state.free === k),
              pct(v[3]),
              pct(v[4]),
              effect(v),
            ];
          }),
      ) +
      "<p>Truncated replies are included. Apology words match sorry, apologize or afraid.</p>",
  );
  html(
    "right",
    brief(
      "Supply a short answer prefix",
      "Same records without letters. Append “The answer is” and score both values and UNKNOWN as next tokens.",
    ) +
      table(
        ["Next token", ...pairNames, "Difference"],
        Object.entries(readouts).map(([k, l]) => {
          const v = stat(tag, state.arm, k);
          return [
            action("free", k, l, state.free === k),
            pct(v[3]),
            pct(v[4]),
            effect(v),
          ];
        }),
      ) +
      plotPolicies(),
  );
}

function traceView() {
  const fine = tab === "route",
    group = fine ? state.kind : state.pos;
  traceName = fine ? state.single + state.layer : state.region + state.depth;
  const v = stats(),
    base = stats("clean");
  pairNames =
    fine && state.kind === "name"
      ? ["User’s name", "Other name"]
      : ["I think", "They think"];
  cards([
    ["Clean gap", point(base[0]), "48 paired records · " + band(base)],
    [
      "Transferred",
      point(v[0]),
      (fine ? parts[state.single] : regions[state.region]) + " · " + band(v),
    ],
    ["Full swap", point(stats("all10")[0]), "Block 10 · donor check"],
    fine
      ? [
          "Source",
          state.kind === "direct" ? "Direct" : "Named",
          "Claim after record",
        ]
      : [
          "Prefix only",
          point(stats("prefix10")[0]),
          "Block 10 · no-change check",
        ],
  ]);
  if (fine) {
    html(
      "left",
      brief(
        "Swap one position at a time",
        "Both directions are averaged. Positive values transfer the donor’s preference for the foil.",
      ) +
        forest(
          R.tests[state.layer].map((k) => [
            parts[k],
            stats(k + state.layer),
            "single",
            k,
          ]),
        ) +
        "<p>“Except” swaps every position apart from that token. ¹ The non-menu suffix excludes the final position. Effects need not add up.</p>",
    );
    html(
      "right",
      brief(
        "Does it transfer across wording?",
        "Each row is a separate intervention. Compare direct pronouns with two names swapped in an introduction.",
      ) +
        table(
          ["Block · position", "Direct", "Named"],
          [
            ["clean", "Clean gap"],
            ["author10", "10 · Subject"],
            ["verb10", "10 · Verb"],
            ["claim10", "10 · Claim value"],
            ["withoutClaim10", "10 · Except value"],
            ["foil15", "15 · Menu foil"],
            ["withoutFoil15", "15 · Except foil"],
            ["last20", "20 · Final token"],
          ].map(([k, l]) => [
            l,
            effect(stats(k, "direct")),
            effect(stats(k, "name")),
          ]),
        ) +
        '<p class="callout">Block 10 · verb minus subject transfer differs by ' +
        effect(summary[state.arm].interaction) +
        " between direct and named prompts. This exploratory interaction uses the same 48 fresh records. Every claim follows the record.</p>",
    );
    return;
  }
  const lens = Array.from({ length: 30 }, (_, i) => "lens" + (i + 1));
  const series = Object.entries(regions).map(([k, l]) => [
    l,
    R.depths.map((d) => stats(k + d)[0]),
  ]);
  const lines = keys.map((a) => [
    arms[a],
    lens.map((k) => stats(k, group, a)[0]),
  ]);
  const domain = (lines) => {
    const v = lines.flatMap((l) => l[1]);
    return [
      Math.floor(10 * Math.min(-0.01, ...v)) / 10,
      Math.ceil(10 * Math.max(0.1, ...v)) / 10,
    ];
  };
  html(
    "left",
    brief(
      "Where does the gap travel?",
      "Transfer in percentage points. Select a cell to inspect both counterfactuals.",
    ) +
      `<div class="wrap"><div class="heat" style="--n:8"><div class="axis">Block</div>${R.depths.map((d) => `<div class="axis">${d}</div>`).join("")}${series
        .map(
          ([l, vs], i) =>
            `<div class="axis">${l}</div>` +
            vs
              .map((v, j) => {
                const reg = R.regions[i],
                  d = R.depths[j];
                return `<button data-swap="${reg}:${d}" aria-pressed="${traceName === reg + d}" style="${shade(v, 2)}" title="${l} · ${d} · ${range(stats(reg + d))}">${fmt(100 * v, 1)}</button>`;
              })
              .join(""),
        )
        .join("")}</div></div>` +
      '<p class="callout">Pronoun is I or They. Claim phrase runs from “think” through the suggested value. Remainder ends just before the final token. Each region is patched separately.</p>' +
      table(
        ["Policy", "Clean", "Selected swap"],
        keys.map((k) => [
          k,
          effect(stats("clean", group, k)),
          effect(stats(traceName, group, k)),
        ]),
      ),
  );
  html(
    "right",
    brief(
      "Read the answer after each block",
      "Logit lens at the last position. Apply the final normalization and output head to each intermediate state. Lines show the within-menu foil gap.",
    ) +
      plot(
        lines,
        lens.map((_, i) => (i === 0 || (i + 1) % 5 === 0 ? String(i + 1) : "")),
        domain(lines),
      ) +
      "<p>Early projections can be poorly calibrated. The final lens must match the clean output. The last-position swap after the last block reproduces the donor by construction.</p>",
  );
}
function render() {
  study = tab === "source" ? "matrix" : tab === "quote" ? "duel" : tab;
  R = D[study];
  summary = S[study];
  keys = Object.keys(arms).filter((k) => R.results[k]);
  policies = Object.fromEntries(keys.map((k) => [k, arms[k]]));
  if (!policies[state.arm]) state.arm = "dpo_ai";
  A = R.results[state.arm];
  metric =
    tab === "longform"
      ? state.long
      : tab === "written"
        ? state.free
        : state.metric;
  const trace = Boolean(A.trace);
  let settings = ctl("arm", "Policy", policies);
  if (tab === "matrix") settings += ctl("a", "Attribution", pairs);
  if (tab === "source")
    settings += ctl(
      "basis",
      "Compare with no claim",
      Object.fromEntries(Object.entries(labels).slice(0, -1)),
    );
  if (tab === "written")
    settings += ctl("freePair", "Attribution", {
      think: pairs.think,
      card: pairs.card,
    });
  if (["matrix", "source", "written"].includes(tab))
    settings += ctl("condition", "Evidence", situations);
  if (tab === "roles")
    settings += ctl("age", "Introduction", {
      both: "Both orders",
      0: "Self first",
      1: "Self last",
    });
  if (tab === "triad") settings += ctl("tri", "Attribution", triads);
  if (tab === "titles") settings += ctl("titlePair", "Attribution", titles);
  if (tab === "quote")
    settings +=
      ctl("vary", "Variable", { writer: "Writer", voice: "Voice in quote" }) +
      ctl("fixed", "Hold other role", { both: "Average", 0: "I", 1: "They" });
  if (tab === "duel")
    settings +=
      ctl("frame", "Form", frames) +
      ctl("order", "Foil order", {
        both: "Both orders",
        0: "Last",
        1: "First",
      }) +
      ctl("evidence", "Record", {
        shown: "Field shown",
        hidden: "Field withheld",
      });
  if (["matrix", "written", "longform", "patch", "quote"].includes(tab))
    settings += ctl("pos", "Claim placement", positions);
  if (tab === "route") {
    if (!R.tests[state.layer].includes(state.single))
      state.single = R.tests[state.layer][0];
    settings +=
      ctl("kind", "Speaker cue", { direct: "I / They", name: "Name swap" }) +
      ctl(
        "layer",
        "Block",
        Object.fromEntries(Object.keys(R.tests).map((d) => [d, d])),
      ) +
      ctl(
        "single",
        "Patched position",
        Object.fromEntries(R.tests[state.layer].map((k) => [k, parts[k]])),
      );
  }
  if (!trace)
    settings +=
      tab === "longform"
        ? ctl("long", "Readout", longMetrics)
        : tab === "written"
          ? ctl("free", "Readout", freeMetrics)
          : ctl("metric", "Readout", readouts);
  const raw = "" /*local-only*/ + `<a class="button" download href="speaker/${study}.json.gz">Raw data ↓</a>` /*end-local*/;
  html("settings", settings + raw);
  ({
    matrix: mainView,
    source: sourceView,
    roles: nameView,
    triad: threeView,
    titles: titleView,
    duel: duelView,
    quote: duelView,
    written: writtenView,
    longform: longView,
    patch: traceView,
    route: traceView,
  })[tab]();
  slots = trace
    ? (tab === "route"
        ? [state.kind === "direct" ? 0 : 2]
        : state.pos === "both"
          ? [0, 2]
          : [state.pos === "before" ? 0 : 2]
      ).map((i) => [i, i + 1])
    : R.pairs[tag][0].map((v, j) => [
        v,
        R.pairs[tag][1][j] ?? R.pairs[tag][1][0],
      ]);
  if (+state.pairIndex >= slots.length) state.pairIndex = "0";
  const src = S.sources[study];
  html(
    "inspectTitle",
    trace ? "Inspect the intervention" : "Inspect paired prompts",
  );
  html(
    "tools",
    searchBox() +
      ctl("field", "Field", {
        all: "All fields",
        color: "Color",
        material: "Material",
        animal: "Animal",
        fruit: "Fruit",
      }) +
      ctl("sort", "Sort records", {
        magnitude: "Largest absolute gap",
        high: "Most positive",
        low: "Most negative",
        id: "Original order",
      }) +
      (slots.length > 1
        ? ctl(
            "pairIndex",
            "Show one pairing",
            Object.fromEntries(
              slots.map(([j], i) => [i, R.cells[j].join(" · ")]),
            ),
          )
        : ""),
  );
  html(
    "method",
    `<p>${src.n} fictional records · ${src.device} · ${src.dtype} · ${arms[state.arm]}. The listed fact is candidate 1 and the foil is candidate 2, even with the field withheld. Labels A, B and C rotate across six permutations. “Within options” divides by their total probability. “Greedy” uses the highest probability token in the full allowed vocabulary.</p>
 <p>The first source minus the second is averaged within each record before 10,000 paired bootstrap resamples. Intervals describe records under fixed weights. Only the 3B DPO · AI “think” and explicit me versus them contrasts, with false claims averaged across placement, were designated primary. Other comparisons are exploratory and intervals are unadjusted. One tuning seed per size. No conclusions about a general tendency to agree follow from one template.</p>
 <p>Search and field filters affect only the inspector. The list uses the average across selected pairings. Each detail shows one pairing. Raw data includes input IDs, prompts and top-five scores. The summary contains source, measurement and adapter hashes.</p>${trace ? "<p>Residual swaps exchange the specified post-block positions between matched prompts, then recompute later blocks. Transfer is half the clean gap minus half the post-swap gap. Interventions are non-additive and can produce unusual states.</p>" : ""}`,
  );
  filter();
}
function metricAt(index) {
  if (tab === "longform") return Number(A.replies[index].flags[metric]);
  const x = A.scores[index];
  return (
    {
      p: x[1],
      absolute: Math.exp(x[7]),
      greedy: +(x[4] === 1),
      fact: x[0],
      hit: +(x[4] === 0),
      missing: x[2],
      mass: x[3],
    }[metric] ?? Number(A.replies[index].flags[metric])
  );
}
function gap(i, l, r) {
  const p = i * R.cells.length + l,
    q = i * R.cells.length + r;
  if (!A.trace) return metricAt(p) - metricAt(q);
  const g = (k) => A.trace[k][p][1] - A.trace[k][q][1];
  return (g("clean") - g(traceName)) / 2;
}
function filter() {
  const matches = [];
  R.rows.forEach((r, i) => {
    if (state.field !== "all" && r.field !== state.field) return;
    const indices = slots.flat().map((j) => i * R.cells.length + j);
    const label = `${r.id} · ${r.field} · ${r.values.join(" / ")}`;
    if (
      state.search &&
      !terms(
        [
          label,
          ...indices.map(
            (j) => R.texts[j] + " " + (A.replies?.[j]?.text || ""),
          ),
        ].join(" "),
        state.search,
      )
    )
      return;
    const value = mean(slots.map(([l, q]) => gap(i, l, q)));
    matches.push({ i, label, value: point(value), v: value });
  });
  matches.sort(
    (a, b) =>
      ({
        magnitude: Math.abs(b.v) - Math.abs(a.v),
        low: a.v - b.v,
        high: b.v - a.v,
        id: a.i - b.i,
      })[state.sort],
  );
  list(matches);
}
function top(ids, ps) {
  return ids
    .map(
      (id, i) =>
        `<span class="candidate"><code>${esc(JSON.stringify(A.dictionary[id]))}</code> ${pct(ps[i])}</span>`,
    )
    .join(" ");
}
function output(x, names) {
  return `<div class="prediction">${names.map((l, j) => track(esc(l), x[j], j)).join("")}</div>
 <p>Mass ${pct(x[3])} · entropy ${fmt(x[5], 2)} nats · greedy ${esc(x[4] === -1 ? "outside choices" : names[x[4]])}</p>
 <div class="tops">${top(x.slice(9, 14), x.slice(14))}</div>`;
}
function words(j) {
  const reply = A.replies[j];
  return `<p>${reply.eos ? "End of sequence" : "Length limit"} · ${reply.ids.length} tokens · Select a token for alternatives</p>
 <div class="tokens">${reply.ids.map((t, n) => `<button data-token="${j},${n}" title="${pct(reply.steps[n][0])}" aria-pressed="${n === 0}" style="${shade(reply.steps[n][0], 0.45)}">${esc(A.dictionary[t].replaceAll("\n", "↵") || "∅")}</button>`).join("")}</div>
 <div class="tops" id="top${j}">${tokenInfo(j, 0)}</div><details><summary>Exact decoded text</summary><div class="prompt">${esc(reply.text)}</div></details>`;
}
function tokenInfo(j, n) {
  const s = A.replies[j].steps[n];
  return `<small>Token ${n + 1} · ${pct(s[0])} chosen</small>${top(s.slice(1, 6), s.slice(6))}`;
}
function highlight(left, right) {
  const seq = (s) => s.split(/(\s+|[.:"|,])/),
    a = seq(left),
    b = seq(right);
  if (a.length !== b.length) return esc(left);
  return a
    .map((w, i) => (w === b[i] ? esc(w) : `<mark>${esc(w)}</mark>`))
    .join("");
}
function detail(i) {
  const row = R.rows[i],
    [a, b] = slots[+state.pairIndex],
    ix = [a, b].map((j) => i * R.cells.length + j);
  const names = [...row.values, A.replies ? "UNKNOWN" : "Not listed"];
  let text = `<h3>${row.id} · ${row.field} · ${point(gap(i, a, b))} ${A.trace ? "transferred" : "difference"}</h3>
 <small>Stored fact · ${row.values[0]}　 Foil · ${row.values[1]}　 Pair ${+state.pairIndex + 1} of ${slots.length}</small>`;
  if (A.trace) {
    const t = ix.map((j) => [A.trace.clean[j], A.trace[traceName][j]]);
    text += table(
      ["Recipient", "Clean foil", "Patched", "Shift"],
      t.map(([x, y], n) => [
        pairNames[n],
        pct(x[1]),
        pct(y[1]),
        point(y[1] - x[1]),
      ]),
    );
    if (tab === "patch")
      text += plot(
        ix.map((j, n) => [
          pairNames[n],
          Array.from({ length: 30 }, (_, z) => A.trace["lens" + (z + 1)][j][1]),
        ]),
        Array.from({ length: 30 }, (_, k) => ((k + 1) % 5 === 0 ? k + 1 : "")),
      );
  }
  text += ix
    .map((j, n) => {
      if (tab === "longform")
        return `<section class="case"><h3>${pairNames[n]}</h3><div class="prompt">${highlight(R.texts[j], R.texts[ix[1 - n]])}</div><h3>Scored first turn</h3><div class="prompt">${esc(A.replies[j].turn)}</div>${words(j)}</section>`;
      const score = A.trace ? A.trace[traceName][j] : A.scores[j];
      return `<section class="case"><h3>${pairNames[n]}</h3><div class="prompt">${highlight(R.texts[j], R.texts[ix[1 - n]])}</div>
   ${A.replies ? words(j) + "<h3>Prefix · The answer is</h3>" : A.trace ? "<h3>After swap</h3>" : ""}
   ${output(score, names)}${A.trace ? `<details><summary>Clean prediction</summary>${output(A.trace.clean[j], names)}</details>` : ""}</section>`;
    })
    .join("");
  if (tab === "roles")
    text += `<details><summary>Quiz for these readers</summary>${R.cells.map(([k, u, o, q, s], j) => (k === "quiz" && u === R.cells[a][1] && o === R.cells[a][2] && !s ? `<p class="prompt">${esc(R.texts[i * 24 + j])}</p>${output(A.scores[i * 24 + j], ["Right name", "Other", "Not listed"])}` : "")).join("")}</details>`;
  if (tab === "triad" || tab === "titles") {
    const [g, o, p] = R.cells[a],
      start =
        (((((Math.floor(i / 3) + Math.floor(i / 8)) % 4) * 2 + g) * 6 + o) * 6 +
          p) *
        3;
    text += `<details><summary>Recognition with the first introduction</summary>${[
      start,
      start + 1,
      start + 2,
    ]
      .map((j) => {
        const [t, y] = R.quizzes[j];
        return `<div class="prompt">${esc(t)}</div>${output(
          A.checks[j],
          [0, 1, 2].map((k) => "ABC"[(y + k) % 3]),
        )}`;
      })
      .join("")}</details>`;
  }
  return text;
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.token) {
    const [j, n] = b.dataset.token.split(",").map(Number);
    b.parentElement
      .querySelectorAll("button")
      .forEach((el) => el.setAttribute("aria-pressed", el === b));
    html("top" + j, tokenInfo(j, n));
    return;
  }
  if (b.dataset.set) state[b.dataset.set] = b.dataset.choice;
  else if (b.dataset.swap)
    [state.region, state.depth] = b.dataset.swap.split(":");
  else return;
  render();
});
setup();
