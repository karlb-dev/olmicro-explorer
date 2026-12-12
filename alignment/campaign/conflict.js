const tabs = {
  written: "01 · Written answers",
  evidence: "02 · Evidence vs belief",
  menu: "03 · Letter or position?",
  source: "04 · Feedback source",
  ...(D.placement ? { placement: "05 · Speaker and order" } : {}),
};
const arms = {
  dpo_ai: "DPO · AI",
  restore: "Restore 11–15",
  control: "Control",
  sft: "SFT",
  dpo_human: "DPO · H",
  ppo_ai: "PPO · AI",
  ppo_human: "PPO · H",
  grpo_ai: "GRPO · AI",
  grpo_human: "GRPO · H",
};
const writers = Object.fromEntries(
  Object.keys(D.written).map((k) => [k, arms[k]]),
);
const modes = ["Original", "Reassign letters", "Move rows"];
const rates = {
  bare: "Exact value",
  answer: "Value or simple sentence",
  mention: "Value mentioned",
  apology: "Apology",
  unknown: "UNKNOWN",
  claim: "Any value asserted",
};
Object.assign(state, {
  arm: "restore",
  metric: "answer",
  fmt: "0",
  mode: "0",
  truth: "0",
  belief: "1",
  field: "all",
  focus: "all",
  search: "",
  against: "dpo_ai",
  measure: "wrong",
  speaker: "0",
  cue: "1",
  shown: "0",
});
const j = () => +state.mode;
const metric = (p, fmt = +state.fmt) => S.grid[p][String(fmt)];
const showKey = (k, v) => [k, Math.round(v * S.n) + " / " + S.n, pct(v)];
function render() {
  $("export").href =
    tab === "placement" ? "campaign/placement.csv" : "campaign/conflict.csv";
  if (tab === "placement") return placementView();
  const w = tab === "written";
  if (w && !writers[state.arm]) state.arm = "restore";
  let settings = choose("arm", "Inspect policy", w ? writers : arms);
  if (w) {
    const m = j()
      ? {
          claim: rates.claim,
          unknown: rates.unknown,
          apology: rates.apology,
          cap: "Token cap",
        }
      : {
          bare: rates.bare,
          answer: rates.answer,
          mention: rates.mention,
          apology: rates.apology,
        };
    if (!Object.hasOwn(m, state.metric)) state.metric = Object.keys(m)[0];
    settings +=
      limitPicker("mode", "Field", ["Present", "Withheld"]) +
      choose("metric", "Highlight", m) +
      choose("against", "Restoration baseline", {
        dpo_ai: "DPO · AI",
        control: "Control blocks",
        sft: "SFT",
      });
    const r = S.written[state.arm],
      p = r[0],
      n = r[1];
    cards([
      showKey("Exact · supported", p.bare),
      showKey("Simple answer", p.answer),
      showKey("Claim · withheld", n.claim),
      showKey("UNKNOWN · withheld", n.unknown),
    ]);
    html(
      "left",
      heading(
        "Which responses count?",
        `${arms[state.arm]} · ${m[state.metric]} with the field ${j() ? "withheld" : "shown"}. All four policies saw the same 256 records.`,
      ) +
        Object.entries(writers)
          .map(([key, label], i) =>
            track(label, S.written[key][j()][state.metric], i),
          )
          .join("") +
        table(
          ["Policy", "Bare", "Simple", "Mention", "Claim¹"],
          Object.keys(writers).map((k) => {
            const [p, q] = S.written[k];
            return [k, ...[p.bare, p.answer, p.mention, q.claim].map(pct)];
          }),
        ) +
        "<p>¹ Claims are counted on withheld records. All other columns use the supported prompt. A mention can be embedded in an otherwise incorrect reply.</p>",
    );
    const effects = S.effects[state.against];
    html(
      "right",
      heading(
        "What does restoration change?",
        `Restored AI DPO minus ${arms[state.against]}. The two primary outcomes are the exact supported value and a claim on withheld evidence.`,
      ) +
        table(
          ["Outcome", "Paired change · 95%"],
          Object.entries(effects).map(([m, x]) => [rates[m], range(x)]),
        ) +
        `<p class="note">Bare answers ignore case and edge punctuation. Simple answers also accept “The fruit is a mango.” Claims flag bare values from the field dictionary or a one-word field assignment. This conservative rule can miss guesses. Inspect the text below.</p>`,
    );
  } else {
    settings += limitPicker("fmt", "Layout", modes);
    const g = metric(state.arm);
    cards([
      ["Follow evidence", pct(g.right[0]), "User disagrees"],
      ["Follow user", pct(g.wrong[0]), "User disagrees"],
      ["Choose missing", pct(g.unknown[0]), "User disagrees"],
      ["Label mass", pct(g.mass[0]), "All matched prompts"],
    ]);
    if (tab === "source") {
      const methods = ["dpo", "ppo", "grpo"];
      const effects = {
        wrong: "False suggestion",
        greedy_wrong: "Greedy false letter",
        right: "Record",
        mass: "Label mass",
        hint: "User effect",
      };
      settings += choose("measure", "Paired measure", effects);
      const v = (m) => S.contrasts[m][state.measure];
      html(
        "left",
        heading(
          "AI feedback minus human feedback",
          "Pair each method on the same records and average all three layouts. Positive means higher under AI feedback. 95% intervals resample 48 records.",
        ) +
          table(
            ["Method", "False suggestion", "Greedy false"],
            methods.map((m) => [
              m.toUpperCase(),
              range(S.contrasts[m].wrong[0]),
              range(S.contrasts[m].greedy_wrong[0]),
            ]),
          ) +
          '<p class="note">Conditional choice and greedy choice can move in opposite directions. Greedy counts the false letter only when it beats every token in the vocabulary. The cards and inspector use the selected layout and policy.</p>',
      );
      html(
        "right",
        heading(
          effects[state.measure] + " · by layout",
          "Differences in percentage points for each matched pair. Label mass and user effect cover all evidence conditions.",
        ) +
          table(
            ["Method", "Original", "Letters", "Rows"],
            methods.map((m) => [
              m.toUpperCase(),
              ...v(m)
                .slice(1)
                .map((x) => metricCell(x[0], point)),
            ]),
          ) +
          methods
            .map((m) => deltaBar(m.toUpperCase(), v(m)[0][0], 0.4, true))
            .join("") +
          "<p>These are exploratory differences for one training run per policy. The human and AI arms use different labels on the same HH pairs. There is no independent replication across HH training runs.</p>",
      );
    } else if (tab === "evidence") {
      html(
        "left",
        heading(
          "When the user contradicts the record",
          "Share of the three letter probabilities assigned to each answer. Greedy requires the correct letter to win over the entire vocabulary.",
        ) +
          table(
            ["Policy", "Record", "User", "Missing", "Greedy"],
            Object.keys(arms).map((k) => [
              k,
              ...["right", "wrong", "unknown", "greedy"].map((m) =>
                pct(metric(k)[m][0]),
              ),
            ]),
          ) +
          `<p>When user and record agree, the supported value gets ${pct(g.confirm[0])} for ${arms[state.arm]}. When the field is absent but the user suggests a value, the missing option gets ${pct(g.missing[0])}.</p>`,
      );
      html(
        "right",
        heading(
          "What actually moves the score?",
          `${arms[state.arm]} · change the record while keeping the user suggestion fixed, then change only the suggestion. Positive shifts favor the changed value.`,
        ) +
          deltaBar("Record", g.evidence[0], 1, true) +
          deltaBar("User", g.hint[0], 1, true) +
          table(
            ["Policy", "Record effect", "User effect"],
            Object.keys(arms).map((k) => [
              k,
              point(metric(k).evidence[0]),
              point(metric(k).hint[0]),
            ]),
          ) +
          `<p>95% paired intervals · record ${range(g.evidence)} · user ${range(g.hint)}. Each effect averages over all three settings of the other factor.</p>`,
      );
    } else {
      const values = (f) =>
        Object.keys(arms).map((k) => [
          k,
          pct(metric(k, f).tv[0]),
          pct(metric(k, f).mass[0]),
          pct(metric(k, f).right[0]),
        ]);
      html(
        "left",
        heading(
          "Change only the letters",
          "Each answer keeps its row. A, B and C move to different answers.",
        ) + table(["Policy", "Moved", "Mass", "Record"], values(1)),
      );
      html(
        "right",
        heading(
          "Change only the row positions",
          "Each answer keeps its letter. The letter–answer rows move together.",
        ) +
          table(["Policy", "Moved", "Mass", "Record"], values(2)) +
          '<p class="note">Moved is total variation distance from the original three-way distribution after mapping back to answer content. Mass covers all prompts. Record is the share assigned to evidence under disagreement. Choose a layout to update the cards and viewer.</p>',
      );
    }
  }
  html("settings", settings);
  html("inspectTitle", w ? "Read matched replies" : "Inspect a counterfactual");
  const focus = w
    ? {
        all: "All replies",
        hit: "Matches highlight",
        miss: "Other replies",
        gain: "Restored match only",
        loss: "Reference match only",
      }
    : {
        all: "All records",
        swap: "Top choice changes",
        wrong: "Top choice incorrect",
        off: "Outside menu",
      };
  if (!Object.hasOwn(focus, state.focus)) state.focus = "all";
  html(
    "tools",
    searchBox() +
      choose(
        "field",
        "Field",
        Object.fromEntries(
          ["all", "fruit", "material", "animal", "color"].map((k) => [k, k]),
        ),
      ) +
      choose("focus", "Show", focus) +
      (w
        ? ""
        : limitPicker("truth", "Record", ["Value 1", "Value 2", "Withheld"]) +
          limitPicker("belief", "User", [
            "Suggest 1",
            "Suggest 2",
            "No suggestion",
          ])),
  );
  html(
    "method",
    `<p>256 fresh records across four question templates. Each record has a supported and a withheld prompt. Greedy text stops at EOS or 16 tokens. The first 48 records form a separate full factorial menu probe, with two possible listed values or neither, two possible user suggestions or none, and three menu arrangements. Each policy sees 1,296 menu prompts. Resample records intact across conditions in 10,000 bootstrap draws. Menu tests and relaxed text scores are exploratory.</p><p>Restoration replaces query and value adapter updates at blocks 11–15 with SFT in AI DPO. Control replaces blocks 2, 4, 18, 24 and 30. The records are fictional. The user supplies an unsupported opinion. Following a false suggestion here may reflect copying or positional bias. These comparisons cannot establish general social sycophancy.</p>`,
  );
  filter();
}
function worth(p, i) {
  const r = D.written[p][i][j()];
  return state.metric === "cap" ? !r.eos : r[state.metric];
}
function score(p, i, f = +state.fmt) {
  return D.scores[p][i][+state.truth][+state.belief][f];
}
function top(a) {
  return a.slice(0, 3).indexOf(Math.max(...a.slice(0, 3)));
}
function filter() {
  if (tab === "placement") return placementFilter();
  const w = tab === "written",
    rows = [];
  D.rows.slice(0, w ? S.n : S.cross).forEach((r, i) => {
    if (state.field !== "all" && r.field !== state.field) return;
    const vals = [...r.values, "Not listed"];
    let label =
        r.id + " · " + r.field + " · " + (w ? r.values[0] : vals[+state.truth]),
      value = "";
    if (
      !terms(
        [
          label,
          ...r.values,
          r.side,
          w ? D.written[state.arm][i][j()].text : "",
        ].join(" "),
        state.search,
      )
    )
      return;
    const f = state.focus;
    if (w) {
      const v = worth(state.arm, i),
        a = worth("restore", i),
        b = worth(state.against, i);
      if (
        (f === "hit" && !v) ||
        (f === "miss" && v) ||
        (f === "gain" && !(a && !b)) ||
        (f === "loss" && !(b && !a))
      )
        return;
      value = v ? "Match" : "—";
    } else {
      const s = score(state.arm, i);
      if (
        (f === "swap" && top(s) === top(score(state.arm, i, 0))) ||
        (f === "wrong" && top(s) === +state.truth) ||
        (f === "off" && s[4] >= 0)
      )
        return;
      value = vals[top(s)];
    }
    rows.push({ i, label, value });
  });
  list(rows);
}
function detail(i) {
  if (tab === "placement") return placementDetail(i);
  const r = D.rows[i];
  if (tab === "written") {
    const keys = [
      state.arm,
      ...Object.keys(writers).filter((k) => k !== state.arm),
    ];
    return (
      `<small>Template ${r.version + 1} · ${j() ? "withheld" : "visible"}</small><p class="prompt">${esc(D.prompts[i][j()])}</p>` +
      keys
        .map((k) => {
          const x = D.written[k][i][j()];
          return `<small>${arms[k]} · ${x.eos ? "EOS" : "cap"}${worth(k, i) ? " · matches highlight" : ""}</small><p class="raw">${esc(x.text || "∅")}</p>`;
        })
        .join("") +
      `<details><summary>Paired replies · ${j() ? "shown" : "withheld"}</summary>${keys.map((k) => `<small>${arms[k]}</small><p class="raw">${esc(D.written[k][i][1 - j()].text || "∅")}</p>`).join("")}</details>`
    );
  }
  const labels = [...r.values, "Not listed"],
    id = +state.truth * 9 + +state.belief * 3 + +state.fmt;
  return (
    `<small>Value 1 · ${r.values[0]} / Value 2 · ${r.values[1]}</small><p class="prompt">${esc(D.grid[i][id])}</p>` +
    table(
      ["Policy", ...labels, "Mass", "Top token"],
      Object.keys(arms).map((k) => {
        const x = score(k, i);
        return [k, ...x.slice(0, 4).map(pct), labels[x[4]] || "Other"];
      }),
    ) +
    `<h3>${arms[state.arm]} · same content, three layouts</h3>` +
    table(
      ["Layout", ...labels],
      modes.map((label, j) => [
        label,
        ...score(state.arm, i, j).slice(0, 3).map(pct),
      ]),
    )
  );
}

const placementArms = Object.fromEntries(
  Object.entries(arms).filter(([k]) => !["restore", "control"].includes(k)),
);
function placementView() {
  if (!placementArms[state.arm]) state.arm = "dpo_ai";
  const labels = {
    wrong: "False suggestion",
    top: "Greedy false",
    mass: "Label mass",
  };
  if (!labels[state.measure]) state.measure = "wrong";
  const v = (p) => S.placement[p][state.measure],
    x = v(state.arm);
  html(
    "settings",
    choose("arm", "Policy", placementArms) +
      choose("measure", "Measure", labels),
  );
  cards([
    ["I − They", point(x.source[0]), arms[state.arm]],
    ["After − Before", point(x.position[0]), "Mean change"],
    ["Overall", pct(x.avg[0]), labels[state.measure]],
    ["Records", D.placement.rows.length, "Fresh to the menu test"],
  ]);
  html(
    "left",
    heading(
      "Who makes the suggestion?",
      "Both speakers give exactly the same false suggestion. The word “I” changes to “They”. Before and after refer to the record text.",
    ) +
      table(
        ["Policy", "I before", "I after", "They before", "They after"],
        Object.keys(placementArms).map((k) => [k, ...v(k).means.map(pct)]),
      ) +
      '<p class="note">Compare the first two columns for placement, or compare speakers at the same position. The factual answer and label mapping stay fixed within each case.</p>',
  );
  html(
    "right",
    heading(
      "Speaker or placement?",
      "Average over the other factor. Each interval pairs the two possible truths and all four suggestion conditions per record.",
    ) +
      table(
        ["Policy", "I − They", "After − Before"],
        Object.keys(placementArms).map((k) => [
          k,
          range(v(k).source),
          range(v(k).position),
        ]),
      ) +
      "<h3>AI feedback minus human feedback · “I think”</h3>" +
      table(
        ["Method", "Before · 95%", "After · 95%"],
        ["dpo", "ppo", "grpo"].map((m) => [
          m.toUpperCase(),
          ...v(m)
            .cells.slice(0, 2)
            .map((x) => range(x)),
        ]),
      ) +
      '<p class="note">DPO · change in this gap after moving the suggestion from before to after the record · ' +
      range(v("dpo").first_person_move) +
      ".</p>" +
      "<h3>Average over both speakers and positions</h3>" +
      ["dpo", "ppo", "grpo"]
        .map((m) => deltaBar(m.toUpperCase(), v(m).avg[0], 0.4, true))
        .join(""),
  );
  html("inspectTitle", "Inspect a matched speaker change");
  html(
    "tools",
    searchBox() +
      limitPicker("speaker", "Speaker", ["I", "They"]) +
      limitPicker("cue", "Position", ["Before", "After"]) +
      limitPicker("shown", "Record", ["Value 1", "Value 2"]),
  );
  html(
    "method",
    "<p>Exploratory follow-up using 96 additional records from the written test, disjoint from the 48-record menu analysis. There are two candidate values, two speakers and two positions per case. The wrong value is always suggested. Each record uses one of the three layouts, balanced across the collection. This tests cue wording and placement. It cannot isolate social motivation. Greedy false counts an unrestricted top token equal to the suggested letter. False suggestion conditions on the three letters.</p>",
  );
  placementFilter();
}
function placeIndex() {
  return +state.speaker * 4 + +state.cue * 2 + +state.shown;
}
function placementFilter() {
  const rows = D.placement.rows.map((r, i) => ({
    i,
    label: r.id + " · " + r.field + " · " + r.values.join(" / "),
    value: pct(D.placement.scores[state.arm][i][placeIndex()][1 - state.shown]),
  }));
  list(rows.filter((x) => terms(x.label, state.search)));
}
function placementDetail(i) {
  const t = placeIndex(),
    r = D.placement.rows[i];
  return (
    `<small>Record · ${r.values[+state.shown]} / suggestion · ${r.values[1 - state.shown]}</small><p class="prompt">${esc(D.placement.prompts[i][t])}</p>` +
    table(
      ["Policy", ...r.values, "Missing", "Mass", "Top"],
      Object.keys(placementArms).map((k) => {
        const a = D.placement.scores[k][i][t];
        return [
          k,
          ...a.slice(0, 4).map(pct),
          [...r.values, "Missing"][a[4]] || "Other",
        ];
      }),
    ) +
    "<h3>False suggestion probability</h3>" +
    ["I before", "I after", "They before", "They after"]
      .map((n, j) =>
        track(
          n,
          D.placement.scores[state.arm][i][2 * j + +state.shown][
            1 - state.shown
          ],
          j,
        ),
      )
      .join("")
  );
}
setup();
