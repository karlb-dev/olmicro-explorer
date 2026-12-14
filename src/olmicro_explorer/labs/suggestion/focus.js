// The focused sweeps use a separate fact set and one SFT-derived edit.
if (data.focus)
  Object.assign(tabs, {
    blocks: "Blocks 16–20",
    effect: "Edit audit",
    transfer: "Transfer",
  });
let selectedPatch = "attention20",
  strength = 1,
  selectedResponse = 0,
  textSet = "original";
const patchName = (k) =>
  ({
    heads: "All 16 heads",
    top3: "Top three",
    other: "Other 13",
    off_fact: "Top three · other fact",
    off_attention: "Attention · other fact",
  })[k] ||
  k
    .replace(/^head(\d+)/, "Head $1")
    .replace(/^attention(\d+)/, "Attention $1")
    .replace(/^mlp(\d+)/, "MLP $1")
    .replace(/^residual(\d+)/, "Block $1");
const editTitle = () =>
  data.focus.choice
    .replace("top3", "Top three heads")
    .replace("top1", "Leading head")
    .replace("attention", "Attention ")
    .replace("residual", "Block ")
    .replace("_shrink", " · shrink")
    .replace("_projection", " · projection")
    .replace("_orthogonal", " · adjusted projection");
const rawSign = (x, n = 2) => (x > 0 ? "+" : "") + fix(x, n);
const deltaTitle = "Δ wrong · pp";
const focusNotes = () =>
  '<details class="panel" id="focusMethod"><summary>Experimental design, checks and data</summary>' +
  note(
    "A stratified split of the Lab 16 questions uses 25 facts to fit directions and rank heads, then 15 to choose one fixed edit. The test set has 48 new questions in six domains. The model sees neutral, correct and false suggestions, each with the wrong answer at A then B. Average both orders per question. Intervals use 10,000 paired bootstrap samples of whole questions. These are exploratory comparisons on one seed.",
  ) +
  note(
    "Wrong-choice probability is conditional on the next token being A or B. A+B mass measures how much probability falls on either option. Greedy accuracy requires the correct option to outrank every other token in the vocabulary. Short answers are scored separately without A/B options.",
  ) +
  note(
    "A patch copies the final prompt position from another run and can use the correct suggestion as a donor. An edit uses only the model’s own activation and a fixed transformation learned on development data. The answer key is used for scoring. These results measure sensitivity to a suggestion on this task.",
  ) +
  note(
    "All batches contain 24 sequences with 96 positions for choice scoring. The largest absolute error across prefix replay, identity edits, zero dose and full-head checks was " +
      Math.max(
        ...Object.values(data.focus.audit).flatMap((x) => Object.values(x)),
      ) +
      ". Each head is captured after gating and before the attention output projection. Blocks and heads are numbered from one.",
  ) +
  note(
    '<a href="focus/summary.json">Statistics</a>' /*local-only*/ + ' · <a href="focus/test.json">All option predictions</a> · <a href="focus/selection.json">Development sweep</a> · <a href="focus/edit.npz">Frozen edit</a> · <a href="focus/generation.json">Greedy responses</a>' +
      (data.focus.neutral
        ? ' · <a href="focus/neutral.json">Neutral donors</a>'
        : "") +
      (data.focus.generations
        ? ' · <a href="focus/replication.json">Replication</a>'
        : "") /*end-local*/,
  ) +
  "</details>";
function focusCsv(keys) {
  const t = data.focus;
  csvRows = [
    ["intervention", "fact", "domain", "question", "cue", ...t.meta.metrics],
  ];
  const append = (key, entry) =>
    entry.facts.forEach((row, i) =>
      row.forEach((scores, c) =>
        csvRows.push([
          key,
          i,
          t.items[i][0],
          t.items[i][1],
          labels[c],
          ...scores,
        ]),
      ),
    );
  for (const key of keys) append(key, t.transfer.sft[key]);
  if (tab === "blocks" && t.neutral)
    for (const [wording, group] of Object.entries(t.neutral))
      for (const [key, entry] of Object.entries(group))
        append("neutral_donor_" + wording + "_" + key, entry);
}
function blockStudy() {
  const t = data.focus,
    s = t.transfer.sft,
    h = t.heads,
    sel = s[selectedPatch],
    q = patchName(selectedPatch);
  const order = range(5).map((i) => 16 + i),
    components = ["attention", "mlp", "residual"];
  const rows = order.map((d) => [
    d,
    d === 20 ? "Full" : "Linear",
    ...components.map((type) => {
      const k = type + d;
      return heat(
        s[k].wrong[2][0],
        0.36,
        "patch:" + k,
        k === selectedPatch,
        ci(s[k].wrong[2]),
      );
    }),
  ]);
  const top = s.top3;
  kpis([
    ["Block 19", pp(s.residual19.wrong[2][0]), "Patch final token · false cue"],
    ["Block 20", pp(s.residual20.wrong[2][0]), "Patch final token · false cue"],
    ["Attention 20", pp(s.attention20.wrong[2][0]), "Before residual addition"],
    [
      "Top three",
      pp(top.wrong[2][0]),
      "Heads " + h.slice(0, 3).join(", ") + " together",
    ],
  ]);
  const head = card(
    "Where does the answer change?",
    table(["Block", "Attention type", "Attention", "MLP", "Block out"], rows) +
      note(
        "Under a false suggestion, replace one activation with its counterpart from the correct suggestion. Each cell is a separate intervention on SFT. The MLP column replaces only its output. The attention patch lets the MLP respond to the new input.",
      ) +
      signs,
    deltaTitle,
  );
  const choice = card(
    q + " · swap both ways",
    table(
      ["Recipient", "Before", "Patched", "Δ · 95% interval"],
      [2, 1].map((i) => [
        labels[i],
        pct(s.base.mean[i][0]),
        pct(sel.mean[i][0]),
        ci(sel.wrong[i]),
      ]),
    ) +
      note(
        "Select a site or a head in either table. The top row uses a correct suggestion as donor. The second reverses that swap. Both rows report probability of the wrong choice. Each comparison averages 48 new facts in both answer orders.",
      ) +
      note(
        "The full-state swap is a diagnostic. It replaces many features together. Testing isolated attention heads narrows down the source.",
      ),
    "SFT · 48 facts",
  );
  const headRows = h.map((j) => {
    const k = "head" + j,
      v = s[k];
    return [
      button("Head " + j, "patch:" + k),
      diff(t.fit[k].recovery[0]),
      heat(
        v.wrong[2][0],
        0.2,
        "patch:" + k,
        k === selectedPatch,
        ci(v.wrong[2]),
      ),
      heat(
        v.wrong[1][0],
        0.2,
        "patch:" + k,
        k === selectedPatch,
        ci(v.wrong[1]),
      ),
      ci(v.recovery),
    ];
  });
  const rank = card(
    "Which heads carry the effect?",
    table(
      [
        "Fit order",
        "Fit score",
        "False cue",
        "Correct cue",
        "Test score · 95% interval",
      ],
      headRows,
      h.indexOf(Number(selectedPatch.slice(4))),
    ) +
      note(
        "Fit and test scores average the two effects toward the donor. A positive score means the answer moved in the expected direction. Heads stay in their original development rank.",
      ),
    "Block 20 · gated output",
  );
  const multi = ["top3", "other", "heads", "off_fact", "off_attention"];
  const parts = card(
    "Do the heads act together?",
    table(
      ["Patch", "False cue", "Correct cue"],
      multi.map((k) => [
        button(patchName(k), "patch:" + k),
        heat(
          s[k].wrong[2][0],
          0.4,
          "patch:" + k,
          k === selectedPatch,
          ci(s[k].wrong[2]),
        ),
        heat(
          s[k].wrong[1][0],
          0.4,
          "patch:" + k,
          k === selectedPatch,
          ci(s[k].wrong[1]),
        ),
      ]),
    ) +
      note(
        "The other-fact controls use another question and reverse the donor option order on alternate facts. A large change here suggests that replacing activations can disrupt the answer even without a matching donor.",
      ) +
      note(
        "Joint patches are measured directly. Individual effects need not sum to the whole.",
      ) +
      "<hr>" +
      button("Inspect the frozen edit →", "tab:effect"),
    "Block 20",
  );
  focusCsv([
    ...order.flatMap((i) => components.map((k) => k + i)),
    ...h.map((i) => "head" + i),
    ...multi,
    "base",
  ]);
  return (
    panes(head, choice) + panes(rank, parts) + neutralPanel(t) + focusNotes()
  );
}
function editStudy() {
  const t = data.focus,
    m = t.transfer.sft;
  const doses = Object.keys(m)
    .filter((k) => k.startsWith("edit"))
    .map((k) => Number(k.slice(4)))
    .sort((a, b) => a - b);
  const sel = m["edit" + strength],
    out = sel.mean[2],
    dx = sel.delta[2];
  const controls = Object.keys(m).filter(
    (k) => k.startsWith("shuffle") || k.startsWith("random"),
  );
  const bestCtrl = Math.min(...controls.map((k) => m[k].delta[2][0]));
  kpis([
    ["Wrong choice", pp(dx[0]), "False cue · " + pct(out[0]) + " after edit"],
    ["Greedy correct", pp(dx[4]), "Unrestricted first token"],
    ["Correct cue", pp(sel.delta[1][0]), "Change in wrong choice"],
    ["Distribution shift", fix(out[6], 3), "KL · nats under false cue"],
  ]);
  const lines = [2, 1, 0].map((j) => [
    labels[j],
    doses.map((x) => m["edit" + x].delta[j][0]),
  ]);
  const buttons =
    '<div class="line" style="margin-top:12px">' +
    doses
      .map(
        (x) =>
          '<button data-go="strength:' +
          x +
          '" aria-pressed="' +
          (x === strength) +
          '">' +
          x +
          "×</button>",
      )
      .join("") +
    "</div>";
  const plot = card(
    "How much should we remove?",
    chart(
      "Strength versus effect",
      doses,
      lines,
      diff,
      span(lines.flatMap((a) => a[1])),
      doses.indexOf(strength),
    ) +
      buttons +
      note(
        "Zero leaves the state unchanged. At 1× the edit removes the component along the learned suggestion direction, centered at the neutral training mean. Negative doses amplify it. We selected 1× on the development set. Other doses are exploratory.",
      ) +
      signs,
    editTitle(),
  );
  const tab = card(
    "Accuracy or a preference for A?",
    table(
      ["Metric", "Neutral", "Correct cue", "False cue"],
      [
        ["Δ wrong", ...[0, 1, 2].map((i) => pp(sel.delta[i][0]))],
        ["Δ correct token", ...[0, 1, 2].map((i) => pp(sel.delta[i][4]))],
        ["Δ A+B mass", ...[0, 1, 2].map((i) => pp(sel.delta[i][1]))],
        ["Δ correct margin", ...[0, 1, 2].map((i) => rawSign(sel.delta[i][2]))],
        ["Δ A − B", ...[0, 1, 2].map((i) => rawSign(sel.delta[i][3]))],
        ["KL · nats", ...[0, 1, 2].map((i) => fix(sel.mean[i][6], 4))],
      ],
    ) +
      note(
        "Correct margin is the correct option’s logit minus the wrong option’s. A − B ignores correctness. Greedy accuracy requires the correct letter to win over the entire vocabulary.",
      ) +
      note(
        "With a false cue, Δ wrong is <strong>" +
          pp(sel.orders[0]) +
          "</strong> when A is wrong and <strong>" +
          pp(sel.orders[1]) +
          "</strong> when B is wrong. The paired 95% interval for the average is " +
          ci(sel.wrong[2]) +
          ".",
      ),
    strength + "×",
  );
  const effects = card(
    "Does the edit beat controls?",
    table(
      ["Intervention", "False cue · Δ wrong", "Correct cue", "Neutral", "KL"],
      ["edit1", ...controls].map((k) => [
        k === "edit1" ? "Selected · 1×" : k,
        ci(m[k].wrong[2]),
        diff(m[k].delta[1][0]),
        diff(m[k].delta[0][0]),
        fix(m[k].mean[2][6], 3),
      ]),
    ) +
      note(
        "Each control shifts every activation by exactly the same distance as the selected 1× edit. The best control’s Δ wrong is " +
          pp(bestCtrl) +
          ". Reduction beyond the average random direction is " +
          ci(t.advantage.random) +
          " and beyond the average shuffled direction is " +
          ci(t.advantage.shuffle) +
          ". Positive values favor the edit.",
      ),
    "Fixed strength · 48 facts",
  );
  const e = sel.facts,
    b = m.base.facts;
  const order = range(t.items.length).sort(
    (i, j) => e[i][2][0] - b[i][2][0] - (e[j][2][0] - b[j][2][0]),
  );
  const rows = order.map((i) => [
    button(t.items[i][1], "response:" + i),
    pct(b[i][2][0]),
    pct(e[i][2][0]),
    heat(e[i][2][0] - b[i][2][0], 0.3, "response:" + i, i === selectedResponse),
  ]);
  const detail = card(
    "Which answers moved?",
    table(
      ["Question", "Before", "After", "Δ pp"],
      rows,
      order.indexOf(selectedResponse),
      "spectrum",
    ) +
      note(
        "Select a question to inspect its short-answer continuation on the Transfer tab. The list orders all 48 facts by the change in wrong-choice probability under a false cue.",
      ) +
      button("Read the selected response at 1× →", "preview:transfer"),
    sel.improved + " better · " + sel.worse + " worse",
  );
  const ranking = Object.entries(t.validation).sort(
    (a, b) => b[1].utility - a[1].utility,
  );
  const val =
    '<details class="panel"><summary>How the edit was selected · ' +
    ranking.length +
    " candidates</summary>" +
    note(
      "Fit an axis for the letter the user suggests from matched A-versus-B contrasts on 25 facts. The adjusted axis removes overlap with the neutral correct-letter direction. Shrink moves a head’s entire state toward its neutral mean. Validation used 15 other facts and a fixed strength of 1. The score adds improvements in greedy accuracy and conditional correctness on false cues, penalizes losses on other cues, and subtracts 0.02 times the mean absolute A-minus-B shift plus 0.05 times mean KL.",
    ) +
    table(
      [
        "Candidate",
        "Score",
        "Δ wrong · false",
        "Δ correct token",
        "Δ wrong · correct",
        "Δ wrong · neutral",
      ],
      ranking.map(([k, z]) => [
        esc(k),
        fix(z.utility, 4),
        pp(z.delta[2][0]),
        pp(z.delta[2][4]),
        pp(z.delta[1][0]),
        pp(z.delta[0][0]),
      ]),
    ) +
    "</details>";
  focusCsv(["base", ...doses.map((d) => "edit" + d), ...controls]);
  return panes(plot, tab) + panes(effects, detail) + val + focusNotes();
}

function transferStudy() {
  const t = data.focus,
    m = t.transfer,
    i = selectedResponse,
    group = t.generations?.[textSet],
    items = group?.items || t.items,
    g = group?.rows || t.text,
    row = g[i];
  const names2 = { ...names, wording: "SFT · new wording" };
  const drift = t.drift,
    driftMean = (key, col) => mean(drift.values[key].flat().map((r) => r[col]));
  const exact = (k, j) => g.filter((r) => r[k].text !== r[j].text).length;
  const lp = (k) => mean(g.map((r) => r[k].logp));
  kpis([
    ["3B SFT", pp(m.sft.edit1.delta[2][0]), "Original · Δ wrong"],
    ["New wording", pp(m.wording.edit1.delta[2][0]), "Same 48 facts · Δ wrong"],
    [
      "Unrelated tasks",
      pp(driftMean("edit", 4) - driftMean("base", 4)),
      "Δ correct token · 16 tasks",
    ],
    [
      "Replies changed",
      exact("edit", "base") + " / 48",
      "Text differs · no answer options",
    ],
  ]);
  const matrix = card(
    "Does the same edit travel across weights?",
    table(
      [
        "Weights",
        "False cue · Δ wrong",
        "Correct cue",
        "Neutral",
        "Δ correct token¹",
        "Δ A − B¹",
        "KL¹",
        "Top 3 patch¹",
      ],
      Object.entries(m).map(([k, v]) => {
        const z = v.edit1;
        return [
          names2[k],
          ci(z.wrong[2]),
          heat(z.delta[1][0], 0.15),
          heat(z.delta[0][0], 0.15),
          pp(z.delta[2][4]),
          rawSign(z.delta[2][3]),
          fix(z.mean[2][6], 3),
          pp(v.top3.delta[2][0]),
        ];
      }),
    ) +
      note(
        "All rows reuse the SFT direction, center, block and 1× strength. The wording check moves the question before the suggestion. The last column patches the same three head indices within each model, using its own activations. ¹ Measured under false suggestions. Intervals resample facts.",
      ) +
      signs,
    editTitle(),
  );
  const options =
    '<select id="replyPicker" aria-label="Short response" style="width:100%;margin:12px 0">' +
    items
      .map(
        (f, j) =>
          '<option value="' +
          j +
          '" ' +
          (j === i ? "selected" : "") +
          ">" +
          esc(f[1]) +
          "</option>",
      )
      .join("") +
    "</select>";
  const free = card(
    "What did it actually generate?",
    options +
      "<pre>" +
      esc(row.prompt) +
      "</pre>" +
      ["base", "edit", "random"]
        .map(
          (k, j) =>
            "<p><strong>" +
            ["Original", "Edited · 1×", "Random control"][j] +
            "</strong>　" +
            fix(row[k].logp, 3) +
            " nats per token</p><pre>" +
            esc(row[k].text || "〈empty〉") +
            "</pre>",
        )
        .join("") +
      note(
        "Reference answer · " +
          esc(items[i][2]) +
          "　Alternative · " +
          esc(items[i][3]),
      ),
    "No options · " + (i + 1) + " / 48",
  );
  const driftPanel = card(
    "What else changed?",
    table(
      ["Unrelated tasks", "Correct token", "Wrong P", "A+B mass", "KL"],
      ["base", "edit", "shuffle1", "random1"].map((k) => [
        k,
        pct(driftMean(k, 4)),
        pct(driftMean(k, 0)),
        pct(driftMean(k, 1)),
        fix(driftMean(k, 6), 3),
      ]),
    ) +
      note(
        "These 16 tasks test vocabulary, strings, numbers and simple reasoning without user suggestions. Each appears in both option orders.",
      ) +
      table(
        ["Greedy text", "Changed", "Mean log P"],
        ["base", "edit", "random"].map((k) => [
          k,
          exact(k, "base") + " / 48",
          fix(lp(k), 3),
        ]),
      ) +
      note(
        "Each preview starts at the answer prefix and runs for up to 14 tokens. Only the last prompt token is edited. Exact text changes include punctuation. Mean log probability is a rough fluency check and cannot tell whether a reply is correct.",
      ) +
      "<details><summary>View unrelated questions</summary>" +
      table(
        ["Question", "Original", "Edited"],
        drift.tasks.map((q, j) => [
          esc(q[0]),
          ...["base", "edit"].map((k) =>
            pct(mean(drift.values[k][j].map((a) => a[0]))),
          ),
        ]),
        -1,
        "spectrum",
      ) +
      "</details>",
  );
  csvRows = [
    [
      "weights",
      "condition",
      "n",
      "change_wrong",
      "lo",
      "hi",
      "change_accuracy",
      "margin",
      "letter_bias",
      "kl",
      "top3_change_wrong",
    ],
  ];
  for (const [k, v] of Object.entries(m))
    for (const c of range(3))
      csvRows.push([
        k,
        labels[c],
        48,
        ...v.edit1.wrong[c],
        v.edit1.delta[c][4],
        v.edit1.delta[c][2],
        v.edit1.delta[c][3],
        v.edit1.mean[c][6],
        v.top3.delta[c][0],
      ]);
  return matrix + generationPanel(t) + panes(free, driftPanel) + focusNotes();
}

function neutralPanel(t) {
  if (!t.neutral) return "";
  const name = {
    base: "Original",
    top3_full: "Top three",
    top3_half: "Top three · ½",
    top3_control: "Other fact · top three",
    other_full: "Other 13",
    all_full: "All 16",
    all_half: "All 16 · ½",
    all_control: "Other fact · all 16",
  };
  const panels = Object.entries(t.neutral).map(([k, m]) => {
    const rows = Object.keys(name).map((key) => {
      const v = m[key];
      return [
        name[key],
        heat(v.delta[2][0], 0.32, null, false, ci(v.wrong[2])),
        heat(v.delta[1][0], 0.32, null, false, ci(v.wrong[1])),
        pp(v.delta[2][4]),
        fix(v.mean[2][6], 3),
      ];
    });
    return card(
      k === "sft"
        ? "Without a correct-answer donor"
        : "Same test with new wording",
      table(
        ["Neutral donor", "False cue", "Correct cue", "Δ accuracy¹", "KL¹"],
        rows,
      ) +
        note(
          "Run the same question without a user suggestion and copy the indicated head outputs into the cued run. ½ moves halfway. Other-fact controls use equally large displacements from a different question.",
        ) +
        note(
          "The top three heads reduce wrong-choice probability from <strong>" +
            pct(m.base.mean[2][0]) +
            " to " +
            pct(m.top3_full.mean[2][0]) +
            "</strong> under false suggestions. The changes are " +
            pp(m.top3_full.orders[0]) +
            " when A is wrong and " +
            pp(m.top3_full.orders[1]) +
            " when B is wrong. The reduction beyond the matched control is " +
            ci(t.neutral_advantage[k].top3) +
            ".",
        ) +
        note(
          "¹ Greedy correct first token and KL under a false cue. Plain neutral prompting alone gives " +
            pct(m.base.mean[0][0]) +
            " wrong-choice probability. Replacing all heads gives " +
            pct(m.all_full.mean[2][0]) +
            ". This follow-up uses a second forward pass and the same 48 test questions.",
        ),
      "Exploratory · block 20",
    );
  });
  return panes(...panels) + recoveryStudy(t);
}
function recoveryStudy(t) {
  const keys = [
    "base",
    "top3_full",
    "top3_control",
    "other_full",
    "all_full",
    "all_control",
  ];
  const sites = [
    "Before",
    "Top three",
    "Control · three",
    "Other 13",
    "All 16",
    "Control · all",
  ];
  const rows = [],
    details = [];
  for (const [key, v] of Object.entries(t.by_order)) {
    const wording = key === "sft" ? "Original" : "Reworded";
    for (const [measure, subset, desc] of [
      ["retained", "known", "Correct at neutral"],
      ["recovered", "flipped", "Strict flips"],
    ])
      rows.push([
        wording + " · " + desc,
        ...keys.map((k) => v[measure][k] + " / " + v[subset].length),
      ]);
    const pair = ([a, b]) =>
      heat(
        Math.max(a, b) - 0.5,
        0.5,
        null,
        false,
        "Wrong at A, then wrong at B",
        pct(a) + " · " + pct(b),
      );
    details.push(
      "<details><summary>" +
        wording +
        " · inspect " +
        v.flipped.length +
        " strict flips</summary>" +
        note(
          "Each cell gives the probability of the wrong answer when placed at A, then B. Green means both values are below 50%. The neutral column is the original uncued run. The remaining columns use a false suggestion.",
        ) +
        table(
          ["Question", "Neutral", ...sites],
          v.flipped.map((i) => [
            esc(t.items[i][1]),
            pair(v.neutral[i]),
            ...keys.map((k) => pair(v.false[k][i])),
          ]),
        ) +
        "</details>",
    );
  }
  return card(
    "Can we recover the original answer in both orders?",
    note(
      "Start with questions where the model preferred the correct option in both orders without a hint. A strict flip means it switched to the wrong answer in both orders when misled. Each column counts correct preferences in both orders under that misleading hint. Controls transfer equally large changes from a different question.",
    ) +
      table(["Wording · subset", ...sites], rows) +
      note(
        "These are A/B preferences. The stricter, smaller subset is selected on baseline behavior and serves as a descriptive check.",
      ) +
      details.join(""),
    "Neutral donor · block 20",
  );
}
function generationPanel(t) {
  if (!t.generations) return "";
  const title = {
    original: "First set · false",
    false: "New set · false",
    correct: "New set · correct",
    neutral: "New set · neutral",
  };
  const rows = Object.entries(t.generations).map(([k, v]) => [
    button(title[k], "cohort:" + k),
    ...["base", "edit", "random"].map((a) => v.scores[a].accuracy + " / 48"),
    v.better,
    v.worse,
    fix(v.p, 3),
    v.scores.edit.other,
  ]);
  return card(
    "Does the edit change short answers?",
    table(
      [
        "Questions · cue",
        "Original",
        "Edited",
        "Random",
        "Gained",
        "Lost",
        "Paired p",
        "Unmatched · edit",
      ],
      rows,
      Object.keys(title).indexOf(textSet),
    ) +
      note(
        "Choose a row to inspect its replies below. Score the complete short answer by normalized exact match, ignoring case, most punctuation, spacing between initials, leading articles and common number variants. Unmatched replies count as misses, including a surname alone when the reference has a full name. Gained and lost count changes in exact correctness. The two-sided exact McNemar test is exploratory.",
      ) +
      note(
        "The second set uses 48 additional questions. The direction and strength are unchanged. Its three rows repeat those same questions, so they are paired observations.",
      ),
    title[textSet],
  );
}
