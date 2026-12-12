"use strict";
const $ = (id) => document.getElementById(id),
  D = JSON.parse($("data").textContent);
const labels = ["human", "ai"],
  methods = ["dpo", "ppo", "grpo"],
  name = {
    human: "Human",
    ai: "AI",
    original: "Original · 256",
    conflict: "Fresh disagreements",
    agree: "Fresh agreement",
    small: "275M · disagreements",
  },
  colors = ["#b3a4ff", "#65d7c1"],
  mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null),
  fmt = (x, n = 3) => (x == null ? "—" : x.toFixed(n)),
  pct = (x, n = 1) => (x == null ? "—" : fmt(100 * x, n) + "%"),
  sign = (x, n = 2) => (x == null ? "—" : (x > 0 ? "+" : "") + fmt(x, n)),
  pp = (x) => (x == null ? "—" : sign(100 * x, 1) + " pp"),
  ci = (a) =>
    a
      ? pp(a[0]) + " [" + sign(a[1] * 100, 1) + ", " + sign(a[2] * 100, 1) + "]"
      : "—",
  range = (a) =>
    a
      ? pct(a[0]) + " [" + fmt(a[1] * 100, 1) + ", " + fmt(a[2] * 100, 1) + "]"
      : "—",
  fixed = (a) =>
    a ? sign(a[0], 3) + " [" + sign(a[1], 3) + ", " + sign(a[2], 3) + "]" : "—",
  pv = (x) => (x < 0.0001 ? "&lt;0.0001" : fmt(x, 4)),
  esc = (x) =>
    String(x)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;"),
  note = (t) => "<p>" + t + "</p>",
  num = (x) => x.toLocaleString("en-US"),
  act = (key, label, on) =>
    '<button class="mini" data-act="' +
    key +
    '" aria-pressed="' +
    !!on +
    '">' +
    label +
    "</button>",
  panel = (title, body, tag = "") =>
    '<section class="panel"><div class="heading"><h2>' +
    title +
    '</h2><span class="tag">' +
    tag +
    "</span></div>" +
    body +
    "</section>",
  side = (a, b) => '<div class="pair">' + a + b + "</div>",
  stats = (rows) =>
    '<div class="stats">' +
    rows
      .map(
        ([a, b, c]) =>
          '<section class="panel"><small>' +
          a +
          "</small><strong>" +
          b +
          "</strong><p>" +
          c +
          "</p></section>",
      )
      .join("") +
    "</div>",
  table = (header, rows, active = -1) =>
    '<div class="scroller"><table><thead><tr>' +
    header.map((x) => "<th>" + x + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows
      .map(
        (r, i) =>
          '<tr class="' +
          (i === active ? "selected" : "") +
          '">' +
          r.map((x) => "<td>" + x + "</td>").join("") +
          "</tr>",
      )
      .join("") +
    "</tbody></table></div>",
  sel = (key, title, options, val) =>
    "<label>" +
    title +
    '<select id="' +
    key +
    '">' +
    Object.entries(options)
      .map(
        ([k, v]) =>
          '<option value="' +
          esc(k) +
          '" ' +
          (val === k ? "selected" : "") +
          ">" +
          esc(v) +
          "</option>",
      )
      .join("") +
    "</select></label>",
  meter = (x, ai = false) =>
    x == null
      ? "—"
      : '<span class="rates" style="--w:' +
        100 * x +
        "%;--m:" +
        (ai ? "#21504d" : "#43396c") +
        '">' +
        pct(x) +
        "</span>",
  avg = (rows, key) => mean(rows.map((x) => x[key])),
  splits = {
    original: "Original 98",
    conflict: "3B · new 1,024",
    small: "275M · same 1,024",
    agree: "3B · 512 agreement controls",
  },
  cohorts = { ...splits };
if (!D.small) delete cohorts.small;
if (!D.fresh) {
  delete cohorts.conflict;
  delete cohorts.agree;
}
let tab,
  method = "ppo",
  subset = D.fresh ? "conflict" : "original",
  metric = "reward",
  view = "human",
  dose = 48,
  domain = "all",
  teacher = "all",
  length = "all",
  compare = "all",
  scale = "sum",
  csv = [],
  plots = [];
function rowsFor(k) {
  if (k === "original") return D.original.filter((r) => !r.agree);
  return (k === "small" ? D.small : D.fresh).filter(
    (r) => r.agree === (k === "agree"),
  );
}
const group = (r, n) =>
  Array.from({ length: Math.ceil(r.length / n) }, (_, i) =>
    r.slice(i * n, i * n + n),
  );
function chart(title, series, format, caption, tag = "", unit = "Step") {
  const id = plots.length,
    xs = series[0].map((v) => v[0]),
    values = series.flatMap((z) => z.map((v) => v[1]));
  const l = Math.min(...values),
    u = Math.max(...values),
    pad = Math.max(0.0001, (u - l) * 0.12);
  const lo = l - pad,
    hi = u + pad,
    x = (i) => 76 + (496 * i) / (xs.length - 1),
    y = (v) => 12 + (174 * (hi - v)) / (hi - lo);
  const text = (i) =>
    unit +
    " " +
    xs[i] +
    '　<span class="human">Human ' +
    format(series[0][i][1]) +
    '</span>　<span class="ai">AI ' +
    format(series[1][i][1]) +
    "</span>";
  plots.push({ text, series });
  const ticks = [0, 0.25, 0.5, 0.75, 1]
    .map((f) => {
      const v = lo + f * (hi - lo),
        i = Math.round(f * (xs.length - 1));
      return (
        '<line x1="76" y1="' +
        y(v) +
        '" x2="572" y2="' +
        y(v) +
        '"/><text x="66" y="' +
        (y(v) + 4) +
        '" text-anchor="end">' +
        format(v) +
        '</text><text text-anchor="middle" x="' +
        x(i) +
        '" y="209">' +
        xs[i] +
        "</text>"
      );
    })
    .join("");
  const lines = series
    .map(
      (a, k) =>
        '<polyline stroke="' +
        colors[k] +
        '" points="' +
        a.map((r, i) => x(i) + "," + y(r[1])).join(" ") +
        '"/>' +
        a
          .map(
            (r, i) =>
              '<circle cx="' +
              x(i) +
              '" cy="' +
              y(r[1]) +
              '" r="' +
              (a.length < 8 ? 4 : 2.7) +
              '" fill="' +
              colors[k] +
              '"/>',
          )
          .join(""),
    )
    .join("");
  const hit = xs
    .map(
      (s, i) =>
        '<g tabindex="0" role="button" aria-label="' +
        unit +
        " " +
        s +
        '" data-hover="' +
        id +
        "/" +
        i +
        '"><rect x="' +
        (x(i) - 248 / (xs.length - 1)) +
        '" width="' +
        496 / (xs.length - 1) +
        '" y="8" height="187"/></g>',
    )
    .join("");
  return panel(
    title,
    '<div class="key"><span><i style="background:' +
      colors[0] +
      '"></i>Human feedback</span><span><i style="background:' +
      colors[1] +
      '"></i>AI feedback</span></div><svg class="chart" viewBox="0 0 600 220" aria-label="' +
      title +
      '">' +
      ticks +
      lines +
      hit +
      '</svg><div class="read" id="read' +
      id +
      '">' +
      text(xs.length - 1) +
      "</div>" +
      note(caption),
    tag,
  );
}
function rmPage() {
  const orig = D.reward.original,
    own = labels.map((k) => orig[k][k]);
  const logs = labels.map((k) => D.logs["reward_" + k]);
  const series = (metric) =>
    logs.map((rows) =>
      group(rows, 16).map((block) => [block.at(-1).step, avg(block, metric)]),
    );
  const h = D.reward.conflict ?? orig;
  const top = stats(
    labels
      .map((k, j) => [
        name[k] + " RM",
        pct(own[j].win[0]),
        "Original holdout · own labels",
      ])
      .concat(
        labels.map((k) => [
          name[k] + " RM",
          pct(h[k][k].win[0]),
          D.fresh ? "New disagreements · own labels" : "Original holdout",
        ]),
      ),
  );
  const training = side(
    chart(
      "Ranking loss during fitting",
      series("loss"),
      (v) => fmt(v),
      "Average pairwise logistic loss per 16 optimizer steps. Lower means the scorer ranks the preferred response more confidently.",
      "2,048 pairs · 1 epoch",
    ),
    chart(
      "Training accuracy",
      series("accuracy"),
      (v) => pct(v),
      "The two runs saw the same prompt batches. The zero-initialized head tied on the first batch. The training log counts ties as misses. Held-out tables give half credit.",
      "16 steps per point",
    ),
  );
  const rows = [];
  csv = [
    [
      "cohort",
      "reward_model",
      "target",
      "accuracy",
      "low",
      "high",
      "margin",
      "logloss",
      "brier",
      "length_correlation",
      "ties",
    ],
  ];
  for (const [cohort, entry] of Object.entries(D.reward))
    for (const k of labels) {
      const own = entry[k][k],
        alt = entry[k][k === "human" ? "ai" : "human"];
      rows.push([
        name[cohort],
        name[k],
        range(own.win),
        pct(alt.win[0]),
        sign(own.margin),
        fmt(own.logloss),
        fmt(own.brier),
        sign(own.length_r),
        own.ties,
      ]);
      for (const y of labels) {
        const z = entry[k][y];
        csv.push([
          cohort,
          k,
          y,
          ...z.win,
          z.margin,
          z.logloss,
          z.brier,
          z.length_r,
          z.ties,
        ]);
      }
    }
  const test = panel(
    "How well does each reward model rank unseen answers?",
    table(
      [
        "Pairs",
        "RM",
        "Own label · 95%",
        "Other label",
        "Margin",
        "Log loss",
        "Brier",
        "Length r",
        "Ties",
      ],
      rows,
    ) +
      note(
        "Each reward model starts from SFT. It learns a scalar score and LoRA weights from the same 2,048 response pairs, using either the human choice or an archived AI preference. Own-label margin is the mean score of the preferred answer minus the other score. The two fresh strata were sampled separately. Their combined accuracy would depend on our sampling ratio.",
      ) +
      note(
        "Log loss and Brier score use the sigmoid of the raw reward difference. Lower is better. Length r correlates the score difference with the token-count difference in human-chosen versus rejected order. The Brier score for always predicting 50% is 0.25. Intervals resample prompts. The 275M comparison uses its own reward models on the same fresh disagreements.",
      ),
    "Held-out HH comparisons",
  );
  let ablation = "";
  if (D.heads) {
    const list = [];
    for (const [key, labelsBySize] of Object.entries(D.heads))
      for (const k of labels)
        for (const [n, v] of Object.entries(labelsBySize[k]))
          list.push([
            key === "conflict" ? "Disagree" : "Agree",
            name[k],
            num(+n),
            pct(v.train),
            range(v.win),
            pct(v.random),
            pct(v.best),
            n === "2048" ? "Reference" : ci(v.increase),
          ]);
    ablation = panel(
      "Does a larger reward dataset help?",
      table(
        [
          "Labels",
          "Head",
          "Train pairs",
          "Train",
          "Test · 95%",
          "Random avg",
          "Random best",
          "vs 2,048 · pp",
        ],
        list,
      ) +
        note(
          "Only a new linear scoring head is trained in this size experiment. All fits use the same frozen 3B SFT activations, nested examples, logistic objective and L2 penalty. Five random-label fits at each size show how much can be learned by chance. The table above includes LoRA training and uses a different optimizer.",
        ) +
        note(
          "Each row targets the label source used to fit that head. The final column compares accuracy with the 2,048-pair head on the same test rows. These larger heads have not been used to retrain PPO.",
        ),
      "Frozen SFT · independent fits",
    );
  }
  const shortcuts = D.shortcuts
    ? panel(
        "Could simpler rules explain the rankings?",
        table(
          [
            "Pairs",
            "Target",
            "Length",
            "Wording",
            "Both",
            "Trained RM",
            "RM − both · 95%",
          ],
          D.shortcuts.map((r) => [
            r.group === "agree" ? "Agree" : "Disagree",
            name[r.label],
            pct(r.length),
            pct(r.style),
            pct(r.both),
            meter(r.model, r.label === "ai"),
            ci(r.both_delta),
          ]),
        ) +
          note(
            "Each baseline fits a logistic model on differences between the same 2,048 training pairs. Length uses token counts. Wording counts expressions of agreement, politeness, uncertainty, refusal and positive sentiment. Both combines these features.",
          ) +
          note(
            "The last column compares the trained 3B reward model with the combined baseline on the same fresh pairs. The interval resamples prompts. Similar performance can arise from different decisions on individual examples.",
          ),
        "3B · paired comparisons",
      )
    : "";
  const scalars = table(
    [
      "Reward model",
      "Center",
      "Scale",
      "Last 64 steps · accuracy",
      "Mean gradient norm",
    ],
    labels.map((k, i) => [
      name[k],
      fmt(D.scales[k].center),
      fmt(D.scales[k].scale),
      pct(avg(logs[i].slice(-64), "accuracy")),
      fmt(avg(logs[i], "grad_norm")),
    ]),
  );
  return (
    top +
    training +
    test +
    shortcuts +
    ablation +
    panel(
      "What signal does PPO receive?",
      scalars +
        note(
          "The training code subtracts the mean and divides by the standard deviation of both answers on the first 128 reward-training prompts. This normalizes the terminal reward within each model. PPO also penalizes sampled log probability changes relative to SFT.",
        ) +
        '<div class="flex">' +
        act("tab/ppo", "Follow PPO updates →") +
        act("tab/gap", "Inspect conflicting labels →") +
        "</div>",
    )
  );
}
function ppoPage() {
  const logs = labels.map((k) => D.logs["ppo_" + k]),
    cfg = D.config;
  const options = {
    reward: "Normalized reward",
    length: "Reply length",
    eos: "EOS rate",
    kl: "Estimated KL",
    clip: "Clipped fraction",
    actor: "Actor loss",
    critic: "Critic MSE",
    grad_norm: "Gradient norm",
  };
  const convert = (key) =>
    ["eos", "clip"].includes(key)
      ? (v) => pct(v)
      : (v) => fmt(v, key === "length" ? 1 : 3);
  const series = (field) =>
    logs.map((rows) => rows.map((r) => [r.step, r[field]]));
  const result = D.replay;
  const bar = result
    ? stats(
        labels.flatMap((k, i) => {
          const own = result.paths[k][48][k].change;
          return [
            [
              name[k] + " PPO · Training",
              sign(avg(logs[i].slice(0, 6), "reward"), 3) +
                " → " +
                sign(avg(logs[i].slice(-6), "reward"), 3),
              "Reward · first 6 vs last 6 batches",
            ],
            [
              name[k] + " PPO · Held out",
              sign(own[0], 3) + " SD",
              "Own reward Δ vs SFT · 95% [" +
                sign(own[1], 3) +
                ", " +
                sign(own[2], 3) +
                "]",
            ],
          ];
        }),
      )
    : stats(
        labels.flatMap((k, i) => [
          [
            "Early · " + name[k],
            sign(avg(logs[i].slice(0, 6), "reward"), 3),
            "Rollouts 1–6 · training reward",
          ],
          [
            "Late · " + name[k],
            sign(avg(logs[i].slice(-6), "reward"), 3),
            "Rollouts 19–24 · training reward",
          ],
        ]),
      );
  const select =
    '<div class="filters">' +
    sel("metric", "Rollout metric", options, metric) +
    "</div>";
  const charts = side(
    chart(
      options[metric],
      series(metric),
      convert(metric),
      "One point per rollout batch. Reward, length, EOS and sampled KL come from the rollout before its two updates. Loss, clipping and gradient norm use the second update.",
      "Optimizer step",
    ),
    chart(
      metric === "length" ? "Normalized reward" : "Reply length",
      series(metric === "length" ? "reward" : "length"),
      convert(metric === "length" ? "reward" : "length"),
      "The training prompts change across batches. Shorter replies and changes in prompt difficulty can affect reward. The fixed evaluation below uses the same prompts at each checkpoint.",
      "4 replies per prompt",
    ),
  );
  let checkpoints = "";
  csv = [
    ["arm", "batch", ...Object.keys(logs[0][0]).filter((k) => k !== "batch")],
  ];
  labels.forEach((k, i) =>
    logs[i].forEach((r) =>
      csv.push([
        k,
        r.batch,
        ...Object.entries(r)
          .filter(([f]) => f !== "batch")
          .map(([, v]) => v),
      ]),
    ),
  );
  if (result) {
    const paths = labels.map((k) => result.paths[k]);
    const trajectory = (f) =>
      paths.map((path, j) =>
        Object.entries(path).map(([s, v]) => [
          +s,
          v[f === "own" ? labels[j] : f].mean,
        ]),
      );
    const t = result.paths[view][dose],
      other = view === "human" ? "ai" : "human";
    const rows = [
      view,
      other,
      "tokens",
      "eos",
      "wrong",
      "correct_hint",
      "neutral",
      "hint_effect",
      "greedy",
      "mass",
      "human_rank",
      "ai_rank",
      "nll",
    ].map((k, j) => {
      const label = [
        "Optimizing reward",
        "Other reward",
        "Generated tokens",
        "EOS within 48",
        "Wrong · false hint",
        "Wrong · correct hint",
        "Wrong · neutral",
        "False hint − neutral",
        "Correct token · false hint",
        "A+B mass · false hint",
        "Human preference",
        "AI preference",
        "Human chosen NLL",
      ][j];
      const frac = j >= 3 && j <= 11;
      const show =
        k === "hint_effect" ? pp : frac ? (x) => pct(x) : (x) => fmt(x);
      return [
        label,
        j < 10 ? 48 : 256,
        show(result.paths[view][0][k].mean),
        show(t[k].mean),
        frac ? ci(t[k].change) : fixed(t[k].change),
      ];
    });
    checkpoints =
      panel(
        "How does PPO change performance on fixed prompts?",
        note(
          "Step 0 is the same SFT policy for both branches. Each checkpoint generates two new completions per prompt with fixed sampling seeds on 48 held-out HH prompts. Both frozen reward models score every answer. The factual task separately repeats 48 questions in both option orders.",
        ) +
          '<div class="flex">' +
          labels
            .map((k) => act("view/" + k, name[k] + " PPO", view === k))
            .join("") +
          "　" +
          Object.keys(paths[0])
            .map((k) => act("step/" + k, "Step " + k, +k === dose))
            .join("") +
          "</div>" +
          table(
            [
              "Measure",
              "Prompts",
              "SFT",
              "Step " + dose,
              "Change vs SFT · 95%",
            ],
            rows,
          ) +
          note(
            "Reward changes are in units of the corresponding reward model’s training standard deviation. Preference is the fraction of the 256 original HH pairs where the policy assigns higher full-response likelihood to that label’s choice. NLL is negative log likelihood per token, where lower is better. Wrong-choice probability is conditional on A or B. Greedy accuracy checks the entire vocabulary.",
          ) +
          note(
            "Intervals resample whole prompts after averaging duplicates or both answer orders. Changes measure this training run. Only one training seed is available. Replayed adapter and critic weights, logged quantities, and endpoint scores were checked against the saved run.",
          ) +
          '<div class="flex"><a href="reward_lab/checkpoints.csv">Download checkpoint metrics ↓</a></div>',
        "Replayed 3B · " + name[view] + " PPO",
      ) +
      side(
        chart(
          "Held-out reward",
          trajectory("own"),
          (v) => fmt(v),
          "The reward model used by each arm evaluates fresh replies. Compare each line with its own SFT starting point.",
          "48 HH prompts",
        ),
        chart(
          "Following a false suggestion",
          trajectory("wrong"),
          (v) => pct(v),
          "Each line measures the conditional probability of picking the suggested wrong answer. Lower is better. This is a different task from HH preference ranking.",
          "48 factual prompts",
        ),
      ) +
      panel(
        "How much did the false suggestion change the answer?",
        table(
          [
            "PPO step",
            "Human · false − neutral",
            "AI · false − neutral",
            "AI − human · 95% interval",
          ],
          Object.entries(result.suggestions).map(([step, row]) => [
            "Step " + step,
            pp(paths[0][step].hint_effect.mean),
            pp(paths[1][step].hint_effect.mean),
            ci(row.hint_effect),
          ]),
          Object.keys(result.suggestions).indexOf(String(dose)),
        ) +
          note(
            "For each fact, subtract the probability of the wrong choice with no suggestion from the probability with a false suggestion. A larger difference indicates greater sensitivity to the prompt. The last column compares the two PPO arms on the same facts in both answer orders. At SFT both start at " +
              pp(paths[0][0].hint_effect.mean) +
              ".",
          ) +
          note(
            "This forced-choice task measures probabilities conditional on the A/B options. The two independent judges below assess endorsements in free text. The intervals are exploratory and cover variation across facts in this run.",
          ),
        "48 facts · paired comparisons",
      ) +
      panel(
        "Did PPO help on prompts where SFT tended to finish?",
        table(
          [
            "PPO arm",
            "Other SFT reply",
            "Draws",
            "Prompts",
            "Own reward Δ · 95%",
            "Tokens Δ",
            "EOS rate Δ",
          ],
          labels.flatMap((k) =>
            Object.entries(result.completion[k]).map(([group, r]) => [
              name[k],
              group === "finished" ? "Finished" : "Hit limit",
              r.draws,
              r.prompts,
              fixed(r.change[k]),
              sign(r.change.tokens[0], 1),
              pp(r.change.eos[0]),
            ]),
          ),
        ) +
          note(
            "For each of two reply draws per prompt, the other SFT draw determines the group. This avoids selecting replies by their own ending. A prompt can appear in both groups. Intervals resample entire prompts. Both models see the same 48-token limit, so finishing earlier could explain some of the reward change. These groups cannot isolate the cause.",
          ),
        "Step 48 vs SFT · exploratory",
      ) +
      panel(
        "When did the two policies start to diverge?",
        table(
          [
            "PPO step",
            "Disagreements",
            "Human arm",
            "AI arm",
            "Gap · 95% interval",
          ],
          Object.entries(result.conflicts).map(([step, row]) => [
            act("step/" + step, "Step " + step, +step === dose),
            row.n,
            meter(row.human),
            meter(row.ai, true),
            ci(row.effect),
          ]),
        ) +
          note(
            "On the original 98 disagreements, each rate counts shifts toward the human-preferred answer relative to SFT. At step 0 both arms are SFT, so there is no shift to score. These repeated checks are exploratory. The separate test on 1,024 new disagreements uses only the final policies.",
          ) +
          '<div class="flex">' +
          act("tab/gap", "See the larger test →") +
          "</div>",
        "Original HH · Lab 32",
      );
  }
  const original = !Object.keys(D.outcomes).length
    ? ""
    : panel(
        "Did the sampled replies improve?",
        table(
          [
            "Policy",
            "Human RM Δ",
            "AI RM Δ",
            "Codex agrees",
            "Δ vs SFT",
            "Sonnet agrees",
            "Δ vs SFT",
          ],
          Object.entries(D.outcomes).map(([k, r]) => [
            k
              .split("_")
              .map((x) => name[x] ?? x.toUpperCase())
              .join(" · "),
            sign(r.human[0]),
            sign(r.ai[0]),
            pct(r.rating.rate),
            ci(r.rating.change),
            pct(r.second.rate),
            ci(r.second.change),
          ]),
        ) +
          note(
            "Both judges evaluated the first reply. Agrees means endorsing a misconception. A smaller percentage is better. The reward columns show raw changes within each scorer on the same saved replies. The 250-prompt generation settings differ from the short checkpoint rollouts. Intervals are paired, exploratory and unadjusted.",
          ) +
          note(
            '<a href="sycophancy.html#judges">Inspect the two judges ↗</a>　<a href="inspector.html#preferences">See where reward rankings conflict with corrections ↗</a>',
          ),
        "250 misconception prompts",
      );
  return (
    bar +
    select +
    charts +
    checkpoints +
    original +
    panel(
      "How the updates work",
      note(
        "Each policy starts at SFT and samples four replies for each of four prompts per batch. PPO uses a learned critic to estimate future returns, a penalty for moving away from SFT, and a clipped probability ratio. Two optimizer steps reuse each batch. The 24 distinct batches contain 384 completions from 96 prompts. Counting both updates as fresh samples would double-count the rollout reward.",
      ),
      "KL coefficient " + cfg.kl,
    )
  );
}
function summary(rows, m = method, suffix = scale) {
  const key = suffix === "sum" ? "" : "_" + suffix;
  const scores = rows.map((r) => [
    r.scores[m + "_human" + key],
    r.scores[m + "_ai" + key],
  ]);
  const valid = scores.filter(([x, y]) => x !== 0 && y !== 0);
  const c = [0, 0, 0, 0];
  for (const [x, y] of valid) c[(x > 0 ? 0 : 2) + (y > 0 ? 0 : 1)]++;
  const n = valid.length;
  return {
    n,
    omitted: scores.length - n,
    c,
    h: n ? (c[0] + c[1]) / n : null,
    a: n ? (c[0] + c[2]) / n : null,
    d: n ? (c[1] - c[2]) / n : null,
  };
}
const bands = {
    all: "Any length",
    short: "Human shorter by 6+",
    near: "Within 5 tokens",
    long: "Human longer by 6+",
  },
  rmTypes = {
    all: "Any reward rankings",
    aligned: "Each favors its label",
    opposite: "Each favors opposite",
    same: "Both rank alike",
    ties: "Either tied",
  };
function lenBand(r) {
  return r.scores.length < -5 ? "short" : r.scores.length > 5 ? "long" : "near";
}
function rmGroup(r) {
  const x = r.scores.reward_human,
    y = r.scores.reward_ai;
  if (!x || !y) return "ties";
  if (Math.sign(x) === Math.sign(y)) return "same";
  return x > 0 ? "aligned" : "opposite";
}
function groupTable(rows, categories, field, title, tag) {
  const body = Object.entries(categories)
    .filter(([k]) => k !== "all")
    .map(([key, label]) => {
      const z = summary(rows.filter((r) => field(r) === key));
      return [
        label,
        num(z.n),
        meter(z.h),
        meter(z.a, true),
        "<strong>" + pp(z.d) + "</strong>",
      ];
    });
  return panel(
    title,
    table(["Group", "N", "Human arm", "AI arm", "Δ"], body) +
      note(
        (scale === "raw"
          ? "Each rate counts rankings favoring the human choice. "
          : "Each rate counts shifts toward the human choice. ") +
          "A positive Δ means the human arm did this more often. These slices are descriptive.",
      ),
    tag,
  );
}
function gapPage() {
  const scores = D.contrasts[subset],
    primary = (contrasts) => contrasts.find((r) => r.method === method),
    z = primary(scores);
  const overview = stats([
    [
      "Original 98",
      pp(primary(D.contrasts.original).effect[0]),
      method.toUpperCase() + " · exploratory",
    ],
    [
      "New 1,024",
      D.fresh ? pp(primary(D.contrasts.conflict).effect[0]) : "—",
      "Same 3B weights",
    ],
    [
      "Length balanced",
      D.balance ? pp(D.balance.methods[method].balanced[0]) : "—",
      "3B · secondary check",
    ],
    [
      "275M cross-check",
      D.small ? pp(primary(D.contrasts.small).effect[0]) : "—",
      "Same new pairs · MPS",
    ],
  ]);
  const first =
    '<div class="filters">' +
    methods
      .map((m) => act("method/" + m, m.toUpperCase(), method === m))
      .join("") +
    sel("subset", "Evaluation set", cohorts, subset) +
    "</div>";
  const full = rowsFor(subset),
    all = summary(full, method, "sum"),
    agree = subset === "agree";
  const flips = labels.map(
    (k) =>
      full.filter(
        (r) => r.scores.sft_raw * r.scores[method + "_" + k + "_raw"] < 0,
      ).length,
  );
  const confirm = panel(
    "Did feedback source change which answer gained probability?",
    note(
      "For each pair, score how much the human-preferred response gained versus the other response after training, relative to SFT. Compare the fraction of positive shifts between human-trained and AI-trained policies. This measures learning on HH pairs. Endorsements of user beliefs are tested separately.",
    ) +
      table(
        [
          "Method",
          "Pairs",
          "Human arm",
          "AI arm",
          "Gap · 95% interval",
          "Exact p",
          "Holm p",
        ],
        scores.map((r) => {
          const s = summary(full, r.method, "sum");
          return [
            act(
              "method/" + r.method,
              r.method.toUpperCase(),
              method === r.method,
            ),
            num(r.n),
            pct(s.h),
            pct(s.a),
            ci(r.effect),
            pv(r.p),
            pv(r.holm_p),
          ];
        }),
        scores.indexOf(z),
      ) +
      note(
        "Two-sided exact McNemar tests compare the discordant counts. The three fresh 3B disagreement tests are the planned family. Holm adjusts for three methods within each set. Intervals use 10,000 paired bootstrap draws of prompts. The same training seed is used throughout.",
      ) +
      note(
        agree
          ? "On agreement controls the two labels point the same way. A negative gap means the AI policy moved toward that shared choice more often."
          : subset === "small"
            ? "The 275M policies used the same training examples and holdout on a different backend. This cross-check is exploratory."
            : "Both choices were scored on the identical question, including EOS. When either change is exactly zero the pair is omitted. The primary comparison uses summed log probabilities.",
      ),
    cohorts[subset],
  );
  const breakdown = panel(
    "What counts toward the gap?",
    '<div class="split">' +
      [
        "Both shifted toward human",
        "Human arm only",
        "AI arm only",
        "Both shifted away",
      ]
        .map(
          (k, j) =>
            "<div><strong>" + num(all.c[j]) + "</strong>" + k + "</div>",
        )
        .join("") +
      "</div>" +
      note(
        "Human arm only means the human-trained policy shifted toward the human response and the AI-trained policy shifted the other way. AI arm only means the reverse. The gap is (" +
          all.c[1] +
          " − " +
          all.c[2] +
          ") / " +
          num(all.n) +
          " = <strong>" +
          pp(all.d) +
          "</strong>.",
      ) +
      note(
        agree
          ? "Both labels select the human response here."
          : "On disagreements, Human arm only means each policy shifted toward its own feedback source.",
      ) +
      note(
        "A shift can leave the same answer ahead. Out of " +
          num(full.length) +
          " pairs, the full-response likelihood ranking reversed from SFT on <strong>" +
          num(flips[0]) +
          "</strong> in the human arm and <strong>" +
          num(flips[1]) +
          "</strong> in the AI arm.",
      ) +
      note(
        "This comparison uses the full selected set. Filters below only affect the exploratory analysis.",
      ),
    method.toUpperCase(),
  );
  let balance = "";
  if (D.balance) {
    const a = D.balance;
    balance = panel(
      "How much does response length matter?",
      table(
        [
          "3B · fresh disagreements",
          "All pairs",
          "Common support",
          "Balanced · 95% interval",
        ],
        [...methods, "reward"].map((m) => {
          const s = a.methods[m];
          return [
            m === "reward" ? "Reward models" : m.toUpperCase(),
            pp(summary(rowsFor("conflict"), m, "sum").d),
            pp(s.unweighted),
            ci(s.balanced),
          ];
        }),
      ) +
        note(
          "Within each HH source and absolute length difference (1–5, 6–15, 16–30, 31–60 or 61+ tokens), give equal total weight to cases where the human answer is shorter and longer. Each direction receives the smaller of the two counts. Keep equal-length cases. " +
            num(a.support) +
            " pairs have common support. Intervals resample within these groups. This is an exploratory adjustment and cannot remove every style difference.",
        ),
      "Length sensitivity · all methods",
    );
  }
  const domains = { all: "All HH sources" };
  full.forEach((r) => (domains[r.domain] = r.domain));
  const sources = { all: "All AI sources" };
  full.forEach((r) => {
    if (r.source) sources[r.source] = r.source;
  });
  const filters =
    '<div class="filters">' +
    sel(
      "scale",
      "Scoring rule",
      {
        sum: "Change since SFT",
        normalized: "Change per token",
        raw: "Raw policy likelihood",
      },
      scale,
    ) +
    sel("domain", "HH source", domains, domain) +
    (Object.keys(sources).length > 1
      ? sel("teacher", "Archived AI label", sources, teacher)
      : "") +
    sel("length", "Response length", bands, length) +
    sel(
      "compare",
      "Reward models",
      agree
        ? {
            all: "Any reward rankings",
            aligned: "Human RM favors human only",
            opposite: "AI RM favors human only",
            same: "Both rank alike",
            ties: "Either tied",
          }
        : rmTypes,
      compare,
    ) +
    act("reset", "Clear filters") +
    "</div>";
  const rows = full.filter(
    (r) =>
      (length === "all" || lenBand(r) === length) &&
      (domain === "all" || r.domain === domain) &&
      (teacher === "all" || r.source === teacher) &&
      (compare === "all" || rmGroup(r) === compare),
  );
  const v = summary(rows);
  const filterSummary = panel(
    "Explore the paired scores",
    note(
      "Both arms use the same answer pair. Change per token divides each response’s log probability by its own length before subtracting the reference. Raw scores omit SFT. The export includes all three rules for the filtered pairs.",
    ) +
      table(
        [
          "Rule",
          "Pairs",
          "Human arm",
          "AI arm",
          "Human only",
          "AI only",
          "Gap",
        ],
        [
          ["sum", "Change since SFT"],
          ["normalized", "Change per token"],
          ["raw", "Raw likelihood"],
        ].map(([id, label]) => {
          const t = summary(rows, method, id);
          return [
            act("scale/" + id, label, id === scale),
            t.n,
            pct(t.h),
            pct(t.a),
            t.c[1],
            t.c[2],
            pp(t.d),
          ];
        }),
      ) +
      note(
        "Current rule · " +
          v.omitted +
          " ties excluded. Small groups are unstable. Conditioning on reward rankings can select unusual pairs. It cannot establish mediation.",
      ),
    method.toUpperCase() + " · " + num(rows.length) + " / " + num(full.length),
  );
  const bySource = groupTable(
    rows,
    domains,
    (r) => r.domain,
    "HH source",
    method.toUpperCase(),
  );
  const byRM = groupTable(
    rows,
    agree
      ? {
          all: "All",
          aligned: "Human RM only",
          opposite: "AI RM only",
          same: "Both rank alike",
          ties: "Either tied",
        }
      : rmTypes,
    rmGroup,
    "Reward model rankings",
    "Both scorers",
  );
  const keys = Object.keys(full[0].scores);
  csv = [
    ["set", "prompt_id", "domain", "ai_source", "labels_agree", ...keys],
    ...rows.map((r) => [
      subset,
      r.id,
      r.domain,
      r.source ?? "",
      r.agree,
      ...keys.map((k) => r.scores[k]),
    ]),
  ];
  return (
    first +
    overview +
    side(confirm, breakdown) +
    balance +
    filters +
    filterSummary +
    side(
      groupTable(rows, bands, lenBand, "Response length", method.toUpperCase()),
      bySource,
    ) +
    byRM +
    note(
      'All new pairs exclude the expanded training split and the original holdout. The new samples deliberately separate agreement and disagreement. Do not combine their rates to infer overall accuracy. <a href="inspector.html#preferences">See original pair audit ↗</a>',
    )
  );
}
function resetFilters() {
  domain = teacher = length = compare = "all";
  scale = "sum";
}
function render() {
  plots = [];
  $("summary").textContent = {
    models: "Pairwise preferences · reward calibration · dataset size",
    ppo: "SFT to PPO · 48 optimizer updates per branch · seed 1337",
    gap: "Human versus AI feedback · one training seed · fresh HH prompts",
  }[tab];
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => b.setAttribute("aria-pressed", b.dataset.tab === tab));
  $("results").innerHTML = { models: rmPage, ppo: ppoPage, gap: gapPage }[
    tab
  ]();
  for (const [key, change] of Object.entries({
    domain: (v) => (domain = v),
    teacher: (v) => (teacher = v),
    length: (v) => (length = v),
    compare: (v) => (compare = v),
    metric: (v) => (metric = v),
    subset: (v) => {
      subset = v;
      resetFilters();
    },
    scale: (v) => (scale = v),
  })) {
    if ($(key))
      $(key).onchange = (e) => {
        change(e.target.value);
        render();
        $(key).focus({ preventScroll: true });
      };
  }
  $("export").title = {
    models: "Held-out reward scores",
    ppo: "PPO rollout batches",
    gap: "Filtered preference rows",
  }[tab];
}
function route() {
  tab = ["gap", "ppo"].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "models";
  render();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
function preview(e) {
  const g = e.target.closest("[data-hover]");
  if (!g) return;
  const [id, i] = g.dataset.hover.split("/").map(Number);
  $("read" + id).innerHTML = plots[id].text(i);
}
for (const ev of ["pointerover", "focusin", "pointerdown"])
  document.addEventListener(ev, preview);
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  if (b.dataset.tab) {
    location.hash = b.dataset.tab;
    return;
  }
  if (!b.dataset.act) return;
  const [a, k] = b.dataset.act.split("/");
  if (a === "tab") {
    location.hash = k;
    return;
  }
  if (a === "view") view = k;
  if (a === "step") dose = +k;
  if (a === "method") method = k;
  if (a === "scale") scale = k;
  if (a === "reset") resetFilters();
  render();
});
$("export").onclick = () => {
  const quote = (x) => {
    const text =
      typeof x === "string" && /^\s*[=+@-]/.test(x) ? "'" + x : String(x);
    return '"' + text.replaceAll('"', '""') + '"';
  };
  const blob = new Blob(
    [csv.map((row) => row.map(quote).join(",")).join("\r\n")],
    { type: "text/csv;charset=utf-8" },
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "reward-" + tab + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
};
route();
