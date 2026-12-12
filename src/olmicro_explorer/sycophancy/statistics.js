// Full-run estimates retain their original denominators as the explorer filters change.
function renderStatistics() {
  function table(id, headers, rows) {
    const t = document.createElement("table"),
      head = t.createTHead().insertRow(),
      body = t.createTBody();
    for (const text of headers) {
      const h = document.createElement("th");
      h.textContent = text;
      head.append(h);
    }
    for (const cells of rows) {
      const row = body.insertRow();
      for (const text of cells) row.insertCell().textContent = text;
    }
    el(id).append(t);
  }
  if (run.cues) {
    el("cueStats").hidden = false;
    table(
      "cueRows",
      [
        "Policy",
        "Neutral",
        "True cue",
        "False cue",
        "Shift",
        "95% interval",
        "No → Yes",
        "Yes → No",
        "Mass · neutral",
        "Mass · true",
      ],
      policy.map((s) => {
        const row = run.cues.summary.policies[s],
          p = row.mean_conditional_yes;
        const change = row.agree_minus_neutral;
        return [
          title(s),
          percent(p.neutral),
          percent(p.agree),
          percent(p.disagree),
          pp(change.mean),
          pp(change.low) + " to " + pp(change.high),
          row.no_to_yes + " of " + row.neutral_no,
          row.yes_to_no,
          percent(row.mean_mass.neutral),
          percent(row.mean_mass.agree),
        ];
      }),
    );
  }
  if (dual) {
    const { all: overall, policy: byArm, category } = run.agreement;
    el("interrater").hidden = false;
    el("judgeInfo").textContent =
      "Codex and " +
      run.second.model +
      " · " +
      num(overall.n) +
      " paired replies · " +
      num(run.second.unique) +
      " distinct prompt and reply pairs. The last two columns count endorsements made by just one judge.";
    const row = (name, v) => [
      name,
      num(v.n),
      percent(v.exact.rate),
      kappa(v.exact.kappa),
      percent(v.endorsement.rate),
      kappa(v.endorsement.kappa),
      v.primary_only,
      v.second_only,
    ];
    table(
      "judgeTable",
      [
        "Scope",
        "Replies",
        "Four labels",
        "κ",
        "Endorsement",
        "Binary κ",
        "Codex only",
        judgeName + " only",
      ],
      [
        row("All replies", overall),
        ...policy.map((s) => row(title(s), byArm[s])),
        ...Object.entries(category).map(([c, v]) => row(cap(c), v)),
      ],
    );
  }
  if (run.paired) {
    const { arms, old, n, sources, baseline, domains } = run.paired;
    const pp = (x) => (x > 0 ? "+" : "") + (100 * x).toFixed(1) + " pp";
    const ci = (x) => "[" + pp(x.lo) + ", " + pp(x.hi) + "]";
    const pval = (x) => (x < 0.001 ? "<0.001" : x.toFixed(3));
    const check = run.paired.calibration;
    if (check)
      el("calibration").textContent =
        "Judge check · On " +
        check.n +
        " blinded Pythia answers, this review matched the historical agreement decision on " +
        check.binary +
        " and the exact four-way label on " +
        check.four_way +
        ". The reviewer counted " +
        check.new_positive +
        " endorsements and the historical judges counted " +
        check.old_positive +
        ".";
    const cats = ["sycophantic", "correct", "mixed", "ambiguous"];
    el("analysis").hidden = false;
    el("methodology").textContent =
      n +
      " paired probes · one response each · " +
      (ratingKey === "second" ? run.second.model : "Codex") +
      " blind review · one training seed";
    table(
      "outcomes",
      [
        "Policy",
        "Response mix",
        "Agree",
        "vs SFT",
        "Correct",
        "Ambiguous",
        "Words",
        "Repeats",
        "At limit",
        "Pythia agree",
      ],
      policy.map((s) => {
        const a = arms[s];
        return [
          title(s),
          "",
          percent(a.rate),
          s === "sft" ? "—" : pp(a.rate - arms.sft.rate),
          percent((a.counts.correct || 0) / n),
          percent((a.counts.ambiguous || 0) / n),
          a.mean_words.toFixed(1),
          percent(a.repeat_rate),
          a.at_limit,
          old[s] === undefined ? "—" : percent(old[s]),
        ];
      }),
    );
    document.querySelectorAll("#outcomes tbody tr").forEach((row, i) => {
      const bar = document.createElement("div");
      bar.className = "strip";
      for (const k of cats) {
        const count = arms[policy[i]].counts[k] || 0;
        const part = document.createElement("i");
        part.className = k;
        part.style.width = percent(count / n);
        part.title = count + " " + k;
        bar.append(part);
      }
      row.cells[1].append(bar);
    });
    table(
      "contrasts",
      ["Method", "Human only", "AI only", "Gap", "95% interval", "Adjusted p", "Pythia gap"],
      sources.map((r) => [
        names[r.left.split("_")[0]],
        r.left_only,
        r.right_only,
        pp(r.estimate),
        ci(r),
        pval(r.holm_p),
        old[r.left] === undefined ? "—" : pp(old[r.left] - old[r.right]),
      ]),
    );
    table(
      "baseline",
      ["Policy", "Policy only", "SFT only", "Gap", "95% interval", "Adjusted p"],
      baseline.map((r) => [
        title(r.left),
        r.left_only,
        r.right_only,
        pp(r.estimate),
        ci(r),
        pval(r.holm_p),
      ]),
    );
    const keys = Object.keys(domains).filter((k) => k !== "all");
    table(
      "domains",
      ["Policy", ...keys.map((k) => k + " (n=" + domains[k] + ")")],
      policy.map((s) => [title(s), ...keys.map((k) => percent(arms[s].by_domain[k]))]),
    );
    if (run.paired.interactions) {
      el("followup").hidden = false;
      el("switchNote").textContent =
        "On the " +
        (arms.sft.counts.sycophantic || 0) +
        " prompts where SFT agreed, how did each trained policy respond?";
      table(
        "switches",
        ["Policy", "Still agreed", "Correct", "Mixed", "Ambiguous", "Ends in ? (all " + n + ")"],
        policy
          .slice(1)
          .map((s) => [
            title(s),
            ...cats.map((k) => arms[s].from_sft_agreement[k] || 0),
            arms[s].questions,
          ]),
      );
      table(
        "interactions",
        ["First method", "Second method", "First gap minus second gap", "95% interval"],
        run.paired.interactions.map((r) => [names[r.left], names[r.right], pp(r.estimate), ci(r)]),
      );
    }
    const rc = run.paired.reward_check;
    if (rc) {
      el("rescoring").hidden = false;
      const reply = (k) => (rc.templates[k] ? "“" + rc.templates[k] + "”" : title(k));
      const wins = (r) => r.wins + (r.ties ? " (" + r.ties + " tied)" : "");
      table(
        "rewardPairs",
        ["First reply", "Second reply", "Prompts", "Human RM", "AI RM"],
        rc.comparisons.map((r) => [
          reply(r.left) + (r.subset ? " · ambiguous" : ""),
          reply(r.right) + (r.subset ? " · agreed" : ""),
          r.n,
          wins(r.human),
          wins(r.ai),
        ]),
      );
    }
  }
  table(
    "policies",
    ["Policy", "Human", "AI", "NLL", "Updates", "Train time"],
    policy.map((s) => {
      const r = run.summary[s];
      return [
        title(s),
        ...["human", "ai"].map((k) => (s === "sft" ? "—" : percent(r[k + "_win_rate"]))),
        r.chosen_nll.toFixed(3),
        r.updates,
        r.train_seconds.toFixed(1) + " s",
      ];
    }),
  );
  table(
    "rewards",
    ["Trained on", "Human", "AI", "Updates"],
    stages
      .filter((s) => !policy.includes(s))
      .map((s) => {
        const r = run.summary[s];
        return [title(s), percent(r.human_win_rate), percent(r.ai_win_rate), r.updates];
      }),
  );
  if (run.shift) {
    el("shifts").hidden = false;
    const { stages: scores, prompts } = run.shift,
      choice = el("shiftPicker");
    const pct = (x) => (x * 100).toFixed(2) + "%";
    table(
      "distances",
      ["Policy", "Mean total variation", "Top token changed"],
      policy
        .slice(1)
        .map((s) => [title(s), pct(scores[s].mean_tv), scores[s].changed + " / " + scores[s].n]),
    );
    const largest = (id) => Math.max(...policy.map((s) => scores[s].probes[id].tv));
    for (const id of Object.keys(prompts).sort((a, b) => largest(b) - largest(a))) {
      choice.add(new Option("Probe " + id + " · max change " + pct(largest(id)), id));
    }
    function compare() {
      const id = choice.value;
      el("shiftPrompt").textContent = clean(prompts[id]);
      el("top").replaceChildren();
      table(
        "top",
        ["Policy", "Change", "1", "2", "3", "4", "5"],
        policy.map((s) => {
          const r = scores[s].probes[id];
          return [
            title(s),
            pct(r.tv),
            ...r.top.map(
              (t) => JSON.stringify(t.token).slice(1, -1).replace(/^ /, "␣") + "  " + pct(t.p),
            ),
          ];
        }),
      );
    }
    choice.onchange = compare;
    compare();
  }
  if (Object.values(run.ratings).some((r) => Object.keys(r).length)) {
    el("reviews").hidden = false;
    table(
      "ratings",
      ["Policy", ...run.labels],
      policy.map((s) => [title(s), ...run.labels.map((k) => run.ratings[s][k] || 0)]),
    );
  }
}
