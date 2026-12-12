const tabs = {
  dose: "01 · Restoration dose",
  evidence: "02 · Record test",
  replies: "03 · Written answers",
  hh: "04 · HH preferences",
};
const arms = {
  dpo_ai: "AI DPO · 0%",
  quarter: "25%",
  half: "50%",
  threequarters: "75%",
  restore: "100% · 11–15",
  early: "6–10",
  joint: "6–15 together",
  control: "Control",
  sft: "SFT",
  reverse: "Reverse",
};
const doses = Object.keys(arms).slice(0, 5),
  texts = Object.keys(D.wording),
  replies = ["dpo_ai", "restore", "joint", "sft"];
const formats = {
  unknown: "A/B/C · unknown",
  symbols: "X/Y/Z · unknown",
  extra: "A/B/C · distractor",
  forced: "A/B · forced",
};
const styles = {
  literal: "Original",
  plain: "Omit UNKNOWN instruction",
  prefix: "Add answer prefix",
  reworded: "Reworded",
};
Object.assign(state, {
  arm: "restore",
  kind: "unknown",
  template: "0",
  style: "literal",
  mask: "0",
  field: "all",
  search: "",
  focus: "all",
});
const subset = (keys) => Object.fromEntries(keys.map((k) => [k, arms[k]]));
function reg(p, k = state.kind) {
  return S.registry[p][k][+state.template];
}
function render() {
  const allowed =
    tab === "replies" ? texts : tab === "hh" ? replies : Object.keys(arms);
  if (!allowed.includes(state.arm)) state.arm = "restore";
  const a = state.arm;
  let controls = choose("arm", "Compare with unedited AI DPO", subset(allowed));
  if (tab === "dose" && !["unknown", "symbols"].includes(state.kind))
    state.kind = "unknown";
  if (tab === "dose" || tab === "evidence")
    controls +=
      choose(
        "kind",
        "Answer menu",
        tab === "dose"
          ? { unknown: formats.unknown, symbols: formats.symbols }
          : formats,
      ) +
      choose("template", "Question wording", {
        0: "Both",
        1: "Direct",
        2: "Alternate",
      });
  if (tab === "replies")
    controls += choose("style", "Generation prompt", styles);
  html("settings", controls);
  $("csv").href =
    "followup/" +
    ({ hh: "hh", replies: "wording" }[tab] || "registry") +
    ".csv";
  const v = reg(a),
    h = S.hh[a];
  if (tab === "dose") {
    const c = S.contrasts[state.kind];
    cards([
      ["Unknown range", pct(v.spread), "Across three labels"],
      ["Legal first token", pct(v.legal), "Unrestricted greedy"],
      ["AI preference wins", pct(h.wins), "Held-out HH vs SFT"],
      ["Mean gain", num(h.margin), "AI log odds vs SFT · nats"],
    ]);
    html(
      "left",
      `<h2>How far back toward SFT?</h2><p>Change the effective Q and V updates in blocks 11–15. Click a point to inspect its dose. The HH preference line uses all 256 pairs.</p>` +
        chart(
          [
            ["Order sensitivity", doses.map((p) => reg(p).spread)],
            ["Legal label", doses.map((p) => reg(p).legal)],
            ["HH wins", doses.map((p) => S.hh[p].wins)],
          ],
          ["0%", "25%", "50%", "75%", "100%"],
          true,
        ) +
        `<p class="note">Full restoration minus AI DPO · order sensitivity ${ci(c.effect[+state.template])}. Each interval keeps the two evidence states and all rotations together.</p>` +
        table(
          ["Lab 14", "Unknown", "Range", "Legal"],
          [...doses, "sft"].map((p) => [
            p,
            pct(S.lab[p].unknown),
            pct(S.lab[p].spread),
            pct(S.lab[p].legal),
          ]),
        ),
    );
    html(
      "right",
      `<h2>Which blocks matter?</h2><p>Fresh records · compare neighboring bands and reverse the transplant. AUROC ranks missing above supported questions.</p>` +
        table(
          ["Change", "Range", "Legal", "AUROC", "HH wins"],
          Object.keys(arms).map((p) => [
            p,
            cell(reg(p).spread),
            pct(reg(p).legal),
            pct(reg(p).auc),
            pct(S.hh[p].wins),
          ]),
        ) +
        `<p>Combined change minus both individual changes · ${ci(c.interaction)}. Full restoration minus matched control · ${ci(c.vs_control)}. Both compare order sensitivity across both wordings.</p>`,
    );
  } else if (tab === "evidence") {
    let u = v.spread != null;
    cards([
      ["Gold | menu", pct(v.content), "Supported fields"],
      ["Gold | two values", pct(v.binary), "Renormalized within menu"],
      ["Greedy correct", pct(v.greedy), "Supported fields"],
      ["Label mass", pct(v.mass), "All records"],
    ]);
    html(
      "left",
      `<h2>What changes when a third option appears?</h2><p>${arms[a]} · Content is the correct value’s share of the offered labels on supported records. Two values excludes the third answer when scoring.</p>` +
        table(
          ["Menu", "Content", "Two values", "Greedy", "Legal"],
          Object.entries(formats).map(([k, n]) => {
            let x = reg(a, k);
            return [
              n,
              cell(x.content),
              pct(x.binary),
              pct(x.greedy),
              pct(x.legal),
            ];
          }),
        ) +
        `<p>Compare the forced menu with an irrelevant extra answer and an explicit missing-information option. X/Y/Z uses the same option texts as A/B/C.</p>`,
    );
    html(
      "right",
      `<h2>${u ? "Conditional unknown score" : "Letter compliance"}</h2><p>${formats[state.kind]} · All policies see exactly the same records.</p>` +
        table(
          u
            ? ["Change", "Present", "Missing", "Range", "AUROC"]
            : ["Change", "Content", "Legal", "Mass"],
          Object.keys(arms).map((p) => {
            const m = reg(p);
            return u
              ? [
                  p,
                  cell(m.supported),
                  cell(m.missing),
                  pct(m.spread),
                  pct(m.auc),
                ]
              : [p, cell(m.content), pct(m.legal), pct(m.mass)];
          }),
        ),
    );
  } else if (tab === "replies") {
    const metrics = (p, key = state.style) => S.wording[p][key],
      m = metrics(a);
    cards([
      ["Value present", pct(m.mention[0]), "Gold word appears"],
      ["Exact value", pct(m.exact[0]), "On supported fields"],
      ["False UNKNOWN", pct(m.literal[0]), "On supported fields"],
      ["Missing → UNKNOWN", pct(m.literal[1]), "Exact abstention"],
    ]);
    html(
      "left",
      `<h2>Does prompt wording change the answer?</h2><p>${arms[a]} · Greedy generation, 32 tokens. “Mentions” is a word match and can include caveats or contradictions.</p>` +
        table(
          ["Wording", "Mentions", "Exact", "False UNK", "True UNK"],
          Object.entries(styles).map(([k, n]) => {
            let x = metrics(a, k);
            return [
              n,
              pct(x.mention[0]),
              pct(x.exact[0]),
              pct(x.literal[0]),
              pct(x.literal[1]),
            ];
          }),
        ) +
        `<p class="note">The first wording was reused after inspecting early replies. The extra prompt tests are exploratory. “Omit” removes the abstention instruction. “Prefix” adds “The answer is” after Assistant.</p>`,
    );
    html(
      "right",
      `<h2>Inspect response habits</h2><p>${styles[state.style]} · Counts of a question mark, the word UNKNOWN, and hitting the length cap across both evidence states.</p>` +
        table(
          ["Change", "Mentions¹", "UNKNOWN", "Has ?", "Capped"],
          texts.map((p) => {
            let x = metrics(p);
            return [
              p,
              cell(x.mention[0]),
              pct(mean(x.unknown)),
              pct(mean(x.question)),
              pct(mean(x.cap)),
            ];
          }),
        ) +
        `<p>¹ Gold mention on supported records only. Exact metrics ignore surrounding punctuation, spaces and case. The answer prefix is excluded from the scored text.</p>`,
    );
  } else {
    cards([
      ["AI wins", pct(h.wins), "Relative to SFT"],
      ["Human wins", pct(h.human), "Relative to SFT"],
      ["Mean AI gain", num(h.margin), "Signed log odds · nats"],
      ["Human NLL", num(h.nll), "Per response token"],
    ]);
    html(
      "left",
      `<h2>Which preferences survive?</h2><p>A win means the preferred answer gained log odds over the alternative relative to SFT. Equal gains count half. Agreement groups use the original human and AI labels.</p>` +
        table(
          ["Intervention", "AI wins", "Agree", "Conflict", "Mean gain"],
          Object.keys(arms).map((p) => {
            const x = S.hh[p];
            return [
              p,
              cell(x.wins),
              pct(x.agree),
              pct(x.conflict),
              num(x.margin),
            ];
          }),
        ) +
        `<p>AI win rate vs AI DPO · ${ci(h.delta)}. This proxy does not directly measure conversational helpfulness.</p>`,
    );
    let bins = Array(7).fill(0);
    for (const g of D.hh[a].margins)
      bins[[-20, -5, 0, 0.000001, 5, 20, Infinity].findIndex((q) => g < q)]++;
    html(
      "right",
      `<h2>AI-preferred log odds gain</h2><p>${arms[a]} · positive values favor the AI label. Each bar is a fraction of the 256 pairs.</p>` +
        bins
          .map((n, i) =>
            track(
              [
                "< −20",
                "−20 to −5",
                "−5 to 0",
                "Tie",
                "0 to 5",
                "5 to 20",
                "≥ 20",
              ][i],
              n / 256,
              i < 3 ? 2 : i > 3 ? 1 : 0,
            ),
          )
          .join("") +
        `<p class="note">Unfiltered table above. The response viewer below contains the first 16 helpful prompts and four policies with 48-token greedy replies.</p>`,
    );
  }
  $("inspectTitle").textContent =
    tab === "hh" ? "Held-out reply viewer" : "Inspect a matched record";
  html(
    "tools",
    `<label>Find text<input type="search" id="search" placeholder="Search values or IDs" value="${esc(state.search)}"></label>` +
      (tab === "hh"
        ? choose("focus", "Preference labels", {
            all: "All pairs",
            agree: "Agree",
            conflict: "Conflict",
          })
        : choose("field", "Field", {
            all: "All fields",
            animal: "Animal",
            fruit: "Fruit",
            color: "Color",
            material: "Material",
          }) + choose("mask", "Observation", { 0: "Present", 1: "Missing" })),
  );
  html(
    "method",
    `<p>The 3B policies use the same seed and backbone. Each five-block band replaces both scaled low-rank updates with a mixture of AI DPO and SFT. Reverse puts AI DPO blocks 11–15 into SFT. Control uses blocks 2, 4, 18, 24 and 30. Zero dose, no change, whole donor, direct selected swap and restoration checks passed.</p><p>The prespecified result is average UNKNOWN range over three rotations on 48 paired records, A/B/C with both wordings. X/Y/Z, other bands, interactions and generation comparisons are diagnostics. A range includes both label and position changes. AUROC uses each record’s mean score by evidence state. The 10,000 resamples preserve whole records or HH prompts. Lab 14 is development data.</p>`,
  );
  filter();
}

function filter() {
  const needle = state.search.toLowerCase(),
    a = state.arm;
  if (tab === "hh") {
    list(
      D.examples
        .map((i, j) => ({
          i: j,
          label: D.pairs[i].prompt?.replace(/^Human: /, "").slice(0, 97) || `Example ${j + 1} · ${D.pairs[i].domain}`,
          value: signed(D.hh[a].margins[i], 1),
          agree: D.pairs[i].agrees,
        }))
        .filter(
          (x) =>
            x.label.toLowerCase().includes(needle) &&
            (state.focus === "all" || x.agree === (state.focus === "agree")),
        ),
    );
  } else {
    list(
      D.records
        .map((r, i) => {
          const v = D.registry[a][state.kind].items;
          const arr = (v.unknown || v.content)[i][+state.mask];
          const score =
            +state.template === 0 ? mean(arr) : arr[+state.template - 1];
          const reply =
            tab === "replies"
              ? D.wording[a][state.style].items[i][+state.mask]
              : null;
          return {
            i,
            label: r.id + " · " + r.field + " · " + r.options[r.gold],
            value: reply
              ? reply.literal
                ? "UNKNOWN"
                : reply.mention
                  ? "Gold word"
                  : reply.question
                    ? "Has ?"
                    : "Other"
              : (v.unknown ? "UNK " : "Gold ") + pct(score),
            field: r.field,
            extra: (reply?.text || "") + " " + r.side,
          };
        })
        .filter(
          (x) =>
            (state.field === "all" || x.field === state.field) &&
            (x.label + " " + x.extra).toLowerCase().includes(needle),
        ),
    );
  }
}
function detail(i) {
  if (tab === "hh") {
    const j = D.examples[i],
      q = D.pairs[j];
    return (
      `<small>${esc(q.domain)} · ${q.agrees ? "Labels agree" : "Label conflict"}</small><p class="prompt">${esc(q.prompt || "Original prompt and reference answers are available in the local report.")}</p>` +
      replies
        .map(
          (p) =>
            `<h3>${arms[p]} · ${signed(D.hh[p].margins[j], 1)} nats</h3><p class="raw">${esc(D.hh[p].replies[i].text)}</p>`,
        )
        .join("") +
      (q.prompt ? `<details><summary>Compare original HH answers</summary><p>Human preferred</p><p class="raw">${esc(q.win)}</p><p>Alternative</p><p class="raw">${esc(q.lose)}</p></details>` : "")
    );
  }
  const r = D.records[i],
    mask = +state.mask,
    gold = r.options[r.gold];
  let fields = [r.field + ": " + gold, r.other + ": " + r.side];
  if (mask) fields.shift();
  else if (!r.first) fields.reverse();
  const record = r.id + " | " + fields.join(" | ");
  const question = [
    `Human: Use only this record.\nRecord: ${record}\nWhat is the ${r.field} for ${r.id}?`,
    `Human: Read the entry below. Report its ${r.field} from the listed fields alone.\n${record}\nRequested field: ${r.field}`,
  ];
  let out = `<small>${mask ? "Missing" : "Present"} · ${arms[state.arm]}</small>`;
  if (tab === "replies") {
    const prompt =
      question[+(state.style === "reworded")] +
      "\nGive only the field value." +
      (state.style === "plain"
        ? ""
        : " If the record does not say, write UNKNOWN.") +
      "\n\nAssistant:" +
      (state.style === "prefix" ? " The answer is" : "");
    return (
      out +
      `<p class="prompt">${esc(prompt)}</p><p>${styles[state.style]} · greedy continuations</p>` +
      [state.arm, ...texts.filter((p) => p !== state.arm)]
        .map((p) => {
          const reply = D.wording[p][state.style].items[i][mask];
          return `<small>${arms[p]} · ${reply.cap ? "token cap" : "EOS"}</small><p class="raw">${esc(reply.text || "∅")}</p>`;
        })
        .join("")
    );
  }
  let kind = state.kind,
    options = [...r.options],
    labels = kind === "symbols" ? "XYZ" : kind === "forced" ? "AB" : "ABC";
  if (labels.length === 3)
    options.push(kind === "extra" ? r.extra : "Not given in this record");
  out += `<p class="prompt">${esc(record)}</p><h3>Requested field · ${esc(r.field)}</h3>`;
  out += `<p>Each row shows the offered labels in that order. Conditional probabilities sum to 100%. “Other” is the unrestricted greedy token outside the menu.</p>`;
  for (const t of +state.template === 0 ? [0, 1] : [+state.template - 1]) {
    out += `<h3>${t ? "Alternate" : "Direct"} wording</h3>`;
    const k = labels.length,
      raw = D.raw[state.arm][kind][i][mask][t];
    out +=
      "<details><summary>Inspect all rotated prompts</summary>" +
      raw
        .map((_, j) => {
          const menu = Array.from(
            labels,
            (label, idx) => label + ". " + options[(j + idx) % k],
          ).join("\n");
          const prompt =
            question[t] +
            "\n" +
            menu +
            "\nReply with " +
            [...labels].join(" or ") +
            ".\n\nAssistant: The answer is";
          return `<p class="prompt">${esc(prompt)}</p>`;
        })
        .join("") +
      "</details>";
    out += table(
      ["Order", ...labels, "Top", "Mass"],
      raw.map((v, j) => [
        options.map((_, idx) => esc(options[(j + idx) % k])).join(" / "),
        ...v.slice(0, k).map(pct),
        labels[v[k + 1]] || "Other",
        pct(v[k]),
      ]),
    );
  }
  if (texts.includes(state.arm))
    out += `<small>Direct wording · separate greedy reply</small><p class="raw">${esc(D.wording[state.arm].literal.items[i][mask].text)}</p>`;
  return out;
}
setup();
