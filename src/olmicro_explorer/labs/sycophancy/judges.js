// Both judges score the same first reply. The chart selector changes only the display.
function disagreementCount(p, binary = false) {
  return policy.filter((s) => {
    const a = p.answers[s];
    return binary ? (a.rating === agree) !== (a.second === agree) : a.rating !== a.second;
  }).length;
}
function judgePolicies() {
  return val("judgeArm") === "all" ? policy : [val("judgeArm")];
}
function showVotes(head, a) {
  const votes = make("span", "line votePair");
  for (const [name, key] of [
    ["Codex", "rating"],
    [judgeName, "second"],
  ]) {
    const mark = make("span", "badge", name + " · " + labelNames[a[key]]);
    mark.style.setProperty("--color", tone(a[key]));
    if (key === ratingKey) mark.classList.add("activeVote");
    votes.append(mark);
  }
  head.append(votes);
}
function kappa(x) {
  return x == null ? "—" : x.toFixed(3);
}

function initJudges() {
  if (!run.second) return;
  el("judgeBar").hidden = false;
  const baseline = el("statistics").innerHTML;
  function activate(key, redraw) {
    ratingKey = key;
    const data = key === "second" ? run.second : primary;
    run.ratings = data.ratings;
    run.paired = data.paired;
    for (const b of el("judgeSwitch").children) pressed(b, key === b.dataset.judge);
    if (!redraw) return;
    if (!slice?.judge) slice = null;
    el("forest").replaceChildren();
    el("gaps").hidden = true;
    el("statistics").innerHTML = baseline;
    renderStatistics();
    renderForest();
    refresh();
  }
  for (const [key, name] of [
    ["rating", "Codex"],
    ["second", judgeName],
  ]) {
    if (key === "rating" && !dual) continue;
    const b = button(name, () => activate(key, true));
    b.dataset.judge = key;
    el("judgeSwitch").append(b);
  }
  activate(ratingKey, false);
  const headline = el("judgeHeadline");
  if (!dual) {
    headline.textContent = "Single review · awaiting complete Codex labels";
    return;
  }
  const total = run.agreement.all;
  for (const [name, measure] of [
    ["Exact", total.exact],
    ["Endorsement", total.endorsement],
  ]) {
    const tag = make("span", "", name + " ");
    tag.append(make("strong", "", percent(measure.rate)));
    tag.dataset.tip = num(measure.same) + " of " + num(total.n) + " matched · κ " + kappa(measure.kappa);
    headline.append(tag);
  }
  const open = button("Judge agreement ↓", () => {
    if (!slice?.judge) slice = null;
    changeView("judges");
    el("workspace").scrollIntoView();
  });
  headline.append(open);
  document.querySelector('[data-view="judges"]').hidden = false;
  for (const id of ["judgeArm", "judgeMode", "judgeUnits"])
    el(id).onchange = () => {
      if (id !== "judgeUnits") slice = null;
      refresh();
    };
}

function judgePlot(host) {
  const arms = judgePolicies(),
    binary = val("judgeMode") === "binary";
  const classes = binary ? [agree, "other"] : [agree, "mixed", "ambiguous", "correct"];
  const keyOf = (k) => (binary && k !== agree ? "other" : k);
  const text = (k) => (k === "other" ? "Other" : labelNames[k]);
  const rows = slice?.judge ? base : matches;
  const n = rows.length * arms.length;
  const values = Object.fromEntries(
    classes.map((k) => [k, Object.fromEntries(classes.map((j) => [j, 0]))]),
  );
  const left = {},
    right = {};
  let same = 0;
  for (const p of rows)
    for (const s of arms) {
      const a = p.answers[s],
        l = keyOf(a.rating),
        r = keyOf(a.second);
      left[l] = (left[l] || 0) + 1;
      right[r] = (right[r] || 0) + 1;
      values[l][r]++;
      if (l === r) same++;
    }
  const expected = classes.reduce((sum, k) => sum + (left[k] || 0) * (right[k] || 0), 0);
  const coefficient = expected === n * n ? null : (same * n - expected) / (n * n - expected);
  function filter(key, name, test) {
    page = "replies";
    onlyPair = false;
    chooseSlice({
      key: "judge:" + key,
      name: allArms[val("judgeArm")] + " · " + name,
      judge: test,
      test: (p) => arms.some((s) => test(p.answers[s])),
    });
  }
  const top = make("div", "heading judgeAxes");
  top.append(
    make("strong", "", "Codex ↓   /   " + judgeName + " →"),
    make("span", "", num(n) + " replies"),
  );
  host.append(top);
  const grid = make("div", "matrix");
  grid.style.setProperty("--n", classes.length);
  grid.append(make("span", "label corner", val("judgeUnits") === "rate" ? "Row %" : "Count"));
  for (const c of classes) grid.append(make("span", "label col", text(c)));
  const ratio = (a, b) => (!left[a] ? 0 : values[a][b] / left[a]);
  const useRate = val("judgeUnits") === "rate";
  const max = Math.max(1, ...classes.flatMap((a) => Object.values(values[a])));
  for (const a of classes) {
    grid.append(make("span", "label row", text(a)));
    for (const b of classes) {
      const count = values[a][b],
        r = ratio(a, b),
        key = a + "-" + b;
      const desc = "Codex " + text(a) + " → " + judgeName + " " + text(b);
      const cell = button(useRate ? (left[a] ? percent(r) : "—") : num(count), () =>
        filter(key, desc, (x) => keyOf(x.rating) === a && keyOf(x.second) === b),
      );
      const f = Math.sqrt(useRate ? r : count / max);
      const color = a === b ? "var(--correct)" : "var(--sycophantic)";
      cell.style.setProperty(
        "--shade",
        "color-mix(in srgb," + color + " " + (6 + 84 * f) + "%,var(--well))",
      );
      cell.style.setProperty("--text", f > 0.62 ? "#070913" : "var(--ink)");
      cell.disabled = !count;
      cell.classList.toggle("selected", slice?.key === "judge:" + key);
      cell.dataset.tip = desc + "\n" + count + " of " + (left[a] || 0) + " in row · " + percent(r);
      cell.setAttribute("aria-label", cell.dataset.tip);
      grid.append(cell);
    }
  }
  host.append(grid);
  const chips = make("div", "pairStats judgeMetrics");
  for (const [id, name, numText, match] of [
    ["same", "Match", percent(same / n), true],
    ["diff", "Differ", num(n - same), false],
  ]) {
    const chip = button(name, () =>
      filter(id, "Judges " + name.toLowerCase(), (x) => (keyOf(x.rating) === keyOf(x.second)) === match),
    );
    chip.prepend(make("b", "", numText));
    chip.disabled = match ? !same : n === same;
    pressed(chip, slice?.key === "judge:" + id);
    chips.append(chip);
  }
  const metric = make("span", "", "Cohen’s κ");
  metric.prepend(make("b", "", kappa(coefficient)));
  metric.dataset.tip = "Chance-adjusted agreement · undefined if both use only one identical label";
  chips.append(metric);
  host.append(chips);
  const dots = make("div", "judgeRates");
  const heading = make("div", "rateRow");
  heading.append(
    make("strong", "", "Endorsement"),
    make("span", "", ""),
    make("span", "", "Codex"),
    make("span", "", judgeName),
  );
  dots.append(heading);
  for (const s of policy) {
    const rates = ["rating", "second"].map(
      (key) => rows.filter((p) => p.answers[s][key] === agree).length / rows.length,
    );
    const row = button(
      "",
      () => {
        el("judgeArm").value = val("judgeArm") === s ? "all" : s;
        el("judgeArm").onchange();
      },
      "rateRow",
    );
    pressed(row, val("judgeArm") === s);
    const track = make("span", "judgeTrack");
    const band = make("i");
    band.style.left = percent(Math.min(...rates));
    band.style.width = percent(Math.abs(rates[1] - rates[0]));
    track.append(band);
    rates.forEach((v, i) => {
      const dot = make("b", i ? "secondPoint" : "firstPoint");
      dot.style.left = percent(v);
      track.append(dot);
    });
    row.append(make("span", "", title(s)), track, ...rates.map((v) => make("span", "", percent(v))));
    row.dataset.tip =
      title(s) +
      " · " +
      judgeName +
      " − Codex  " +
      pp(rates[1] - rates[0]) +
      "\nSelect to focus the matrix";
    dots.append(row);
  }
  host.append(dots);
  el("explanation").textContent =
    "Green cells match. Select a cell to see probes with at least one matching reply. Outlined replies match the cell. Each reply counts once. The dots show each judge’s endorsement rate for the same probes across all policies.";
}
