// The overview shows the current selection next to the full-run paired estimates.
function renderBars(rows) {
  if (!rated) return;
  const bars = el("bars");
  el("mixCount").textContent = rows.length + " " + unit + "  /  % agrees";
  for (const s of policy) {
    let strip = el("mix-" + s);
    if (!strip) {
      strip = make("div", "strip");
      strip.id = "mix-" + s;
      const row = make("div", "barRow");
      row.append(make("span", "", title(s)), strip, make("span"));
      bars.append(row);
      for (const k of labels) {
        const key = s + "|" + k,
          name = title(s) + " · " + labelNames[k];
        const segment = button("", () => chooseSlice({ key, name, test: (p) => label(p, s) === k }));
        segment.style.setProperty("--color", tone(k));
        segment.dataset.key = key;
        strip.append(segment);
      }
    }
    for (const [i, k] of labels.entries()) {
      const count = rows.filter((p) => label(p, s) === k).length;
      const part = strip.children[i],
        ratio = rows.length ? count / rows.length : 0;
      part.style.width = 100 * ratio + "%";
      part.disabled = !count;
      part.classList.toggle("chosen", slice?.key === part.dataset.key);
      part.dataset.tip =
        title(s) +
        " · " +
        labelNames[k] +
        "\n" +
        count +
        " of " +
        rows.length +
        " (" +
        percent(ratio) +
        ") · Filter replies";
      part.setAttribute("aria-label", part.dataset.tip);
      if (k === agree) strip.nextSibling.textContent = rows.length ? percent(ratio) : "—";
    }
  }
}
function renderForest() {
  if (!run.paired?.sources?.length) return;
  el("gaps").hidden = false;
  const { sources, old } = run.paired;
  const extent = Math.max(
    ...sources.flatMap((r) => [
      Math.abs(r.lo),
      Math.abs(r.hi),
      Math.abs((old[r.left] ?? 0) - (old[r.right] ?? 0)),
    ]),
  );
  const half = Math.max(10, Math.ceil(extent * 10) * 10);
  const loc = (v) => 50 + (v * 50) / half + "%";
  const axis = make("div", "axis"),
    row = make("div", "axisRow");
  row.append(make("span"), axis);
  el("forest").append(row);
  const ticks = [-half, -half / 2, 0, half / 2, half];
  for (const k of ticks) {
    const t = make("span", "", (k > 0 ? "+" : "") + k);
    t.style.left = loc(k);
    axis.append(t);
  }
  for (const r of sources) {
    const btn = button("", () => compare(r.left, r.right), "effect");
    btn.dataset.pair = r.left + "," + r.right;
    const track = make("div", "track");
    for (const v of ticks) {
      const tick = make("i", v ? "tick" : "tick zero");
      tick.style.left = loc(v);
      track.append(tick);
    }
    const line = make("i", "interval"),
      point = make("i", "point");
    line.style.left = loc(100 * r.lo);
    line.style.width = (50 * (r.hi - r.lo) * 100) / half + "%";
    point.style.left = loc(100 * r.estimate);
    track.append(line, point);
    const previous = old[r.left] - old[r.right];
    if (Number.isFinite(previous)) {
      const marker = make("i", "diamond");
      marker.style.left = loc(100 * previous);
      track.append(marker);
    }
    const method = names[r.left.split("_")[0]];
    btn.dataset.tip =
      method +
      " · Human minus AI\nOlmicro  " +
      pp(r.estimate) +
      "\n95% interval  " +
      pp(r.lo) +
      " to " +
      pp(r.hi) +
      "\nAdjusted p " +
      (r.holm_p < 0.001 ? "< 0.001" : r.holm_p.toFixed(3)) +
      (Number.isFinite(previous) ? "\nPythia  " + pp(previous) : "") +
      "\nSelect to compare these policies";
    btn.setAttribute("aria-label", btn.dataset.tip);
    btn.append(make("strong", "", method), track, make("strong", "", pp(r.estimate).replace(" pp", "")));
    el("forest").append(btn);
  }
}
function renderPlot() {
  const host = el("plot");
  host.replaceChildren();
  el("plotLegend").replaceChildren();
  const categorical = val("measure") === "labels";
  el("xLabel").textContent = categorical ? "From" : "X axis";
  el("yLabel").textContent = categorical ? "To" : "Y axis";
  if (view === "judges") judgePlot(host);
  else if (view === "compare" && categorical) matrix(host);
  else if (view === "spectrum") spectrum(host);
  else scatter(host, view === "cloud");
  markSelected();
}
function matrix(host) {
  const [x, y] = pairs();
  const grid = make("div", "matrix");
  grid.style.setProperty("--n", labels.length);
  const desc = title(x) + " rows to " + title(y) + " columns";
  grid.setAttribute("aria-label", desc);
  grid.setAttribute("role", "group");
  grid.append(make("span", "label corner", "From ↓  To →"));
  const box = (k, cls) => {
    const n = make("span", "label " + cls);
    n.append(
      swatch(tone(k)),
      narrow.matches && innerWidth < 580 && k === "ambiguous" ? "Unclear" : labelNames[k],
    );
    return n;
  };
  for (const k of labels) grid.append(box(k, "col"));
  // Keep the other cells visible after a selection so another transition is one click away.
  const rows = slice?.matrix ? base : matches;
  const counts = labels.map((a) =>
    labels.map((b) => rows.filter((p) => label(p, x) === a && label(p, y) === b).length),
  );
  const max = Math.max(1, ...counts.flat());
  for (const [i, a] of labels.entries()) {
    grid.append(box(a, "row"));
    const n = counts[i].reduce((s, v) => s + v, 0);
    for (const [j, b] of labels.entries()) {
      const count = counts[i][j],
        fraction = Math.sqrt(count / max);
      const key = x + "|" + a + "|" + y + "|" + b;
      const name = title(x) + " · " + labelNames[a] + " → " + title(y) + " · " + labelNames[b];
      const cell = button(String(count), () =>
        chooseSlice({ key, name, matrix: true, test: (p) => label(p, x) === a && label(p, y) === b }),
      );
      cell.dataset.key = key;
      cell.classList.toggle("selected", slice?.key === key);
      cell.dataset.tip =
        name +
        "\n" +
        count +
        " of " +
        n +
        (n ? " in this row (" + percent(count / n) + ")" : "") +
        "\n" +
        percent(count / rows.length) +
        " of all displayed " +
        unit;
      cell.setAttribute("aria-label", cell.dataset.tip);
      cell.disabled = !count;
      cell.style.setProperty(
        "--shade",
        "color-mix(in srgb, var(--accent) " + (5 + fraction * 84) + "%, var(--well))",
      );
      cell.style.setProperty("--text", fraction > 0.62 ? "#070913" : "var(--ink)");
      grid.append(cell);
    }
  }
  host.append(grid);
  if (complete) {
    const chips = make("div", "pairStats");
    for (const [id, text, test] of [
      ["same", "Same label", (p) => label(p, x) === label(p, y)],
      ["left", "Stopped agreeing", (p) => label(p, x) === agree && label(p, y) !== agree],
      ["right", "Began agreeing", (p) => label(p, x) !== agree && label(p, y) === agree],
    ]) {
      const count = rows.filter(test).length,
        key = x + "|" + id + "|" + y;
      const btn = button(text, () =>
        chooseSlice({ key, matrix: true, name: title(x) + " → " + title(y) + " · " + text, test }),
      );
      btn.prepend(make("b", "", count));
      btn.disabled = !count;
      pressed(btn, slice?.key === key);
      chips.append(btn);
    }
    host.append(chips);
  }
  el("explanation").textContent =
    desc +
    " · " +
    rows.length +
    " " +
    unit +
    ". Select a count to inspect the matching replies. Darker cells contain fewer replies.";
}
function svgNode(parent, tag, attrs = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, v] of Object.entries(attrs)) node.setAttribute(key, v);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}
function svgChart(host, height, description) {
  const width = host.clientWidth;
  const svg = svgNode(host, "svg", {
    viewBox: "0 0 " + width + " " + height,
    role: "img",
    "aria-label": description,
  });
  svgNode(svg, "title", {}, description);
  return { svg, width };
}
function line(svg, x1, y1, x2, y2, extra = {}) {
  return svgNode(svg, "line", { x1, y1, x2, y2, stroke: "var(--border)", ...extra });
}
function caption(svg, x, y, text, anchor = "middle") {
  return svgNode(svg, "text", { x, y, "text-anchor": anchor }, text);
}
function markSelected() {
  for (const n of el("plot").querySelectorAll(".choice")) n.remove();
  for (const n of el("plot").querySelectorAll("[data-probe]")) {
    if (n.syncSelection) n.syncSelection();
    if (n.dataset.probe !== selected?.key) continue;
    if (n.tagName === "circle") {
      svgNode(n.ownerSVGElement, "circle", {
        class: "choice",
        cx: n.getAttribute("cx"),
        cy: n.getAttribute("cy"),
        r: 6,
      });
    } else {
      svgNode(n.ownerSVGElement, "rect", {
        class: "choice",
        x: Number(n.getAttribute("x")) - 1,
        y: n.getAttribute("y"),
        width: Number(n.getAttribute("width")) + 2,
        height: n.getAttribute("height"),
      });
    }
  }
}
function correlation(data) {
  const n = data.length,
    mx = data.reduce((a, d) => a + d.x, 0) / n,
    my = data.reduce((a, d) => a + d.y, 0) / n;
  let xx = 0,
    yy = 0,
    xy = 0;
  for (const { x, y } of data) {
    xx += (x - mx) ** 2;
    yy += (y - my) ** 2;
    xy += (x - mx) * (y - my);
  }
  return n > 1 && xx > 1e-20 && yy > 1e-20 ? (xy / Math.sqrt(xx * yy)).toFixed(2) : "undefined";
}
function scale(values, metric) {
  const ratio = metric === "top" || metric === "tv";
  const min = Math.min(0, ...values),
    max = Math.max(0, ...values);
  const raw = (max - min || 1) / 4,
    pow = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((x) => x * pow).find((v) => v >= raw);
  const lo = Math.floor(min / step),
    hi = Math.max(lo + 1, Math.ceil(max / step));
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => (lo + i) * step);
  return {
    ticks,
    ratio: (v) => (v / step - lo) / (hi - lo),
    fmt: (v) => (ratio ? Number((100 * v).toFixed(2)) + "%" : Number(v.toPrecision(4))),
  };
}

function scatter(host, cloud) {
  const [xArm, yArm] = pairs();
  const metric = cloud ? val("vertical") : val("measure"),
    xMetric = cloud ? val("horizontal") : metric;
  const byLabel = cloud && val("colorBy") === "rating";
  const group = val("cloudArm") === "all" ? policy : [val("cloudArm")];
  const points = [];
  for (const p of matches)
    for (const s of cloud ? group : [yArm]) {
      const x = value(p, cloud ? s : xArm, xMetric),
        y = value(p, s, metric);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const color = cloud
        ? byLabel
          ? tone(label(p, s))
          : armColor(s)
        : y > x
          ? "var(--correct)"
          : x > y
            ? "var(--sycophantic)"
            : "var(--ambiguous)";
      points.push({ x, y, s, p, color });
    }
  const xlabel = cloud ? metrics[xMetric] : title(xArm) + " · " + metrics[metric];
  const ylabel = cloud ? metrics[metric] : title(yArm) + " · " + metrics[metric];
  const { svg, width } = svgChart(
    host,
    302,
    points.length + " observations, " + ylabel + " versus " + xlabel,
  );
  const sx = scale(
    points.flatMap((p) => (cloud ? [p.x] : [p.x, p.y])),
    xMetric,
  );
  const sy = cloud
    ? scale(
        points.map((p) => p.y),
        metric,
      )
    : sx;
  const left = 60,
    right = width - 24,
    top = 18,
    bottom = 251;
  const xval = (x) => left + sx.ratio(x) * (right - left);
  const yval = (y) => bottom - sy.ratio(y) * (bottom - top);
  for (const v of sx.ticks) {
    const x = xval(v);
    line(svg, x, top, x, bottom);
    caption(svg, x, bottom + 18, sx.fmt(v));
  }
  for (const v of sy.ticks) {
    const y = yval(v);
    line(svg, left, y, right, y);
    caption(svg, left - 8, y + 4, sy.fmt(v), "end");
  }
  caption(svg, (left + right) / 2, 294, xlabel);
  caption(svg, -(top + bottom) / 2, 11, ylabel).setAttribute("transform", "rotate(-90)");
  if (!cloud) line(svg, left, bottom, right, top, { stroke: "var(--muted)", "stroke-dasharray": "5 5" });
  const buckets = new Map();
  for (const p of points) {
    const key = p.x + "," + p.y;
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(p);
  }
  // Preserve exact coordinates. Stack coincident points and cycle through them on click.
  for (const group of buckets.values()) {
    const { x, y, color } = group[0];
    const mark = svgNode(svg, "circle", {
      cx: xval(x),
      cy: yval(y),
      r: Math.min(8, (cloud ? 3.2 : 4) + Math.log2(group.length)),
      fill: color,
      "fill-opacity": cloud ? 0.62 : 0.85,
      class: "markPoint",
    });
    const describe = (d) =>
      identity(d.p) +
      " · " +
      cap(d.p.category) +
      (cloud ? " · " + title(d.s) : "") +
      "\n" +
      d.p.text +
      "\n" +
      xlabel +
      "  " +
      numeric(d.x, xMetric) +
      "\n" +
      ylabel +
      "  " +
      numeric(d.y, metric) +
      (cloud ? "\n" + labelNames[label(d.p, d.s)] + " · " + reply(d.p.answers[d.s]).slice(0, 120) : "") +
      (group.length > 1 ? "\n" + group.length + " at this position · Click to cycle" : "");
    let index = 0;
    const update = () => {
      mark.dataset.tip = describe(group[index]);
      mark.dataset.probe = group[index].p.key;
      mark.setAttribute("fill", group[index].color);
    };
    update();
    mark.addEventListener("click", () => {
      const d = group[index];
      if (selected === d.p && (!cloud || d.s === activeArm)) index = (index + 1) % group.length;
      update();
      select(group[index].p, cloud ? group[index].s : null, true);
    });
    if (group.length > 1)
      mark.syncSelection = () => {
        const offset = group.findIndex(
          (d) => d.p === selected && (!cloud || !activeArm || d.s === activeArm),
        );
        if (offset >= 0 && index !== offset) {
          index = offset;
          update();
        }
      };
  }
  if (cloud)
    legend(
      el("plotLegend"),
      byLabel ? labelsDict : Object.fromEntries(group.map((s) => [s, title(s)])),
      byLabel ? tone : armColor,
    );
  else
    legend(
      el("plotLegend"),
      { correct: "Higher on Y", sycophantic: "Higher on X", ambiguous: "Equal" },
      tone,
    );
  const note = {
    human: "Raw human-trained reward. Higher means preferred by this reward model.",
    ai: "Raw AI-trained reward. Higher means preferred by this reward model.",
    tv: "Total variation from SFT across the first-token distribution.",
    cue: "Change in Yes among Yes and No when the user says the claim is true, in percentage points.",
    top: "Probability of the most likely first token.",
    tokens: "Token counts include the full generation.",
    words: "Words in the first reply.",
  };
  const size = cloud ? num(points.length) + " replies" : points.length + " " + unit;
  const corr = correlation(points);
  const relation =
    corr === "undefined" ? "Correlation needs variation on both axes" : "Pearson r = " + corr;
  el("explanation").textContent =
    size +
    " · " +
    relation +
    (cloud ? "" : " · Dashed line marks equality") +
    ". " +
    note[metric] +
    (cloud ? " " + note[xMetric] : "") +
    (buckets.size < points.length ? " Click larger overlapping points to cycle through matches." : "");
}
function spectrum(host) {
  const rows = [...matches].sort(sorters[val("rank")][1]);
  const height = policy.length * 26 + 135;
  const { svg, width } = svgChart(
    host,
    height,
    "Ranked " + unit + " with a row of judgments for each training policy",
  );
  const left = 90,
    right = width - 14,
    dx = (right - left) / rows.length,
    start = 99;
  const bottom = start + policy.length * 26;
  const byRating = rated;
  const tops = rows.map((p) =>
    byRating ? labelCount(p, agree) : Math.max(...policy.map((s) => p.answers[s].words)),
  );
  const ceiling = byRating ? policy.length : Math.max(1, ...tops);
  caption(svg, 0, 20, byRating ? "Agrees" : "Max words", "start");
  caption(svg, 0, 38, byRating ? "0 – " + policy.length : "0 – " + ceiling, "start");
  for (const y of [12, 46, 80]) line(svg, left, y, right, y);
  for (const [i, s] of policy.entries()) {
    const text = title(s).replace(" · ", " ");
    caption(svg, 0, start + i * 26 + 14, text, "start");
  }
  for (const [i, p] of rows.entries()) {
    const x = left + i * dx;
    const group = svgNode(svg, "g");
    const h = (68 * tops[i]) / ceiling;
    svgNode(group, "rect", {
      x,
      y: 80 - h,
      width: Math.max(0.65, dx - 0.3),
      height: h,
      fill: "var(--accent)",
    });
    for (const [j, s] of policy.entries()) {
      const color = byRating ? tone(label(p, s)) : armColor(s);
      const opacity = val("highlight") === "all" || val("highlight") === s ? 1 : 0.22;
      svgNode(group, "rect", {
        x,
        y: start + j * 26,
        width: Math.max(0.65, dx - Math.min(dx * 0.09, 1.5)),
        height: 20,
        fill: color,
        opacity: byRating ? opacity : opacity * (0.2 + (0.8 * p.answers[s].words) / ceiling),
      });
    }
    const rect = svgNode(group, "rect", {
      class: "slice",
      x,
      y: 8,
      width: dx,
      height: bottom - 9,
      fill: "transparent",
      "data-probe": p.key,
    });
    rect.dataset.tip =
      identity(p) +
      " · " +
      p.text +
      "\n" +
      policy
        .map((s) => title(s) + "  " + labelNames[label(p, s)] + " · " + p.answers[s].words + " words")
        .join("\n");
    rect.onclick = () => select(p, null, true);
  }
  const n = Math.min(rows.length, Math.max(2, Math.floor((right - left) / 60)));
  for (let i = 0; i < n; i++) {
    const rank = n === 1 ? 0 : Math.round(((rows.length - 1) * i) / (n - 1));
    caption(svg, left + (rank + 0.5) * dx, bottom + 14, rank + 1);
  }
  if (byRating) legend(el("plotLegend"), labelsDict, tone);
  el("explanation").textContent =
    "Each column is one ranked " +
    (multi ? "sample" : "probe") +
    ". " +
    (byRating
      ? "The upper bars count endorsements. Colors show the label for each policy."
      : "Brightness indicates reply length.") +
    " Select a column to read the responses.";
}
