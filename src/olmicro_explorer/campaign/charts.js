const options = (keys, labels) =>
  Object.fromEntries(keys.map((key, i) => [key, labels[i]]));
const searchBox = () =>
  `<label>Search<input id="search" type="search" value="${esc(state.search || "")}" placeholder="Filter cases…"></label>`;
const fmt = (x, n = 3) => Number(x).toFixed(n);
const point = (x, n = 1) =>
  (x >= 0 ? "+" : "−") + fmt(100 * Math.abs(x), n) + " pp";
const range = (a, unit = true) =>
  (unit ? point(a[0]) : signed(a[0], 1)) +
  " [" +
  a
    .slice(1)
    .map((x) => (unit ? fmt(100 * x, 1) : fmt(x, 3)))
    .join(", ") +
  "]";
const shade = (x, k = 0.75) =>
  `background:rgba(${x >= 0 ? "72,216,176" : "244,129,108"},${0.065 + Math.min(1, Math.abs(x)) * k})`;
function deltaBar(label, v, limit = 1, asPct = false) {
  const w = Math.min(50, (Math.abs(v) * 50) / limit);
  return `<div class="barline"><span>${label}</span><i><em style="background:${v < 0 ? colors[2] : colors[1]};width:${w}%;left:${v < 0 ? 50 - w : 50}%"></em></i><b>${asPct ? point(v) : fmt(v)}</b></div>`;
}
function heading(name, subtitle) {
  return `<h2>${name}</h2><p>${subtitle}</p>`;
}
function plot(lines, labels, domain = [0, 1], percent = true) {
  const [lo, hi] = domain,
    x = (i) => 53 + (i * 430) / Math.max(1, labels.length - 1),
    y = (v) => 187 - ((v - lo) * 162) / (hi - lo);
  const pretty = (v) => (percent ? Math.round(v * 100) + "%" : fmt(v, 2));
  const marks = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * i) / 4)
    .map(
      (v) =>
        `<path d="M51 ${y(v)}H484" stroke="var(--border)"/><text x="46" y="${y(v) + 4}" text-anchor="end">${pretty(v)}</text>`,
    )
    .join("");
  return `<svg viewBox="0 0 514 218" class="pathChart" aria-label="${lines.map((l) => l[0]).join(", ")}" role="img">${marks}${lo < 0 && hi > 0 ? `<path d="M51 ${y(0)}H484" stroke="var(--soft)"/>` : ""}
 ${labels.map((l, i) => `<text x="${x(i)}" y="207" text-anchor="middle">${l}</text>`).join("")}
 ${lines.map(([label, vs], j) => `<polyline points="${vs.map((v, i) => x(i) + "," + y(v)).join(" ")}" fill="none" stroke="${colors[j]}" stroke-width="2.5"/>` + vs.map((v, i) => `<circle cx="${x(i)}" cy="${y(v)}" r="${labels.length > 40 ? 1.7 : 4}" fill="${colors[j]}"><title>${label} · ${labels[i] || i + 1} · ${pretty(v)}</title></circle>`).join("")).join("")}</svg><div class="keys">${lines.map(([l], i) => `<span style="color:${colors[i]}">● ${l}</span>`).join("")}</div>`;
}
const metricCell = (x, format = fmt) =>
  `<span class="delta" style="color:${x > 0 ? colors[1] : x < 0 ? colors[2] : "inherit"}">${format(x)}</span>`;
const meanOf = (rows, key) => mean(rows.map((r) => +r[key]));
const terms = (x, q) => x.toLowerCase().includes(q.toLowerCase().trim());
function limitPicker(key, name, labels) {
  return choose(
    key,
    name,
    Object.fromEntries(labels.map((v, i) => [String(i), v])),
  );
}
