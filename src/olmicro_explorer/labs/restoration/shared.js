"use strict";
const $ = (id) => document.getElementById(id),
  html = (id, v) => ($(id).innerHTML = v),
  esc = (x) =>
    String(x)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
const pct = (x) => (x * 100).toFixed(1) + "%",
  num = (x) => x.toFixed(2),
  signed = (x, k = 100) =>
    (x >= 0 ? "+" : "−") + Math.abs(k * x).toFixed(k === 1 ? 2 : 1),
  ci = (a, k = 100) =>
    `${signed(a[0], k)}${k === 100 ? " pp" : ""} [${signed(a[1], k)}, ${signed(a[2], k)}]`;
const mean = (x) => x.reduce((a, b) => a + b, 0) / x.length;
const colors = ["#b3a4ff", "#56ceae", "#f48c79", "#eac16d"];
const state = {},
  S = D.summary;
let selected,
  visible = [],
  tab;
function choose(key, label, values) {
  return `<label>${label}<select id="${key}">${Object.entries(values)
    .map(
      ([k, v]) =>
        `<option value="${esc(k)}" ${String(state[key]) === k ? "selected" : ""}>${esc(v)}</option>`,
    )
    .join("")}</select></label>`;
}
function cards(items) {
  html(
    "cards",
    items
      .map(
        ([k, v, d]) => `<div><small>${k}</small><b>${v}</b><p>${d}</p></div>`,
      )
      .join(""),
  );
}
const cell = (x) =>
  `<span class="cell" style="--amt:${pct(x)}">${pct(x)}</span>`;
function table(cols, rows) {
  return `<div class="wrap"><table><thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${rows.map(([k, ...vals]) => `<tr class="${k === state.arm ? "selected" : ""}"><td>${Object.hasOwn(arms, k) ? `<button data-arm="${k}" aria-pressed="${state.arm === k}">${arms[k]}</button>` : k}</td>${vals.map((x) => `<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
const track = (key, x, c = 0) =>
  `<div class="tracks"><span>${key}</span><i><b style="width:${pct(x)};background:${colors[c]}"></b></i><span>${pct(x)}</span></div>`;
function chart(lines, labels, selectable = false) {
  const n = labels.length,
    x = (i) => 48 + (i * 420) / Math.max(1, n - 1),
    y = (v) => 183 - v * 155;
  const ticks = [0, 0.25, 0.5, 0.75, 1]
    .map(
      (t) =>
        `<path d="M40 ${y(t)}H482" stroke="var(--border)"/><text x="34" y="${y(t) + 3}" text-anchor="end">${100 * t}%</text>`,
    )
    .join("");
  const axis = labels
    .map((label, i) =>
      label
        ? `<text x="${x(i)}" y="204" text-anchor="middle">${label}</text>`
        : "",
    )
    .join("");
  const curves = lines
    .map(
      ([label, data], j) =>
        `<polyline points="${data.map((v, i) => x(i) + "," + y(v)).join(" ")}" stroke="${colors[j]}" fill="none" stroke-width="2.5"/>` +
        data
          .map(
            (v, i) =>
              `<circle cx="${x(i)}" cy="${y(v)}" r="${selectable && doses[i] === state.arm ? 6 : n > 40 ? 1.5 : 4}" fill="${colors[j]}" stroke="var(--panel)" ${selectable ? 'data-arm="' + doses[i] + '"' : ""}><title>${label} · ${labels[i]} · ${pct(v)}</title></circle>`,
          )
          .join(""),
    )
    .join("");
  return `<svg class="pathChart" viewBox="0 0 510 220" role="img" aria-label="${lines.map((x) => x[0]).join(", ")}">${ticks}${axis}${curves}</svg><div class="keys">${lines.map(([n], j) => `<span style="color:${colors[j]}">● ${n}</span>`).join("")}</div>`;
}
function list(rows) {
  visible = rows;
  if (!rows.some((r) => r.i === selected)) selected = rows[0]?.i ?? null;
  $("n").textContent = rows.length + " matches";
  html(
    "list",
    rows
      .map(
        (r) =>
          `<button data-idx="${r.i}" aria-pressed="${r.i === selected}"><span>${esc(r.label)}</span><b>${esc(r.value)}</b></button>`,
      )
      .join("") || "<p>No matches. Try another filter.</p>",
  );
  show();
}
function show() {
  html(
    "detail",
    selected === null ? "<p>No matching observations.</p>" : detail(selected),
  );
}
function setup() {
  const go = () => {
    tab = Object.hasOwn(tabs, location.hash.slice(1))
      ? location.hash.slice(1)
      : Object.keys(tabs)[0];
    selected = null;
    html(
      "tabs",
      Object.entries(tabs)
        .map(
          ([k, v]) =>
            `<button data-tab="${k}" aria-pressed="${tab === k}">${v}</button>`,
        )
        .join(""),
    );
    render();
  };
  document.addEventListener("click", (e) => {
    let b = e.target.closest("[data-arm],[data-tab],[data-idx]");
    if (!b) return;
    if (b.dataset.tab) {
      location.hash = b.dataset.tab;
      return;
    }
    if (b.dataset.arm) {
      state.arm = b.dataset.arm;
      render();
      return;
    }
    selected = +b.dataset.idx;
    document
      .querySelectorAll("[data-idx]")
      .forEach((el) =>
        el.setAttribute("aria-pressed", +el.dataset.idx === selected),
      );
    show();
  });
  document.addEventListener("change", (e) => {
    const el = e.target;
    if (el.tagName !== "SELECT") return;
    state[el.id] = el.value;
    render();
    $(el.id)?.focus({ preventScroll: true });
  });
  document.addEventListener("input", (e) => {
    if (e.target.id === "search") {
      state.search = e.target.value;
      filter();
    }
  });
  window.addEventListener("hashchange", go);
  go();
}
