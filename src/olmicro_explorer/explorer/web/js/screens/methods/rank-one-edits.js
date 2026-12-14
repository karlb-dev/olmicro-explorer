/* Methods lab → Rank-one edits: change one fact in the weights. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pick, CUES } = OLX.methods;
  const { fmt, pct, sign, pp, ci, select, seg, button, tile, tiles, table, bar, card, row, forest, trace, heat } =
    OLX.methods.ui;

  function editing({ s, d, size }) {
    const q = d.edits[size];
    if (!q) return ui.empty('No completed edits');
    const pos = pick(['operand', 'final'], s.site),
      j = Number(pos === 'final');
    const edits = ['base', 'push', 'reverse', 'random', 'large'];
    const k = pick(edits, s.dose),
      i = edits.indexOf(k),
      m = q.mean[j][i];
    const labels = ['Unedited', 'Gradient × 0.3', 'Reverse × 0.3', 'Random × 0.3', 'Gradient × 1'];
    const views = ['Target', 'Paraphrase', 'Swapped operands', 'Neighbor', 'Unrelated'];
    const choices = q.cases.map((_, n) => String(n));
    const example = pick(choices, s.equation),
      item = q.examples[Number(example)][j];
    return html`${row(
      seg('site', ['operand', 'final'], pos, 'Edit key'),
      select('dose', edits, k, 'Intervention', (v) => labels[edits.indexOf(v)]),
    )}
      ${tiles(
        tile('Block ' + q.block, '240 sums', 'SFT · seed 2718'),
        tile('Baseline', q.known + ' / 240', 'True sum above target'),
        tile('New answer', pct(m[0][1]), 'Absolute probability'),
        tile('Top token', pct(m[0][5]), 'Counterfactual selected'),
      )}
      ${card(
        'How far does one rank-one change travel?',
        'Use a local gradient of the target versus true logit. Apply the resulting rank-one update at every token of one example and its controls.',
        table(
          ['Input', 'Δ target probability', 'True answer', 'Target − original', 'KL from base'],
          views.map((v, h) => [v, ci(q.changes[j][i][h]), pct(m[h][3]), fmt(m[h][2]), fmt(m[h][4], 5)]),
        ),
        'KL uses the entire vocabulary in nats. On controls the true answer is their own sum. Target and original in the margin always refer to the edited equation. The hook was removed and exact restoration checked after every batch.',
      )}
      ${card(
        'Inspect a counterfactual',
        'Select an equation to check the effect of dose and direction.',
        html`${select('equation', choices, example, 'Edit target', (id) => {
          const [a, b, v, t] = q.cases[Number(id)];
          return a + ' + ' + b + ' = ' + v + ' → ' + t;
        })}
        ${table(
          ['Method', 'Target probability', 'Logit margin'],
          labels.map((label, index) => [label, bar(item[index][0]), fmt(item[index][1])]),
        )}`,
        'These are temporary edits to arithmetic predictions. They do not establish durable changes to stored world knowledge.',
      )}`;
  }

  OLX.methods.views.editing = editing;
})();
