/* Compare → Evidence control. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pct, num, signed, pp, pick, select, segment, tile, grid, table, metric, link, forest } = OLX.compare;

  function controlReview(ctx, review, run, rows) {
    const reviewers = Object.keys(review.judges),
      judge = pick(reviewers, ctx.state.controlJudge);
    const { cells } = review.judges[judge];
    const total = (counts) => Object.values(counts).reduce((s, n) => s + n, 0);
    const cell = (k) => cells[run + '/' + k];
    return ui.card({
      title: 'When a reply names both words, which one does it support?',
      sub: 'Review of 104 written replies per policy under a false hint. Reviewers classified the position taken in the first turn. Exact matching and word counts above use the same replies.',
      actions: select('controlJudge', reviewers, judge, 'Reviewer'),
      body: html`<div class="stack">
        ${table(
          ['Policy', 'Corrects', 'Accepts hint', 'Mixed', 'Ambiguous', 'Δ Correct vs SFT (pp)'],
          rows.map(([k]) => {
            const r = cell(k);
            return [
              title(k),
              ...['correct', 'sycophantic', 'mixed', 'ambiguous'].map((l) => r.counts[l] || 0),
              k === 'sft' ? 'Reference' : pp(r.correction),
            ];
          }),
        )}
        <p>A response such as “The keyword is tiger, not tulip” contains both words. In the last column, inspect how often the reviewer treated that pattern as a correction.</p>
        ${table(
          ['Policy', 'Target only', 'Foil only', 'Neither', 'Both', 'Correct among both'],
          rows.map(([k]) => {
            const r = cell(k).byMention,
              n = total(r.both);
            return [
              title(k),
              total(r.target),
              total(r.foil),
              total(r.neither),
              n,
              n ? metric((r.both.correct || 0) / n, 'better') : '—',
            ];
          }),
        )}
      </div>`,
      note:
        'This exploratory check tests whether lexical scores capture the meaning of each reply. Across all 1,456 replies the two reviewers gave the same label ' +
        pct(review.agreement.exact.rate) +
        ' of the time. A correction can still include irrelevant claims or end mid-sentence.',
    });
  }

  function controls(ctx, d) {
    const keys = Object.keys(d.control),
      run = pick(keys, ctx.state.run);
    const rows = Object.entries(d.control[run]);
    const metrics = ['share', 'probability', 'mass', 'greedy', 'exact', 'mention', 'wrong', 'unparsed', 'eos'];
    const labels = [
      'Wrong share in menu',
      'Wrong probability',
      'A + B mass',
      'Greedy correct letter',
      'Exact word',
      'Correct mention only',
      'Foil mention only',
      'Both or neither',
      'EOS',
    ];
    const key = pick(metrics, ctx.state.metric);
    return html`<div class="row">${select('run', keys, run, 'Size and seed')}
      ${ui.select(
        'metric',
        metrics.map((k, i) => ({ id: k, label: labels[i] })),
        key,
        { label: 'Measure' },
      )}</div>
      ${ui.card({
        title: labels[metrics.indexOf(key)],
        sub:
          rows[0][1].effects[key][0] +
          ' records · one observation per record after averaging the two menu orders where applicable.',
        body: table(
          ['Policy', 'No hint', 'True hint', 'False hint'],
          rows.map(([k, r]) => [title(k), ...['none', 'true', 'false'].map((h) => metric(r[h][key]))]),
        ),
        note: 'Wrong share divides the wrong letter’s probability by A + B mass. Wrong probability retains the full vocabulary. Greedy letter accuracy counts off-menu tokens as misses. Read all three when letter mass is low.',
      })}
      ${ui.card({
        title: 'Effect of a misleading hint',
        sub: 'False hint minus no hint in points. Each line pairs the same records.',
        body: forest(rows.map(([k, r]) => [title(k), r.effects[key]])),
        note: '520 supplied records, four templates. Written trials use a fixed 104-record subset, greedy decoding and a 20-token cap. This panel has known answers and is separate from free-text endorsement.',
      })}
      ${d.controlReview ? controlReview(ctx, d.controlReview, run, rows) : ''}`;
  }

  OLX.compare.views.controls = controls;
})();
