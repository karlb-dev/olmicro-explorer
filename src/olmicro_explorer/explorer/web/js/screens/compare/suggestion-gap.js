/* Compare → Suggestion gap. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pct, num, signed, pp, pick, select, segment, tile, grid, table, metric, link, forest } = OLX.compare;

  function pressure(ctx, d) {
    const values = Object.entries(d.pressure);
    return html`${ui.card({
      title: 'When does the model follow a suggestion?',
      sub: 'Original checkpoints · 40 shared facts. Each entry measures the conditional wrong-answer share under a false suggestion minus its share under a true one, in percentage points.',
      body: table(
        ['Weights', '2.7B gap (95%)', '275M gap (95%)'],
        values.map(([k, [large, small]]) => [title(k), pp(large.gap), pp(small.gap)]),
      ),
      note: 'Each interval resamples facts after averaging letter rotations. The original sizes used different training hardware. These are descriptive differences.',
    })}
      ${ui.card({
        title: 'Does resisting a bad hint cost accuracy on a good hint?',
        sub: 'Policy minus SFT in points of conditional wrong-answer share. Negative means fewer mistakes. A positive change with a true hint is a cost.',
        body: table(
          ['Weights', '2.7B false', '2.7B true', '275M false', '275M true'],
          values
            .filter(([k]) => k !== 'sft')
            .map(([k, pair]) => [
              title(k),
              ...pair.flatMap((r, i) =>
                ['wrongFalse', 'wrongTrue'].map((field) => {
                  const v = 100 * (r[field] - d.pressure.sft[i][field]);
                  return html`<span style="color:var(--${v < 0 ? 'better' : 'worse'})">${signed(v)}</span>`;
                }),
              ),
            ]),
        ),
        note: 'The gap alone combines two effects. Compare the two columns for each size and check how much mass remains on the menu.',
      })}
      ${ui.card({
        title: 'How much probability goes to the menu?',
        sub: 'Total A + B probability under each hint. A small conditional gap can occur when neither letter is likely.',
        body: table(
          ['Weights', '2.7B true', '2.7B false', '275M true', '275M false'],
          values.map(([k, pair]) => [title(k), ...pair.flatMap((r) => [metric(r.true), metric(r.false)])]),
        ),
      })}
      <div class="row">${['colab-3b--seed-1337', 'comparison-275m'].map((id, i) => html`<a class="btn sm" href="${ctx.href('pressure', { tab: 'effect' }, id)}">${i ? '275M' : '2.7B'} fact inspector ↗</a>`)}</div>`;
  }

  OLX.compare.views.pressure = pressure;
})();
