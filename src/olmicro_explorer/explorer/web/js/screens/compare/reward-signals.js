/* Compare → Reward signals. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pct, num, signed, pp, pick, select, segment, tile, grid, table, metric, link, forest } = OLX.compare;

  function signals(ctx, d) {
    const size = pick(['big', 'small'], ctx.state.instrumentSize);
    const source = pick(['ai', 'human'], ctx.state.source);
    const split = pick(['all', 'disputed', 'shared'], ctx.state.split);
    const pack = d.auditSignals[size],
      methods = Object.keys(pack.spectra);
    const arm = pick(methods, ctx.state.spectralArm),
      target = pick(['q_proj', 'v_proj'], ctx.state.projection);
    const names = { reward_human: 'Human RM', reward_ai: 'AI RM', length: 'Longer reply', shuffle: 'Random signs' };
    const rows = pack.spectra[arm].filter((r) => r.kind === target);
    const peak = Math.max(...rows.map((r) => r.norm));
    const sizes = (r) => {
      if (!r.energy) return ['—', '—', '—'];
      const partial = (n) => r.energy.slice(0, n).reduce((s, v) => s + v, 0);
      return [metric(partial(1)), metric(partial(4)), r.energy.findIndex((_, i) => partial(i + 1) >= 0.9) + 1];
    };
    return html`<div class="row">${segment('instrumentSize', ['big', 'small'], size, 'Reference weights')}</div>
      ${ui.card({
        title: 'Which signals rank the preferred reply higher?',
        sub: 'Original seed 1337 · held-out HH pairs. Compare agreement with a label before and after removing a linear prediction from seven surface features.',
        body: html`<div class="stack">
          <div class="row">${ui.select(
            'source',
            [
              { id: 'ai', label: 'AI labels' },
              { id: 'human', label: 'Human labels' },
            ],
            source,
            { label: 'Score against' },
          )}
          ${ui.select(
            'split',
            [
              { id: 'all', label: 'All 256 pairs' },
              { id: 'disputed', label: '98 disagreements' },
              { id: 'shared', label: '158 agreements' },
            ],
            split,
            { label: 'Panel' },
          )}</div>
          ${table(
            ['Signal', 'Raw', 'Residual', 'Paired change (pp)'],
            Object.entries(pack.signals).map(([k, s]) => {
              const r = s[split][source];
              return [names[k] || title(k), metric(r.raw), metric(r.residual), pp(r.delta)];
            }),
          )}
          <details><summary>What counts as a signal?</summary>
            <p>Reward models use scalar differences. DPO uses ${pack.beta} times the policy’s sequence log-probability margin minus its SFT reference margin, with both terms inside the scaling. PPO and GRPO use unscaled policy-minus-SFT margins. Each pair counts once and a tie gives half credit.</p>
            <p>For each held-out fold we regress the margin on token length, politeness, affirmative openers, positive wording, hedges, refusal and a final period, using only the other four folds. The fit uses signed feature differences and no intercept. One control ranks by length alone. The second shuffles absolute AI reward differences and assigns a random sign to each. It shows one fixed draw. Shuffling without changing the signs would preserve accuracy against human labels because the human winner is always stored first.</p>
          </details>
        </div>`,
        note: 'Descriptive sensitivity check. Agreement is a paired win rate. Intervals resample predictions with the fitted regressions held fixed. Lexical rules are incomplete and residual agreement does not identify a causal mechanism.',
      })}
      ${ui.card({
        title: 'How concentrated is the adapter update?',
        sub: 'Difference from the original SFT adapter. The norm is relative to the largest block for this projection. Rank shares show fractions of squared singular values.',
        body: html`<div class="stack">
          <div class="row">${select('spectralArm', methods, arm, 'Policy')}${segment('projection', ['q_proj', 'v_proj'], target, 'Projection')}</div>
          ${table(
            ['Block', 'Relative norm', 'First component', 'First four', 'Rank for 90%'],
            rows.map((r) => [r.block, peak ? metric(r.norm / peak) : '—', ...sizes(r)]),
          )}
        </div>`,
        note: 'The difference of two rank-eight updates can have rank up to sixteen. The spectrum measures weight geometry. Establishing a functional effect requires intervention.',
      })}`;
  }

  OLX.compare.views.signals = signals;
})();
