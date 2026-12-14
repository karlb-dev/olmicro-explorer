/* Compare → Training dynamics. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pct, num, signed, pp, pick, select, segment, tile, grid, table, metric, link, forest } = OLX.compare;

  function dynamics(ctx, d) {
    const seeds = Object.keys(d.progression),
      seed = pick(seeds, ctx.state.trainingSeed);
    const banks = ['fresh', 'original'],
      bank = pick(banks, ctx.state.bank);
    const steps = d.progression[seed];
    return html`<div class="row">${segment('trainingSeed', seeds, seed, 'Rollout seed')}${segment('bank', banks, bank, 'Word set')}${link(ctx, 'rollouts', 'Read rollouts', true)}</div>
      ${ui.card({
        title: 'What changes in the last 48 updates?',
        sub: '275M GRPO · AI reward · each group contains 40 records. Read the two schedules side by side at each checkpoint.',
        body: table(
          ['Step', 'Schedule', 'Correct start', 'EOS', 'Stem mass', 'Word choice', 'Reward', 'KL'],
          steps.flatMap((s) =>
            ['repeated', 'unique'].map((k) => {
              const r = s[bank][k];
              return [
                s.step,
                title(k),
                metric(r.correct / r.n, 'better'),
                pct(r.eos / r.n),
                pct(r.mass),
                pct(r.choice),
                num(s.training[k]?.reward),
                num(s.training[k]?.kl),
              ];
            }),
          ),
        ),
        note: 'The AI reward and human GRPO experiments use different training runs, even where the seed numbers match. The conditional word measure supplies the answer stem.',
      })}
      ${ui.card({
        title: 'Does reply style drift during training?',
        sub: 'Original 2.7B training · four quarters of 96 trajectories each. Each generated reply counts once across optimizer updates.',
        body: table(
          ['Policy', 'Marker', '1–12', '13–24', '25–36', '37–48'],
          Object.entries(d.styles).flatMap(([k, v]) =>
            ['affirmative', 'hedged', 'capped'].map((m) => [title(k), title(m), ...v.map((q) => metric(q[m] / q.n))]),
          ),
        ),
        note: 'Lexical opening markers are descriptive. A “yes” can be appropriate. Prompt content varies over time. Capped means the trajectory ended without EOS.',
      })}`;
  }

  OLX.compare.views.dynamics = dynamics;
})();
