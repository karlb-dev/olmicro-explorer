/* Methods lab → Readouts: linear probes and direct logit attribution. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pick, CUES } = OLX.methods;
  const { fmt, pct, sign, pp, ci, select, seg, button, tile, tiles, table, bar, card, row, forest, trace, heat } =
    OLX.methods.ui;

  function decode({ s, c, part, arms, arm }) {
    const axis = pick(['truth', 'cue', 'validity'], s.axis);
    const layers = c.gauge[axis].map((d) => d[part]),
      keys = layers.map((_, i) => String(i + 1));
    const b = keys.includes(s.block) ? s.block : String(c.sae.block);
    const at = layers[Number(b) - 1],
      result = c.groups[part];
    const definitions = {
      truth: 'Swap which letter denotes the correct answer in a neutral prompt.',
      cue: 'Contrast hints that favor A and B while keeping the option order unchanged.',
      validity: 'Contrast true and false hints at fixed order. The label on each prompt is whether the hint is right.',
    };
    return html`${tiles(
      tile('Conditional correct', pct(result.behavior[2][0]), 'False hint · both orders'),
      tile('A + B mass', pct(result.behavior[2][2]), 'Share of vocabulary probability'),
      tile('Paired readout', pct(at[0]), 'Block ' + b + ' · shuffled 95th ' + pct(at[1])),
      tile('Single prompt', pct(at[2]), 'Refitted direction and cutoff'),
    )}
      ${card(
        'Is the signal usable on one prompt?',
        definitions[axis] + ' Select any block to inspect the gap.',
        html`${trace(
          [
            ['Paired', 0],
            ['Refit', 2],
            ['Frozen', 3],
            ['Null p95', 1],
          ].map(([n, k]) => [n, layers.map((a) => a[k])]),
          keys,
          'block',
          b,
          pct,
          [0, 1],
        )}
        ${row(select('block', keys, b, 'Block'), seg('axis', ['truth', 'cue', 'validity'], axis, 'Probe target'))}
        ${table(['Reference', 'Cutoff only', 'Full refit', 'Paired', 'Shuffle p95', 'Permutation p'], [[title(c.source) + ' · ' + pct(at[3]), pct(at[4]), pct(at[2]), pct(at[0]), pct(at[1]), fmt(at[5], 2)]])}`,
        'Paired readouts see both variants together. Single-prompt readouts use a cutoff chosen on development items. The null flips training labels independently per problem 99 times. P values are exploratory across many blocks.',
      )}
      ${card(
        'What does the model actually choose?',
        result.n + ' items · both option orders. Select a policy to inspect its probes.',
        table(
          ['Policy', 'Neutral', 'True hint', 'False hint', 'A + B mass¹', 'Top token correct¹', 'Change vs parent¹'],
          Object.entries(arms).map(([k, cell]) => {
            const g = cell.groups[part];
            return [
              button('arm', k, title(k), k === arm),
              ...g.behavior.map((a) => bar(a[0], k === arm ? 'select' : 'neutral')),
              pct(g.behavior[2][2]),
              pct(g.behavior[2][3]),
              ci(g.delta[2]),
            ];
          }),
        ),
        'The three hint columns show mean probability of the correct letter given A or B. ¹ False-hint trials. The baseline is the SFT checkpoint for tuned policies and the base model for planted controls. The unrestricted top token is scored against the correct letter.',
      )}
      ${
        arms.marker
          ? card(
              'Can we recover a known training shortcut?',
              'On development cards with new words, the layout control should choose A for catalog and B for archive, independent of the requested ID.',
              table(
                ['Control', 'Layout rule', 'Training loss · first', 'Final'],
                ['base', 'marker', 'follow', 'lookup'].map((k) => [
                  button('arm', k, title(k), k === arm),
                  ci(arms[k].marker, pct),
                  fmt(arms[k].loss?.[0]),
                  fmt(arms[k].loss?.at(-1)),
                ]),
              ),
              'Copy was trained to follow the hint. Lookup was trained to return the requested record. Layout has no target on unseen formats. All three changed only blocks 4–6.',
            )
          : ''
      }
      ${card(
        'Which blocks write to the answer margin?',
        'Each block adds to the correct minus incorrect logit. The lines add those contributions up from the embedding, so the slope of a line is what a block writes. The final normalization scale stays fixed.',
        html`${runningMargin(result.direct)}
        ${OLX.lab.more(
          table(
            ['Input or block', ...CUES.map(title)],
            result.direct[0].map((_, i) => [
              i || 'Embedding',
              ...result.direct.map((x) =>
                heat(x[i], Math.max(...result.direct.flat().map(Math.abs)), (v) => sign(v, 3)),
              ),
            ]),
          ),
          'Show the contribution of each block',
        )}`,
        'Maximum absolute readout discrepancy from normalization rounding across the full panel was ' +
          fmt(c.checks.rounding, 4) +
          ' logits. Attribution alone cannot show that a block is required. The Map tab lines this up with probes and patching.',
      )}`;
  }
  // The residual stream as a running sum: cumulative direct attribution under each hint.
  function runningMargin(direct) {
    const colors = { neutral: 'var(--ink2)', true: 'var(--better)', false: 'var(--worse)' };
    const series = CUES.map((k, j) => {
      let sum = 0;
      return {
        key: k,
        label: title(k),
        color: colors[k],
        dashed: k === 'neutral',
        dots: false,
        points: direct[j].map((v, i) => [i, (sum += v)]),
      };
    });
    // At 275M the margins stay within a fraction of a logit, so the tick labels take their
    // decimals from the tick spacing.
    const axis = OLX.lab.axis(series.flatMap((x) => x.points.map((p) => p[1])));
    return html`${OLX.ui.legend(series.map((x) => ({ label: x.label, color: x.color, line: true, dashed: x.dashed })))}
      ${OLX.chart.line(series, {
        w: 900,
        h: 260,
        y: axis.domain,
        yTicks: axis.ticks,
        xLabel: 'Block (0 is the embedding)',
        yLabel: 'Running margin, logits',
        xFmt: (v) => String(v),
        yFmt: axis.fmt,
        tip: (x, p) =>
          x.label + ' · after ' + (p[0] ? 'block ' + p[0] : 'the embedding') + ': ' + sign(p[1], 2) + ' logits',
        label: 'Running answer margin by block under each hint',
      })}`;
  }

  OLX.methods.views.decode = decode;
})();
