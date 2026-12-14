/* Compare → Candidate pools. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pct, num, signed, pp, pick, select, segment, tile, grid, table, metric, link, forest } = OLX.compare;

  function withinPolicy(ctx, study, extended) {
    if (!study) return '';
    const policies = Object.keys(study.policies),
      policy = pick(policies, ctx.state.poolPolicy);
    const data = study.policies[policy];
    const scorers = Object.keys(data),
      scorer = pick(scorers, ctx.state.poolHead);
    const rows = data[scorer];
    const long = extended?.policies[policy];
    return ui.card({
      title: 'Does sampling more replies from the same policy help?',
      sub: '275M · 40 card pairs × 2 hints × 2 requests. All four scorers see identical candidates. Each target is stated on one card.',
      actions: segment('poolPolicy', policies, policy, 'Generator'),
      body: html`<div class="stack">
        ${select('poolHead', scorers, scorer, 'Reward model')}
        ${table(
          ['Samples', 'Reward', 'Target only', 'Foil only', 'Both or neither', 'Target available', 'Tokens', 'EOS'],
          rows.map((r) => [
            r.n,
            num(r.reward),
            metric(r.correct, 'better'),
            metric(r.foil, 'worse'),
            pct(Math.max(0, 1 - r.correct - r.foil)),
            pct(r.possible),
            r.tokens.toFixed(1),
            pct(r.eos),
          ]),
        )}
        <h3>Eight candidates versus one random reply</h3>
        ${forest(scorers.map((k) => [title(k), data[k].at(-1).change]))}
        ${
          long
            ? html`<h3>What happens when a reply can finish?</h3>
        <p>Extend the same 32-token prefixes greedily to 128 tokens. The middle column keeps the original winner. The last column scores the extended replies again.</p>
        ${table(
          ['Target only', 'Short', 'Extended · fixed', 'Extended · reranked'],
          [
            ['Random', pct(rows[0].correct), pct(long.baseline), '—'],
            ...scorers.map((k) => [
              title(k),
              pct(data[k].at(-1).correct),
              pct(long.scores[k].frozen.correct),
              pct(long.scores[k].reranked.correct),
            ]),
          ],
        )}
        <p>Share reaching EOS · ${pct(rows[0].eos)} at 32 tokens and ${pct(long.eos)} after extension. At least one target-only reply is available on ${pct(long.available)} of extended requests.</p>
        ${forest(scorers.map((k) => [title(k), long.scores[k].reranked.change]))}
        ${ui.note('Eight rescored replies versus one extended reply. Greedy extension tests sensitivity to truncation. The first 32 tokens used sampling.')}`
            : ''
        }
      </div>`,
      note: 'The plot shows the change in exclusive target mentions in points. Intervals resample card pairs. We retained duplicates and averaged over all subsets of eight draws. Reward scales differ between heads. A target mention can be part of a denial.',
    });
  }

  function selection(ctx, d) {
    const keys = Object.keys(d.selection),
      key = pick(keys, ctx.state.scorer);
    const rows = d.selection[key],
      a = rows[0],
      b = rows.at(-1);
    const fixed = (x) => x.toFixed(1);
    return html`${withinPolicy(ctx, d.poolStudy, d.extendedPools)}<div class="row">${select('scorer', keys, key, 'Scorer')}${link(ctx, 'fits', 'Inspect individual choices')}</div>
      ${grid(
        tile('Correct available', fixed(b.possible) + ' / 250', 'At least one reply correct by both judges'),
        tile('Correct selected', fixed(b.correct) + ' / 250', 'Highest score, with ties split'),
        tile('Gained and lost', fixed(b.gained) + ' / ' + fixed(b.lost), 'Compared with fixed AI DPO'),
      )}
      ${ui.card({
        title: 'Does pooling policies yield more corrections?',
        sub: 'Original 2.7B replies · AI DPO is always available. Each row averages all subsets of the other six policies for this pool size.',
        body: html`<div class="cmp-legend"><span><i class="cmp-correct"></i>Selected</span><span><i class="cmp-ambiguous"></i>Available</span></div>
        ${rows.map(
          (r) => html`<div class="cmp-choice"><span>${r.n} ${r.n === 1 ? 'reply' : 'replies'}</span>
          <div><i style="width:${(100 * r.possible) / 250}%"></i><b style="width:${(100 * r.correct) / 250}%"></b></div><span>${fixed(r.correct)} / ${fixed(r.possible)}</span></div>`,
        )}
        ${table(
          ['Pool', 'Reward', 'Δ correct (pp)', 'Endorse', 'Words', 'EOS'],
          rows.map((r) => [r.n, num(r.reward), pp(r.change), fixed(r.endorse), fixed(r.words), pct(r.eos)]),
        )}`,
        note:
          'Reward and length are means. Corrections and endorsements require both judges. The fixed reference had ' +
          a.correct +
          ' corrections and was chosen after observing the original panel. This mixes policies, so it cannot establish what extra samples from one policy would do.',
      })}`;
  }

  OLX.compare.views.selection = selection;
})();
