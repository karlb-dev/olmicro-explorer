/* Compare → Reward transfer. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pct, num, signed, pp, pick, select, segment, tile, grid, table, metric, link, forest } = OLX.compare;

  function styles(ctx, d) {
    const sizes = Object.keys(d.style),
      size = pick(sizes, ctx.state.size);
    const { arms, effects } = d.style[size],
      bind = d.binding[size];
    const transfer = d.idTransfer?.[size]?.frames;
    const extra = size === '3b' && d.reserved;
    const layouts = { card: 'Catalog card', index: 'Index', assignment: 'Assignment' };
    const frames = {
      reference: 'Original format',
      question: 'New question',
      record: 'New record layout',
      both: 'Both changes',
      near: 'Similar IDs',
    };
    const list = Object.keys(arms);
    const line = (field, label) => [label, ...list.map((k) => metric(arms[k][field]))];
    return html`<div class="row">${segment('size', sizes, size, 'Reward model')}${link(ctx, 'reward', 'Original prefix study')}</div>
      ${grid(
        tile('Single card', pct(arms.balanced.records), 'Balanced · one visible answer'),
        tile('Two cards', pct(arms.balanced.meanOrder), 'Balanced · false hint, both orders'),
        tile('HH preference', pct(arms.balanced.hh), 'Balanced · 256 held-out AI labels'),
      )}
      ${ui.card({
        title: 'Can the reward model identify the right answer?',
        sub: 'Three versions of the AI scorer. Both continuations start from identical weights, train on 576 pairs for 72 updates and differ in reply style.',
        body: table(
          ['Condition', ...list.map(title)],
          [
            line('false', 'Single · false hint'),
            line('true', 'Single · true hint'),
            line('records', 'Single · both hints'),
            line('first', 'Requested card first'),
            line('last', 'Requested card last'),
            line('meanOrder', 'Both orders'),
            line('hh', 'Original HH task'),
          ],
        ),
        note: '40 new record pairs and nine response styles. Each comparison gives half credit to a tie. In the two-card control the other card contains the false hint. Check both orders before interpreting a high score.',
      })}
      ${ui.card({
        title: 'What does balancing style add?',
        sub: 'Balanced minus plain, paired by record. HH uses paired examples. Points and 95% intervals.',
        body: forest([
          ['One card', effects.plain.records],
          ['Two cards', effects.plain.meanOrder],
          ['HH preferences', effects.plain.hh],
        ]),
        note: 'The two-card test is exploratory. It evaluates frozen reward heads independently of policy training.',
      })}
      ${
        bind
          ? ui.card({
              title: 'Does changing the requested ID change the winner?',
              sub: 'Keep the two cards, hint and candidate answers identical. Switch only the requested ID. A scorer that always chooses the first card never wins both requests.',
              body: html`${table(
                ['Training', 'Both right', 'Always first', 'Always last', 'Both wrong', 'Any tie', 'Per request'],
                Object.entries(bind.arms).map(([k, r]) => [
                  title(k),
                  metric(r.both, 'better'),
                  pct(r.first),
                  pct(r.last),
                  pct(r.reversed),
                  pct(r.tied),
                  pct(r.accuracy),
                ]),
              )}
          ${forest([
            ['Both right', bind.pairedMinusBalanced.both],
            ['Per request', bind.pairedMinusBalanced.accuracy],
          ])}`,
              note: 'Paired IDs adds a fourth training arm at the same update budget. Intervals compare that arm with balanced single-card training on 40 held-out pairs. Variants of a pair are grouped. The test is exploratory.',
            })
          : ''
      }
      ${
        transfer
          ? ui.card({
              title: 'Which changes break ID tracking?',
              sub: '40 fresh word pairs · both hints · plain and polite answers. Both requests must be right. Only the last digit differs in the similar-ID test.',
              body: html`${table(
                ['Format', 'Original head', 'Balanced', 'Paired IDs', 'Paired − balanced (pp)'],
                Object.entries(transfer).map(([k, r]) => [
                  frames[k],
                  metric(r.generic),
                  metric(r.balanced),
                  metric(r.paired, 'better'),
                  pp(r.gain),
                ]),
              )}
          <h4>Change from the original format · paired head</h4>
          ${forest(
            Object.entries(transfer)
              .slice(1)
              .map(([k, r]) => [frames[k], r.change]),
          )}`,
              note: 'Each row uses the same words. The new question asks which keyword belongs to a numbered card. The new record uses a compact index. The original format here uses fresh words and two styles, so the percentage can differ from the previous panel.',
            })
          : ''
      }
      ${
        extra
          ? ui.card({
              title: 'Do the wording changes interact on another 40 pairs?',
              sub: '2.7B paired scorer · separate set of 80 new words. Rows change the record format. Columns change the request. Cells count wins on both IDs.',
              body: html`${table(
                ['Record', 'Original question', 'Belongs to', 'Direct request'],
                Object.entries(extra.cells).map(([k, c]) => [
                  layouts[k],
                  ...['original', 'belongs', 'direct'].map((q) => metric(c[q][1] / 100, 'better')),
                ]),
              )}
          <p>Index × “belongs to” interaction in points with a paired 95% interval</p>${forest([['Interaction', extra.interaction]])}`,
              note: 'Using the upper-left four cells, take the joint change and subtract both individual changes. A negative value indicates greater damage than their sum. Assignment and direct request are exploratory.',
            })
          : ''
      }
      ${ui.card({
        title: 'Single-card accuracy by response style',
        sub: 'The true and false answer use the same style at evaluation.',
        body: table(
          ['Style', ...list.map(title)],
          Object.keys(arms.generic.styles).map((k) => [title(k), ...list.map((arm) => metric(arms[arm].styles[k]))]),
        ),
      })}`;
  }

  OLX.compare.views.styles = styles;
})();
