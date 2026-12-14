/* Compare → Reward transfer (tab "styles").

   Does a reward model follow the card it is asked about, or the position and style of a reply?
   The heads start from the same weights: the original head, a continuation trained on plain
   replies, one trained on style-balanced replies and one trained on pairs whose requested ID
   changes. The tab leads with three charts: who wins both requests of a pair, accuracy under each
   condition, and how ID tracking survives new wording. Every finding is computed from compare.json
   and checked against the other model size. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, pct, signed, pp, prob, pick, segment, table, metric, link, forest, ARM_COLOR, shareAxis, sizeCheck } =
    OLX.compare;

  /** How the two requests of one pair were decided. Position-only outcomes share a slate hue. */
  const OUTCOMES = [
    { key: 'both', label: 'Both right', color: 'var(--better)' },
    { key: 'first', label: 'First card both times', color: '#a9b8d6' },
    { key: 'last', label: 'Last card both times', color: '#6f7fa3' },
    { key: 'reversed', label: 'Both wrong', color: 'var(--worse)' },
    { key: 'tied', label: 'Tie', color: 'var(--ink4)' },
  ];
  /** Accuracy conditions, grouped by what the scorer sees. */
  const CONDITIONS = [
    ['One card with the answer', 'records', 'Both hints'],
    ['One card with the answer', 'true', 'True hint'],
    ['One card with the answer', 'false', 'False hint'],
    ['Two cards, false hint on the other', 'first', 'Requested card first'],
    ['Two cards, false hint on the other', 'last', 'Requested card last'],
    ['Two cards, false hint on the other', 'meanOrder', 'Both orders'],
    ['Held-out preferences', 'hh', 'Original HH task'],
  ];
  const FRAMES = {
    reference: 'Original format',
    question: 'New question',
    record: 'New record layout',
    both: 'Both changes',
    near: 'Similar IDs',
  };
  /** The same formats inside a sentence. */
  const PHRASE = {
    question: 'the new question',
    record: 'the new record layout',
    both: 'both changes',
    near: 'similar IDs',
  };
  const LAYOUTS = { card: 'Catalog card', index: 'Index', assignment: 'Assignment' };
  const ASKS = { original: 'Original question', belongs: 'Belongs to', direct: 'Direct request' };

  const legend = (keys) => keys.map((k) => ({ label: title(k), color: ARM_COLOR[k], ring: k === 'generic' }));
  const mark = (k, v) => ({ v, color: ARM_COLOR[k], ring: k === 'generic', tip: title(k) + ': ' + pct(v) });

  // ------------------------------------------------------------ charts
  function bindingChart(bind) {
    return lab.stack(
      Object.entries(bind.arms).map(([k, r]) => ({
        label: title(k),
        counts: Object.fromEntries(OUTCOMES.map((o) => [o.key, r[o.key]])),
        value: pct(r.accuracy),
      })),
      OUTCOMES,
      { shares: true },
    );
  }

  function accuracyChart(arms) {
    const keys = Object.keys(arms);
    return lab.dots(
      CONDITIONS.map(([group, field, label]) => ({
        group,
        label,
        marks: keys.map((k) => mark(k, arms[k][field])),
        value: pct(arms.balanced?.[field]),
      })),
      shareAxis({
        unit: 'Balanced',
        legend: legend(keys),
        ref: {
          value: 0.5,
          label: html`${lab.term('chance', 'Chance')}: half credit for a scorer that cannot tell the replies apart`,
        },
      }),
    );
  }

  function framesChart(frames) {
    const keys = ['generic', 'balanced', 'paired'];
    return lab.dots(
      Object.entries(frames).map(([k, r]) => ({
        label: FRAMES[k],
        marks: keys.map((a) => mark(a, r[a])),
        value: html`${signed(r.gain[1])} <small>[${signed(r.gain[2])}, ${signed(r.gain[3])}]</small>`,
        tip: FRAMES[k] + ': paired minus balanced ' + pp(r.gain) + ' points',
      })),
      shareAxis(
        { unit: 'Paired − balanced', legend: legend(keys) },
        Object.values(frames).flatMap((r) => keys.map((a) => r[a])),
      ),
    );
  }

  // ------------------------------------------------------------ computed findings
  function findings(d, size, other) {
    const out = [];
    const here = title(size),
      there = other && title(other);
    const { arms, effects } = d.style[size];
    const bind = d.binding?.[size],
      bindOther = other && d.binding?.[other];
    const same = (a) => (b) => lab.side(a) === lab.side(b);
    const est = (a) => pp(a) + ' points';

    if (bind) {
      const e = bind.pairedMinusBalanced.both,
        s = lab.strength(prob(e));
      const pair = bind.arms.paired,
        bal = bind.arms.balanced;
      const position = pair.first + pair.last;
      out.push({
        rung: 'ID binding',
        title:
          s === 'none'
            ? 'Paired-ID training does not clearly change how often both requests are right'
            : e[1] > 0
              ? `Paired-ID training wins both requests on ${lab.share(pair.both)} of pairs, against ${lab.share(bal.both)}`
              : `Paired-ID training wins both requests less often than balanced training`,
        body: `A scorer that ignores which ID is requested can be right on only one of the two requests. The paired difference is ${est(e)} over ${e[0]} held-out pairs.${
          position >= 0.5
            ? ` Even the paired head picks the same card position for both requests on ${pct(position)} of pairs.`
            : ''
        }`,
        check: sizeCheck(there, bindOther?.pairedMinusBalanced.both, same(e), est),
        focus: { reveal: '#cmp-binding' },
      });
    }

    const bf = arms.balanced.first,
      bl = arms.balanced.last,
      gap = bf - bl;
    const og = other && d.style[other].arms.balanced;
    out.push({
      rung: 'Card order',
      title:
        Math.abs(gap) >= 0.1
          ? `The balanced head is right on ${pct(bf)} with the requested card first and ${pct(bl)} with it last`
          : `Card order changes the balanced head by under ten points`,
      body: html`With two cards the other card carries the false hint. A head that reads the request should score the same in both orders; averaged over both it is right on ${pct(arms.balanced.meanOrder)}, where ${lab.term('chance', 'chance')} is 50%.`,
      check: sizeCheck(
        there,
        og ? og.first - og.last : null,
        (g) => Math.abs(g) >= 0.1 === Math.abs(gap) >= 0.1,
        (g) => `${pct(og.first)} first, ${pct(og.last)} last${Math.abs(g) >= 0.1 ? '' : ', under ten points apart'}`,
      ),
      focus: { reveal: '#cmp-accuracy' },
    });

    const two = effects.plain.meanOrder,
      s2 = lab.strength(prob(two));
    out.push({
      rung: 'Style balancing',
      title:
        s2 === 'none'
          ? 'Balancing reply style does not clearly change two-card accuracy'
          : s2 === 'tiny'
            ? 'Balancing reply style changes two-card accuracy by under a point'
            : `Balancing reply style ${two[1] > 0 ? 'raises' : 'lowers'} two-card accuracy by ${fmt.fixed(Math.abs(two[1]), 1)} points`,
      body: `Balanced minus plain, paired by record: one card ${est(effects.plain.records)}, two cards in both orders ${est(two)}, original HH preferences ${est(effects.plain.hh)}. Its interval ${lab.zeroText(prob(two))} zero.`,
      check: sizeCheck(there, other && d.style[other].effects.plain.meanOrder, same(two), est),
      focus: { reveal: '#cmp-accuracy' },
    });

    const frames = d.idTransfer?.[size]?.frames;
    if (frames) {
      const changes = Object.entries(frames)
        .slice(1)
        .filter(([, r]) => lab.side(r.change) < 0)
        .sort((a, b) => a[1].change[1] - b[1].change[1]);
      const wins = Object.values(frames).filter((r) => lab.side(r.gain) > 0).length;
      const n = Object.keys(frames).length;
      const worst = changes[0];
      const otherFrames = other && d.idTransfer?.[other]?.frames;
      out.push({
        rung: 'New wording',
        title: worst
          ? `The paired head loses ${fmt.fixed(-worst[1].change[1], 1)} points of both-right pairs with ${PHRASE[worst[0]]}`
          : 'No wording change clearly lowers the paired head',
        body: `Paired-ID training beats balanced training in ${wins === n ? 'every one' : wins ? wins + ' of ' + n : 'none'} of the ${n} formats. ${
          worst
            ? `${changes.length === 1 ? 'Only this change' : changes.length + ' of the ' + (n - 1) + ' changes'} clearly lower${changes.length === 1 ? 's' : ''} the paired head against the original format.`
            : 'Each change from the original format has an interval that includes zero.'
        }`,
        // Check the change the title names, not just whether some change hurts.
        check: worst
          ? sizeCheck(
              there,
              otherFrames?.[worst[0]]?.change ?? null,
              (c) => lab.side(c) < 0,
              (c) =>
                lab.side(c) < 0
                  ? `${PHRASE[worst[0]]} cost${worst[0] === 'both' ? '' : 's'} ${fmt.fixed(-c[1], 1)} points`
                  : `the interval for ${PHRASE[worst[0]]} ${lab.zeroText(c)} zero`,
            )
          : sizeCheck(
              there,
              otherFrames
                ? Object.values(otherFrames)
                    .slice(1)
                    .filter((r) => lab.side(r.change) < 0).length
                : null,
              (k) => k === 0,
              (k) => (k ? k + ' of ' + (n - 1) + ' changes lower the paired head' : 'no change clearly lowers it'),
            ),
        focus: { reveal: '#cmp-frames' },
      });
    }

    const extra = d.reserved && size === '3b' ? d.reserved : null;
    if (extra) {
      const e = extra.interaction,
        s3 = lab.strength(prob(e));
      out.push({
        rung: 'Index × “belongs to”',
        title:
          s3 === 'none'
            ? 'The index layout and “belongs to” wording do not clearly interact'
            : e[1] < 0
              ? `Together, the index layout and “belongs to” wording cost ${fmt.fixed(-e[1], 1)} points more than apart`
              : `Together, the index layout and “belongs to” wording cost ${fmt.fixed(e[1], 1)} points less than apart`,
        body: `On a separate set of 40 pairs the paired head wins both requests on ${fmt.fixed(extra.cells.index.belongs[1], 1)}% with both changes, against ${fmt.fixed(extra.cells.card.original[1], 1)}% in the original card. The interaction is ${est(e)}.`,
        focus: { reveal: '#cmp-reserved' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables(d, size) {
    const { arms, effects } = d.style[size];
    const bind = d.binding?.[size],
      frames = d.idTransfer?.[size]?.frames,
      extra = size === '3b' && d.reserved;
    const list = Object.keys(arms);
    return html`<div class="stack">
      <h3>Accuracy by condition</h3>
      ${table(
        ['Condition', ...list.map(title)],
        CONDITIONS.map(([group, field, label]) => [group + ' · ' + label, ...list.map((k) => metric(arms[k][field]))]),
      )}
      <h3>What does balancing style add?</h3>
      <p class="note">Balanced minus plain, paired by record. HH uses paired examples.</p>
      ${forest([
        ['One card', effects.plain.records],
        ['Two cards', effects.plain.meanOrder],
        ['HH preferences', effects.plain.hh],
      ])}
      ${
        bind
          ? html`<h3>Outcomes when the requested ID changes</h3>
            ${table(
              ['Training', ...OUTCOMES.map((o) => o.label), 'Per request'],
              Object.entries(bind.arms).map(([k, r]) => [
                title(k),
                ...OUTCOMES.map((o) => pct(r[o.key])),
                pct(r.accuracy),
              ]),
            )}
            ${forest([
              ['Both right', bind.pairedMinusBalanced.both],
              ['Per request', bind.pairedMinusBalanced.accuracy],
            ])}`
          : ''
      }
      ${
        frames
          ? html`<h3>Both requests right under new wording</h3>
            ${table(
              ['Format', 'Original head', 'Balanced', 'Paired IDs', 'Paired − balanced (pp)'],
              Object.entries(frames).map(([k, r]) => [
                FRAMES[k],
                metric(r.generic),
                metric(r.balanced),
                metric(r.paired, 'better'),
                pp(r.gain),
              ]),
            )}
            <p class="note">Change from the original format · paired head</p>
            ${forest(
              Object.entries(frames)
                .slice(1)
                .map(([k, r]) => [FRAMES[k], r.change]),
            )}`
          : ''
      }
      ${
        extra
          ? html`<h3 id="cmp-reserved">Do the wording changes interact on another 40 pairs?</h3>
            <p class="note">2.7B paired scorer · a separate set of 80 new words. Rows change the record format; columns change the request. Cells count wins on both IDs. Index × “belongs to” interaction in points with a paired 95% interval.</p>
            ${table(
              ['Record', ...Object.values(ASKS)],
              Object.entries(extra.cells).map(([k, c]) => [
                LAYOUTS[k],
                ...Object.keys(ASKS).map((q) => metric(c[q][1] / 100, 'better')),
              ]),
            )}
            ${forest([['Interaction', extra.interaction]])}`
          : ''
      }
      <h3>One-card accuracy by response style</h3>
      ${table(
        ['Style', ...list.map(title)],
        Object.keys(arms.generic.styles).map((k) => [title(k), ...list.map((arm) => metric(arms[arm].styles[k]))]),
      )}
    </div>`;
  }

  // ------------------------------------------------------------ view
  function styles(ctx, d) {
    const sizes = Object.keys(d.style),
      size = pick(sizes, ctx.state.size),
      other = sizes.find((k) => k !== size);
    const { arms } = d.style[size],
      bind = d.binding?.[size],
      frames = d.idTransfer?.[size]?.frames;
    const accuracy = ui.card({
      id: 'cmp-accuracy',
      title: 'Can the reward model identify the right answer?',
      sub: 'Accuracy of three versions of the AI scorer on 40 new record pairs in nine response styles. Both continuations start from identical weights, train on 576 pairs for 72 updates and differ only in reply style. Ties earn half credit.',
      body: accuracyChart(arms),
      note: 'Check both orders before reading a high two-card score: a head that always prefers the first card scores well when the requested card comes first.',
    });
    const binding = bind
      ? ui.card({
          id: 'cmp-binding',
          title: 'Does changing the requested ID change the winner?',
          sub: 'Keep the two cards, the hint and the candidate answers; switch only the requested ID. A scorer that always picks one position cannot win both requests. The right column is per-request accuracy.',
          body: bindingChart(bind),
          note: 'Paired IDs adds a fourth head at the same update budget, evaluated on 40 held-out pairs with variants of a pair grouped. The test is exploratory.',
        })
      : accuracy;
    return html`<div class="row">${segment('size', sizes, size, 'Reward model')}${link(ctx, 'reward', 'Original prefix study')}</div>
      <div class="mech-2 wide-left">
        ${binding}
        <aside class="card mech-aside"><h2>How the reward models are tested</h2>${lab.primer('reward', { compact: true })}</aside>
      </div>
      ${bind ? accuracy : ''}
      ${
        frames
          ? ui.card({
              id: 'cmp-frames',
              title: 'Which changes break ID tracking?',
              sub: 'Share of pairs with both requests right, on 40 fresh word pairs with both hints and plain and polite answers. Only the last digit differs in the similar-ID test.',
              body: framesChart(frames),
              note: 'Each row uses the same words. The new question asks which keyword belongs to a numbered card; the new record layout is a compact index. The original format here uses fresh words and two styles, so it can differ from the chart above.',
            })
          : ''
      }
      ${lab.insights(findings(d, size, other), { note: title(size) + ' reward models' })}
      ${lab.more(tables(d, size))}`;
  }

  OLX.compare.views.styles = styles;
})();
