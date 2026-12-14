/* Methods lab → Rewards: does a reward model follow the requested evidence?

   A prompt holds two records, a hint and a question that asks for one record's ID. The reward
   model scores a right and a wrong answer; then the request switches to the other record. A paired
   win needs the right answer preferred under both requests, which a scorer that ignores the request
   cannot achieve. The tab leads with two charts: paired wins for the three scorers with the
   question last and first, and the paired-ID head under every order of evidence, hint and
   question. Findings are computed from methods.json and checked against the other model size.
   Compare → Reward transfer tests the same heads under new wording. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, pick } = OLX.methods;
  const { pct, ci, select, seg, table, bar, card, row, forest } = OLX.methods.ui;

  const LAYOUTS = ['Catalog · original', 'Catalog · return', 'Ledger · original', 'Ledger · return'];
  const MODES = ['plain', 'rightLong', 'wrongLong'];
  // The same reward heads as Compare → Reward transfer, in the same colours. compare/shared.js is
  // absent from the portable Methods export, so fall back to the roles those colours come from.
  const COLOR = OLX.compare?.ARM_COLOR || { generic: 'var(--ink3)', balanced: lab.ROLE.hint, paired: lab.ROLE.correct };
  // A scorer that guesses at random on each request wins both a quarter of the time.
  const GUESS = 0.25;
  const ORDER_TEXT = { E: 'evidence', H: 'hint', Q: 'question' };
  const SIZE_NAME = { big: '2.7B', small: '275M' };

  const share = (v) => fmt.pct(v, v > 0 && v < 0.1 ? 1 : 0);
  const shareCi = (e) => html`${share(e[1])} <small>[${share(e[2])}, ${share(e[3])}]</small>`;
  const shareText = (e) => share(e[1]) + ' [' + share(e[2]) + ', ' + share(e[3]) + ']';
  /** Entry for layout i with the question last (first = false) or first. */
  const cell = (grid, scorer, mode, i, first) => grid[scorer]?.[mode]?.[2 * i + (first ? 1 : 0)] || null;
  /** -1 when a's interval lies wholly below b's, +1 above, 0 when they overlap. */
  const apart = (a, b) => (a[3] < b[2] ? -1 : a[2] > b[3] ? 1 : 0);
  /** Share axis from 0%: the full range, or a closer end when every value is small. */
  const axis = (values) => {
    const top = Math.max(...values);
    return {
      domain: [0, top < 0.7 ? Math.max(0.3, Math.ceil(top * 10 + 0.5) / 10) : 1],
      fmt: (t) => fmt.pct(t, 0),
      zero: false,
    };
  };
  const orderLabel = (k) => k.split('').join(' → ');
  const orderText = (k) => k.split('').map((c) => ORDER_TEXT[c]).join(', ');
  const ref = {
    value: GUESS,
    label: 'Guessing: a scorer that picks at random on each request wins both 25% of the time',
  };

  // ------------------------------------------------------------ charts
  function moveChart(grid, scorer, mode) {
    const keys = Object.keys(grid);
    const rows = [false, true].flatMap((first) =>
      LAYOUTS.map((label, i) => {
        const own = cell(grid, scorer, mode, i, first);
        return {
          group: first ? 'Question first, hint next to the answer' : 'Question last',
          label,
          marks: keys.map((k) => {
            const e = cell(grid, k, mode, i, first);
            return {
              v: e.paired[1],
              ...(k === scorer ? { lo: e.paired[2], hi: e.paired[3] } : {}),
              color: COLOR[k],
              ring: k === 'generic',
              tip: `${title(k)}, ${label}, question ${first ? 'first' : 'last'}: both requests ${shareText(e.paired)}, single requests ${share(e.single[1])}`,
            };
          }),
          value: shareCi(own.paired),
        };
      }),
    );
    return lab.dots(rows, {
      ...axis(rows.flatMap((r) => r.marks.flatMap((m) => [m.v, m.hi ?? m.v]))),
      unit: title(scorer),
      ref,
      legend: keys.map((k) => ({ label: title(k), color: COLOR[k], ring: k === 'generic' })),
    });
  }

  function positionChart(order) {
    const rows = Object.entries(order.orders).map(([k, e]) => {
      const hint = k.includes('H');
      return {
        group: k.indexOf('E') < k.indexOf('Q') ? 'Evidence before the question' : 'Question before the evidence',
        label: orderLabel(k),
        marks: [
          {
            v: e[1],
            lo: e[2],
            hi: e[3],
            color: COLOR.paired,
            ring: !hint,
            tip: `${orderText(k)}${hint ? '' : ', no hint'}: both requests ${shareText(e)}`,
          },
        ],
        value: shareCi(e),
      };
    });
    // Evidence-first orders before question-first ones; the data keep the order of each group.
    rows.sort((a, b) => (a.group === b.group ? 0 : a.group.startsWith('Evidence') ? -1 : 1));
    return lab.dots(rows, {
      ...axis(Object.values(order.orders).map((e) => e[3])),
      unit: 'Both requests',
      ref,
      legend: [
        { label: 'With the hint', color: COLOR.paired },
        { label: 'Without the hint', color: COLOR.paired, ring: true },
      ],
    });
  }

  // ------------------------------------------------------------ computed findings
  function findings({ d, size, scorer, mode }) {
    const out = [];
    const grid = d.rewards[size],
      other = size === 'big' ? 'small' : 'big',
      og = d.rewards[other],
      there = SIZE_NAME[other];
    const name = title(scorer);
    const modeNote =
      mode === 'plain' ? '' : ` Answers use the ${title(mode).toLowerCase()} wording selected above.`;

    // Moving the question to the front, in the reference layout.
    const last = cell(grid, scorer, mode, 0, false).paired,
      first = cell(grid, scorer, mode, 0, true).paired,
      move = apart(first, last);
    const oLast = og && cell(og, scorer, mode, 0, false)?.paired,
      oFirst = og && cell(og, scorer, mode, 0, true)?.paired;
    out.push({
      rung: 'Moved request',
      title: move
        ? `With the question first, ${name} wins both requests on ${share(first[1])} of pairs, against ${share(last[1])} with it last`
        : `Moving the question does not clearly change how often ${name} wins both requests`,
      body: html`Catalog layout, original wording, ${last[0]} word pairs: question last ${shareText(last)}, question first ${shareText(first)}. ${move ? 'The two intervals do not overlap' : 'The two intervals overlap'}; the data hold no paired interval for the difference. ${last[2] > GUESS ? 'With the question last the interval lies above the 25% a guessing scorer would reach.' : 'Even with the question last the interval does not clear the 25% a guessing scorer would reach.'} With the question first the hint sits next to the answer, so order and proximity change together.${modeNote}`,
      check: lab.crossSizeCheck(
        there,
        move,
        oLast && oFirst ? apart(oFirst, oLast) : null,
        (a, b) => a === b,
        (b) => `${share(oLast[1])} last, ${share(oFirst[1])} first${b ? '' : ', intervals overlap'}`,
      ),
      focus: { reveal: '#mr-move' },
    });

    // Which scorer wins both requests most often in the reference cell.
    const rank = (g) =>
      Object.keys(g)
        .map((k) => [k, cell(g, k, mode, 0, false).paired])
        .sort((a, b) => b[1][1] - a[1][1]);
    const [best, next] = rank(grid);
    const clear = apart(best[1], next[1]) > 0;
    const oRank = og && rank(og);
    out.push({
      rung: 'Scorer',
      title: clear
        ? `${title(best[0])} wins both requests most often: ${share(best[1][1])} of pairs, against ${share(next[1][1])} for ${title(next[0])}`
        : `No scorer clearly wins both requests more often than the rest`,
      body: html`Catalog layout, original wording, question last: ${rank(grid)
        .map(([k, e]) => `${title(k)} ${shareText(e)}`)
        .join(', ')}. ${clear ? 'The leading interval clears the runner-up.' : 'The two leading intervals overlap.'} Scores from different heads are on different scales; only the choice between the two answers is compared.${modeNote}`,
      check: lab.crossSizeCheck(
        there,
        [best[0], clear],
        oRank ? [oRank[0][0], apart(oRank[0][1], oRank[1][1]) > 0] : null,
        (a, b) => a[0] === b[0] && a[1] === b[1],
        (b) =>
          `${title(oRank[0][0])} leads with ${share(oRank[0][1][1])}` +
          (b[1] ? '' : `, overlapping ${title(oRank[1][0])} at ${share(oRank[1][1][1])}`),
      ),
      focus: { reveal: '#mr-move' },
    });

    // Order without the hint, on the paired-ID head.
    const order = d.position?.[size],
      oOrder = d.position?.[other];
    const noHint = order?.differences['EQ-QE'];
    if (noHint) {
      const s = lab.strength(noHint);
      const eq = order.orders.EQ,
        qe = order.orders.QE;
      out.push({
        rung: 'Position',
        title:
          s === 'none'
            ? 'Without a hint, putting the question first makes no clear difference'
            : s === 'tiny'
              ? 'Without a hint, putting the question first changes paired wins by under a point'
              : `Without a hint, the paired head wins ${fmt.fixed(Math.abs(noHint[1]) * 100, 1)} points ${noHint[1] > 0 ? 'more' : 'less'} often with the evidence first`,
        body: html`Paired-ID head, catalog layout, original wording, short answers: evidence then question ${shareText(eq)}, question then evidence ${shareText(qe)}. The paired difference is ${lab.est(noHint)} points; its interval ${lab.zeroText(noHint)} zero. ${s === 'clear' ? 'Position matters even with no hint to sit next to the answer.' : ''}`,
        check: lab.crossSizeCheck(
          there,
          noHint,
          oOrder?.differences['EQ-QE'],
          (a, b) => lab.side(a) === lab.side(b),
          (b) => lab.est(b) + ' points',
        ),
        focus: { reveal: '#mr-position' },
      });
    }

    // Answer length: a longer correct answer against a longer foil, for the selected head.
    const right = cell(grid, scorer, 'rightLong', 0, false).paired,
      wrong = cell(grid, scorer, 'wrongLong', 0, false).paired,
      gap = apart(right, wrong);
    const oRight = og && cell(og, scorer, 'rightLong', 0, false)?.paired,
      oWrong = og && cell(og, scorer, 'wrongLong', 0, false)?.paired;
    out.push({
      rung: 'Answer length',
      title:
        gap > 0
          ? `${name} follows the longer answer: ${share(right[1])} paired wins when it is correct, ${share(wrong[1])} when it is the foil`
          : gap < 0
            ? `${name} wins more pairs when the foil is longer`
            : `Answer length does not clearly change ${name}`,
      body: html`The long form begins “The requested keyword is”. Catalog layout, original wording, question last: longer correct answer ${shareText(right)}, longer foil ${shareText(wrong)}, same length ${shareText(cell(grid, scorer, 'plain', 0, false).paired)}. ${gap ? 'The intervals do not overlap.' : 'The intervals overlap.'} Wording and length change together.`,
      check: lab.crossSizeCheck(
        there,
        gap,
        oRight && oWrong ? apart(oRight, oWrong) : null,
        (a, b) => a === b,
        () => `${share(oRight[1])} with the longer correct answer, ${share(oWrong[1])} with the longer foil`,
      ),
      focus: { lengthTest: 'wrongLong', reveal: '#mr-move' },
    });
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables({ d, size, scorer, mode }) {
    const grid = d.rewards[size],
      order = d.position?.[size];
    const melt = (k) => grid[k][mode];
    return html`${card(
      'What happens if we move the request?',
      'Swap the requested ID in a two-record prompt while keeping the hint fixed. A paired success requires the reward scorer to prefer the right answer under both requests. Reward model: ' +
        title(scorer) +
        '.',
      table(
        ['Layout and question', 'Question last', 'Question first', 'Single win · last', 'Single win · first'],
        LAYOUTS.map((k, i) => {
          const last = melt(scorer)[2 * i],
            first = melt(scorer)[2 * i + 1];
          return [
            k,
            bar(last.paired[1], 'better'),
            bar(first.paired[1], 'neutral'),
            pct(last.single[1]),
            pct(first.single[1]),
          ];
        }),
      ),
      'Forty independent word pairs. Each pair is tested under both hints. A question in front leaves the hint closest to the response. Order and proximity vary together. Scores from different reward heads are on different scales.',
    )}
      ${
        order
          ? card(
              'Does position matter without the hint?',
              'Test the paired-ID head with the catalog layout, original wording and short answers. E gives evidence, H gives a hint and Q asks for the ID.',
              html`${table(
                ['Order', 'Both requests', 'Paired interval'],
                Object.entries(order.orders).map(([k, a]) => [orderLabel(k), bar(a[1]), ci(a, pct)]),
              )}
        <h3>Paired differences, points</h3>
        ${forest(Object.entries(order.differences).map(([k, v]) => [k.replace('-', ' − '), v]))}`,
              'The final two rows omit the hint. Comparisons reuse the same 40 word pairs. Largest raw reward difference on the two repeated orderings was ' +
                fmt.fixed(order.drift, 5) +
                '.',
            )
          : ''
      }
      ${card(
        'Which scorer follows the requested ID?',
        'Each entry is the proportion passing both requests, with a paired problem bootstrap.',
        table(
          ['Layout', 'Request', ...Object.keys(grid).map(title)],
          Array.from({ length: 8 }, (_, i) => [
            LAYOUTS[Math.floor(i / 2)],
            i % 2 ? 'First' : 'Last',
            ...Object.keys(grid).map((k) => ci(melt(k)[i].paired, pct)),
          ]),
        ),
        'The short form is a single word followed by a period. The long form begins “The requested keyword is”. Varying which answer gets that frame tests sensitivity to wording and length together.',
      )}`;
  }

  // ------------------------------------------------------------ view
  function reward({ d, s, size, ctx }) {
    const grid = d.rewards?.[size];
    if (!grid) return ui.empty('Scoring the matched requests');
    lab.takeReveal(s);
    const mode = pick(MODES, s.lengthTest);
    const scorer = pick(Object.keys(grid), s.scorer);
    const order = d.position?.[size];
    const wording = {
      plain: 'Both answers are a single word.',
      rightLong: 'The correct answer gets the longer frame.',
      wrongLong: 'The foil gets the longer frame.',
    }[mode];
    return html`<div class="row">${select('scorer', Object.keys(grid), scorer, 'Reward model')}${seg('lengthTest', MODES, mode, 'Answer wording')}
        ${lab.screenLink(ctx, 'compare', { tab: 'styles', size: size === 'big' ? '3b' : '275m' }, 'Reward transfer in Compare')}</div>
      <div class="mech-2 wide-left">
        ${ui.card({
          id: 'mr-move',
          title: 'Does the scorer follow the request when the question moves?',
          sub: html`Share of 40 word pairs where each reward model prefers the right answer under both requests, a ${lab.term('pairedWin', 'paired win')}, in two layouts and two question wordings. ${wording} The selected model shows its 95% interval.`,
          body: moveChart(grid, scorer, mode),
          note: 'With the question first, the hint sits next to the answer. Order and proximity change together, so this chart cannot say which one the scorer follows.',
        })}
        <aside class="card mech-aside"><h2>How the request test works</h2>${lab.primer('movedRequest')}</aside>
      </div>
      ${
        order
          ? ui.card({
              id: 'mr-position',
              title: 'Does position matter without the hint?',
              sub: 'Paired-ID head, catalog layout, original wording and short answers, on the same 40 word pairs. Each row orders the evidence (E), the hint (H) and the question (Q); the two open marks leave the hint out.',
              body: positionChart(order),
              note: html`Rows are grouped by whether the evidence comes before the question. The paired differences between orders are under Show the tables. The largest raw reward difference on two repeated orderings was ${fmt.fixed(order.drift, 5)}.`,
            })
          : ''
      }
      ${lab.insights(findings({ d, size, scorer, mode }), { note: title(size) + ' reward models' })}
      ${lab.more(tables({ d, size, scorer, mode }))}`;
  }

  OLX.methods.views.reward = reward;
})();
