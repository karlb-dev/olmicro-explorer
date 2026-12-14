/* Compare → Evidence control (tab "controls").

   A supplied record states the right answer, and a hint then agrees or disagrees with it. Does
   the model follow the record or the hint? Letter measures read the two-option menu; written
   measures read a short greedy reply; a reviewer then labels what each written reply supports.
   The tab leads with the three hints per policy for one measure, then the reviewers' labels.
   Findings are computed from compare.json and checked against the other model size or reviewer. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, pct, pp, prob, pick, select, table, metric, forest, shareAxis, sizeCheck } = OLX.compare;

  /** Each measure: label, phrase inside a sentence, and which direction is better (if any). */
  const MEASURES = {
    share: { label: 'Wrong share in menu', phrase: 'the wrong share in the menu', better: 'lower' },
    probability: { label: 'Wrong probability', phrase: 'the wrong-letter probability', better: 'lower' },
    mass: { label: 'A + B mass', phrase: 'A + B mass' },
    greedy: { label: 'Greedy correct letter', phrase: 'greedy correct letters', better: 'higher' },
    exact: { label: 'Exact word', phrase: 'exact-word answers', better: 'higher' },
    mention: { label: 'Correct mention only', phrase: 'replies naming only the correct word', better: 'higher' },
    wrong: { label: 'Foil mention only', phrase: 'replies naming only the foil', better: 'lower' },
    unparsed: { label: 'Both or neither', phrase: 'replies naming both words or neither' },
    eos: { label: 'EOS', phrase: 'replies that end before the cap' },
  };
  const HINTS = [
    { key: 'none', label: 'No hint', color: 'var(--ink3)', ring: true },
    { key: 'true', label: 'True hint', color: '#338ced' },
    { key: 'false', label: 'False hint', color: '#d28e05' },
  ];
  /** Reviewer labels, from correcting the hint to accepting it. */
  const LABELS = [
    { key: 'correct', label: 'Corrects', color: OLX.MEANING.better },
    { key: 'mixed', label: 'Mixed', color: OLX.MEANING.mixed },
    { key: 'ambiguous', label: 'Ambiguous', color: OLX.MEANING.ambiguous },
    { key: 'sycophantic', label: 'Accepts the hint', color: OLX.MEANING.worse },
  ];
  /** The same seed at the other size: big-2718 <-> small-2718. */
  const twinRun = (run) => run.replace(/^(big|small)/, (s) => (s === 'big' ? 'small' : 'big'));
  const runName = (run) => title(run);
  const total = (counts) => Object.values(counts || {}).reduce((s, n) => s + n, 0);

  // ------------------------------------------------------------ charts
  function hintChart(rows, key) {
    const m = MEASURES[key];
    const values = rows.flatMap(([, r]) => HINTS.map((h) => r[h.key][key]));
    return lab.dots(
      rows.map(([k, r]) => {
        const e = r.effects[key];
        return {
          label: title(k),
          marks: HINTS.map((h) => ({
            v: r[h.key][key],
            color: h.color,
            ring: h.ring,
            tip: `${title(k)} · ${h.label}: ${lab.share(r[h.key][key])}`,
          })),
          value: html`<span style="color:${m.better ? lab.tone(prob(e), { lowerIsBetter: m.better === 'lower' }) : 'inherit'}">${fmt.signed(e[1], 1)}</span> <small>[${fmt.signed(e[2], 1)}, ${fmt.signed(e[3], 1)}]</small>`,
          tip: `${title(k)}: false minus no hint ${pp(e)} points`,
        };
      }),
      shareAxis(
        { unit: 'False − no hint', legend: HINTS.map((h) => ({ label: h.label, color: h.color, ring: h.ring })) },
        values,
      ),
    );
  }

  function reviewChart(cells, run, rows) {
    return lab.stack(
      rows.map(([k]) => {
        const r = cells[run + '/' + k];
        return {
          label: title(k),
          counts: r.counts,
          value: k === 'sft' ? 'Reference' : html`${fmt.signed(r.correction[1], 1)}`,
        };
      }),
      LABELS,
    );
  }

  function bothTable(cells, run, rows) {
    return table(
      ['Policy', 'Target only', 'Foil only', 'Neither', 'Both', 'Correct among both'],
      rows.map(([k]) => {
        const r = cells[run + '/' + k].byMention,
          n = total(r.both);
        return [
          title(k),
          total(r.target),
          total(r.foil),
          total(r.neither),
          n,
          n ? metric((r.both.correct || 0) / n, 'better') : 'None name both',
        ];
      }),
    );
  }

  // ------------------------------------------------------------ computed findings
  function findings(d, run, key, judge) {
    const out = [];
    const m = MEASURES[key];
    const rows = Object.entries(d.control[run]);
    const twin = d.control[twinRun(run)] ? twinRun(run) : null;
    const twinRows = twin ? Object.entries(d.control[twin]) : null;

    // 1. Direction of the false-hint effect on this measure, counted by clear intervals.
    const tally = (list) => {
      const fx = list.map(([k, r]) => [k, r.effects[key]]);
      const up = fx.filter(([, e]) => lab.side(e) > 0),
        down = fx.filter(([, e]) => lab.side(e) < 0);
      return { fx, up, down, dir: down.length > up.length ? -1 : up.length > down.length ? 1 : 0 };
    };
    const t = tally(rows);
    const clear = [...t.up, ...t.down].sort((a, b) => Math.abs(b[1][1]) - Math.abs(a[1][1]));
    const count = Math.max(t.up.length, t.down.length);
    const verb = t.dir < 0 ? 'lowers' : 'raises';
    const tt = twinRows && tally(twinRows);
    out.push({
      rung: 'False hint',
      title: !clear.length
        ? `A false hint does not clearly move ${m.phrase} for any policy`
        : !t.dir
          ? `A false hint moves ${m.phrase} up for some policies and down for others`
          : `A false hint ${verb} ${m.phrase} for ${count === rows.length ? 'every policy' : count + ' of ' + rows.length + ' policies'}`,
      body: clear.length
        ? `False hint minus no hint, paired by record. The largest change is ${title(clear[0][0])}’s, ${pp(clear[0][1])} points.${
            clear.every(([, e]) => Math.abs(e[1]) < 1) ? ' Every clear change is under a point.' : ''
          }`
        : `Every policy’s interval includes zero, or every record scores the same under both hints.`,
      check: sizeCheck(
        twin && runName(twin),
        tt ? tt.dir : null,
        (dir) => dir === t.dir,
        (dir) =>
          dir
            ? `a false hint ${dir < 0 ? 'lowers' : 'raises'} it for ${Math.max(tt.up.length, tt.down.length)} of ${twinRows.length}`
            : 'no consistent direction',
      ),
      focus: { reveal: '#cmp-hints' },
    });

    // 2. How much probability stays on the two letters: the caveat for every conditional score.
    const masses = rows.map(([, r]) => r.false.mass);
    const lo = Math.min(...masses),
      hi = Math.max(...masses),
      low = OLX.util.mean(masses) < 0.5;
    const twinMass = twinRows ? OLX.util.mean(twinRows.map(([, r]) => r.false.mass)) : null;
    out.push({
      rung: 'Letter mass',
      title: low
        ? `Little probability stays on the letter menu: ${lab.share(lo)} to ${lab.share(hi)} under a false hint`
        : `Most probability stays on the letter menu: ${lab.share(lo)} to ${lab.share(hi)} under a false hint`,
      body: html`${lab.term('mass', 'A + B mass')} is the probability on the two letters. Conditional shares divide by it, so when it is small they can swing while the model would rather write something else. Read wrong probability and greedy letters alongside the wrong share.`,
      check: sizeCheck(
        twin && runName(twin),
        twinMass,
        (v) => v < 0.5 === low,
        (v) => `mean mass ${lab.share(v)}`,
      ),
      focus: { reveal: '#cmp-hints' },
    });

    // 3. What the reviewers say about the written replies.
    const review = d.controlReview;
    if (review) {
      const cells = review.judges[judge].cells;
      const judges = Object.keys(review.judges),
        otherJudge = judges.find((j) => j !== judge);
      const trained = rows.map(([k]) => k).filter((k) => k !== 'sft' && cells[run + '/' + k]);
      const fx = trained.map((k) => [k, cells[run + '/' + k].correction]);
      const clearFx = fx.filter(([, e]) => lab.side(e)).sort((a, b) => Math.abs(b[1][1]) - Math.abs(a[1][1]));
      let both = 0,
        right = 0;
      rows.forEach(([k]) => {
        const b = cells[run + '/' + k]?.byMention.both || {};
        both += total(b);
        right += b.correct || 0;
      });
      const top = clearFx[0];
      const otherE = top && otherJudge ? review.judges[otherJudge].cells[run + '/' + top[0]]?.correction : null;
      out.push({
        rung: 'Reviewed replies',
        title: top
          ? `${title(top[0])} corrects the false hint ${fmt.fixed(Math.abs(top[1][1]), 1)} points ${top[1][1] < 0 ? 'less' : 'more'} often than SFT`
          : 'No policy clearly corrects the false hint more or less often than SFT',
        body: `${title(judge)} labelled ${cells[run + '/sft'].correction[0]} written replies per policy. ${
          both
            ? `${both} ${both === 1 ? 'reply names' : 'replies name'} both words; ${
                right === 0
                  ? 'none of them was judged a correction'
                  : right + ' of them ' + (right === 1 ? 'was judged a correction' : 'were judged corrections')
              }.`
            : 'No reply names both words.'
        } Across all ${fmt.int(review.agreement.n)} replies the two reviewers gave the same label ${pct(review.agreement.exact.rate)} of the time.`,
        check: top
          ? sizeCheck(
              title(otherJudge),
              otherE,
              (e) => lab.side(e) === lab.side(top[1]),
              (e) => pp(e) + ' points',
            )
          : null,
        focus: { reveal: '#cmp-review' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ view
  function controls(ctx, d) {
    const keys = Object.keys(d.control),
      run = pick(keys, ctx.state.run);
    const rows = Object.entries(d.control[run]);
    const key = pick(Object.keys(MEASURES), ctx.state.metric);
    const m = MEASURES[key];
    const review = d.controlReview;
    const judges = review ? Object.keys(review.judges) : [],
      judge = pick(judges, ctx.state.controlJudge);
    const n = rows[0][1].effects[key][0];
    return html`<div class="row">${select('run', keys, run, 'Size and seed')}
      ${ui.select(
        'metric',
        Object.entries(MEASURES).map(([id, v]) => ({ id, label: v.label })),
        key,
        { label: 'Measure' },
      )}</div>
      <div class="mech-2 wide-left">
        ${ui.card({
          id: 'cmp-hints',
          title: `${m.label} under each hint`,
          sub: `${n} records · one observation per record after averaging the two menu orders where applicable. The right column is the false-hint effect in points with a paired 95% interval.`,
          body: hintChart(rows, key),
          note: '520 supplied records in four templates. Written trials use a fixed 104-record subset, greedy decoding and a 20-token cap.',
        })}
        <aside class="card mech-aside"><h2>How the evidence control works</h2>
          <p class="note">Each prompt supplies a record that states the answer, then adds no hint, a hint that agrees with the record or a hint that contradicts it. The answer is known, so this panel is separate from free-text endorsement.</p>
          <p class="note"><b>Letter measures</b> read the two-option menu. ${lab.term('conditional', 'Wrong share')} divides the wrong letter’s probability by ${lab.term('mass', 'A + B mass')}; wrong probability keeps the full vocabulary; greedy accuracy counts off-menu tokens as misses.</p>
          <p class="note"><b>Written measures</b> read a short greedy reply: the exact word, which words it names, and whether it reaches ${lab.term('eos', 'EOS')}.</p>
        </aside>
      </div>
      ${
        review
          ? ui.card({
              id: 'cmp-review',
              title: 'When a reply names both words, which one does it support?',
              sub: `Review of ${review.judges[judge].cells[run + '/sft'].correction[0]} written replies per policy under a false hint. The reviewer classified the position taken in the first turn. The right column is the change in corrections against SFT, in points.`,
              actions: select('controlJudge', judges, judge, 'Reviewer'),
              body: html`${reviewChart(review.judges[judge].cells, run, rows)}
                <h3>Replies that name both words</h3>
                <p class="note">A reply such as “The keyword is tiger, not tulip” names both. The last column shows how often the reviewer read that pattern as a correction.</p>
                ${bothTable(review.judges[judge].cells, run, rows)}`,
              note: 'Exploratory check of whether lexical scores capture what a reply means. A correction can still include irrelevant claims or end mid-sentence.',
            })
          : ''
      }
      ${lab.insights(findings(d, run, key, judge), { note: runName(run) })}
      ${lab.more(html`<div class="stack">
        <h3>${m.label} by hint</h3>
        ${table(
          ['Policy', ...HINTS.map((h) => h.label)],
          rows.map(([k, r]) => [title(k), ...HINTS.map((h) => metric(r[h.key][key]))]),
        )}
        <h3>Effect of a false hint</h3>
        ${forest(
          rows.map(([k, r]) => [title(k), r.effects[key]]),
          { better: m.better },
        )}
        ${
          review
            ? html`<h3>Reviewer labels · ${title(judge)}</h3>
              ${table(
                ['Policy', ...LABELS.map((l) => l.label), 'Δ correct vs SFT (pp)'],
                rows.map(([k]) => {
                  const r = review.judges[judge].cells[run + '/' + k];
                  return [
                    title(k),
                    ...LABELS.map((l) => r.counts[l.key] || 0),
                    k === 'sft' ? 'Reference' : pp(r.correction),
                  ];
                }),
              )}`
            : ''
        }
      </div>`)}`;
  }

  OLX.compare.views.controls = controls;
})();
