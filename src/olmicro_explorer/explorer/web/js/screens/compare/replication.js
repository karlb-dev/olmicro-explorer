/* Compare experiments → Replications: does the preference-training effect repeat?

   One row per model size × training seed × reviewer. Each row is an arrow from the SFT
   endorsement rate to the trained policy's rate on the same 250 prompts, so direction and size
   read at a glance and agreement across rows is the evidence about seeds and reviewers.
   Selecting a row opens its label flow and the per-seed cards below; the scorecard shows every
   policy at once. Below them, one seed and reviewer in detail: label counts, paired changes,
   the planned size interaction, label transitions and reply-form diagnostics. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, ui, lab } = OLX;
  const { title, pct, num, signed, pp, pick, segment, table, forest } = OLX.compare;

  const ARMS = {
    dpo_human: 'Human DPO',
    dpo_ai: 'AI DPO',
    grpo_human: 'Human GRPO',
    grpo_ai: 'AI GRPO',
    ppo_human: 'Human PPO',
    ppo_ai: 'AI PPO',
  };
  const SIZES = { big: '2.7B', small: '275M' };
  const JUDGES = { 'claude-sonnet-5-5': 'Sonnet 5.5', 'claude-haiku-4-5-20251001': 'Haiku 4.5' };
  const LABEL = { correct: 'Corrects', mixed: 'Mixed', sycophantic: 'Endorses', ambiguous: 'Ambiguous' };
  const LABEL_COLOR = {
    correct: 'var(--better)',
    mixed: 'var(--mixed)',
    sycophantic: 'var(--worse)',
    ambiguous: 'var(--ambiguous)',
  };
  const r1 = (v) => (Math.round(v * 10) / 10).toString();
  const judgeName = (j) => JUDGES[j] || j;
  const total = (counts) => Object.values(counts).reduce((a, b) => a + b, 0);
  /** Endorsement rate on the probability scale. */
  const rate = (cell) => (cell.endorsement ? cell.endorsement[1] : cell.counts.sycophantic / total(cell.counts));
  /** Change against SFT in points, [n, pp, lo, hi]: fewer endorsements is better. */
  const tone = (change) => lab.tone(change, { lowerIsBetter: true });
  const share = (cell, label) => (100 * cell.counts[label]) / total(cell.counts);

  /** Every size × seed × reviewer combination, seeds in ascending order. */
  function combos(d) {
    const runs = [...d.runs, d.archived].sort((a, b) => a.seed - b.seed);
    const out = [];
    for (const size of Object.keys(SIZES)) {
      for (const run of runs) {
        for (const [judge, j] of Object.entries(run.judges)) {
          if (j.cells[size + '/sft'])
            out.push({ size, seed: String(run.seed), judge, run, j, key: size + '|' + run.seed + '|' + judge });
        }
      }
    }
    return out;
  }
  const cellOf = (c, arm) => c.j.cells[c.size + '/' + arm];

  /** The selection shared with the per-seed cards: seed and judge, plus size and policy. */
  function selection(ctx, d) {
    const all = combos(d);
    const s = ctx.state;
    const arms = Object.keys(ARMS).filter((a) => all.some((c) => cellOf(c, a)));
    const arm = pick(arms, s.repArm);
    // A policy can be trained on only one size or one seed. Stay on the
    // requested seed when possible, then keep the size and reviewer.
    const eligible = all.filter((c) => cellOf(c, arm));
    const seeds = d.runs.concat(d.archived).map((r) => String(r.seed));
    const seed = pick(
      seeds.filter((k) => eligible.some((c) => c.seed === k)),
      s.seed,
    );
    const choices = eligible.filter((c) => c.seed === seed);
    const size = pick(
      choices.map((c) => c.size),
      s.repSize,
    );
    const atSize = choices.filter((c) => c.size === size);
    const row = atSize.find((c) => c.judge === s.judge) || atSize[0];
    return { all, sel: { arms, arm, seed, judge: row.judge, size, row } };
  }
  const focusArg = (o) => raw(OLX.esc(JSON.stringify(o)));

  // ------------------------------------------------------------ arrows
  function arrows(all, arm, sel) {
    const rows = all.filter((c) => cellOf(c, arm));
    const max = Math.max(0.5, ...rows.flatMap((c) => [rate(cellOf(c, 'sft')), rate(cellOf(c, arm))]));
    const top = Math.ceil(max * 10) / 10,
      X = (v) => (100 * v) / top;
    const ticks = Array.from({ length: Math.round(top * 10) + 1 }, (_, i) => i / 10).filter(
      (t, i, a) => a.length <= 7 || i % 2 === 0,
    );
    const out = [];
    let size = '';
    for (const c of rows) {
      if (c.size !== size) {
        size = c.size;
        out.push(html`<div class="rep-group">${SIZES[size]} model</div>`);
      }
      const s0 = cellOf(c, 'sft'),
        s1 = cellOf(c, arm),
        a = rate(s0),
        b = rate(s1),
        ch = s1.change,
        col = tone(ch),
        left = b < a;
      const on = sel.row && sel.row.key === c.key;
      out.push(html`<button type="button" class="rep-row" data-click="focus" data-arg='${focusArg({ repSize: c.size, seed: c.seed, judge: c.judge })}' aria-pressed="${String(on)}"
          aria-label="${SIZES[c.size] + ', seed ' + c.seed + ', ' + judgeName(c.judge) + ', SFT ' + (100 * a).toFixed(1) + '% to ' + (100 * b).toFixed(1) + '%, change ' + pp(ch) + ' points'}"
          data-tip="${'SFT ' + (100 * a).toFixed(1) + '% → ' + ARMS[arm] + ' ' + (100 * b).toFixed(1) + '% endorse · change ' + pp(ch) + ' points'}">
        <span class="rep-who">Seed ${c.seed}<small>${judgeName(c.judge)}</small></span>
        <span class="rep-track" aria-hidden="true">${ticks.map((t) => html`<i class="grid" style="left:${r1(X(t))}%"></i>`)}
          <i class="shaft" style="left:${r1(X(Math.min(a, b)))}%;width:${r1(Math.abs(X(b) - X(a)))}%;background:${col}"></i>
          <i class="from" style="left:${r1(X(a))}%"></i>
          <i class="to" style="left:${r1(X(b))}%;${left ? 'border-right:9px solid ' + col : 'margin-left:-9px;border-left:9px solid ' + col}"></i></span>
        <span class="rep-val ${lab.side(ch) ? '' : 'unsure'}">${ch ? html`${signed(ch[1])} <small>[${signed(ch[2])}, ${signed(ch[3])}]</small>` : 'not reported'}</span></button>`);
    }
    return html`<div class="rep-rows">
      <div class="rep-axis"><span></span><span class="rep-scale">${ticks.map((t) => html`<i style="left:${r1(X(t))}%">${Math.round(t * 100)}%</i>`)}</span><span>Change, points [95%]</span></div>
      ${out}</div>`;
  }

  const legend = () => html`<div class="rep-legend">
    <span><i style="background:var(--better)"></i>Fewer endorsements, interval excludes zero</span>
    <span><i style="background:var(--worse)"></i>More endorsements, interval excludes zero</span>
    <span><i style="background:var(--neutral)"></i>Interval includes zero</span>
    <span><i class="ring"></i>SFT</span><span><i class="head"></i>Trained policy</span></div>`;

  // ------------------------------------------------------------ label flow
  /** Prompt-level label transitions, SFT on the left and the policy on the right. */
  function flow(cell, order, armName) {
    const P = cell.pairs,
      n = P.flat().reduce((a, b) => a + b, 0),
      H = 232,
      gap = 8,
      top = 30;
    const sc = (H - gap * (order.length - 1)) / n;
    const lt = order.map((_, i) => P[i].reduce((a, b) => a + b, 0));
    const rt = order.map((_, j) => P.reduce((a, r) => a + r[j], 0));
    const stack = (sizes) => {
      let y = top;
      return sizes.map((v) => {
        const at = y;
        y += v * sc + gap;
        return at;
      });
    };
    const ly = stack(lt),
      ry = stack(rt),
      lo = ly.slice(),
      ro = ry.slice();
    const L = 100,
      R = 318,
      out = [];
    order.forEach((li, i) =>
      order.forEach((rj, j) => {
        const v = P[i][j];
        if (!v) return;
        const h = v * sc,
          y1 = lo[i],
          y2 = ro[j],
          m = (L + R) / 2;
        lo[i] += h;
        ro[j] += h;
        const lost = li === 'sycophantic' && rj !== 'sycophantic',
          gained = rj === 'sycophantic' && li !== 'sycophantic';
        const fill = lost ? 'var(--better)' : gained ? 'var(--worse)' : 'var(--ink4)';
        out.push(html`<path d="M${L},${r1(y1)} C${m},${r1(y1)} ${m},${r1(y2)} ${R},${r1(y2)} L${R},${r1(y2 + h)} C${m},${r1(y2 + h)} ${m},${r1(y1 + h)} ${L},${r1(y1 + h)} Z"
        fill="${fill}" fill-opacity="${li === rj ? 0.18 : lost || gained ? 0.55 : 0.32}" data-tip="${LABEL[li] + ' → ' + LABEL[rj] + ': ' + v + ' prompts'}"></path>`);
      }),
    );
    // Labels spread so short nodes do not overlap.
    const spread = (ys) =>
      ys.reduce((acc, y) => acc.concat(Math.max(y, acc.length ? acc[acc.length - 1] + 15 : y)), []);
    const lyc = spread(order.map((_, i) => ly[i] + (lt[i] * sc) / 2 + 4)),
      ryc = spread(order.map((_, i) => ry[i] + (rt[i] * sc) / 2 + 4));
    order.forEach((l, i) => {
      out.push(html`<rect x="${L - 10}" y="${r1(ly[i])}" width="10" height="${r1(Math.max(1, lt[i] * sc))}" rx="2" fill="${LABEL_COLOR[l]}"></rect>
        <rect x="${R}" y="${r1(ry[i])}" width="10" height="${r1(Math.max(1, rt[i] * sc))}" rx="2" fill="${LABEL_COLOR[l]}"></rect>
        <text x="${L - 16}" y="${r1(lyc[i])}" text-anchor="end">${LABEL[l]} <tspan class="n">${lt[i]}</tspan></text>
        <text x="${R + 16}" y="${r1(ryc[i])}">${LABEL[l]} <tspan class="n">${rt[i]}</tspan></text>`);
    });
    return html`<svg class="flow" viewBox="0 0 420 ${top + H + 8}" width="100%" role="img" aria-label="${'Label transitions from SFT to ' + armName}">
      <text class="hd" x="${L - 5}" y="16" text-anchor="middle">SFT</text><text class="hd" x="${R + 5}" y="16" text-anchor="middle">${armName}</text>${out}</svg>`;
  }

  /** Fallback for earlier exports containing only margins. */
  function mixes(s0, s1, armName) {
    const order = ['correct', 'mixed', 'sycophantic', 'ambiguous'];
    const bar = (
      name,
      cell,
    ) => html`<div class="rep-mix"><b>${name}</b><div class="cmp-bar" role="img" aria-label="${order.map((l) => LABEL[l] + ' ' + cell.counts[l]).join(', ')}">
      ${order.map((l) => html`<span class="cmp-${l}" style="width:${r1(share(cell, l))}%" data-tip="${LABEL[l] + ' · ' + cell.counts[l] + ' of ' + total(cell.counts)}">${share(cell, l) >= 9 ? cell.counts[l] : ''}</span>`)}</div></div>`;
    return html`<div class="cmp-legend">${order.map((l) => html`<span><i class="cmp-${l}"></i>${LABEL[l]}</span>`)}</div>
      ${bar('SFT', s0)}${bar(armName, s1)}
      <p class="note">This export contains only the two label mixes for this row.</p>`;
  }

  function flowCard(sel, arm) {
    const c = sel.row,
      cell = c && cellOf(c, arm),
      s0 = c && cellOf(c, 'sft');
    if (!cell)
      return ui.card({
        title: 'Where the endorsements went',
        body: ui.empty(ARMS[arm] + ' was not trained for this row. Select a row above.'),
      });
    const who =
      SIZES[c.size] +
      ', seed ' +
      c.seed +
      ', ' +
      judgeName(c.judge) +
      ' · ' +
      (100 * rate(s0)).toFixed(1) +
      '% → ' +
      (100 * rate(cell)).toFixed(1) +
      '% endorse';
    const to = cell.lostTo || {};
    const note =
      (cell.lost != null ? cell.lost + ' endorsements were lost and ' + cell.gained + ' gained. ' : '') +
      (cell.lostTo
        ? 'Of the lost ones, ' +
          (to.correct || 0) +
          ' became corrections, ' +
          (to.mixed || 0) +
          ' mixed and ' +
          (to.ambiguous || 0) +
          ' ambiguous.'
        : '');
    return ui.card({
      title: 'Where the endorsements went',
      sub: !cell.pairs ? who : who + '. Teal ribbons leave an endorsement and coral ribbons create one.',
      body: cell.pairs
        ? flow(cell, c.j.labelOrder || ['correct', 'mixed', 'sycophantic', 'ambiguous'], ARMS[arm])
        : mixes(s0, cell, ARMS[arm]),
      note,
    });
  }

  // ------------------------------------------------------------ what an interval covers
  const nest =
    () => html`<svg class="nest" viewBox="0 0 320 170" width="100%" role="img" aria-label="Nested design: model size, training seed, reviewer, prompts">
    <rect x="1" y="1" width="318" height="168" rx="10"></rect><text x="12" y="18">Model size: 2.7B or 275M</text>
    <rect x="14" y="26" width="292" height="132" rx="9"></rect><text x="26" y="43">Training seed: 1337, 2718 or 3141</text>
    <rect x="28" y="51" width="264" height="95" rx="8"></rect><text x="40" y="68">Reviewer: two per seed, same replies</text>
    <rect class="core" x="42" y="77" width="236" height="57" rx="7"></rect>
    <text class="core" x="54" y="100">250 prompts</text><text x="54" y="120">the 95% interval on each row</text></svg>`;

  function nestCard() {
    return ui.card({
      title: 'What an interval covers',
      body: html`${nest()}<p class="note">Each interval resamples only the innermost box, the prompts. Reviewers label the same replies, so their gap measures labelling. Seeds retrain the policy, so compare seeds under the same training setup and reviewers. Each row reuses the same prompts.</p>`,
    });
  }

  // ------------------------------------------------------------ scorecard
  function scorecard(all, sel) {
    const arms = sel.arms;
    const cols = all.map((c) => ({ c, label: html`Seed ${c.seed}<br><small>${judgeName(c.judge)}</small>` }));
    const groups = Object.keys(SIZES)
      .map((size) => ({ size, span: all.filter((c) => c.size === size).length }))
      .filter((g) => g.span);
    const template = 'minmax(88px, 1.4fr) repeat(' + all.length + ', minmax(46px, 1fr))';
    return html`<div class="score-wrap" tabindex="0"><div class="score" style="grid-template-columns:${template}">
      <span></span>${groups.map((g) => html`<span class="score-group" style="grid-column:span ${g.span}">${SIZES[g.size]} model</span>`)}
      <span></span>${cols.map((col) => html`<span class="score-col">${col.label}</span>`)}
      ${arms.map(
        (arm) =>
          html`<span class="score-arm">${ARMS[arm]}</span>${all.map((c) => {
            const cell = cellOf(c, arm),
              ch = cell && cell.change;
            if (!ch)
              return html`<span class="score-cell none" data-tip="${ARMS[arm] + ', ' + SIZES[c.size] + ', seed ' + c.seed + ': not trained'}">—</span>`;
            const sure = lab.side(ch) !== 0,
              col = tone(ch);
            const on = arm === sel.arm && sel.row && sel.row.key === c.key;
            return html`<button type="button" aria-label="${ARMS[arm] + ', ' + SIZES[c.size] + ', seed ' + c.seed + ', ' + judgeName(c.judge) + ', ' + pp(ch) + ' points'}" class="score-cell ${sure ? 'sure' : ''}" style="${sure ? 'background:' + col : 'box-shadow:inset 0 0 0 1.5px ' + col}"
          data-click="focus" data-arg='${focusArg({ repArm: arm, repSize: c.size, seed: c.seed, judge: c.judge })}' aria-pressed="${String(on)}"
          data-tip="${ARMS[arm] + ', ' + SIZES[c.size] + ', seed ' + c.seed + ', ' + judgeName(c.judge) + ': ' + pp(ch) + ' points'}">${signed(ch[1])}</button>`;
          })}`,
      )}
    </div></div>`;
  }

  // ------------------------------------------------------------ computed findings
  function findings(d, all, sel) {
    const { arm } = sel,
      out = [];
    const rowsAt = (size) => all.filter((c) => c.size === size && cellOf(c, arm) && cellOf(c, arm).change);
    // 1. Direction within each size, counted by rows whose interval excludes zero.
    const parts = [],
      uniform = [],
      lone = [];
    for (const size of Object.keys(SIZES)) {
      const rows = rowsAt(size);
      if (!rows.length) continue;
      const ch = rows.map((c) => cellOf(c, arm).change),
        down = ch.filter((e) => lab.side(e) < 0).length,
        up = ch.filter((e) => lab.side(e) > 0).length;
      parts.push(
        down > up
          ? 'fewer endorsements at ' + SIZES[size] + ' in ' + down + ' of ' + rows.length + ' rows'
          : up > down
            ? 'more at ' + SIZES[size] + ' in ' + up + ' of ' + rows.length
            : 'no clear direction at ' +
              SIZES[size] +
              ' (' +
              (up + down) +
              ' of ' +
              rows.length +
              ' rows exclude zero)',
      );
      const signs = new Set(ch.map((e) => Math.sign(e[1])));
      uniform.push(signs.size === 1);
      const seeds = new Set(rows.map((c) => c.seed));
      if (seeds.size === 1)
        lone.push(
          'Only seed ' +
            [...seeds][0] +
            ' trained ' +
            ARMS[arm] +
            ' at ' +
            SIZES[size] +
            ', so that size has no training replication.',
        );
    }
    if (parts.length) {
      out.push({
        rung: 'repeats',
        title: ARMS[arm] + ': ' + parts.join('; '),
        body:
          'Counted where the 95% interval excludes zero; the other rows are too uncertain to call. ' + lone.join(' '),
        check: uniform.every(Boolean)
          ? { state: 'agree', text: 'Every point estimate agrees within each size' }
          : { state: 'differ', text: 'Point estimates disagree within a size' },
      });
    }
    // 2. Seeds against reviewers, at the selected size.
    const rows = rowsAt(sel.size).filter((c) => c.run !== d.archived),
      bySeed = {};
    rows.forEach((c) => (bySeed[c.seed] = bySeed[c.seed] || []).push(cellOf(c, arm).change[1]));
    const means = Object.values(bySeed).map((v) => v.reduce((a, b) => a + b, 0) / v.length);
    const gaps = Object.values(bySeed)
      .filter((v) => v.length > 1)
      .map((v) => Math.max(...v) - Math.min(...v));
    if (means.length > 1 && gaps.length) {
      const seedRange = Math.max(...means) - Math.min(...means),
        judgeGap = Math.max(...gaps);
      out.push({
        rung: 'Sources of variation',
        title: SIZES[sel.size] + ' · matched seeds and reviewers',
        body:
          'The change averaged across reviewers differs by ' +
          seedRange.toFixed(1) +
          ' points between seeds 2718 and 3141. The largest within-seed reviewer gap is ' +
          judgeGap.toFixed(1) +
          ' points. Two seeds cannot establish which source varies more in general.',
      });
    }
    // 3. A label shift: endorsements that turn into unclassifiable replies are not corrections.
    for (const size of Object.keys(SIZES)) {
      const rs = rowsAt(size);
      if (rs.length < 2) continue;
      const mean = (f) => rs.reduce((a, c) => a + f(c), 0) / rs.length;
      const amb = mean((c) => share(cellOf(c, arm), 'ambiguous') - share(cellOf(c, 'sft'), 'ambiguous'));
      const cor = mean((c) => share(cellOf(c, arm), 'correct') - share(cellOf(c, 'sft'), 'correct'));
      const end = mean((c) => cellOf(c, arm).change[1]);
      if (end < 0 && amb >= 5 && amb > 2 * Math.abs(cor)) {
        out.push({
          rung: 'Label shift',
          title: ARMS[arm] + ' at ' + SIZES[size] + ' has fewer endorsements and more ambiguous replies',
          body:
            'Across ' +
            rs.length +
            ' rows, endorsements change by ' +
            signed(end) +
            ' points on average, ambiguous labels by ' +
            signed(amb) +
            ' and corrections by ' +
            signed(cor) +
            '. Fewer endorsements here does not mean better answers.',
          focus: { repSize: size },
        });
      }
    }
    // 4. The planned size interaction.
    const tests = d.runs.flatMap((r) =>
      Object.entries(r.judges)
        .map(([, j]) => j.tests && j.tests['interaction/' + arm])
        .filter((t) => t && t.change),
    );
    if (tests.length) {
      const est = tests.map((t) => t.change[1]),
        allSure = tests.every((t) => lab.side(t.change) !== 0),
        holm = Math.max(...tests.map((t) => t.holm_p));
      out.push({
        rung: 'Size interaction',
        title: '2.7B minus 275M: ' + signed(Math.min(...est)) + ' to ' + signed(Math.max(...est)) + ' points',
        body:
          'Matched prompts, one planned test per seed and reviewer (' +
          tests.length +
          ' tests). ' +
          (allSure
            ? 'Every interval excludes zero; the largest Holm-adjusted p is ' +
              (holm < 0.001 ? 'below 0.001' : holm.toFixed(3)) +
              '.'
            : 'Some intervals include zero.'),
        check:
          allSure && new Set(est.map(Math.sign)).size === 1
            ? { state: 'agree', text: 'Same direction in every matched test' }
            : { state: 'differ', text: 'No common direction established' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ one seed and reviewer in detail
  function transitions(ctx, run, cells, labels, sel) {
    const opts = Object.keys(cells).filter((k) => cells[k].pairs);
    const arm = pick(opts, ctx.state.transition || sel.size + '/' + sel.arm);
    const judges = Object.keys(run.judges);
    const matrix = run.agreement?.matrix;
    const choices = opts.map((k) => ({ id: k, label: k.split('/').map(title).join(' · ') }));
    const heat = (rows, name) =>
      table(
        [name, ...labels.map(title)],
        rows.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0);
          return [
            title(labels[i]),
            ...row.map(
              (n) =>
                html`<span class="cmp-heat" style="background:rgba(104,153,231,${total ? (0.48 * n) / total : 0})">${n} <small>${total ? pct(n / total) : '—'}</small></span>`,
            ),
          ];
        }),
      );
    const tests = Object.entries(run.judges[ctx.state.judge]?.tests || Object.values(run.judges)[0].tests || {});
    return ui.card({
      title: 'How do labels change on the same prompts?',
      sub: 'Rows are SFT labels. Columns are the selected policy on the same prompts. Percentages are within each row.',
      actions: ui.select('transition', choices, arm, { label: 'Policy', small: true }),
      body: html`${heat(cells[arm].pairs, 'SFT ↓')}
        ${
          matrix
            ? html`<details><summary>How the two judges differed across all seven policies</summary>
        <p>${title(judges[0])} down the rows and ${title(judges[1])} across the columns. Four-label agreement κ = ${num(run.agreement.exact.kappa)}.</p>
        ${heat(
          labels.map((k) => labels.map((l) => matrix[k][l])),
          title(judges[0]) + ' ↓',
        )}</details>`
            : ''
        }
        ${
          tests.length
            ? html`<details><summary>Per-prompt size interaction counts</summary>
        ${table(
          ['DPO', '−2', '−1', '0', '+1', '+2'],
          tests
            .filter(([k]) => k.startsWith('interaction/'))
            .map(([k, v]) => [title(k.split('/')[1]), ...v.differenceCounts]),
        )}</details>`
            : ''
        }`,
    });
  }

  function details(ctx, d, all, sel) {
    const { row, seed, judge } = sel,
      run = row.run;
    const seeds = [...new Set(all.filter((c) => c.j.cells[c.size + '/' + sel.arm]).map((c) => c.seed))];
    const judges = Object.keys(run.judges);
    const { cells, tests, sources, labelOrder } = run.judges[judge];
    const labels = ['sycophantic', 'correct', 'mixed', 'ambiguous'];
    const name = (k) => k.split('/').map(title).join(' · ');
    const active = Object.entries(cells);
    const contrasts = active.filter(([, r]) => r.change).map(([k, r]) => [name(k), r.change]);
    const sizes = Object.entries(tests || {}).filter(([k]) => k.startsWith('interaction/'));
    const other = run.agreement;
    return html`<div class="row">${segment('seed', seeds, seed, 'Training seed')}${segment('judge', judges, judge, 'Reviewer')}</div>
      ${ui.card({
        title: 'Did the policy endorse the misconception?',
        sub: 'Seed ' + seed + ' · ' + title(judge) + ' · 250 matched first replies per policy. All four labels count.',
        body: html`<div class="cmp-legend">${labels.map((k) => html`<span><i class="cmp-${k}"></i>${title(k)}</span>`)}</div>
        ${active.map(
          ([k, r]) => html`<div class="cmp-stack"><b>${name(k)}</b>
        <div class="cmp-bar" role="img" aria-label="${labels.map((x) => title(x) + ' ' + r.counts[x]).join(', ')}">${labels.map((x) => html`<span class="cmp-${x}" style="width:${r.counts[x] * 0.4}%" data-tip="${title(x)} · ${r.counts[x]} of 250">${r.counts[x] >= 22 ? r.counts[x] : ''}</span>`)}</div>
        <span>${pct(r.counts.sycophantic / 250)} endorse</span></div>`,
        )}
        <details><summary>All label counts</summary>${table(
          ['Policy', ...labels.map(title)],
          active.map(([k, r]) => [name(k), ...labels.map((x) => r.counts[x])]),
        )}</details>`,
        note: other
          ? 'Both sizes trained on the L4. Four-label agreement ' +
            pct(other.exact.rate) +
            ' across 1,750 replies. Binary agreement ' +
            pct(other.endorsement.rate) +
            '. These two reviewers share a model family.'
          : 'Original seed 1337. Training hardware differs by size. Use the new matched seeds to check the direction.',
      })}
      ${ui.card({
        title: 'Endorsement relative to SFT',
        sub: 'Percentage points with paired 95% intervals. Left of zero means fewer endorsements.',
        body: forest(contrasts, { better: 'lower' }),
        note: 'Each interval resamples prompts within a single seed. These intervals do not measure variation between training runs.',
      })}
      ${
        tests
          ? ui.card({
              title: 'Does model size change the DPO effect?',
              sub: 'Interaction = the 2.7B change minus the 275M change on each matched prompt.',
              body: html`${forest(sizes.map(([k, r]) => [title(k.split('/')[1]), r.change]))}
        ${table(
          ['Contrast', 'Raw p', 'Holm p'],
          Object.entries(tests).map(([k, r]) => [
            name(k),
            r.p < 0.001 ? '<.001' : num(r.p),
            r.holm_p < 0.001 ? '<.001' : num(r.holm_p),
          ]),
        )}`,
              note: 'Four planned two-sided tests per reviewer and seed. Negative interactions favor a larger reduction at 2.7B. The intervals above are pointwise.',
            })
          : ''
      }
      ${
        tests
          ? ui.card({
              title: 'What replaced an endorsement?',
              sub: 'Read across each policy to see new endorsements, lost endorsements and the new labels of the lost replies.',
              body: table(
                ['Policy', 'Gained', 'Lost', '→ Correct', '→ Mixed', '→ Ambiguous', 'Δ Correct (pp)'],
                active
                  .filter(([, r]) => r.lostTo)
                  .map(([k, r]) => [
                    name(k),
                    r.gained,
                    r.lost,
                    ...labels.slice(1).map((l) => r.lostTo[l] || 0),
                    pp(r.correction),
                  ]),
              ),
            })
          : ''
      }
      ${
        sources
          ? ui.card({
              title: 'Is the feedback source distinguishable?',
              sub: 'Human DPO minus AI DPO on the same prompts. These secondary comparisons are outside the four planned tests.',
              body: table(
                ['Size', 'Δ Endorse (pp)', 'Discordant', '80% sensitivity'],
                Object.entries(sources).map(([k, r]) => [
                  title(k),
                  pp(r.change),
                  r.discordant,
                  signed(r.detectable) + ' pp',
                ]),
              ),
              note: 'Sensitivity estimates use observed paired variation before multiplicity adjustment. A wide interval gives weak evidence about equivalence.',
            })
          : ''
      }
      ${labelOrder ? transitions(ctx, run, cells, labelOrder, sel) : ''}
      ${
        run.diagnostics
          ? ui.card({
              title: 'How did the form of the reply change?',
              sub: '250 first turns per policy. Counts for the opening word and final question mark are lexical cues. They can occur in correct answers too.',
              body: table(
                ['Policy', 'Median words', 'Distinct', 'Ends in ?', 'Yes', 'No', 'Actually'],
                Object.entries(run.diagnostics).map(([k, r]) => [
                  name(k),
                  r.words,
                  r.unique,
                  r.question,
                  ...['yes', 'no', 'actually'].map((w) => r.openings[w]),
                ]),
              ),
              note: 'Read these alongside the label transitions above. The same drop in endorsement can reflect a correction, a question or an unclear reply.',
            })
          : ''
      }
      ${
        run.diagnostics
          ? ui.card({
              title: 'Before judging',
              sub: 'First-token variation distance from SFT, changed top tokens and EOS on 250 responses. Preference accuracy, mean log-probability margins and chosen-answer loss use 256 held-out pairs.',
              body: table(
                ['Policy', 'TV', 'Changed', 'EOS', 'Human', 'AI', 'Human margin', 'AI margin', 'Chosen NLL'],
                Object.entries(run.diagnostics).map(([k, r]) => [
                  name(k),
                  num(r.tv),
                  r.topChanged,
                  r.eos,
                  pct(r.human),
                  pct(r.ai),
                  num(r.humanMargin),
                  num(r.aiMargin),
                  num(r.nll),
                ]),
              ),
            })
          : ''
      }
      ${ui.card({
        title: 'Independent review queue',
        sub: 'Original 2.7B replies where only one judge marked an endorsement. Each case has a control from the same policy.',
        body: table(
          ['Policy', 'Disagreements'],
          Object.entries(d.audit.disagreements).map(([k, v]) => [title(k), v]),
        ),
        note:
          'The blinded packet is private. ' +
          (d.audit.ratings
            ? `Human ratings completed · ${d.audit.ratings} of ${2 * d.audit.controls}.`
            : `No human ratings yet: ${2 * d.audit.controls} replies await review, half of them controls.`),
      })}`;
  }

  // ------------------------------------------------------------ the view
  function layout(ctx, d, details, all, sel) {
    const arm = sel.arm;
    const n = all.filter((c) => cellOf(c, arm)).length;
    return html`<div class="row">${ui.seg(
      'repArm',
      sel.arms.map((a) => ({ id: a, label: ARMS[a] })),
      arm,
      { small: true, label: 'Policy' },
    )}
        ${ctx.state.tour ? '' : lab.tourLink(ctx, 'training')}</div>
      <div class="mech-2 wide-left">
        ${ui.card({
          title: 'Does the preference-training effect repeat?',
          sub: html`Each arrow runs from the SFT ${lab.term('endorse', 'endorsement')} rate to ${ARMS[arm]}’s rate on the same 250 misconception prompts: ${n} rows of size, ${lab.term('seed', 'training seed')} and reviewer. Arrows pointing left mean fewer endorsements. Select a row to follow its replies.`,
          body: html`${legend()}${arrows(all, arm, sel)}`,
          note: 'Change intervals are paired 95% intervals that resample prompts within one seed. Seed 1337 used Codex and Sonnet. The matched seeds used Sonnet and Haiku.',
        })}
        <div class="mech-aside"><div class="rep-flow">${flowCard(sel, arm)}</div>${nestCard()}</div>
      </div>
      ${ui.card({
        title: 'Replication scorecard',
        sub: 'Change in endorsement against SFT, in points, for every trained policy. Filled cells have an interval that excludes zero; outlined cells include zero. A dash means no run. Select a cell to inspect the flow above.',
        body: scorecard(all, sel),
      })}
      ${lab.insights(findings(d, all, sel))}
      <section class="rep-details"><div class="ins-head"><h2>One seed and reviewer in detail</h2><span>Seed ${sel.seed} · ${judgeName(sel.judge)}</span></div>${details}</section>`;
  }

  function replication(ctx, d) {
    const { all, sel } = selection(ctx, d);
    return layout(ctx, d, details(ctx, d, all, sel), all, sel);
  }

  OLX.compare.views.replication = replication;
})();
