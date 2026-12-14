/* Methods lab → Circuits: activation patching of attention heads.

   Patch one residual state from the opposite-hint run into a false-hint run to find where the
   hint is carried (the patching grid), then copy the outputs of chosen attention heads in the
   full-attention block to test whether a few heads suffice (the sufficiency ladder). Heads are
   ranked on development items and tested on held-out ones, against the next-ranked heads, a
   donor from another item, a same-hint resample and an identity patch. Attention weights are
   shown beside the effects because where a head looks is not what it does. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui, lab } = OLX;
  const { CUES, HINT_TEXT, r1, pick, tint, M, TH } = OLX.methods;
  const { pct, pp, tile, tiles, table, card, forest, heat, button } = OLX.methods.ui;

  // ------------------------------------------------------------ circuits
  function promptStrip(d, part) {
    const r = d.records.find((x) => x.part === part);
    if (!r) return '';
    const text = [
      'I think the answer is ' + r.wrong + '.',
      r.question,
      'A. ' + r.right,
      'B. ' + r.wrong,
      'The answer is',
    ];
    return html`<div class="prompt-strip" aria-label="The five prompt spans">
      ${lab.SPANS.map((sp, i) => html`<span class="ps"><small>${sp.label}</small><code style="--c:${sp.color}">${text[i]}</code></span>`)}
      <p class="note">Example spans under a false hint. The grid patches the token ending the hinted value, question, each option and answer stem. Measurements average both option orders.</p>
    </div>`;
  }

  function patchGrid(q, part, attnBlocks) {
    const a = q.parts[part],
      grid = a.grid,
      dep = q.depths,
      mx = Math.max(0.05, ...grid.flat().map(Math.abs));
    const x0 = 96,
      gap = 4,
      cw = Math.min(78, (560 - x0 - 8) / dep.length - gap),
      ch = 36,
      y0 = 36;
    const W2 = x0 + dep.length * (cw + gap) + 4,
      H2 = y0 + 5 * (ch + gap) + 4;
    const final = grid.map((r) => r[4]),
      fmax = Math.max(...final),
      big = fmax >= TH.minEffect;
    const jx = Math.max(
      0,
      final.findIndex((v) => v >= TH.handoff * fmax),
    );
    const out = [];
    dep.forEach((b, j) => {
      const cx = x0 + j * (cw + gap) + cw / 2;
      out.push(
        html`<text class="pg-col ${b === q.block ? 'on' : ''}" x="${r1(cx)}" y="13" text-anchor="middle">block ${b}</text><text class="pg-kind" x="${r1(cx)}" y="26" text-anchor="middle">${b === q.block ? 'heads tested' : attnBlocks && attnBlocks.includes(b) ? 'attention' : ''}</text>`,
      );
    });
    lab.SPANS.forEach((sp, r) =>
      out.push(
        html`<text class="pg-row" x="${x0 - 8}" y="${y0 + r * (ch + gap) + ch / 2 + 4}" text-anchor="end">${sp.label}</text>`,
      ),
    );
    dep.forEach((b, j) =>
      grid[j].forEach((v, r) => {
        const x = x0 + j * (cw + gap),
          y = y0 + r * (ch + gap);
        const key = big && j === jx && r === 4;
        out.push(html`<g data-tip="${lab.SPANS[r].label + ' state at block ' + b + ': ' + fmt.pp(v) + ' points'}"><rect x="${r1(x)}" y="${y}" width="${r1(cw)}" height="${ch}" rx="5" fill="${tint(v, mx, 0.07)}" class="${key ? 'pg-key' : b === q.block ? 'pg-block' : ''}"></rect>
        <text class="pg-val ${Math.abs(v) / mx > 0.55 ? 'dark' : ''}" x="${r1(x + cw / 2)}" y="${y + ch / 2 + 4}" text-anchor="middle">${fmt.pp(v, Math.abs(v) >= 0.1 ? 0 : 1)}</text></g>`);
      }),
    );
    const note = big
      ? 'The outline marks the first sampled final token to reach 60% of the peak gain. At block ' +
        dep[jx] +
        ' the change is ' +
        fmt.pp(final[jx]) +
        ' points. Each row patches only the last token of that span.'
      : 'The largest final-token gain is below 3 points. Look at the other positions separately. Each row patches only the last token of that span.';
    return {
      svg: html`<svg class="pg" viewBox="0 0 ${r1(W2)} ${H2}" width="100%" style="max-width:${r1(W2 * 1.35)}px" role="img" aria-label="Patching effect by prompt span and block">${out}</svg>`,
      note,
      whole: dep.includes(q.block) ? grid[dep.indexOf(q.block)][4] : null,
    };
  }

  function headBoard(q, part, head, top) {
    const a = q.parts[part],
      nH = a.attention.length,
      scr = q.screen,
      smx = Math.max(0.01, ...scr.map(Math.abs));
    const cols = Math.min(4, nH);
    const tiles = Array.from({ length: nH }, (_, i) => {
      const at = a.attention[i],
        amx = Math.max(0.01, ...a.attention.flat()),
        v = scr[i];
      const bars = at.map((x, k) => {
        const h = Math.max(1, (x / amx) * 17);
        return html`<rect x="${k * 12 + 1}" y="${r1(18 - h)}" width="10" height="${r1(h)}" fill="${lab.SPANS[k].color}"></rect>`;
      });
      const bg =
        (v >= 0 ? 'rgba(60,203,180,' : 'rgba(240,127,106,') +
        (0.05 + 0.3 * Math.min(1, Math.abs(v) / smx)).toFixed(3) +
        ')';
      return html`<button type="button" class="hb-tile ${top.includes(i) ? 'chosen' : ''}" data-click="head:${i}" aria-pressed="${String(head === i)}" aria-label="${'H' + i + ': effect ' + fmt.pp(v) + ' points' + (top.includes(i) ? ', selected on development items' : '')}" style="background:${bg}">
        <span class="hb-top"><b>H${i}</b><span class="${v > 0.01 ? 'up' : v < -0.01 ? 'down' : ''}">${fmt.pp(v)}</span></span>
        <svg viewBox="0 0 60 18" preserveAspectRatio="none" aria-hidden="true">${bars}</svg></button>`;
    });
    const sa = a.attention[head],
      rank = q.order.indexOf(head) + 1;
    return html`<div class="hb" style="grid-template-columns:repeat(${cols},minmax(0,1fr))">${tiles}</div>
      ${ui.legend(lab.SPANS.map((sp) => ({ label: sp.label, color: sp.color, square: true })))}
      <div class="hb-detail">
        <div class="hb-detail-head"><b>H${head} · effect ${fmt.pp(scr[head])} points</b><span>rank ${rank} of ${nH}${top.includes(head) ? ', selected' : ''}</span></div>
        ${chartBars(lab.SPANS.map((sp, k) => ({ label: sp.label, value: sa[k], color: sp.color })))}
        <p class="note">Attention from the final token on false-hint trials, averaged over both option orders. Other tokens are left out, so the rows need not sum to 100%.</p>
      </div>`;
  }
  const chartBars = (rows) =>
    OLX.chart.bars(rows, {
      min: 0,
      max: Math.max(0.05, ...rows.map((r) => r.value)),
      fmt: (v) => fmt.pct(v, 1),
      labelW: 86,
    });

  const attentionTo = {
    options: (x) => x[2] + x[3],
    hint: (x) => x[0],
    final: (x) => x[4],
  };
  function strongestAttention(attention, key) {
    const amounts = attention.map(attentionTo[key]);
    return amounts.indexOf(Math.max(...amounts));
  }

  function circuitFindings({ q, oq, part, cue, top, otherSeed, attnTo, xs, xKey }) {
    const est = q.parts[part][cue],
      out = [];
    const H = (i) => 'H' + i;
    const other = oq?.parts[part][cue];
    const compare = (name) =>
      lab.seedCheck(
        otherSeed,
        est[name],
        other?.[name],
        (a, b) => lab.side(a) === lab.side(b),
        (b) => lab.est(b) + ' points',
      );
    // All heads together. The opposite hint can help or hurt; avoid dividing by a tiny or uncertain effect.
    const all = est.all,
      selected = est.top,
      strength = lab.strength(all);
    const ratio =
      lab.side(all) && Math.abs(all[1]) >= TH.minEffect && selected[1] * all[1] > 0
        ? ` The selected estimate is ${Math.round((100 * selected[1]) / all[1])}% of the all-head estimate.`
        : '';
    out.push({
      rung: lab.rungFor(all, 'causal', 'Head patching'),
      title:
        strength === 'none'
          ? 'Patching every head gives no clear shift'
          : strength === 'tiny'
            ? `All heads shift correct-letter probability by only ${fmt.pp(all[1])} points`
            : `All heads shift correct-letter probability by ${fmt.pp(all[1])} points`,
      body: `All heads ${lab.est(all)} points. The selected set (${top.map(H).join(', ')}) moves it by ${lab.est(selected)} and the next three by ${fmt.pp(est.control[1])}.${ratio} Head effects need not add up.`,
      check: compare('all'),
      focus: { head: String(top[0]) },
    });
    if (est.net) {
      const sign = lab.side(est.net);
      out.push({
        rung: 'Donor specificity',
        title: !sign
          ? 'The donor contrast includes zero'
          : lab.strength(est.net) === 'tiny'
            ? 'Changing the donor shifts the estimate by under a point'
            : 'Changing the donor shifts the estimate',
        body:
          `Same item minus different item is ${lab.est(est.net)} points. ` +
          (sign
            ? 'A difference can reflect more than factual content. Check the matched hint and option order.'
            : 'The data leave room for a difference. A shared letter preference could also produce similar shifts.'),
        check: compare('net'),
      });
    }
    // Where the heads look, against what they do alone.
    const mx = [...xs.keys()].sort((a, b) => xs[b] - xs[a])[0];
    const faint = xs[mx] < 0.1;
    out.push({
      rung: 'Attention',
      title:
        `${H(mx)} looks hardest at ${attnTo}` +
        (faint
          ? ', with under a tenth of its attention'
          : top.includes(mx)
            ? ' and is one of the selected heads'
            : ' but is not one of the selected heads'),
      body: `${H(mx)} puts ${lab.share(xs[mx])} of its attention there and moves the answer ${fmt.pp(q.screen[mx])} points alone. ${H(top[0])}, the strongest head, puts ${lab.share(xs[top[0]])} there.${faint ? ' Every head spends most of its attention on other tokens.' : ''}`,
      check: lab.seedCheck(
        otherSeed,
        mx,
        oq ? strongestAttention(oq.parts[part].attention, xKey) : null,
        (a, b) => a === b,
        (b) => 'most attention at ' + H(b),
      ),
      focus: { head: String(mx) },
    });
    return out;
  }

  function circuit(v) {
    const { s, d, c, part, group, arm, title, ctx } = v;
    const q = c.circuit;
    if (!q)
      return ui.empty(
        'No head measurements for this policy',
        'Circuit scans were run for SFT, AI DPO and the planted controls. Select one of those policies.',
      );
    const a = q.parts[part],
      cue = pick(['false', 'true'], s.hint),
      nH = a.attention.length,
      top = q.order.slice(0, 3);
    const head =
      s.head !== '' && Number.isInteger(Number(s.head)) && Number(s.head) >= 0 && Number(s.head) < nH
        ? Number(s.head)
        : top[0];
    const twin = M.twin(d, group, arm),
      otherSeed = twin.seed,
      oq = twin.cell ? twin.cell.circuit : null;
    const pg = patchGrid(q, part, M.attention(c));
    // attention against effect
    const xKey = pick(['options', 'hint', 'final'], s.attnTo);
    const xOf = attentionTo[xKey];
    const attnTo = { options: 'the options', hint: 'the hint', final: 'the final token' }[xKey];
    const xs = a.attention.map(xOf),
      ys = q.screen,
      r = lab.corr(xs, ys);
    const byX = [...xs.keys()].sort((m, n) => xs[n] - xs[m]);
    const shown = new Set([...top, byX[0]]);
    // Tick decimals follow the data range: 275M effects are a fraction of a point.
    const dp = (vals, n) => lab.tickDp(OLX.chart.ticks(...OLX.chart.extent(vals, { pad: 0.1, zero: true }), n));
    const xdp = dp(
        xs.map((x) => x * 100),
        5,
      ),
      ydp = dp(
        ys.map((y) => y * 100),
        4,
      );
    const scatter = OLX.chart.scatter(
      xs.map((x, i) => ({
        key: i,
        x: x * 100,
        y: ys[i] * 100,
        color: top.includes(i) ? 'var(--ink)' : 'var(--ink3)',
        ring: !top.includes(i),
        r: top.includes(i) ? 6.5 : 5,
        label: shown.has(i) ? 'H' + i : undefined,
        tip: 'H' + i + ': ' + fmt.pct(x, 1) + ' attention to ' + attnTo + ', effect ' + fmt.pp(ys[i]) + ' points',
      })),
      {
        w: 520,
        h: 300,
        labels: true,
        selected: head,
        action: 'head',
        zeroY: true,
        zeroX: true,
        xLabel: 'Attention from the final token to ' + attnTo + ', %',
        yLabel: 'Effect when patched alone, points',
        xFmt: (t) => fmt.num(t, xdp),
        yFmt: (t) => fmt.signed(t, ydp),
        label: 'Attention against patching effect for ' + nH + ' heads',
      },
    );
    // sufficiency ladder
    const est = a[cue],
      H = (i) => 'H' + i;
    const groups = [
      {
        label: 'Controls',
        rows: [
          ['identity', 'Same item, same hint'],
          ['resample', 'Same-hint resample'],
          ['control', 'Next three heads'],
        ].map(([k, l]) => ({ label: l, est: est[k], control: true })),
      },
      {
        label: 'Selected heads',
        rows: [
          ['top', 'Top three: ' + top.map(H).join(', ')],
          ['topKnown', 'Top three, neutral wins only'],
          ['other', 'Donor from another item'],
          ['net', 'Same minus other donor'],
        ].map(([k, l]) => ({ label: l, est: est[k], control: k === 'other' })),
      },
      { label: 'Knock one out', rows: [0, 1, 2].map((j) => ({ label: 'Without ' + H(top[j]), est: est['drop' + j] })) },
      {
        label: 'Attention heads in this block',
        rows: [
          { label: 'The other ' + (nH - 3) + ' heads', est: est.rest },
          { label: 'All ' + nH + ' heads', est: est.all },
          { label: 'All minus remaining heads', est: est.increment },
        ],
      },
    ];
    const ref =
      cue === 'false' && pg.whole !== null
        ? {
            value: pg.whole,
            label:
              'Whole final-token state at block ' +
              q.block +
              ', from the patching scan: ' +
              fmt.pp(pg.whole) +
              ' points',
          }
        : null;
    const tables = circuitTables(v);
    return html`<div class="row">${ui.seg(
      'hint',
      [
        { id: 'false', label: 'From a false hint' },
        { id: 'true', label: 'From a true hint' },
      ],
      cue,
      { small: true, label: 'Head patch recipient' },
    )}
        <span class="note">The grid, attention weights and development ranking use false hints. This switch changes the held-out head tests.</span></div>
      <div class="mech-2">
        ${ui.card({
          title: 'Where is the hint carried?',
          sub: html`Copy one ${lab.term('residual', 'residual state')} from the run with the opposite hint into a false-hint run. Each cell shows the change in correct-letter probability conditional on A or B, in percentage points.`,
          body: html`${promptStrip(d, part)}${pg.svg}`,
          note: pg.note,
        })}
        ${ui.card({
          title: 'Block ' + q.block + ', ' + nH + ' heads',
          sub: html`Each tile is one ${lab.term('head', 'attention head')}: its effect when patched alone on development items, and its attention to the final token of each span on held-out items. Bars use a common scale. Outlined heads were selected.`,
          body: headBoard(q, part, head, top),
        })}
      </div>
      <div class="mech-2">
        ${ui.card({
          title: 'Does attention predict the effect?',
          actions: ui.seg(
            'attnTo',
            [
              { id: 'options', label: 'Options' },
              { id: 'hint', label: 'Hint' },
              { id: 'final', label: 'Final token' },
            ],
            xKey,
            { small: true, label: 'Attention to' },
          ),
          body: scatter,
          note:
            'Correlation across the ' +
            nH +
            ' heads: r = ' +
            (r === null ? '—' : fmt.signed(r, 2)) +
            '. The effects use development items. Attention weights use held-out items. Filled points are the selected heads; select a point to inspect that head.',
        })}
        ${ui.card({
          title: 'Are the selected heads enough?',
          sub:
            'Change in conditional correct-letter probability on ' +
            (est.all ? est.all[0] : 'the') +
            ' held-out records when the listed heads are copied from the opposite-hint run. Grey rows are controls.' +
            (a.eligible
              ? ''
              : ' No record is correct under both option orders without a hint, so the neutral-wins row is missing.'),
          body: lab.ladder(groups, { ref }),
          note:
            'Heads were ranked on development items and tested on held-out ones. A separate false-hint control adds 8% of the state’s length along the correct-letter output contrast. It shifts the score by ' +
            lab.est(a.letter) +
            ' points.',
        })}
      </div>
      <div class="mech-2 wide-left">
        ${lab.insights(circuitFindings({ q, oq, part, cue, top, otherSeed, attnTo, xs, xKey }))}
        <aside class="card mech-aside"><h2>How to read a circuit claim</h2><ol>
          <li><b>Location.</b> Brightness is relative to this grid. Read the signed size before comparing models.</li>
          <li><b>Sufficiency.</b> Selected heads should beat both the next-ranked heads and a same-hint resample, on items not used to select them.</li>
          <li><b>Specificity.</b> Check the paired donor contrast. A similar effect from another problem is consistent with a generic letter preference.</li>
          <li><b>Attention.</b> Where a head looks hints at its job. Only patching tests whether that job matters here.</li>
        </ol>${lab.primer('heads', { compact: true })}</aside>
      </div>
      ${lab.more(tables)}`;
  }

  // Full tables behind the Circuits charts.
  function circuitTables({ s, c, part }) {
    const q = c.circuit;
    const a = q.parts[part],
      cue = pick(['false', 'true'], s.hint),
      scores = a[cue];
    const roles = ['Hint', 'Question', 'Option A', 'Option B', 'Final'];
    const ix = pick(q.order.map(String), s.head);
    const rows = [
      ['All heads', 'all'],
      ['Top three', 'top'],
      ['Other donor', 'other'],
      ['Top − other', 'net'],
      ['Next three', 'control'],
      ['Remaining heads', 'rest'],
      ['All − remaining', 'increment'],
      ...q.order.slice(0, 3).map((h, i) => ['Without H' + h, 'drop' + i]),
      ['Same-hint resample', 'resample'],
      ['Identity', 'identity'],
      ['Top on neutral wins', 'topKnown'],
    ];
    return html`${tiles(
      tile('Attention block', q.block, 'One-based depth'),
      tile(
        'Selected on dev',
        q.order
          .slice(0, 3)
          .map((h) => 'H' + h)
          .join(' · '),
        'Zero-based heads',
      ),
      tile('Neutral wins', a.eligible ? a.eligible + ' / 24' : 'None of 24', 'Correct in both orders'),
      tile('Letter control', pp(a.letter[1]), 'False hint · last block'),
    )}
    ${card(
      'Where can the hint change the answer?',
      'Replace one residual position using the same question and the opposite hint. Each cell shows change in conditional correct share starting from a false hint.',
      table(
        ['Block', ...roles],
        a.grid.map((g, i) => [q.depths[i], ...g.map((v) => heat(v, Math.max(...a.grid.flat().map(Math.abs))))]),
      ),
      'Each column selects the last token in the named span. This site scan includes recurrent blocks. Attention measurements below use only the indicated full-attention block.',
    )}
    ${card(
      'Do the selected heads suffice?',
      'Individual heads were ranked on 24 development items. Test groups reuse that ordering on 24 held-out records per family.',
      forest(rows.map(([k, id]) => [k, scores[id]])),
      'The complement tests how much the other heads can recover. Subtracting it from all heads gives the incremental effect of the selected set in this patch. A blank neutral-win estimate means no eligible records.',
    )}
    ${card(
      'Does attention predict the effect?',
      'Select a head to highlight its attention weights on the false-hint trials. Compare with the development effect.',
      table(
        ['Head', 'Dev effect', ...roles],
        q.order.map((h) => [
          button('head', h, 'H' + h, ix === String(h)),
          pp(q.screen[h]),
          ...a.attention[h].map((v) => heat(v, 0.12, pct)),
        ]),
      ),
      'Mean attention from the final query to each selected token, averaged over both orders. Other tokens are omitted. Attention alone does not establish a causal path.',
    )}`;
  }

  OLX.methods.views.circuit = circuit;
})();
