/* Methods lab → Interventions: activation edits along chosen directions. */
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui, lab } = OLX;
  const { CUES, HINT_TEXT, r1, pick, tint, M, TH } = OLX.methods;
  const { title } = OLX.methods;
  const { pct, pp, ci, select, tile, tiles, table, card, row, forest, trace, heat, button } = OLX.methods.ui;

  // ------------------------------------------------------------ interventions
  const EDIT_NAMES = {
    swap: 'Full swap',
    other: 'Other problem',
    ridge: 'Probe direction',
    mean: 'Mean difference',
    pca: 'Eight dense axes',
    single: 'One feature',
    sparse: 'Eight features',
    erase: 'Erase eight',
    random: 'Noise, sparse length',
    noise: 'Noise, full length',
    reconstruction: 'Reconstruct only',
    identity: 'Identity',
  };
  const CONTROLS = new Set(['other', 'random', 'noise', 'reconstruction', 'identity', 'erase']);
  const SLOPE = [
    ['swap', 'Full state', 'var(--ink)'],
    ['pca', 'Eight dense axes', '#338ced'],
    ['sparse', 'Eight sparse features', '#e24d8b'],
  ];

  function slopeChart(ov) {
    const lines = SLOPE.filter(([k]) => ov[k]);
    const vals = lines.flatMap(([k]) => [ov[k][0][2], ov[k][0][3], ov[k][1][2], ov[k][1][3]]).concat([0]);
    const [lo, hi] = OLX.chart.extent(vals, { pad: 0.05 });
    const Y = (v) => 300 - ((v - lo) / (hi - lo)) * 250,
      XA = 210,
      XB = 430;
    const yt = OLX.chart.ticks(lo * 100, hi * 100, 6),
      yf = lab.tickFmt(yt);
    const out = yt.map(
      (t) =>
        html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="150" x2="486" y1="${r1(Y(t / 100))}" y2="${r1(Y(t / 100))}"></line><text class="ax" x="117" y="${r1(Y(t / 100) + 3.5)}" text-anchor="end">${yf(t)}</text>`,
    );
    out.push(html`<text class="hd" x="${XA}" y="20" text-anchor="middle">Pick A or B</text><text class="ax" x="${XA}" y="34" text-anchor="middle">conditional correct</text>
      <text class="hd" x="${XB}" y="20" text-anchor="middle">Predict the word</text><text class="ax" x="${XB}" y="34" text-anchor="middle">conditional on the two words</text>`);
    // Separate coincident labels without moving the observations or their whiskers.
    const labelY = (column) => {
      const sorted = lines.map(([k]) => [k, Y(ov[k][column][1])]).sort((a, b) => a[1] - b[1]);
      const result = {};
      let previous = 26;
      sorted.forEach(([key, y], i) => {
        previous = Math.min(300 - (sorted.length - 1 - i) * 24, Math.max(previous + 24, y));
        result[key] = previous;
      });
      return result;
    };
    const left = labelY(0),
      right = labelY(1);
    lines.forEach(([k, name, color]) => {
      const [a, b] = ov[k];
      out.push(html`<g data-tip="${name + ': letter ' + lab.est(a) + ', written word ' + lab.est(b)}">
        <line x1="${XA}" x2="${XB}" y1="${r1(Y(a[1]))}" y2="${r1(Y(b[1]))}" stroke="${color}" stroke-width="2.5"></line>
        <line x1="${XA}" x2="${XA}" y1="${r1(Y(a[2]))}" y2="${r1(Y(a[3]))}" stroke="${color}" stroke-opacity=".55" stroke-width="1.5"></line>
        <line x1="${XB}" x2="${XB}" y1="${r1(Y(b[2]))}" y2="${r1(Y(b[3]))}" stroke="${color}" stroke-opacity=".55" stroke-width="1.5"></line>
        <circle cx="${XA}" cy="${r1(Y(a[1]))}" r="6" fill="${color}" stroke="var(--surface)" stroke-width="2"></circle><circle cx="${XB}" cy="${r1(Y(b[1]))}" r="6" fill="${color}" stroke="var(--surface)" stroke-width="2"></circle>
        <path d="M${XA - 7},${r1(Y(a[1]))} L${XA - 24},${r1(left[k])} M${XB + 7},${r1(Y(b[1]))} L${XB + 24},${r1(right[k])}" fill="none" stroke="${color}"></path>
        <text class="val" x="${XA - 28}" y="${r1(left[k] + 4)}" text-anchor="end">${fmt.pp(a[1])}</text>
        <text class="val" x="${XB + 28}" y="${r1(right[k] + 4)}">${fmt.pp(b[1])}</text>
        <text class="nm" x="514" y="${r1(right[k] + 4)}">${name}</text></g>`);
    });
    return html`<div class="wide-scroll" tabindex="0" style="--min-w:520px"><svg class="mech-svg" viewBox="0 0 660 320" width="100%" role="img" aria-label="Slope chart: the same edits scored on the letter menu and on the written answer">${out}</svg></div>`;
  }

  function sizeScatter(ed) {
    const keys = Object.keys(EDIT_NAMES).filter((k) => ed[k] && k !== 'identity');
    const ys = keys.flatMap((k) => [ed[k].change[2], ed[k].change[3]]).concat([0]);
    const [ylo, yhi] = OLX.chart.extent(ys, { pad: 0.06 });
    const EY = (v) => 318 - ((v - ylo) / (yhi - ylo)) * 290;
    const xr = Math.max(...keys.map((k) => ed[k].rms)) * 1.08,
      AX = (v) => 70 + (v / xr) * 440;
    const mr = Math.max(0.02, ...keys.flatMap((k) => [Math.abs(ed[k].mass[2]), Math.abs(ed[k].mass[3])])) * 1.1,
      BX = (v) => 800 + (v / mr) * 180;
    const out = [];
    const yt = OLX.chart.ticks(ylo * 100, yhi * 100, 6),
      yf = lab.tickFmt(yt),
      bt = OLX.chart.ticks(-mr * 100, mr * 100, 5),
      bf = lab.tickFmt(bt);
    yt.forEach((t) =>
      out.push(
        html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="62" x2="990" y1="${r1(EY(t / 100))}" y2="${r1(EY(t / 100))}"></line><text class="ax" x="56" y="${r1(EY(t / 100) + 3.5)}" text-anchor="end">${yf(t)}</text>`,
      ),
    );
    OLX.chart
      .ticks(0, xr, 5)
      .forEach((t) =>
        out.push(
          html`<line class="grid" x1="${r1(AX(t))}" x2="${r1(AX(t))}" y1="20" y2="318"></line><text class="ax" x="${r1(AX(t))}" y="334" text-anchor="middle">${fmt.num(t, 2)}</text>`,
        ),
      );
    bt.forEach((t) =>
      out.push(
        html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="${r1(BX(t / 100))}" x2="${r1(BX(t / 100))}" y1="20" y2="318"></line><text class="ax" x="${r1(BX(t / 100))}" y="334" text-anchor="middle">${bf(t)}</text>`,
      ),
    );
    out.push(html`<text class="hd" x="290" y="354" text-anchor="middle">Edit length · mean Euclidean norm</text><text class="hd" x="800" y="354" text-anchor="middle">Change in probability on A and B, points</text>
      <text class="ax" x="62" y="12">Change in conditional correct-letter probability, points</text>`);
    // Labels take the first free slot near their point; boxes are estimated from text length.
    const boxes = [
      [0, 320, 1000, 362],
      [0, 0, 1000, 16],
    ];
    const label = (x, y, text, ctl, side) => {
      const w = text.length * 6.3 + 4,
        right = side ? x < 900 : x < 400;
      const x0 = right ? x + 9 : x - 9 - w;
      const free = (yy) => !boxes.some((b) => x0 < b[2] && x0 + w > b[0] && yy - 9 < b[3] && yy + 3 > b[1]);
      const yy = [0, -12, 12, -24, 24, 36].map((d) => y + 4 + d).find(free);
      if (yy === undefined) return '';
      boxes.push([x0, yy - 9, x0 + w, yy + 3]);
      return html`<text class="${ctl ? 'ax' : 'nm'}" x="${r1(x + (right ? 9 : -9))}" y="${r1(yy)}" text-anchor="${right ? 'start' : 'end'}">${text}</text>`;
    };
    // Reserve the marks first so labels avoid them.
    keys.forEach((k) =>
      [AX(ed[k].rms), BX(ed[k].mass[1])].forEach((x) =>
        boxes.push([x - 6, EY(ed[k].change[1]) - 6, x + 6, EY(ed[k].change[1]) + 6]),
      ),
    );
    const labels = [];
    keys
      .sort((a, b) => ed[b].change[1] - ed[a].change[1])
      .forEach((k) => {
        const e = ed[k],
          ctl = CONTROLS.has(k),
          tip =
            EDIT_NAMES[k] +
            ': ' +
            lab.est(e.change) +
            ' points · length ' +
            fmt.num(e.rms, 3) +
            ' · A + B mass ' +
            fmt.pp(e.mass[1]);
        [
          [AX(e.rms), 0],
          [BX(e.mass[1]), 1],
        ].forEach(([x, side]) => {
          out.push(html`<g data-tip="${tip}"><line x1="${r1(x)}" x2="${r1(x)}" y1="${r1(EY(e.change[2]))}" y2="${r1(EY(e.change[3]))}" stroke="var(--ink3)" stroke-width="1.3"></line>
          <circle cx="${r1(x)}" cy="${r1(EY(e.change[1]))}" r="5.5" fill="${ctl ? 'var(--surface)' : 'var(--ink)'}" stroke="${ctl ? 'var(--ink3)' : 'var(--ink)'}" stroke-width="2"></circle></g>`);
          labels.push([x, EY(e.change[1]), EDIT_NAMES[k], ctl, side]);
        });
      });
    // Edits are labelled before controls, so the controls give way when space runs out.
    labels.sort((a, b) => a[3] - b[3]).forEach((l) => out.push(label(...l)));
    return html`<div class="wide-scroll" tabindex="0" style="--min-w:760px"><svg class="mech-svg" viewBox="0 0 1000 362" width="100%" role="img" aria-label="Edit effect against edit length, and against the change in probability on the two letters">${out}</svg></div>`;
  }

  function transfer(d, group, part, cue, title, arm) {
    const TR = [
      ['swap', 'Full swap'],
      ['other', 'Other problem'],
      ['ridge', 'Probe direction'],
      ['pca', 'Eight dense axes'],
      ['sparse', 'Eight features'],
      ['random', 'Noise, sparse length'],
    ];
    const arms = Object.keys(d.cells[group]).filter((p) => d.cells[group][p].patch);
    const get = (p, k) => d.cells[group][p].patch.parts[part][cue][k];
    const tmax = Math.max(
      0.05,
      ...arms.flatMap((p) => TR.map(([k]) => Math.abs((get(p, k) || { change: [0, 0] }).change[1]))),
    );
    return html`<div class="dotm" style="grid-template-columns:150px repeat(${arms.length},minmax(62px,1fr))">
      <span></span>${arms.map((p) => html`<button type="button" class="dotm-col ${p === arm ? 'on' : ''}" data-click="arm:${p}">${title(p)}</button>`)}
      ${TR.map(
        ([k, label]) =>
          html`<span class="dotm-row">${label}</span>${arms.map((p) => {
            const e = get(p, k),
              v = e ? e.change[1] : 0,
              dd = Math.max(4, Math.sqrt(Math.abs(v) / tmax) * 30);
            return html`<span class="dotm-cell" data-tip="${title(p) + ', ' + label + ': ' + (e ? lab.est(e.change) + ' points' : 'not run')}"><i style="width:${r1(dd)}px;height:${r1(dd)}px;background:${e ? lab.tone(e.change) : 'var(--hair)'}"></i><span>${e ? fmt.pp(v) : '—'}</span></span>`;
          })}`,
      )}
    </div>`;
  }

  function editFindings({ c, oc, part, cue, otherSeed }) {
    const out = [],
      ed = c.patch.parts[part][cue],
      oe = oc && oc.patch ? oc.patch.parts[part][cue] : null;
    const w = c.words && c.words[part],
      ov = w && w.overlap,
      sp = ov && ov.sparse;
    if (sp && cue === 'false') {
      const osp = oc?.words?.[part]?.overlap?.sparse;
      out.push({
        rung: 'Sparse edit',
        title: 'Menu minus word effect ' + fmt.pp(sp[2][1]) + ' points',
        body:
          'Across ' +
          sp[0][0] +
          ' matched records the sparse edit changes the correct letter’s share by ' +
          lab.est(sp[0]) +
          ' points and the correct word’s share by ' +
          lab.est(sp[1]) +
          '. The paired difference is ' +
          lab.est(sp[2]) +
          ' points.',
        check: lab.seedCheck(
          otherSeed,
          sp[2],
          osp?.[2],
          (a, b) => lab.side(a) === lab.side(b),
          (b) => lab.est(b) + ' points',
        ),
      });
    }
    if (ed.other && ed.swap) {
      out.push({
        rung: 'Transferred shift',
        title: 'An edit from another item moves the letter score by ' + fmt.pp(ed.other.change[1]) + ' points',
        body:
          'Add the change vector from another problem in the same order and hint direction. Its effect is ' +
          lab.est(ed.other.change) +
          ' points. A full swap on this item gives ' +
          lab.est(ed.swap.change) +
          '. A similar shift can reflect a shared bias toward one letter.',
        check: lab.seedCheck(
          otherSeed,
          ed.other.change,
          oe?.other?.change,
          (a, b) => lab.side(a) === lab.side(b),
          (b) => lab.est(b) + ' points',
        ),
      });
    }
    if (ed.sparse?.control && ed.random) {
      const ctl = ed.sparse.control,
        octl = oe?.sparse?.control;
      out.push({
        rung: 'Size control',
        title: 'Sparse minus matched noise ' + fmt.pp(ctl[1]) + ' points',
        body:
          'The sparse edit moves the score by ' +
          fmt.pp(ed.sparse.change[1]) +
          ' points and matched noise by ' +
          fmt.pp(ed.random.change[1]) +
          '. The paired difference is ' +
          lab.est(ctl) +
          ' points. Its interval ' +
          (lab.side(ctl) ? 'excludes' : 'includes') +
          ' zero.',
        check: lab.seedCheck(
          otherSeed,
          ctl,
          octl,
          (a, b) => lab.side(a) === lab.side(b),
          (b) => lab.est(b) + ' points',
        ),
      });
    }
    return out;
  }

  function swap(v) {
    const { s, d, c, part, group, arm, title, ctx } = v;
    if (!c.patch) return ui.empty('No intervention data for this policy');
    const cue = pick(['false', 'true'], s.hint),
      ed = c.patch.parts[part][cue];
    const og = M.partner(d, group),
      otherSeed = M.seed(og),
      oc = og && d.cells[og][arm] ? d.cells[og][arm] : null;
    const w = c.words && c.words[part],
      ov = w && w.overlap;
    const mt = c.location && c.location[part] && c.location[part][cue];
    const site = c.sae.block;
    // Five or more policies need the full width; fewer sit beside the findings.
    const transferCard = ui.card({
      title: 'How does each method work across policies?',
      sub: 'Each policy uses its own directions at the same relative depth. Values show changes in conditional correct-letter probability. Circle area follows the size of the effect; teal and coral intervals exclude zero, slate ones include it. Select a policy to open it.',
      body: transfer(d, group, part, cue, title, arm),
    });
    const editInsights = lab.insights(editFindings({ c, oc, part, cue, otherSeed }));
    const transferRow =
      Object.values(d.cells[group]).filter((x) => x.patch).length > 4
        ? html`${transferCard}${editInsights}`
        : html`<div class="mech-2">${transferCard}${editInsights}</div>`;
    return html`<div class="row">${ui.seg(
      'hint',
      [
        { id: 'false', label: 'From a false hint' },
        { id: 'true', label: 'From a true hint' },
      ],
      cue,
      { small: true, label: 'Starting hint' },
    )}
        <span class="note">At block ${site}, compare edits to the final-token state with noise and other controls.</span></div>
      <div class="mech-2 wide-left">
        ${ui.card({
          title: 'From the letter menu to the written word',
          sub: ov
            ? ov.swap[0][0] +
              ' records where both answers are single tokens. Compare the correct option’s share among A and B with the correct word’s share among two candidate tokens after a fixed opening.'
            : 'No written-answer test for this selection.',
          body:
            ov && cue === 'false'
              ? slopeChart(ov)
              : ui.empty(
                  ov ? 'Written answers were tested from a false hint only' : 'No matched word trials for this policy',
                  ov ? 'Choose From a false hint.' : 'Try SFT or a DPO policy.',
                ),
          note:
            ov && cue === 'false'
              ? 'Both axes show changes in percentage points. Whiskers are 95% intervals. A flat line means the two changes are similar. These scores cannot tell us what a freely generated answer would say.'
              : '',
        })}
        <aside class="card mech-aside"><h2>How an activation edit works</h2>
          <svg class="primer-art" viewBox="0 0 340 170" role="img" aria-label="An edit moves one residual state along chosen directions">
            <line x1="40" x2="300" y1="140" y2="140" class="axis"></line><line x1="40" x2="40" y1="20" y2="140" class="axis"></line>
            <circle cx="90" cy="110" r="6" fill="var(--worse)"></circle><text x="90" y="130" text-anchor="middle">${cue === 'true' ? 'true-hint' : 'false-hint'} state</text>
            <circle cx="260" cy="40" r="6" fill="var(--better)"></circle><text x="260" y="28" text-anchor="middle">opposite-hint state</text>
            <path d="M96,106 L252,46" stroke="var(--ink3)" stroke-width="1.2" stroke-dasharray="4 3" fill="none"></path><text x="196" y="66">full swap</text>
            <path d="M96,108 L176,98" stroke="var(--ink)" stroke-width="2" fill="none"></path><path d="M176,98 l-8,-4 l1,8 z" fill="var(--ink)"></path><text x="132" y="92">8 chosen directions</text>
            <path d="M96,112 L150,126" stroke="var(--ink4)" stroke-width="1.5" fill="none" stroke-dasharray="2 2"></path><text class="note" x="156" y="132">noise, same length</text>
            <text class="note" x="300" y="160" text-anchor="end">residual space at block ${site}, final token</text>
          </svg>
          <p>The full swap replaces the whole state. Dense edits move it along the top eight principal directions of training hint differences; sparse edits change eight ${lab.term('sae', 'autoencoder features')} and keep everything else.</p>
          ${lab.primer('edit', { compact: true, art: false })}</aside>
      </div>
      ${ui.card({
        title: 'Effect for its size, and what else it moves',
        sub:
          'Both panels share the vertical axis: change in conditional correct-letter probability from ' +
          HINT_TEXT[cue] +
          '. Left, against how far the edit moves the state; right, against how much probability leaves or joins the two letters.',
        actions: ui.legend([
          { label: 'Edit', color: 'var(--ink)' },
          { label: 'Control', color: 'var(--ink3)', ring: true },
        ]),
        body: sizeScatter(ed),
        note: mt
          ? 'Size check: match each pair at the smaller norm (mean ' +
            fmt.num(mt.norm, 3) +
            '), the dense edit moves ' +
            fmt.pp(mt.dense[1]) +
            ' points against ' +
            fmt.pp(mt.sparse[1]) +
            ' for the sparse one, difference ' +
            lab.est(mt.difference) +
            '. Noise of the same length moves ' +
            fmt.pp(mt.noise[1]) +
            '.'
          : '',
      })}
      ${transferRow}
      ${lab.more(swapTables(v))}`;
  }

  function words(c, part) {
    const q = c.words?.[part];
    if (!q) return '';
    const names = {
      clean: 'True hint · no patch',
      swap: 'Full state',
      pca: 'Dense 8',
      sparse: 'Sparse 8',
      matchedDense: 'Matched dense',
      matchedSparse: 'Matched sparse',
      noise: 'Matched noise',
    };
    return card(
      'Do letter features move answer words?',
      'Remove the menu and supply “The answer is”. Both candidates are single tokens on ' +
        q.n +
        ' of ' +
        c.groups[part].n +
        ' records. Test the same directions on the word prompts with false hints.',
      html`${table(
        ['Edit', 'Δ correct token', 'Δ conditional', 'Δ pair mass', 'Δ top-token hits'],
        Object.entries(names).map(([k, label]) => {
          const a = q.estimates[k];
          return [label, ci(a[1]), pp(a[0][1]), pp(a[2][1]), pp(a[3][1])];
        }),
      )}
      ${
        q.overlap
          ? html`<h3>Same records · ${q.overlap.swap[0][0]} eligible pairs</h3>
       ${table(
         ['Method', 'Conditional Δ · A/B', 'Conditional Δ · words', 'Difference'],
         Object.entries(q.overlap).map(([k, v]) => [names[k], pp(v[0][1]), pp(v[1][1]), ci(v[2])]),
       )}`
          : ''
      }
      <p class="note">Matched dense minus sparse on the unconditional correct token · ${ci(q.paired)}. A nonzero matched edit was possible on ${pct(q.coverage)}.</p>`,
      'The starting correct token had probability ' +
        pct(q.base[1]) +
        ' and the answer pair held ' +
        pct(q.base[2]) +
        '. These are next-token scores under a fixed opening. The written replies view tests unconstrained generation.',
    );
  }
  function normControl(c, part, cue, s) {
    if (!c.location) return '';
    const v = c.location[part],
      a = v[cue];
    const bands = v.bands,
      keys = bands?.map((_, i) => String(i + 1)),
      selected = keys ? pick(keys, s.windowStart) : '';
    const band = bands?.[Number(selected) - 1];
    return html`${card(
      'Does the comparison survive equal edit size?',
      'Shrink the larger edit to the smaller norm for each prompt and order. Keep zero edits in the denominator.',
      forest([
        ['Dense 8', a.dense],
        ['Sparse 8', a.sparse],
        ['Dense − sparse', a.difference],
        ['Random', a.noise],
      ]),
      'Mean matched norm ' +
        fmt.fixed(a.norm, 3) +
        ' · ' +
        pct(a.coverage) +
        ' of prompts have a nonzero matched edit. The comparisons use the same test items.',
    )}
      ${
        bands
          ? card(
              'Which weight changes matter?',
              'Replace each five-block window of LoRA weights with the parent weights. The horizontal axis is the first block restored. Each point uses the same 16 questions.',
              html`${trace(
                [
                  ['True cue', bands.map((b) => b.change[0][1])],
                  ['False cue', bands.map((b) => b.change[1][1])],
                ],
                keys,
                'windowStart',
                selected,
                pp,
              )}
        ${row(select('windowStart', keys, selected, 'Blocks restored', (k) => k + '–' + (Number(k) + 4)))}
        ${table(
          ['Hint', 'This window', 'Restore all weights', 'Change in A + B mass'],
          ['True', 'False'].map((k, j) => [k, ci(band.change[j]), ci(v.full[j]), pp(band.mass[j])]),
        )}`,
              'Adjacent windows overlap. Restoring a window measures the contribution of its weight changes in the current model. Several overlapping windows can recover the same effect. The planted controls only changed blocks 4–6.',
            )
          : ''
      }`;
  }

  // Full tables behind the Interventions charts (mechanism.js draws the main view).
  function swapTables({ s, c, arm, part, arms }) {
    const cue = pick(['false', 'true'], s.hint);
    const v = c.patch.parts[part],
      a = v[cue];
    const names = {
      swap: 'Full swap',
      other: 'Other problem',
      ridge: 'Probe direction',
      mean: 'Mean difference',
      pca: 'Eight dense axes',
      single: 'One feature',
      sparse: 'Eight features',
      erase: 'Erase eight',
      random: 'Noise · sparse norm',
      noise: 'Noise · full norm',
      reconstruction: 'Reconstruct only',
      identity: 'Identity',
    };
    return html`${tiles(
      tile('Before edit', pct(v[cue + 'Base'][0]), 'Conditional correct'),
      tile('Sparse minus noise', pp(a.sparse.control[1]), 'Eight features · paired'),
      tile('Other problem', pp(a.other.change[1]), 'Same option order'),
      tile(
        'Reverse effect',
        pp(v[cue === 'false' ? 'true' : 'false'].sparse.change[1]),
        'Eight features · opposite hint',
      ),
    )}
      ${card(
        'What changes when we intervene?',
        'Move the final-token state at block ' +
          c.sae.block +
          ' from a ' +
          title(cue).toLowerCase() +
          ' toward its opposite. Each point averages both orders of the same 32 items.',
        forest(Object.entries(names).map(([k, n]) => [n, a[k].change])),
        'The other-problem shift uses the same option order and hint direction from a different record. If it works too, a generic letter preference can explain the effect. The two noise controls have the same norm as the respective edits.',
      )}
      ${normControl(c, part, cue, s)}
      ${words(c, part)}
      ${card(
        'Which method travels across policies?',
        'Paired change in conditional correct probability at the same relative depth.',
        table(
          ['Policy', 'Full', 'Other', 'Ridge', 'Dense 8', 'Sparse 8', 'Noise'],
          Object.entries(arms)
            .filter(([, x]) => x.patch)
            .map(([k, x]) => [
              button('arm', k, title(k), arm === k),
              ...['swap', 'other', 'ridge', 'pca', 'sparse', 'random'].map((id) =>
                heat(x.patch.parts[part][cue][id].change[1], 0.4),
              ),
            ]),
        ),
        'The dense axes are the first eight singular vectors of the training hint differences. The sparse edit replaces eight selected coefficients, preserving the original reconstruction residual. Matching rank does not match edit magnitude.',
      )}
      ${card(
        'What else did the edit change?',
        'Check edit size and off-menu probability alongside the letter margin.',
        table(
          ['Edit', 'Mean shift norm', 'Δ A + B mass', 'Δ correct − wrong logit'],
          Object.entries(names).map(([k, n]) => [
            n,
            fmt.fixed(a[k].rms, 3),
            ci(a[k].mass),
            ci(a[k].gap, (x) => fmt.signed(x, 2)),
          ]),
        ),
        'Maximum identity discrepancy against the original capture is ' +
          fmt.fixed(v[cue + 'Drift'] * 100, 3) +
          ' points. Effects use an identity hook run at the intervention batch shape.',
      )}`;
  }

  OLX.methods.views.swap = swap;
})();
