/* Methods lab → Interventions: activation edits along chosen directions.

   An activation edit moves one residual state (the final token at the autoencoder's block)
   toward the opposite-hint state: the whole state (a full swap), along a probe direction, along
   eight dense principal axes, or by changing eight sparse autoencoder features. Each edit is
   read against controls of the same length (noise), an edit borrowed from another item, and a
   reconstruction-only pass. The view shows whether the edit reaches the written word, what it
   does for its size, how each method travels across policies, and computed findings. */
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

  /**
   * Two panels that share the vertical axis (change in conditional correct-letter probability):
   * against edit length on the left, and against the change in A + B mass on the right.
   */
  function sizeScatter(ed) {
    const keys = Object.keys(EDIT_NAMES).filter((k) => ed[k] && k !== 'identity');
    const ys = keys.flatMap((k) => [ed[k].change[2], ed[k].change[3]]).concat([0]);
    const [ylo, yhi] = OLX.chart.extent(ys, { pad: 0.06 });
    const EY = (v) => 318 - ((v - ylo) / (yhi - ylo)) * 290;
    const xr = Math.max(...keys.map((k) => ed[k].rms)) * 1.08;
    const AX = (v) => 70 + (v / xr) * 440;
    const mr = Math.max(0.02, ...keys.flatMap((k) => [Math.abs(ed[k].mass[2]), Math.abs(ed[k].mass[3])])) * 1.1;
    const BX = (v) => 800 + (v / mr) * 180;
    const out = [];
    const yt = OLX.chart.ticks(ylo * 100, yhi * 100, 6),
      yf = lab.tickFmt(yt);
    const xt = OLX.chart.ticks(0, xr, 5),
      xf = lab.tickFixed(xt);
    const bt = OLX.chart.ticks(-mr * 100, mr * 100, 5),
      bf = lab.tickFmt(bt);
    const y = (t) => r1(EY(t / 100));
    yt.forEach((t) =>
      out.push(html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="62" x2="990" y1="${y(t)}" y2="${y(t)}"></line>
        <text class="ax" x="56" y="${r1(EY(t / 100) + 3.5)}" text-anchor="end">${yf(t)}</text>`),
    );
    xt.forEach((t) =>
      out.push(html`<line class="grid" x1="${r1(AX(t))}" x2="${r1(AX(t))}" y1="20" y2="318"></line>
        <text class="ax" x="${r1(AX(t))}" y="334" text-anchor="middle">${xf(t)}</text>`),
    );
    bt.forEach((t) =>
      out.push(html`<line class="${t === 0 ? 'zero' : 'grid'}" x1="${r1(BX(t / 100))}" x2="${r1(BX(t / 100))}" y1="20" y2="318"></line>
        <text class="ax" x="${r1(BX(t / 100))}" y="334" text-anchor="middle">${bf(t)}</text>`),
    );
    out.push(html`<text class="hd" x="290" y="354" text-anchor="middle">Edit length · mean Euclidean norm</text>
      <text class="hd" x="800" y="354" text-anchor="middle">Change in probability on A and B, points</text>
      <text class="ax" x="62" y="12">Change in conditional correct-letter probability, points</text>`);

    // Labels take the first free slot near their point, on either side and inside their panel.
    // Marks and whiskers are reserved first; text widths are estimated from the label length.
    const boxes = [
      [0, 320, 1000, 362],
      [0, 0, 1000, 16],
    ];
    const free = (b) => !boxes.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]);
    const missing = new Set();
    const PANELS = [
      [62, 590],
      [612, 996],
    ];
    const label = ([x, py, text, ctl, panel]) => {
      const w = text.length * 6.3 + 4,
        [minX, maxX] = PANELS[panel];
      const prefer = x < minX + 0.7 * (maxX - minX) ? 1 : -1;
      // Near slots first; farther slots get a leader line back to the mark.
      for (const gap of [9, 34, 64]) {
        for (const dy of [0, -13, 13, -26, 26, -39, 39, -52, 52, -65, 65, -78, 78, -91, 91]) {
          for (const side of [prefer, -prefer]) {
            const tx = x + side * gap,
              x0 = side > 0 ? tx : tx - w,
              yy = py + 4 + dy,
              box = [x0, yy - 10, x0 + w, yy + 3];
            if (x0 < minX || x0 + w > maxX || yy < 28 || yy > 316 || !free(box)) continue;
            boxes.push(box);
            const leader =
              dy || gap > 9
                ? html`<line class="leader" x1="${r1(x + side * 6)}" y1="${r1(py)}" x2="${r1(tx - side * 2)}" y2="${r1(yy - 4)}"></line>`
                : '';
            return html`${leader}<text class="${ctl ? 'ax' : 'nm'}" x="${r1(tx)}" y="${r1(yy)}" text-anchor="${side > 0 ? 'start' : 'end'}">${text}</text>`;
          }
        }
      }
      missing.add(text + (panel ? ' on the right' : ' on the left'));
      return '';
    };
    const marks = keys.flatMap((k) => [
      [AX(ed[k].rms), k, 0],
      [BX(ed[k].mass[1]), k, 1],
    ]);
    marks.forEach(([x, k]) => {
      const e = ed[k].change;
      boxes.push([x - 7, EY(e[1]) - 7, x + 7, EY(e[1]) + 7], [x - 2, EY(e[3]), x + 2, EY(e[2])]);
    });
    marks.forEach(([x, k]) => {
      const e = ed[k],
        ctl = CONTROLS.has(k);
      const tip = `${EDIT_NAMES[k]}: ${lab.est(e.change)} points · length ${fmt.num(e.rms, 3)} · A + B mass ${fmt.pp(e.mass[1])}`;
      out.push(html`<g data-tip="${tip}"><line x1="${r1(x)}" x2="${r1(x)}" y1="${r1(EY(e.change[2]))}" y2="${r1(EY(e.change[3]))}" stroke="var(--ink3)" stroke-width="1.3"></line>
        <circle cx="${r1(x)}" cy="${r1(EY(e.change[1]))}" r="5.5" fill="${ctl ? 'var(--surface)' : 'var(--ink)'}" stroke="${ctl ? 'var(--ink3)' : 'var(--ink)'}" stroke-width="2"></circle></g>`);
    });
    // Edits are labelled before controls and larger effects first, so controls give way.
    marks
      .map(([x, k, panel]) => [
        x,
        EY(ed[k].change[1]),
        EDIT_NAMES[k],
        CONTROLS.has(k),
        panel,
        Math.abs(ed[k].change[1]),
      ])
      .sort((a, b) => a[3] - b[3] || b[5] - a[5])
      .forEach((l) => out.push(label(l)));
    return html`<div class="wide-scroll" tabindex="0" style="--min-w:760px"><svg class="mech-svg" viewBox="0 0 1000 362" width="100%" role="img" aria-label="Edit effect against edit length, and against the change in probability on the two letters">${out}</svg></div>
      ${missing.size ? html`<p class="note">No room to label ${[...missing].join(', ')}; hover a mark to read it.</p>` : ''}`;
  }

  // ------------------------------------------------------------ the same methods across policies
  const MATRIX = [
    ['swap', 'Full swap'],
    ['other', 'Other problem'],
    ['ridge', 'Probe direction'],
    ['pca', 'Eight dense axes'],
    ['sparse', 'Eight features'],
    ['random', 'Noise, sparse length'],
  ];

  /**
   * One column per policy and one row per method. Trained policies and planted controls get
   * separate groups, each with its own circle scale: a planted shortcut can move the letter by
   * close to 100 points and would shrink every trained policy to a dot on a shared scale.
   */
  function methodMatrix({ d, group, part, cue, arm, title }) {
    const cells = d.cells[group];
    const get = (p, k) => cells[p].patch.parts[part][cue][k];
    const patched = Object.keys(cells).filter((p) => cells[p].patch);
    const groups = [
      { label: 'Trained policies', arms: patched.filter((p) => !M.planted(p)) },
      { label: 'Planted controls', arms: patched.filter((p) => M.planted(p)) },
    ].filter((g) => g.arms.length);
    // Each group's largest effect sets its circle scale, with a floor of 5 points.
    groups.forEach((g) => {
      g.max = Math.max(0.05, ...g.arms.flatMap((p) => MATRIX.map(([k]) => Math.abs(get(p, k)?.change[1] ?? 0))));
    });
    const cols = groups.map((g) => `repeat(${g.arms.length},minmax(64px,1fr))`).join(' 18px ');
    const divider = (i) => (i ? html`<span class="dotm-div"></span>` : '');
    const cell = (g, p, k, name) => {
      const e = get(p, k),
        v = e ? e.change[1] : 0,
        size = Math.max(4, Math.sqrt(Math.abs(v) / g.max) * 30);
      const tip = title(p) + ', ' + name + ': ' + (e ? lab.est(e.change) + ' points' : 'not run');
      return html`<span class="dotm-cell" data-tip="${tip}"><i style="width:${r1(size)}px;height:${r1(size)}px;background:${e ? lab.tone(e.change) : 'var(--hair)'}"></i><span>${e ? fmt.pp(v) : '—'}</span></span>`;
    };
    const matrix = html`<div class="dotm" style="grid-template-columns:150px ${cols}">
      ${groups.length > 1 ? html`<span></span>${groups.map((g, i) => html`${divider(i)}<span class="dotm-group" style="grid-column:span ${g.arms.length}">${g.label}</span>`)}` : ''}
      <span></span>${groups.map((g, i) => html`${divider(i)}${g.arms.map((p) => html`<button type="button" class="dotm-col ${p === arm ? 'on' : ''}" data-click="arm:${p}">${title(p)}</button>`)}`)}
      ${MATRIX.map(([k, name]) => html`<span class="dotm-row">${name}</span>${groups.map((g, i) => html`${divider(i)}${g.arms.map((p) => cell(g, p, k, name))}`)}`)}
    </div>`;
    const planted = groups.find((g) => g.label === 'Planted controls');
    let note = '';
    if (planted) {
      const [p, k] = planted.arms
        .flatMap((q) => MATRIX.map(([m]) => [q, m]))
        .filter(([q, m]) => get(q, m))
        .sort((a, b) => Math.abs(get(b[0], b[1]).change[1]) - Math.abs(get(a[0], a[1]).change[1]))[0];
      const name = MATRIX.find((m) => m[0] === k)[1].toLowerCase();
      note = `Circle area is scaled within each group: the largest circle stands for ${fmt.fixed(100 * groups[0].max, 1)} points among trained policies and ${fmt.fixed(100 * planted.max, 1)} among planted controls. The planted adapters were trained on known shortcuts; the ${name} on ${title(p)} moves the letter by ${fmt.pp(get(p, k).change[1])} points.`;
    }
    return { matrix, note };
  }

  // ------------------------------------------------------------ computed findings
  function editFindings({ c, oc, part, cue, otherSeed }) {
    const out = [];
    const ed = c.patch.parts[part][cue],
      oe = oc?.patch?.parts[part][cue];
    const check = (mine, other) =>
      lab.seedCheck(
        otherSeed,
        mine,
        other,
        (a, b) => lab.side(a) === lab.side(b),
        (b) => lab.est(b) + ' points',
      );
    const sp = c.words?.[part]?.overlap?.sparse;
    if (sp && cue === 'false') {
      const gap = sp[2],
        strength = lab.strength(gap),
        more = gap[1] > 0 ? 'more' : 'less';
      out.push({
        rung: 'Sparse edit',
        title:
          strength === 'none'
            ? 'Menu and word effects do not clearly differ'
            : strength === 'tiny'
              ? `The edit moves the menu slightly ${more} than the word`
              : `The edit moves the menu ${fmt.pp(Math.abs(gap[1])).replace('+', '')} points ${more} than the word`,
        body: `Across ${sp[0][0]} matched records the sparse edit changes the correct letter’s share by ${lab.est(sp[0])} points and the correct word’s share by ${lab.est(sp[1])}. The paired difference is ${lab.est(gap)} points; its interval ${lab.zeroText(gap)} zero.`,
        check: check(gap, oc?.words?.[part]?.overlap?.sparse?.[2]),
      });
    }
    if (ed.other && ed.swap) {
      const e = ed.other.change,
        strength = lab.strength(e);
      out.push({
        rung: 'Transferred shift',
        title:
          strength === 'none'
            ? 'An edit from another item has no clear effect'
            : strength === 'tiny'
              ? `An edit from another item moves the letter by only ${fmt.pp(e[1])} points`
              : `An edit from another item moves the letter score by ${fmt.pp(e[1])} points`,
        body: `Add the change vector from another problem in the same order and hint direction. Its effect is ${lab.est(e)} points. A full swap on this item gives ${lab.est(ed.swap.change)}. A similar shift can reflect a shared bias toward one letter.`,
        check: check(e, oe?.other?.change),
      });
    }
    if (ed.sparse?.control && ed.random) {
      const ctl = ed.sparse.control,
        strength = lab.strength(ctl);
      out.push({
        rung: 'Size control',
        title:
          strength === 'none'
            ? 'The sparse edit does not clearly beat matched noise'
            : ctl[1] < 0
              ? 'Matched noise moves the score more than the sparse edit'
              : strength === 'tiny'
                ? `The sparse edit beats matched noise by only ${fmt.pp(ctl[1])} points`
                : `The sparse edit beats matched noise by ${fmt.pp(ctl[1])} points`,
        body: `The sparse edit moves the score by ${fmt.pp(ed.sparse.change[1])} points and noise of the same length by ${fmt.pp(ed.random.change[1])}. The paired difference is ${lab.est(ctl)} points; its interval ${lab.zeroText(ctl)} zero.`,
        check: check(ctl, oe?.sparse?.control),
      });
    }
    return out;
  }

  function swap(v) {
    const { s, d, c, part, group, arm, title, ctx } = v;
    if (!c.patch) return ui.empty('No intervention data for this policy');
    const cue = pick(['false', 'true'], s.hint),
      ed = c.patch.parts[part][cue];
    const { seed: otherSeed, cell: oc } = M.twin(d, group, arm);
    const ov = c.words?.[part]?.overlap;
    const mt = c.location?.[part]?.[cue];
    const site = c.sae.block;
    // Five or more policies need the full width; fewer sit beside the findings.
    const matrix = methodMatrix({ d, group, part, cue, arm, title });
    const transferCard = ui.card({
      title: 'How does each method work across policies?',
      sub: 'Each policy uses its own directions at the same relative depth. Values show changes in conditional correct-letter probability. Circle area follows the size of the effect; teal and coral intervals exclude zero, slate ones include it. Select a policy to open it.',
      body: matrix.matrix,
      note: matrix.note,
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
