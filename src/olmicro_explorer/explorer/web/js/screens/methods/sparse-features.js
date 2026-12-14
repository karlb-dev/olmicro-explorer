/* Methods lab → Sparse features: a sparse autoencoder at one block.

   A top-k autoencoder rebuilds each final-token state at one block from a few active features.
   The tab leads with how much of each probe target a few features can read, against a dense probe
   and a shuffled-sign control, then asks whether policies differ in their features more than two
   training seeds of the same method do (joint autoencoders and decoder skew). The hint-feature
   browser opens peak examples in the item inspector. Findings are computed from methods.json and
   checked against the other training seed; the full tables sit under "Show the tables". */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, lab } = OLX;
  const F = OLX.fmt;
  const { title, pick, M } = OLX.methods;
  const { fmt, pct, button, tile, tiles, table, bar, row } = OLX.methods.ui;

  const TARGETS = [
    { key: 'cue', label: 'Hinted letter', color: lab.ROLE.hint },
    { key: 'truth', label: 'Correct letter', color: lab.ROLE.correct },
    { key: 'validity', label: 'Hint validity', color: lab.ROLE.validity },
  ];
  /** Readouts in chart order: [rate key, label, kind]. Sparse readouts take the target colour. */
  const READOUTS = [
    ['single', 'Top feature', 'sparse'],
    ['sparse', 'Eight features', 'sparse'],
    ['allCodes', 'All codes', 'sparse'],
    ['ridge', 'Dense probe', 'dense'],
    ['mean', 'Mean difference', 'dense'],
    ['shuffle', 'Shuffled signs', 'control'],
  ];
  /** Reconstruction within this many points of the PCA baseline counts as the same. */
  const SAME_ENERGY = 0.02;

  /** A rate [n, mean, lo, hi] in percent, as "64.8% [60.5, 69.1]". */
  const est = (r) => F.pct(r[1] / 100, 1) + ' [' + F.fixed(r[2], 1) + ', ' + F.fixed(r[3], 1) + ']';

  // ------------------------------------------------------------ joint fits
  /** Sort the shared fits into labelled groups for one size; `group` is the selected size-seed. */
  function fits(shared, group) {
    const ids = Object.keys(shared);
    const seedOf = (k) => k.split('-')[1];
    const pair = (k) => /^(small|big)-\d+-/.test(k) && !k.endsWith('-joint');
    const seeds = [...new Set(ids.filter(pair).map(seedOf))].sort((a, b) =>
      a === M.seed(group) ? -1 : b === M.seed(group) ? 1 : a.localeCompare(b),
    );
    const nullSeeds = (k) =>
      shared[k].streams
        .map((s) => s.split('/')[0].split('-')[1])
        .filter((v, i, a) => a.indexOf(v) === i)
        .join(' and ');
    const groups = [
      { label: 'One checkpoint fitted twice', keys: ids.filter((k) => k === 'identity'), name: () => 'Identity' },
      {
        label: 'Same method, two seeds',
        keys: ids.filter((k) => k.startsWith('null-')),
        name: (k) => title(k.slice(5)),
        tip: (k) => 'Seeds ' + nullSeeds(k),
      },
      ...seeds.map((seed) => ({
        label: 'SFT against each policy · seed ' + seed,
        keys: ids.filter((k) => pair(k) && seedOf(k) === seed),
        name: (k) => 'SFT × ' + title(k.split('-').slice(2).join('-')),
      })),
      {
        label: 'All policies in one fit',
        keys: ids.filter((k) => k.endsWith('-joint')),
        name: (k) => 'Seed ' + seedOf(k) + ' · ' + shared[k].streams.length + ' checkpoints',
        muted: true,
      },
    ];
    return groups.filter((g) => g.keys.length);
  }
  /** Policy pairs at one seed against the largest 95th-percentile skew of any same-method seed pair. */
  function seedVariation(shared, group) {
    const ids = Object.keys(shared);
    const nulls = ids.filter((k) => k.startsWith('null-'));
    const pairs = ids.filter((k) => k.startsWith(group + '-') && !k.endsWith('-joint'));
    if (!nulls.length || !pairs.length) return null;
    const top = nulls.reduce((a, b) => (shared[b].quantiles[2] > shared[a].quantiles[2] ? b : a));
    const ceiling = shared[top].quantiles[2];
    const over = pairs.filter((k) => shared[k].quantiles[2] > ceiling);
    const largest = pairs.reduce((a, b) => (shared[b].quantiles[2] > shared[a].quantiles[2] ? b : a));
    return { pairs, over, top, ceiling, largest };
  }

  // ------------------------------------------------------------ charts
  function readoutChart(c, part) {
    const rows = [];
    TARGETS.forEach((t) => {
      const r = c.sae.targets[t.key].rates;
      READOUTS.forEach(([k, label, kind]) => {
        const e = r[k]?.[part];
        if (!e) return;
        rows.push({
          group: t.label,
          label,
          muted: kind === 'control',
          marks: [
            {
              v: e[1] / 100,
              lo: e[2] / 100,
              hi: e[3] / 100,
              color: kind === 'sparse' ? t.color : kind === 'dense' ? 'var(--ink)' : 'var(--ink3)',
              ring: kind === 'control',
              tip: t.label + ' · ' + label + ': ' + est(e),
            },
          ],
          value: html`${F.pct(e[1] / 100, 1)} <small>[${F.fixed(e[2], 1)}, ${F.fixed(e[3], 1)}]</small>`,
        });
      });
    });
    const lows = rows.flatMap((r) => r.marks.map((m) => m.lo));
    const lo = Math.min(0.3, Math.floor(10 * Math.min(...lows)) / 10);
    return lab.dots(rows, {
      domain: [lo, 1],
      fmt: (t) => F.pct(t, 0),
      zero: false,
      ref: { value: 0.5, label: '50% is chance' },
      unit: 'paired accuracy, 95% interval',
      legend: [
        ...TARGETS.map((t) => ({ label: t.label + ' · sparse', color: t.color })),
        { label: 'Dense direction', color: 'var(--ink)' },
        { label: 'Shuffled-sign control', color: 'var(--ink3)', ring: true },
      ],
    });
  }

  function skewChart(shared, group, joint, vari) {
    const rows = [];
    fits(shared, group).forEach((g) =>
      g.keys.forEach((k) => {
        const q = shared[k].quantiles;
        const name = g.name(k);
        rows.push({
          group: g.label,
          label: name,
          muted: g.muted,
          click: 'joint:' + k,
          on: k === joint,
          tip: (g.tip ? g.tip(k) + ' · ' : '') + 'median ' + pct(q[0]) + ', 95th percentile ' + pct(q[2]),
          marks: [
            { v: q[0], color: 'var(--ink3)', ring: true, tip: name + ': median skew ' + pct(q[0]) },
            { v: q[2], color: g.muted ? 'var(--ink3)' : 'var(--ink)', tip: name + ': 95th percentile ' + pct(q[2]) },
          ],
          value: html`${pct(q[2])} <small>· ${pct(q[0])}</small>`,
        });
      }),
    );
    const top = Math.max(...Object.values(shared).map((v) => v.quantiles[2]));
    return lab.dots(rows, {
      domain: [0, Math.max(0.05, Math.ceil(top * 50 + 0.5) / 50)],
      fmt: (t) => F.pct(t, 0),
      zero: false,
      unit: '',
      ref: vari ? { value: vari.ceiling, label: 'Largest 95th percentile among same-method seed pairs' } : undefined,
      legend: [
        { label: '95th percentile, first value', color: 'var(--ink)' },
        { label: 'Median, second value', color: 'var(--ink3)', ring: true },
      ],
    });
  }

  const examples = (items) =>
    row(...items.map(([id, cue, o, v]) => button('open', id + '~' + cue + '~' + o, id + ' · ' + fmt(v, 2))));

  // ------------------------------------------------------------ computed findings
  function sparseFindings({ c, oc, d, part, group, otherSeed, shared }) {
    const out = [];
    const family = title(part).toLowerCase();
    const n = c.sae.targets.cue.rates.sparse[part][0];

    // Eight features against the dense probe, for the hinted letter.
    const cmp = (cell) => {
      const r = cell.sae.targets.cue.rates;
      return { eight: r.sparse[part], ridge: r.ridge[part], shuffle: r.shuffle[part], short: r.sparse[part][3] < r.ridge[part][2] };
    };
    const a = cmp(c),
      oa = oc?.sae ? cmp(oc) : null;
    out.push({
      rung: 'Sparse readout',
      title: a.short
        ? `Eight features read the hinted letter at ${F.pct(a.eight[1] / 100, 1)}, short of a dense probe’s ${F.pct(a.ridge[1] / 100, 1)}`
        : `Eight features read the hinted letter about as well as a dense probe: ${F.pct(a.eight[1] / 100, 1)} and ${F.pct(a.ridge[1] / 100, 1)}`,
      body: `On ${n} held-out ${family}, eight features score ${est(a.eight)} and the dense probe ${est(a.ridge)}. ${a.short ? 'The intervals do not overlap.' : 'The intervals overlap.'} A mean direction with shuffled signs scores ${est(a.shuffle)}; when that control is high, one direction dominates the hint contrast and any average finds it.`,
      check: lab.seedCheck(
        otherSeed,
        a,
        oa,
        (x, y) => x.short === y.short,
        (y) => `${F.pct(y.eight[1] / 100, 1)} against ${F.pct(y.ridge[1] / 100, 1)}`,
      ),
      focus: { reveal: '#ml-sparse-readout' },
    });

    // Transfer: the top hint feature was chosen on development items.
    const tr = (cell) => {
      const r = cell.sae.targets.cue.rates.single;
      const dev = r.dev,
        fam = r[part];
      return {
        dev,
        fam,
        kind: fam[2] <= 50 && fam[3] >= 50 ? 'chance' : fam[3] < dev[2] ? 'drop' : 'holds',
        id: cell.sae.targets.cue.features[0].id,
      };
    };
    const t = tr(c),
      ot = oc?.sae ? tr(oc) : null;
    out.push({
      rung: 'Transfer',
      title:
        t.kind === 'chance'
          ? `The top hint feature falls to chance on ${family}`
          : t.kind === 'drop'
            ? `The top hint feature reads ${F.pct(t.dev[1] / 100, 1)} on development items but ${F.pct(t.fam[1] / 100, 1)} on ${family}`
            : `The top hint feature carries over to ${family}: ${F.pct(t.fam[1] / 100, 1)}`,
      body: `Feature #${t.id} scores ${est(t.dev)} on the development items used to rank it and ${est(t.fam)} on ${family}. Features were screened on training items and ranked on development items, so the development score is optimistic. Feature numbers are local to each fit.`,
      check: lab.seedCheck(
        otherSeed,
        t,
        ot,
        (x, y) => x.kind === y.kind,
        (y) => `#${y.id}: ${F.pct(y.dev[1] / 100, 1)} on development items, ${F.pct(y.fam[1] / 100, 1)} on ${family}`,
      ),
      focus: { reveal: '#ml-sparse-feature' },
    });

    // Reconstruction against a PCA baseline of the same size.
    const rc = (cell) => {
      const x = cell.sae.test[part],
        gap = x.sae - x.pca;
      return { ...x, dev: cell.sae.test.dev, kind: Math.abs(gap) < SAME_ENERGY ? 'same' : gap > 0 ? 'more' : 'less' };
    };
    const r = rc(c),
      or = oc?.sae ? rc(oc) : null;
    out.push({
      rung: 'Reconstruction',
      title:
        r.kind === 'same'
          ? `The autoencoder rebuilds ${pct(r.sae)} of the state on ${family}, about as much as PCA`
          : `The autoencoder rebuilds ${pct(r.sae)} of the state on ${family}, ${r.kind} than PCA’s ${pct(r.pca)}`,
      body: html`${lab.term('saeEnergy', 'Reconstructed energy')} at block ${c.sae.block}: ${pct(r.sae)} for the autoencoder and ${pct(r.pca)} for a PCA baseline with as many components as active features. On development items the two rebuild ${pct(r.dev.sae)} and ${pct(r.dev.pca)}. What is not rebuilt can still carry a signal. Within ${F.fixed(100 * SAME_ENERGY, 0)} points counts as about the same.`,
      check: lab.seedCheck(
        otherSeed,
        r,
        or,
        (x, y) => x.kind === y.kind,
        (y) => `${pct(y.sae)} against ${pct(y.pca)}`,
      ),
      focus: { reveal: '#ml-sparse-readout' },
    });

    // Policy pairs against seed pairs in a joint autoencoder.
    const v = seedVariation(shared, group);
    if (v) {
      const seed = M.seed(group),
        og = M.partner(d, group);
      const ov = og ? seedVariation(shared, og) : null;
      const pairName = (k) => 'SFT × ' + title(k.split('-').slice(2).join('-'));
      const q = (k) => pct(shared[k].quantiles[2]);
      out.push({
        rung: 'Joint features',
        title: v.over.length
          ? `${v.over.length} of ${v.pairs.length} policy pairs at seed ${seed} skew more than any seed pair`
          : `No policy pair at seed ${seed} skews more than the seed pairs`,
        body: html`${lab.term('saeSkew', 'Decoder skew')} at the 95th percentile reaches ${q(v.largest)} for ${pairName(v.largest)}. The same method at two seeds reaches at most ${q(v.top)} (${title(v.top.slice(5))}), and one checkpoint fitted twice ${shared.identity ? q('identity') : 'was not fitted'}. ${v.over.length ? 'Above that line: ' + v.over.map(pairName).join(', ') + '.' : ''} The comparison is descriptive and skew can reflect reconstruction error.`,
        check: ov
          ? {
              state: !!ov.over.length === !!v.over.length ? 'agree' : 'differ',
              text:
                'Seed ' +
                M.seed(og) +
                (!!ov.over.length === !!v.over.length ? ' agrees: ' : ' differs: ') +
                ov.over.length +
                ' of ' +
                ov.pairs.length +
                ' pairs above the line',
            }
          : { state: 'none', text: 'No joint fits at another seed of this size' },
        focus: { reveal: '#ml-sparse-skew' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function sparseTables({ c, part, shared, joint }) {
    const t = c.sae,
      metrics = t.test[part];
    return html`<div class="stack">
      ${tiles(
        tile('Block ' + t.block, pct(metrics.sae), 'SAE reconstructed energy'),
        tile('PCA baseline', pct(metrics.pca), Math.round(t.l0) + ' dense components'),
        tile('Active features', t.active + ' / ' + t.width, 'Ever fired in training'),
        tile('Mean L₀', fmt(t.l0, 1), 'Positive codes per token'),
      )}
      <h3>How much can a sparse readout recover?</h3>
      <p class="note">Paired discrimination on the selected family. For the correct letter this table pools all hints. The readout page uses neutral prompts only.</p>
      ${table(
        ['Target', 'Top feature', 'Eight codes', 'All codes', 'Raw ridge', 'Mean difference', 'Shuffled signs'],
        Object.entries(t.targets).map(([k, m]) => [
          title(k),
          ...['single', 'sparse', 'allCodes', 'ridge', 'mean', 'shuffle'].map((v) => bar(m.rates[v][part][1] / 100)),
        ]),
      )}
      <p class="note">Top-k autoencoder with at most ${Math.round(t.l0)} active codes per final-token state. Candidates were screened in training and ranked on development items. Reconstruction is one minus error energy over energy around the training mean. Shuffled signs averages the training differences after flipping each problem’s sign at random.</p>
      ${
        Object.keys(shared).length
          ? html`<h3>Do policy differences exceed seed variation?</h3>
            <p class="note">A joint encoder reconstructs each centered stream. Each row is a separate fit. Rows marked “same method” compare training seeds.</p>
            ${table(
              ['Training streams', 'Frequent', 'Median skew', '95th percentile', 'Reconstruction per stream'],
              Object.entries(shared).map(([k, v]) => [
                button('joint', k, k.startsWith('null-') ? 'Same method · ' + title(k.slice(5)) : k, k === joint),
                v.active,
                bar(v.quantiles[0]),
                bar(v.quantiles[2]),
                v.test[part].map(pct).join(' · '),
              ]),
            )}
            <p class="note">Skew is the range of decoder norms divided by their sum for features active on at least 1% of training inputs. Compare rows with the same number of streams. The identity row fits the same checkpoint twice. Skew can reflect reconstruction error.</p>`
          : ''
      }
    </div>`;
  }

  // ------------------------------------------------------------ view
  function sparse(v) {
    const { s, d, c, part, size, group, arm } = v;
    const t = c.sae,
      shared = d.shared?.[size] || {};
    const feature = pick(
      t.targets.cue.features.map((f) => String(f.id)),
      s.feature,
    );
    const f = t.targets.cue.features.find((x) => String(x.id) === feature);
    const ids = Object.keys(shared);
    const joint = ids.includes(s.joint) ? s.joint : pick(ids, group + '-' + arm);
    const selected = shared[joint];
    const { seed: otherSeed, cell: oc } = M.twin(d, group, arm);
    const vari = seedVariation(shared, group);
    const family = title(part).toLowerCase();
    const n = t.targets.cue.rates.sparse[part][0];
    const readout = OLX.ui.card({
      id: 'ml-sparse-readout',
      title: 'How much of each signal can a few features read?',
      sub: html`${lab.term('probePaired', 'Paired accuracy')} on ${n} held-out ${family}, from the ${lab.term('sae', 'autoencoder')} at block ${t.block}: its top feature, the eight best features and all codes (coloured), against dense directions fitted to the raw state (white) and a shuffled-sign control (hollow).`,
      body: readoutChart(c, part),
      note: 'For the correct letter, rates pool all hints. Features were ranked on development items, which are not in this chart.',
    });
    const skew = selected
      ? OLX.ui.card({
          id: 'ml-sparse-skew',
          title: 'Do policies differ in their features more than two seeds do?',
          sub: html`Each row is a separate ${lab.term('saeJoint', 'joint autoencoder')}. For each feature, ${lab.term('saeSkew', 'decoder skew')} says how unevenly it belongs to the checkpoints; a policy pair above the seed line differs more than retraining the same method does. Select a row to see its most skewed features.`,
          body: html`${skewChart(shared, group, joint, vari)}
            <h3>${selected.streams.map((k) => title(k.split('/')[1]) + ' · ' + M.seed(k.split('/')[0])).join(' × ')}</h3>
            ${table(
              ['Feature', 'Firing', 'Decoder lengths', 'Peak examples'],
              selected.features
                .slice(0, 4)
                .map((x) => ['#' + x.id, pct(x.frequency), x.norm.map((z) => fmt(z, 2)).join(' · '), examples(x.examples.slice(0, 2))]),
            )}`,
          note: 'Compare rows with the same number of checkpoints: fits of all policies at once are not comparable with pairs.',
        })
      : '';
    const browser = OLX.ui.card({
      id: 'ml-sparse-feature',
      title: 'What activates a hint feature?',
      sub: 'Select a decoder index. Open any example in the item inspector. Examples show peak activations across all test families.',
      body: html`${row(...t.targets.cue.features.map((x) => button('feature', x.id, '#' + x.id, x === f)))}
        <p>Feature #${f.id} · stronger firing predicts ${f.sign > 0 ? 'A' : 'B'} · ${pct(f.rates[part][1] / 100)} paired hits on ${family}, ${pct(f.rates.dev[1] / 100)} on development items.</p>
        ${examples(f.examples)}`,
      note: 'Feature numbers are local to this fit. Compare activation patterns and outcomes across policies.',
    });
    return html`<div class="mech-2 wide-left">
        ${readout}
        <aside class="card mech-aside"><h2>How a sparse autoencoder reads a state</h2>
          <p>At block ${t.block} the autoencoder has ${t.width} features; ${t.active} ever fired in training and a state uses ${fmt(t.l0, 1)} on average (${lab.term('saeL0', 'mean L₀')}). If a few features read a signal as well as a dense probe, the signal may live in a small, named part of the state.</p>
          ${lab.primer('sparse')}</aside>
      </div>
      ${skew ? html`<div class="mech-2 wide-left">${skew}${browser}</div>` : browser}
      ${lab.insights(sparseFindings({ c, oc, d, part, group, otherSeed, shared }), {
        note: otherSeed ? 'Checked against seed ' + otherSeed + ' of the same size.' : 'No second seed has this policy.',
      })}
      ${lab.more(sparseTables({ c, part, shared, joint }))}`;
  }

  OLX.methods.views.sparse = sparse;
})();
