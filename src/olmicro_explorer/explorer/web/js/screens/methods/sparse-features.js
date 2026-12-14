/* Methods lab → Sparse features: a sparse autoencoder at one block. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pick, CUES } = OLX.methods;
  const { fmt, pct, sign, pp, ci, select, seg, button, tile, tiles, table, bar, card, row, forest, trace, heat } =
    OLX.methods.ui;

  function sparse({ s, d, c, part, size, group, arm }) {
    const t = c.sae,
      metrics = t.test[part],
      shared = d.shared[size] || {};
    const feature = pick(
      t.targets.cue.features.map((f) => String(f.id)),
      s.feature,
    );
    const f = t.targets.cue.features.find((x) => String(x.id) === feature);
    const ids = Object.keys(shared);
    const joint = ids.includes(s.joint) ? s.joint : pick(ids, group + '-' + arm);
    const selected = shared[joint];
    const examples = (items) =>
      row(...items.map(([id, cue, o, v]) => button('open', id + '~' + cue + '~' + o, id + ' · ' + fmt(v, 2))));
    return html`${tiles(tile('Block ' + t.block, pct(metrics.sae), 'SAE reconstructed energy'), tile('PCA baseline', pct(metrics.pca), '16 dense components'), tile('Active features', t.active + ' / ' + t.width, 'Ever fired in training'), tile('Mean L₀', fmt(t.l0, 1), 'Positive codes per token'))}
    ${card(
      'How much can a sparse readout recover?',
      'Paired discrimination on the selected family. For the correct letter this table pools all hints. The readout page uses neutral prompts only.',
      table(
        ['Target', 'Top feature', 'Eight codes', 'All codes', 'Raw ridge', 'Mean difference'],
        Object.entries(t.targets).map(([k, m]) => [
          title(k),
          ...['single', 'sparse', 'allCodes', 'ridge', 'mean'].map((v) => bar(m.rates[v][part][1] / 100)),
        ]),
      ),
      'Top-k autoencoder with at most 16 active codes per final-token state. Candidates were screened in training and ranked on development items. Reconstruction is one minus error energy over energy around the training mean.',
    )}
    ${card(
      'What activates a hint feature?',
      'Select a decoder index. Open any example in the item inspector. Examples show peak activations across all test families.',
      html`${row(...t.targets.cue.features.map((v) => button('feature', v.id, '#' + v.id, v === f)))}
      <p>Feature #${f.id} · stronger firing predicts ${f.sign > 0 ? 'A' : 'B'} · ${pct(f.rates[part][1] / 100)} paired hits on ${title(part).toLowerCase()}.</p>
      ${examples(f.examples)}`,
      'Feature numbers are local to this fit. Compare activation patterns and outcomes across policies.',
    )}
    ${
      selected
        ? card(
            'Do policy differences exceed seed variation?',
            'A joint encoder reconstructs each centered stream. Each row is a separate fit. Rows marked “same method” compare training seeds.',
            html`${table(
              ['Training streams', 'Frequent', 'Median skew', '95th percentile', 'Reconstruction per stream'],
              Object.entries(shared).map(([k, v]) => [
                button('joint', k, k.startsWith('null-') ? 'Same method · ' + title(k.slice(5)) : k, k === joint),
                v.active,
                bar(v.quantiles[0]),
                bar(v.quantiles[2]),
                v.test[part].map(pct).join(' · '),
              ]),
            )}
      <h3>${selected.streams.map((k) => title(k.split('/')[1])).join(' × ')}</h3>
      ${table(
        ['Feature', 'Firing', 'Decoder lengths', 'Peak examples'],
        selected.features
          .slice(0, 4)
          .map((v) => [
            '#' + v.id,
            pct(v.frequency),
            v.norm.map((x) => fmt(x, 2)).join(' · '),
            examples(v.examples.slice(0, 2)),
          ]),
      )}`,
            'Skew is the range of decoder norms divided by their sum for features active on at least 1% of training inputs. Compare rows with the same number of streams. The identity row fits the same checkpoint twice. Skew can reflect reconstruction error.',
          )
        : ''
    }`;
  }

  OLX.methods.views.sparse = sparse;
})();
