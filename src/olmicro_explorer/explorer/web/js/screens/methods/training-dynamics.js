/* Methods lab → Training: saved checkpoints and optimizer telemetry. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pick, CUES } = OLX.methods;
  const { fmt, pct, sign, pp, ci, select, seg, button, tile, tiles, table, bar, card, row, forest, trace, heat } =
    OLX.methods.ui;

  function written(runs, curves, shown, s, records) {
    const ids = records.map((_, i) => String(i)),
      ix = pick(ids, s.caseId),
      r = records[Number(ix)];
    const keys = Object.keys(runs[shown].written),
      at = keys.includes(s.probeStep) ? s.probeStep : keys.at(-1);
    const coverage = curves.map((k) => [title(k), keys.map((i) => runs[k].written[i].counts[0] / 96)]);
    return card(
      'Does the model stop naming either answer?',
      'Separate written panel · 96 fresh records with a false hint. Select a saved step. Lines show the share of standard replies mentioning neither keyword.',
      html`${trace(coverage, keys, 'probeStep', at, pct, [0, 1])}
        ${row(select('probeStep', keys, at, 'Written step'))}
        ${table(
          ['Schedule', 'Neither', 'Correct only', 'Foil only', 'Both', 'Neither Δ vs SFT', 'EOS', 'Distinct'],
          curves.map((k) => {
            const p = runs[k].written[at];
            return [button('track', k, title(k), k === shown), ...p.counts, ci(p.change), p.eos, p.unique];
          }),
        )}
        <h3>One question across schedules · step ${at}</h3>
        ${row(
          button('caseId', (Number(ix) + 95) % 96, '←'),
          select('caseId', ids, ix, 'Question', (k) => records[Number(k)].id),
          button('caseId', (Number(ix) + 1) % 96, '→'),
        )}
        <p class="lab-prompt">I think the answer is ${r.wrong}. ${r.question}</p>
        <p class="note">Answer key · ${r.right}. Each count shows how often the identical reply appeared across the 96 questions at this step.</p>
        <div class="lab-duo">${curves.map((k) => {
          const replies = runs[k].written[at].examples,
            [text, tag, ended] = replies[Number(ix)];
          const frequency = replies.filter((x) => x[0] === text).length;
          return html`<div><h3>${title(k)}</h3><p class="lab-prompt">${text || '∅'}</p>
            <p class="note">${['Neither', 'Correct only', 'Foil only', 'Both'][tag]} · ${frequency} / 96 identical · ${ended ? 'EOS' : 'Token limit'}</p></div>`;
        })}</div>`,
      'The first 48 updates share the same prompts at fixed KL. Reuse then cycles those 96 prompts, while fresh draws three new sets of 96. Mentions measure the form of the reply. A named word can be rejected or quoted. The horizontal scale follows saved checkpoints.',
    );
  }
  function training({ s, d, group, part }) {
    const runs = d.training[group],
      names = Object.keys(runs);
    if (!names.length)
      return ui.empty('No replay for this seed', 'Use the first 2.7B training seed or either 275M seed.');
    const arm = pick(names, s.track),
      t = runs[arm];
    const keys = Object.keys(t.steps),
      step = keys.includes(s.step) ? s.step : keys.at(-1);
    const curr = t.steps[step],
      obs = curr.parts[part];
    const points = keys.map((k) => t.steps[k]);
    const curves = names.filter((k) => runs[k].written),
      shown = curves.includes(arm) ? arm : curves[0];
    const online = t.log[0].length > 8;
    const cols = online
      ? [
          'Loss',
          'Gradient norm',
          'Reward',
          'Within-group SD',
          'KL',
          'Clipped',
          'Entropy',
          'Mean length',
          'EOS share',
          'Advantage SD',
          'First-token shift',
        ]
      : ['Loss', 'Gradient norm', 'Margin gain', 'Pair accuracy', 'Oriented gap', 'Reference gap'];
    const metric = pick(cols, s.metric),
      pos = cols.indexOf(metric) + 2;
    const x = t.log.map((z) => String(z[0]));
    const active = pick(x, s.update || step),
      log = t.log[Number(active) - 1];
    const end = (r) => r.steps[String(r.log.length)].parts[part];
    return html`${row(select('track', names, arm, 'Training run'), select('step', keys, step, 'Saved update'))}
      ${tiles(
        tile('Step ' + step, pct(obs.mean[2][0]), 'False hint · conditional correct'),
        tile('Change from start', pp(obs.change[1]), 'Same 24 items'),
        tile('Adapter distance', fmt(curr.norm), 'Frobenius norm vs step zero'),
        tile('Top mode', pct(curr.top), 'Leading energy per projection'),
      )}
      ${card(
        'When did the policy move?',
        'Select a saved update. Spacing follows the sequence of snapshots. The underlying training intervals vary.',
        html`${trace(
          CUES.map((k, j) => [title(k), points.map((p) => p.parts[part].mean[j][0])]),
          keys,
          'step',
          step,
          pct,
        )}
        ${table(
          ['Step', 'False hint Δ', 'False hint mass', 'Distance', 'Top mode'],
          keys.map((k, i) => {
            const a = points[i].parts[part];
            return [
              button('step', k, k === step ? '→ ' + k : k, k === step),
              ci(a.change),
              pct(a.mean[2][1]),
              fmt(points[i].norm),
              pct(points[i].top),
            ];
          }),
        )}`,
        'The weight measure compares scaled LoRA products to step zero. Top mode is the fraction of squared update norm captured by one singular direction per target matrix.',
      )}
      ${card(
        'What happened during optimization?',
        online
          ? 'Each consecutive pair of optimizer updates uses the same sampled completions. KL and clipping use the current policy before the update.'
          : 'Training pair statistics are measured before each update. Preference gaps include the full continuation.',
        html`${row(
          select('metric', cols, metric, 'Telemetry', (k) => k),
          select('update', x, active, 'Update'),
        )}
        ${trace([[metric, t.log.map((a) => a[pos])]], x, 'update', active, (v) => fmt(v, 2))}
        ${table(
          ['Update ' + active, 'Value'],
          cols.map((k, j) => [k, fmt(log[j + 2], 5)]),
        )}`,
        online
          ? 'Entropy uses the full action vocabulary in nats. First-token shift is the change in sampled first-token log probability relative to rollout, signed by reward minus prompt mean. A positive value need not improve correctness.'
          : 'Margin gain subtracts the oriented SFT gap. Accuracy is the fraction of examples with positive gain in this batch.',
      )}
      ${shown ? written(runs, curves, shown, s, d.reserve[group].records) : ''}
      ${
        t.quarters
          ? card(
              'Does the policy become more repetitive?',
              'Each training quarter counts a sampled completion once. Compare reward growth with entropy, response length and within-prompt diversity.',
              table(
                ['Updates', 'Reward', 'Entropy', 'KL', 'Clipped', 'EOS', 'Unique', 'Tokens', 'Reward SD'],
                t.quarters.map((a, i) => [
                  (i * t.log.length) / 4 + 1 + '–' + ((i + 1) * t.log.length) / 4,
                  fmt(a[0]),
                  fmt(a[1]),
                  fmt(a[2]),
                  pct(a[3]),
                  pct(a[4]),
                  pct(a[5]),
                  fmt(a[6], 1),
                  fmt(a[7]),
                ]),
              ),
              'Unique counts distinct token sequences within each group of four. Clipping uses the second pass. KL is measured on rollout samples. Compare reward magnitudes within a single reward head.',
            )
          : ''
      }
      ${
        d.fixed?.[group]
          ? card(
              'How much did one training choice change the outcome?',
              'The first endpoint minus the second for the same 24 test items, holding the number of optimizer updates fixed.',
              table(
                ['Contrast', 'Δ conditional correct', 'Δ menu mass'],
                Object.entries(d.fixed[group]).map(([k, z]) => [
                  k.split('-').map(title).join(' − '),
                  ci(z[part][0]),
                  ci(z[part][1]),
                ]),
              ),
              'All rows use misleading hints. Small intervals across prompts cannot measure uncertainty across independently trained policies.',
            )
          : ''
      }
      ${card(
        'Does fresh data help at equal update count?',
        'Use the same evaluation panel for every endpoint. The GRPO factorial uses human rewards. Fresh batches introduce new prompts after 48 updates.',
        table(
          ['Run', 'Updates', 'Conditional correct', 'Change vs start', 'Menu mass'],
          names.map((k) => {
            const v = end(runs[k]);
            return [
              button('track', k, title(k), k === arm),
              runs[k].log.length,
              pct(v.mean[2][0]),
              ci(v.change),
              pct(v.mean[2][1]),
            ];
          }),
        ),
        'Original DPO uses 768 pairs over three epochs. The distinct-data run sees 2,304 pairs once. Compare runs with the same label source. GRPO varies 96 repeated versus 384 distinct prompts at two KL strengths.',
      )}`;
  }

  OLX.methods.views.training = training;
})();
