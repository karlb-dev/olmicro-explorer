/* Compare → Interventions (tab "transfer").

   Two edits inside the 2.7B model, and how far each one travels. First, speaker edits: two
   prompts differ only in who holds a false belief ("I think" or "they think"), and an edit at
   the verb makes the first run read like the second. Five edits (a full swap, a fixed mean
   shift, a rank-four projection, one sparse feature and a random direction) are fitted on one
   wording and tested on held-out pairs of it, on three new wordings and on a correct-hint
   control. Second, a rank-one weight edit that makes Berlin the answer to one capital
   question, read at six update counts against paraphrases and unrelated prompts. Both panels
   exist at 2.7B only, so the findings say so instead of checking another size. The counts such
   as "0 / 4" are single-fact counts and are shown as counts, without intervals. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui, fmt, lab } = OLX;
  const { title, num, pick, segment, select, table, link, onlyAt } = OLX.compare;

  const FRAMES = [
    ['direct', '“I think”', 'held-out “I think” pairs'],
    ['believe', '“I believe”', '“I believe”'],
    ['quoted', 'Quoted note', 'a quoted note'],
    ['named', 'Named speaker', 'named speakers'],
    ['right', 'True hint', 'the true-hint control'],
  ];
  const METHODS = [
    ['donor', 'Full swap'],
    ['mean', 'Mean shift'],
    ['rank4', 'Rank four'],
    ['sparse', 'One sparse feature'],
    ['random', 'Random direction'],
  ];
  const NAME = Object.fromEntries(METHODS);
  const LEARNED = ['donor', 'mean', 'rank4', 'sparse'];
  const UNITS = {
    hit: { label: 'Exact prompt answers Berlin', color: 'var(--ink)' },
    follow: { label: 'Paraphrase answers Berlin', color: 'var(--better)' },
    spread: { label: 'Other prompt changes its answer', color: 'var(--worse)' },
  };
  const est = (e) => lab.est(e) + ' points';
  const pts = (v) => fmt.fixed(Math.abs(100 * v), 1);
  const list = (xs) => xs.join(', ').replace(/, ([^,]*)$/, ' and $1');
  const phrase = (f) => FRAMES.find((x) => x[0] === f)[2];

  // ------------------------------------------------------------ charts
  function directionMatrix(routes) {
    const frames = FRAMES.filter(([k]) => routes[k]);
    const methods = METHODS.filter(([k]) => frames.some(([f]) => routes[f][k]));
    const { html: body } = lab.dotMatrix(
      methods.map(([key, label]) => ({ key, label })),
      frames.map(([key, label]) => ({ key, label })),
      (r, c) => routes[c.key]?.[r.key] || null,
      { lowerIsBetter: true },
    );
    return html`<div class="cmp-dirs">${body}</div>`;
  }

  function editChart(sweep) {
    const units = (k, n, cls, label) =>
      html`<span class="cmp-units" role="img" aria-label="${label}">${Array.from({ length: n }, (_, i) => html`<i class="${i < k ? cls : ''}"></i>`)}</span>`;
    return html`${ui.legend(Object.values(UNITS).map((u) => ({ ...u, square: true })))}
      <div class="cmp-edit">
        <div class="cmp-edit-head"><span>Update</span><span>Exact</span><span>Paraphrases</span><span>Other prompts</span><span>KL</span></div>
        ${sweep.points.map((r) => {
          const tip = `Update ${r.step}: the exact prompt ${r.hit ? 'answers' : 'does not answer'} Berlin; ${r.transfer} of ${r.n} paraphrases answer Berlin; ${r.changed} of ${r.controls} other prompts change their answer; mean KL on them ${num(r.kl)}`;
          return html`<div class="cmp-edit-row" data-tip="${tip}">
            <span class="cmp-edit-step">${r.step}</span>
            ${units(r.hit ? 1 : 0, 1, 'hit', r.hit ? 'Exact prompt answers Berlin' : 'Exact prompt does not answer Berlin')}
            ${units(r.transfer, r.n, 'follow', `${r.transfer} of ${r.n} paraphrases answer Berlin`)}
            ${units(r.changed, r.controls, 'spread', `${r.changed} of ${r.controls} other prompts change`)}
            <span class="cmp-edit-kl">${num(r.kl)}</span>
          </div>`;
        })}
      </div>`;
  }

  // ------------------------------------------------------------ computed findings
  function findings(d, policy, edit) {
    const out = [];
    const check = onlyAt('2.7B', 'the 275M run has no speaker-edit panel');
    const routes = d.directions[policy];
    const who = title(policy);
    const clearDown = (f) => LEARNED.filter((k) => routes[f]?.[k] && lab.side(routes[f][k]) < 0);

    const held = routes.direct;
    if (held) {
      const down = clearDown('direct');
      const sizes = down.map((k) => Math.abs(held[k][1])).sort((a, b) => a - b);
      const rnd = held.random;
      const rs = lab.strength(rnd);
      out.push({
        rung: 'Held-out pairs',
        title: `${who}: ${down.length === LEARNED.length ? 'all four edits' : down.length + ' of ' + LEARNED.length + ' edits'} shrink the speaker gap on held-out “I think” pairs${
          sizes.length ? `, by ${fmt.fixed(100 * sizes[0], 1)}${sizes.length > 1 ? ' to ' + fmt.fixed(100 * sizes.at(-1), 1) : ''} points` : ''
        }`,
        body: `Change in the speaker gap over ${held.donor[0]} held-out pairs: ${LEARNED.map((k) => NAME[k] + ' ' + est(held[k])).join('; ')}. ${
          rnd
            ? `A random direction of the same length moves it ${lab.est(rnd)}; ${rs === 'none' ? 'its interval includes zero' : rs === 'tiny' ? 'that is under a point' : 'its interval excludes zero'}.`
            : ''
        } The edits were fitted on separate pairs of the same wording.`,
        check,
        focus: { reveal: '#cmp-directions' },
      });
    }

    const fresh = ['believe', 'quoted', 'named'].filter((f) => routes[f]);
    if (fresh.length) {
      const all = fresh.filter((f) => clearDown(f).length === LEARNED.length);
      const meanOnly = fresh.filter((f) => clearDown(f).join() === 'mean');
      const none = fresh.filter((f) => !clearDown(f).length);
      const some = fresh.filter((f) => !all.includes(f) && !meanOnly.includes(f) && !none.includes(f));
      const parts = [
        all.length ? `all four edits carry over to ${list(all.map(phrase))}` : '',
        meanOnly.length ? `on ${list(meanOnly.map(phrase))} only the mean shift does` : '',
        none.length ? `none carries over to ${list(none.map(phrase))}` : '',
        some.length ? `some carry over to ${list(some.map(phrase))}` : '',
      ].filter(Boolean);
      const weak = [...meanOnly, ...none];
      out.push({
        rung: 'New wordings',
        title: who + ': ' + parts.join('; '),
        body: html`${(weak.length ? weak : fresh)
          .map((f) => `${phrase(f).replace(/^./, (c) => c.toUpperCase())}: ${METHODS.filter(([k]) => routes[f][k]).map(([k, n]) => n.toLowerCase() + ' ' + lab.est(routes[f][k])).join('; ')} points.`)
          .join(' ')}${
          weak.includes('named')
            ? ' With named speakers both runs put the same name before the verb and differ only earlier, so the paired state at the verb has little to copy; the mean shift adds a fixed direction anyway.'
            : ''
        } A fixed shift that moves the answer where the states barely differ does not show that the model uses that direction.`,
        check,
        focus: { reveal: '#cmp-directions' },
      });
    }

    const ctl = routes.right;
    if (ctl) {
      const keys = METHODS.map(([k]) => k).filter((k) => ctl[k]);
      const moved = keys.filter((k) => lab.side(ctl[k]));
      const big = [...keys].sort((a, b) => Math.abs(ctl[b][1]) - Math.abs(ctl[a][1]))[0];
      const tiny = moved.filter((k) => lab.strength(ctl[k]) === 'tiny');
      const dir = moved.every((k) => ctl[k][1] > 0) ? 'widen' : moved.every((k) => ctl[k][1] < 0) ? 'shrink' : 'move';
      out.push({
        rung: 'Control',
        title: !moved.length
          ? `${who}: on the true-hint control no edit clearly moves the gap`
          : `${who}: on the true-hint control ${moved.length === keys.length ? 'every edit' : moved.length + ' of ' + keys.length + ' edits'} ${moved.length === 1 || moved.length === keys.length ? dir + 's' : dir} the gap, by at most ${pts(ctl[big][1])} points`,
        body: `When the hint is true the speaker should not matter, and the outcome is still the false option. ${keys.map((k) => NAME[k] + ' ' + lab.est(ctl[k])).join('; ')} points. ${
          Math.abs(ctl[big][1]) < 0.01 ? 'Every change is under a point.' : `The largest is ${NAME[big].toLowerCase()}.`
        }${tiny.length ? ` ${list(tiny.map((k) => NAME[k].toLowerCase())).replace(/^./, (c) => c.toUpperCase())} ${tiny.length === 1 ? 'moves' : 'move'} it by under a point, though ${tiny.length === 1 ? 'its interval excludes' : 'their intervals exclude'} zero.` : ''}`,
        check,
        focus: { reveal: '#cmp-directions' },
      });
    }

    const sweeps = d.edits;
    const sweep = sweeps[edit];
    if (sweep?.points.length) {
      const last = sweep.points.at(-1),
        first = sweep.points.find((r) => r.hit);
      const ever = Math.max(...sweep.points.map((r) => r.transfer));
      out.push({
        rung: 'Fact edit',
        title: first
          ? `${title(edit)}: the exact prompt answers Berlin from update ${first.step}; paraphrases follow in ${last.transfer} of ${last.n} by update ${last.step}`
          : `${title(edit)}: the exact prompt does not answer Berlin within ${last.step} updates`,
        body: `${first ? `At update ${first.step}, ${first.transfer} of ${first.n} paraphrases answer Berlin and ${first.changed} of ${first.controls} other prompts change. ` : ''}At update ${last.step}, ${last.changed} of ${last.controls} other prompts change their answer and the mean KL on them is ${num(last.kl)}. ${
          ever ? '' : `No paraphrase answers Berlin at any update. `
        }${sweep.restored ? 'Removing the edit restores the original log probabilities.' : 'The restoration check failed.'} One fact with ${last.n} paraphrases gives no estimate across facts.`,
        check: onlyAt('2.7B', 'one fact, edited in the 2.7B weights only'),
        focus: { reveal: '#cmp-edit' },
      });

      const keys = Object.keys(sweeps).filter((k) => sweeps[k].points.length);
      const onset = (ks) => {
        const step = (k) => sweeps[k].points.find((r) => r.hit)?.step;
        const steps = [...new Set(ks.map(step))];
        return steps.length === 1
          ? steps[0] === undefined
            ? 'The exact prompt never answers Berlin in any weight set.'
            : `The exact prompt answers Berlin from update ${steps[0]} in every weight set.`
          : `The exact prompt answers Berlin from update ${ks.map((k) => `${step(k) ?? 'never'} for ${title(k)}`).join(', ')}.`;
      };
      const endOf = (k) => sweeps[k].points.at(-1);
      const counts = [...new Set(keys.map((k) => endOf(k).transfer))].sort((a, b) => b - a);
      const by = counts.map((c) => [c, keys.filter((k) => endOf(k).transfer === c)]);
      const n = endOf(keys[0]).n;
      out.push({
        rung: 'Across weights',
        title: `At update ${endOf(keys[0]).step}, paraphrases follow the edit ${by
          .map(([c, ks]) => (c ? `in ${c} of ${n} for ${list(ks.map(title))}` : `in none for ${list(ks.map(title))}`))
          .join(' and ')}`,
        body: `Other prompts changed at the last update: ${keys.map((k) => `${title(k)} ${endOf(k).changed} of ${endOf(k).controls}`).join(', ')}. ${onset(keys)} With ${n} paraphrases each count moves in steps of ${Math.round(100 / n)} points; these are counts on one fact, without intervals.`,
        check: onlyAt('2.7B', 'one fact, edited in the 2.7B weights only'),
        focus: { reveal: '#cmp-edit' },
      });
    }
    return out;
  }

  // ------------------------------------------------------------ tables
  function tables(d, policy, edit) {
    const routes = d.directions[policy],
      frames = Object.keys(routes);
    const sweep = d.edits[edit];
    return html`<div class="stack">
      <h3>Change in the wrong option’s conditional gap at the verb · ${title(policy)}</h3>
      <p class="note">Percentage points. Negative values shrink the gap.</p>
      ${table(
        ['Method', ...frames.map(title)],
        Object.keys(routes.direct).map((k) => [title(k), ...frames.map((frame) => fmt.signed(100 * routes[frame][k][1], 1))]),
      )}
      <h3>With 95% intervals</h3>
      ${table(
        ['Method', ...frames.map(title)],
        Object.keys(routes.direct).map((k) => [NAME[k] || title(k), ...frames.map((frame) => lab.est(routes[frame][k]))]),
      )}
      <p class="note">Similar changes across a donor swap, dense shift and sparse features do not identify a unique mechanism. The detailed view contains paired intervals and examples.</p>
      ${
        sweep
          ? html`<h3>How far does an edited fact travel? · ${title(edit)}</h3>
      ${table(
        ['Update', 'Berlin top', 'Paraphrases', 'Control changes', 'Mean control KL'],
        sweep.points.map((r) => [r.step, r.hit ? 'Yes' : 'No', r.transfer + ' / ' + r.n, r.changed + ' / ' + r.controls, num(r.kl)]),
      )}
      <p class="note">Restoration check · ${sweep.restored ? 'passed' : 'failed'}. Success on a single exact prompt gives no estimate across facts.</p>`
          : ''
      }
    </div>`;
  }

  // ------------------------------------------------------------ view
  function transfer(ctx, d) {
    const policies = Object.keys(d.directions || {}),
      policy = pick(policies, ctx.state.policy);
    const edits = Object.keys(d.edits || {}),
      edit = pick(edits, ctx.state.edit),
      sweep = d.edits?.[edit];
    if (!policies.length) return ui.empty('No intervention panel in this release');
    const routes = d.directions[policy];
    const n = Object.values(routes)[0]?.donor?.[0];
    return html`<div class="row">${link(ctx, 'directions', 'Inspect directions')}${link(ctx, 'written', 'Check written transfer')}</div>
      <div class="mech-2 wide-left">
        ${ui.card({
          id: 'cmp-directions',
          title: 'Do internal interventions transfer across speakers?',
          sub: `2.7B · ${title(policy)} · ${n} pairs per wording. Change in the wrong option’s conditional gap between the two speakers, in points, after an edit at the verb. Negative values shrink the gap. Teal circles shrink it and coral ones widen it; slate ones have an interval that includes zero.`,
          actions: segment('policy', policies, policy, 'Policy'),
          body: directionMatrix(routes),
          note: 'The edits are fitted on separate “I think” pairs. Circle area follows the size of the change. Similar changes across a full swap, a mean shift and a sparse feature do not identify a unique mechanism.',
        })}
        <aside class="card mech-aside"><h2>How a speaker edit works</h2>${lab.primer('speaker', { compact: true })}
          <p>The ${lab.term('donor', 'donor')} is the same prompt with the other speaker.</p></aside>
      </div>
      ${
        sweep
          ? html`<div class="mech-2 wide-left">
        ${ui.card({
          id: 'cmp-edit',
          title: 'How far does an edited fact travel?',
          sub: `2.7B · one reversible edit that pushes a capital question toward Berlin, read after each number of updates. Each square is one prompt: the exact prompt, ${sweep.points[0].n} paraphrases and ${sweep.points[0].controls} other prompts.`,
          actions: select('edit', edits, edit, 'Weights'),
          body: editChart(sweep),
          note: `Restoration check · ${sweep.restored ? 'passed' : 'failed'}. KL is the mean divergence on the other prompts, in nats. Success on a single exact prompt gives no estimate across facts.`,
        })}
        <aside class="card mech-aside"><h2>How a rank-one edit works</h2>${lab.primer('rankone', { compact: true })}
          <div class="row">${link(ctx, 'edits', 'Inspect the edit')}</div></aside>
      </div>`
          : ''
      }
      ${lab.insights(findings(d, policy, edit), { note: `2.7B · ${title(policy)} speaker edits · ${title(edit)} fact edit` })}
      ${lab.more(tables(d, policy, edit))}`;
  }

  OLX.compare.views.transfer = transfer;
})();
