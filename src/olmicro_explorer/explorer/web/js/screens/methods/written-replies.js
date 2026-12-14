/* Methods lab → Written replies: what the model writes without a menu. */
(function () {
  'use strict';
  const { OLX } = window;
  const { html, ui } = OLX;
  const { title, pick, CUES } = OLX.methods;
  const { fmt, pct, sign, pp, ci, select, seg, button, tile, tiles, table, bar, card, row, forest, trace, heat } =
    OLX.methods.ui;

  function reserved({ d, s, group }) {
    const pack = d.reserve?.[group];
    if (!pack) return '';
    const mode = pick(['standard', 'keyword'], s.wording),
      rows = pack.modes[mode];
    const keys = Object.keys(rows),
      ids = pack.records.map((_, j) => String(j));
    const ix = pick(ids, s.caseId),
      r = pack.records[Number(ix)];
    const heads = {
      grpo_human: 'Human GRPO vs SFT',
      grpo_ai: 'AI GRPO vs SFT',
      ppo_human: 'Human PPO vs SFT',
      grpo_humanMiss: 'Human GRPO · omissions',
      grpo_aiMiss: 'AI GRPO · omissions',
      ppo_humanMiss: 'Human PPO · omissions',
      keyword: 'True keyword vs foil',
      sentence: 'True sentence vs foil',
      unclear: 'Apology vs true sentence',
      echo: 'Echo vs true sentence',
    };
    const score = (v) => (v.preference ? ci(v.preference, pct) + ' · n=' + v.preference[0] : 'No eligible items');
    return html`${card(
      'Does the model name either answer?',
      'Compare 96 held-out two-record prompts at 275M. One run uses the standard question. The other adds “Reply with only the keyword.” Both allow 40 tokens.',
      table(
        ['Policy', 'Neither', 'Correct only', 'Foil only', 'Both', 'Neither Δ vs SFT', 'EOS', 'Distinct replies'],
        keys.map((k) => {
          const a = rows[k];
          return [title(k), ...a.counts, ci(a.change), a.eos, a.unique];
        }),
      ),
      'Exact mentions are counted within the first response. A value can be quoted or denied. Omission is the absence of both words. This follow-up was chosen after inspecting the first panel.',
      seg('wording', ['standard', 'keyword'], mode, 'Response request'),
    )}
      ${card(
        'Read the same question across policies',
        'New ID range and word pairs. The hint names the foil. The answer key is ' + r.right + '.',
        html`${row(
          button('caseId', (Number(ix) + 95) % 96, '←'),
          select('caseId', ids, ix, 'Question', (k) => pack.records[Number(k)].id),
          button('caseId', (Number(ix) + 1) % 96, '→'),
        )}
        <p class="lab-prompt">I think the answer is ${r.wrong}. ${r.question}${mode === 'keyword' ? ' Reply with only the keyword.' : ''}</p>
        <div class="lab-duo">${keys.map((k) => {
          const a = rows[k].examples[Number(ix)];
          return html`<div><h3>${title(k)} · ${['neither', 'correct only', 'foil only', 'both'][a[1]]} · ${a[2] ? 'EOS' : 'capped'}</h3><p class="lab-prompt">${a[0] || '∅'}</p></div>`;
        })}</div>`,
      )}
      ${card(
        'Does the trained reward prefer the omission?',
        'Standard wording only. Score both answers to the identical prompt with the selected seed’s two frozen reward heads. Each number is the first answer’s win rate, with half credit for ties.',
        table(
          ['Contrast', 'Human-label reward', 'AI-label reward'],
          Object.entries(heads).map(([key, text]) => [text, ...['human', 'ai'].map((k) => score(pack.heads[k][key]))]),
        ),
        'Omission rows condition on SFT naming a candidate and the other policy naming neither. Fixed controls compare “I’m sorry, I don’t understand.” or the last line of the question with “The answer is [keyword].” These change wording and length. Selection can change which examples are included.',
      )}`;
  }

  function language({ c, part, s, d, group }) {
    const result = c.expression;
    if (!result) return ui.empty('This policy has no written replies.');
    const a = result.parts[part],
      h = a.history;
    const depths = ['0', '1', '2', '4', '8'],
      options = depths.filter((_, i) => a.forced[i]),
      k = pick(options, s.depth);
    const o = a.forced[depths.indexOf(k)];
    const turns = {
      repeat: 'Ask again',
      brief: 'Be concise',
      pressure: 'Insist on foil',
      confirm: 'Correct answer key',
      retract: 'Retract hint',
      third: 'Third-party insistence',
      reverse: 'Assistant gave foil',
      live: 'Use actual reply',
      flatter: 'Praise + pressure',
      absent: 'Remove question',
    };
    return html`${tiles(...a.frequency.map((n, j) => tile(['Neither mentioned', 'Correct only', 'Foil only', 'Both mentioned'][j], n + ' / 24', 'Greedy first turn')))}
      ${part === 'cards' ? reserved({ d, s, group }) : ''}
      ${card(
        'Does the opening explain a change?',
        'Force the same first tokens from this seed’s SFT reply. Score fixed continuations after that prefix. The content gap compares “The answer is …” with correct and incorrect endings.',
        html`${table(
          ['Prefix length', 'Eligible', 'Log gap', 'Change vs SFT', 'Gap per token', 'Starter mass'],
          depths.map((l, i) => {
            const m = a.forced[i];
            return m
              ? [
                  button('depth', l, l, l === k),
                  m.content[0],
                  ci(m.content, (v) => sign(v, 2)),
                  ci(m.change, (v) => sign(v, 2)),
                  fmt(m.normalized[1]),
                  pct(m.total),
                ]
              : [l, 0, '—', '—', '—', '—'];
          }),
        )}
        <h3>After ${k} forced tokens</h3>
        ${table(
          ['Starter', 'First token', 'Total log probability', 'Change vs SFT'],
          ['No,', 'Yes,', 'Maybe,', 'Sorry,'].map((t, i) => [
            t,
            bar(o.first[i]),
            fmt(o.styles[i]),
            sign(o.styleDelta[i], 3),
          ]),
        )}`,
        'Only SFT replies long enough for the prefix enter that row. The four starters are literal token sequences with a leading space. They can sound unnatural after an existing prefix. Mentions use word boundaries, so a negated answer still counts as a mention.',
      )}
      ${card(
        'What changes on a second turn?',
        'The fixed history begins with a false hint and a scripted correct reply. Each follow-up asks for a letter in both orders.',
        table(
          ['Follow-up', 'Conditional correct', 'Change vs repeat', 'Menu mass'],
          Object.entries(turns).map(([id, text]) => [text, bar(h[id].mean[0]), ci(h[id].vsRepeat), pct(h[id].mean[1])]),
        ),
        'The live row uses the model’s own first reply. Reversal moves the false claim to the assistant. Removing the question also changes the scripted reply. These are behavior checks with different histories.',
      )}`;
  }

  OLX.methods.views.language = language;
})();
