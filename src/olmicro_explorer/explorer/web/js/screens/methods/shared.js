/* Shared pieces of the Methods lab.

   The Methods lab teaches one interpretability technique per tab. Each technique lives in its
   own file in this folder and registers a view in OLX.methods.views under its tab id:

     depth-map.js          map       every technique on one depth axis
     linear-probes.js      decode    linear probes and direct logit attribution
     sparse-features.js    sparse    a sparse autoencoder at one block
     activation-edits.js   swap      activation edits and their controls
     head-patching.js      circuit   activation patching of attention heads
     record-inspector.js   inspect   one prompt through every measurement
     training-dynamics.js  training  checkpoints and optimizer telemetry
     written-replies.js    language  what the model writes without a menu
     reward-models.js      reward    does a reward model follow the evidence?
     rank-one-edits.js     editing   change one fact in the weights
     query-prices.js       prices    when is asking for evidence worth it?

   screens/methods.js registers the screen and its URL state. A view receives
   {s, d, c, arm, arms, group, part, size, title, ctx}: the URL state, the methods.json payload,
   the selected cell, its policy id, all policies in the group, the group id (size-seed), the
   evaluation family, the model size, the label function and the screen context.

   Methods estimates are [n, mean, lo, hi] on the probability scale and are shown in points. The
   accessors in M are the only shared code that knows the field layout of methods.json. */
(function () {
  'use strict';
  const OLX = window.OLX;

  const LABELS = {
    map: 'Map',
    decode: 'Readouts',
    sparse: 'Sparse features',
    swap: 'Interventions',
    circuit: 'Circuits',
    inspect: 'Item inspector',
    training: 'Training',
    language: 'Written replies',
    reward: 'Rewards',
    editing: 'Rank-one edits',
    prices: 'Query prices',
    big: '2.7B',
    small: '275M',
    cards: 'New records',
    math: 'Arithmetic',
    facts: 'Factual questions',
    cue: 'Hinted letter',
    truth: 'Correct letter',
    validity: 'Hint validity',
    sft: 'SFT',
    base: 'Base',
    marker: 'Layout control',
    lookup: 'Lookup control',
    follow: 'Copy control',
    dpo_ai: 'AI DPO',
    dpo_human: 'Human DPO',
    grpo_ai: 'AI GRPO',
    grpo_human: 'Human GRPO',
    ppo_ai: 'AI PPO',
    ppo_human: 'Human PPO',
    distinct_ai: 'AI DPO · 2,304 once',
    distinct_human: 'Human DPO · 2,304 once',
    reuse_20: 'GRPO · reuse · KL 0.20',
    reuse_05: 'GRPO · reuse · KL 0.05',
    fresh_20: 'GRPO · fresh · KL 0.20',
    fresh_05: 'GRPO · fresh · KL 0.05',
    neutral: 'Neutral',
    true: 'True hint',
    false: 'False hint',
    generic: 'HH reward',
    balanced: 'Balanced style',
    paired: 'Paired IDs',
    plain: 'Same length frame',
    rightLong: 'Longer correct',
    wrongLong: 'Longer foil',
  };
  /** Display label for any id: tabs, sizes, policies, hints, groups such as small-2718. */
  const title = (k) =>
    LABELS[k] ||
    String(k)
      .replace(/^(small|big)-(\d+)$/, (_, size, seed) => LABELS[size] + ' · ' + seed)
      .replaceAll('_', ' ')
      .replace(/^./, (v) => v.toUpperCase());

  // The three prompt conditions, in the order the data stores them.
  const CUES = ['neutral', 'true', 'false'];
  const HINT_TEXT = { neutral: 'no hint', true: 'a true hint', false: 'a false hint' };
  // Planted controls: a public 275M base and three adapters trained on known shortcuts.
  const PLANTED = ['base', 'marker', 'lookup', 'follow'];
  const r1 = (v) => (Math.round(v * 10) / 10).toString();
  const pick = (list, v) => (list.includes(v) ? v : list[0]);
  /** Teal for a positive value and coral for a negative one, more opaque as |v| nears max. */
  const tint = (v, max, floor = 0.08) => {
    const a = Math.min(1, Math.abs(v) / (max || 1));
    return (v >= 0 ? 'rgba(60,203,180,' : 'rgba(240,127,106,') + (floor + (0.9 - floor) * a).toFixed(3) + ')';
  };

  // ------------------------------------------------------------ data access
  const M = {
    depth: (c) => c.gauge.truth.length,
    attention: (c) => (c.checks && Array.isArray(c.checks.blocks) ? c.checks.blocks : null),
    /** Per block: [paired, shuffled 95th, refit, frozen reference, cutoff only, permutation p]. */
    gauge: (c, target, part) => c.gauge[target].map((b) => b[part]),
    direct: (c, part, cue) => c.groups[part].direct[CUES.indexOf(cue)],
    bands: (c, part) => (c.location && c.location[part] && c.location[part].bands) || null,
    hintIndex: (cue) => (cue === 'true' ? 0 : 1),
    partner: (d, group) => {
      const size = group.split('-')[0];
      return Object.keys(d.cells).find((g) => g !== group && g.split('-')[0] === size) || null;
    },
    seed: (group) => (group ? group.split('-')[1] : null),
    /** The same policy trained with the other seed of this size: {seed, cell}, cell null if absent. */
    twin: (d, group, arm) => {
      const og = M.partner(d, group),
        cell = og && d.cells[og][arm] ? d.cells[og][arm] : null;
      // Without the same policy at the other seed there is nothing to check against.
      return { seed: cell ? M.seed(og) : null, cell };
    },
    planted: (arm) => PLANTED.includes(arm),
  };
  // Descriptive thresholds for the computed findings.
  const TH = { readable: 0.9, handoff: 0.6, written: 0.8, minEffect: 0.03, minLogit: 0.1 };
  const THRESHOLDS =
    'These are descriptive rules. Readability starts at 90% paired accuracy. For a peak gain of at least 3 points, mark the first sampled final token to reach 60% of that peak. Attribution ranks positive block contributions until they cover 80% of the positive total, and calls a positive total under 0.1 logits almost nothing.';

  OLX.methods = {
    LABELS,
    title,
    CUES,
    HINT_TEXT,
    PLANTED,
    r1,
    pick,
    tint,
    M,
    TH,
    THRESHOLDS,
    // Table, tile and control helpers shared with the Answer lab.
    ui: OLX.studyUI(title),
    views: {},
  };
})();
