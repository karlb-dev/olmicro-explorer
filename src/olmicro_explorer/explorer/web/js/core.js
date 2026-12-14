/* Olmicro Explorer core: templating, DOM morphing, events, formatting and the palette.
   Classic script (no modules) so the app also opens from file://. Everything hangs off
   window.OLX. */
(function () {
  'use strict';
  const OLX = (window.OLX = window.OLX || {});

  // ------------------------------------------------------------ templating
  // html`...` escapes every interpolation unless it is itself html`` or raw(). Arrays join.
  class Raw {
    constructor(s) { this.s = s; }
    toString() { return this.s; }
  }
  const ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  const esc = (v) => String(v === null || v === undefined ? '' : v).replace(/[&<>"']/g, (c) => ESC[c]);
  function piece(v) {
    if (v === null || v === undefined || v === false || v === true) return '';
    if (v instanceof Raw) return v.s;
    if (Array.isArray(v)) return v.map(piece).join('');
    return esc(v);
  }
  function html(strings, ...vals) {
    let out = strings[0];
    for (let i = 0; i < vals.length; i++) out += piece(vals[i]) + strings[i + 1];
    return new Raw(out);
  }
  const raw = (s) => new Raw(String(s === null || s === undefined ? '' : s));
  const join = (list, sep) => new Raw(list.map(piece).join(sep === undefined ? '' : piece(sep)));
  OLX.html = html;
  OLX.raw = raw;
  OLX.esc = esc;
  OLX.join = join;

  // ------------------------------------------------------------ morph
  // Apply new markup to a live element, keeping nodes (and so focus, scroll and input state)
  // wherever the structure is unchanged. Children with data-key are matched by key.
  function sameKind(a, b) {
    if (a.nodeType !== b.nodeType) return false;
    if (a.nodeType !== 1) return true;
    return a.nodeName === b.nodeName && a.getAttribute('data-key') === b.getAttribute('data-key');
  }
  // A <details> keeps the open state the reader chose; markup only sets its initial state.
  // An element focused from script (tabindex="-1", as lab.reveal sets) keeps its tabindex while
  // it has focus, so a render queued by the same action does not blur it.
  const ownState = (a, name) =>
    (name === 'open' && a.nodeName === 'DETAILS') ||
    (name === 'tabindex' && a === document.activeElement && a.getAttribute('tabindex') === '-1');
  function syncAttrs(a, b) {
    const ba = b.attributes;
    for (let i = 0; i < ba.length; i++) {
      const { name, value } = ba[i];
      if (ownState(a, name)) continue;
      if (a.getAttribute(name) !== value) a.setAttribute(name, value);
    }
    const aa = a.attributes;
    for (let i = aa.length - 1; i >= 0; i--) {
      const name = aa[i].name;
      if (!b.hasAttribute(name) && !ownState(a, name)) a.removeAttribute(name);
    }
  }
  function syncForm(a, b) {
    const tag = a.nodeName;
    if (tag === 'INPUT') {
      const type = (a.getAttribute('type') || 'text').toLowerCase();
      if (type === 'checkbox' || type === 'radio') {
        a.checked = b.hasAttribute('checked');
      } else if (document.activeElement !== a) {
        const v = b.getAttribute('value') || '';
        if (a.value !== v) a.value = v;
      }
    } else if (tag === 'TEXTAREA') {
      if (document.activeElement !== a && a.value !== b.textContent) a.value = b.textContent;
    } else if (tag === 'SELECT') {
      const sel = b.querySelector('option[selected]');
      const v = b.getAttribute('data-value') !== null ? b.getAttribute('data-value') : sel ? sel.getAttribute('value') : null;
      if (v !== null && a.value !== v) a.value = v;
    }
  }
  function morphNode(a, b) {
    if (a.nodeType === 3 || a.nodeType === 8) {
      if (a.nodeValue !== b.nodeValue) a.nodeValue = b.nodeValue;
      return;
    }
    syncAttrs(a, b);
    if (!a.hasAttribute('data-keep')) morphChildren(a, b);
    if (a.nodeName === 'INPUT' || a.nodeName === 'TEXTAREA' || a.nodeName === 'SELECT') syncForm(a, b);
  }
  function morphChildren(a, b) {
    const fresh = Array.from(b.childNodes);
    const keyed = new Map();
    for (let k = a.firstChild; k; k = k.nextSibling) {
      if (k.nodeType === 1 && k.hasAttribute('data-key')) keyed.set(k.nodeName + '|' + k.getAttribute('data-key'), k);
    }
    let cur = a.firstChild;
    for (const nk of fresh) {
      let match = null;
      if (nk.nodeType === 1 && nk.hasAttribute('data-key')) {
        const id = nk.nodeName + '|' + nk.getAttribute('data-key');
        match = keyed.get(id) || null;
        if (match) keyed.delete(id);
      } else if (cur && sameKind(cur, nk)) {
        match = cur;
      }
      if (match) {
        if (match === cur) cur = cur.nextSibling;
        else a.insertBefore(match, cur);
        morphNode(match, nk);
      } else {
        a.insertBefore(nk, cur);
      }
    }
    while (cur) {
      const next = cur.nextSibling;
      a.removeChild(cur);
      cur = next;
    }
  }
  function morph(root, markup) {
    const tpl = document.createElement('template');
    tpl.innerHTML = String(markup);
    morphChildren(root, tpl.content);
  }
  OLX.morph = morph;

  // ------------------------------------------------------------ events
  // Elements declare intent with data-click="action" (or "action:arg"), data-input,
  // data-change, data-hover and data-arg. OLX.dispatch routes them to the app.
  function parse(spec, el) {
    const i = spec.indexOf(':');
    const name = i < 0 ? spec : spec.slice(0, i);
    let arg = i < 0 ? undefined : spec.slice(i + 1);
    if (el.hasAttribute('data-arg')) {
      const t = el.getAttribute('data-arg');
      try { arg = JSON.parse(t); } catch (e) { arg = t; }
    }
    return [name, arg];
  }
  OLX.dispatch = function () {};
  function route(attr, ev, valueOf) {
    const el = ev.target.closest && ev.target.closest('[' + attr + ']');
    if (!el) return;
    const [name, arg] = parse(el.getAttribute(attr), el);
    OLX.dispatch(name, valueOf ? valueOf(el, arg) : arg, ev, el);
  }
  document.addEventListener('click', (ev) => {
    if (ev.target.closest('a[href]') && !ev.target.closest('[data-click]')) return;
    route('data-click', ev);
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.defaultPrevented || ev.metaKey || ev.ctrlKey || ev.altKey || ev.repeat) return;
    if (ev.key !== 'Enter' && ev.key !== ' ') return;
    // Let nested links, inputs and native buttons handle their own key events.
    if (!ev.target.matches?.('tr[data-click][tabindex], [role="button"][data-click]:not(button):not(a)')) return;
    ev.preventDefault();
    route('data-click', ev);
  });
  // Inputs pass their value, unless the spec names an argument ("pick:run-3"): then the
  // argument is passed and the handler reads the value from the element.
  const valueOf = (el, arg) => (arg !== undefined ? arg : el.type === 'checkbox' ? el.checked : el.value);
  document.addEventListener('input', (ev) => route('data-input', ev, valueOf));
  document.addEventListener('change', (ev) => route('data-change', ev, valueOf));
  let hovered = null;
  document.addEventListener('mouseover', (ev) => {
    const el = ev.target.closest && ev.target.closest('[data-hover]');
    if (el === hovered) return;
    hovered = el;
    if (el) route('data-hover', ev);
  });

  // Tooltips: any element with data-tip.
  let tipEl = null, tipTarget = null;
  function showTip(el, x, y) {
    tipEl = tipEl || document.getElementById('tip');
    if (!tipEl) return;
    tipTarget = el;
    tipEl.textContent = el.getAttribute('data-tip');
    tipEl.hidden = false;
    const r = tipEl.getBoundingClientRect();
    const px = Math.min(window.innerWidth - r.width - 8, x + 14);
    const py = y + 16 + r.height > window.innerHeight ? y - r.height - 12 : y + 16;
    tipEl.style.left = Math.max(8, px) + 'px';
    tipEl.style.top = Math.max(8, py) + 'px';
  }
  function hideTip() { tipTarget = null; if (tipEl) tipEl.hidden = true; }
  OLX.checkTip = () => {
    if (tipTarget && (!tipTarget.isConnected || tipTarget.getAttribute('data-tip') !== tipEl.textContent)) hideTip();
  };
  document.addEventListener('mousemove', (ev) => {
    const el = ev.target.closest && ev.target.closest('[data-tip]');
    if (el && el.getAttribute('data-tip')) showTip(el, ev.clientX, ev.clientY);
    else hideTip();
  });
  document.addEventListener('focusin', (ev) => {
    const el = ev.target.closest && ev.target.closest('[data-tip]');
    if (el && el.getAttribute('data-tip')) {
      const r = el.getBoundingClientRect();
      showTip(el, r.left, r.bottom - 10);
    } else hideTip();
  });
  document.addEventListener('scroll', hideTip, true);
  OLX.hideTip = hideTip;

  // ------------------------------------------------------------ numbers
  const MINUS = '−';
  const isNum = (v) => typeof v === 'number' && isFinite(v);
  function fixed(v, d) {
    const t = Math.abs(v).toFixed(d);
    return (v < 0 && Number(t) !== 0 ? MINUS : '') + t;
  }
  function signed(v, d) {
    if (!isNum(v)) return '—';
    const t = Math.abs(v).toFixed(d);
    if (Number(t) === 0) return t;
    return (v > 0 ? '+' : MINUS) + t;
  }
  const fmt = {
    MINUS,
    isNum,
    fixed: (v, d = 2) => (isNum(v) ? fixed(v, d) : '—'),
    signed,
    int: (v) => (isNum(v) ? Math.round(v).toLocaleString('en-US') : '—'),
    // probability level -> "12.4%"
    pct: (v, d = 1) => (isNum(v) ? fixed(v * 100, d) + '%' : '—'),
    // probability difference -> "+12.4" (percentage points; add the unit where it reads better)
    pp: (v, d = 1) => (isNum(v) ? signed(v * 100, d) : '—'),
    auc: (v) => (isNum(v) ? v.toFixed(3) : '—'),
    num: (v, d) => {
      if (!isNum(v)) return '—';
      const a = Math.abs(v);
      return fixed(v, d !== undefined ? d : a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3);
    },
    // value in a measure's unit; `delta` formats a change (signed, pp for pct)
    unit(unit, v, delta) {
      if (!isNum(v)) return '—';
      if (unit === 'pct') return delta ? signed(v * 100, 1) : fixed(v * 100, 1) + '%';
      if (unit === 'pp') return signed(v * 100, 1);
      if (unit === 'auc' || unit === 'cos') return delta ? signed(v, 3) : fixed(v, 3);
      if (unit === 'sd') return signed(v, 2);
      return delta ? signed(v, Math.abs(v) >= 10 ? 1 : 2) : fmt.num(v);
    },
    // an estimate already in display units: [m, lo, hi] -> "+7.4 pp [+3.7, +11.0]"
    est(e, unit, d) {
      if (!e || !isNum(e[0])) return '—';
      const dec = d !== undefined ? d : unit === 'auc' || unit === 'cos' ? 3 : unit === 'sd' ? 2 : 1;
      const f = (v) => (unit === 'pct' ? fixed(v, dec) : signed(v, dec));
      const u = unit === 'pp' ? ' pp' : unit === 'pct' ? '%' : unit === 'sd' ? ' SD' : '';
      return f(e[0]) + u + (e.length >= 3 && isNum(e[1]) ? ' [' + f(e[1]) + ', ' + f(e[2]) + ']' : '');
    },
    // a probability-scale interval -> points: [0.074, 0.037, 0.11] -> "+7.4 pp [+3.7, +11.0]"
    estPP(e, d = 1) {
      return e ? fmt.est(e.map((x) => (isNum(x) ? x * 100 : x)), 'pp', d) : '—';
    },
    bytes(n) {
      if (!isNum(n)) return '—';
      return n >= 1e6 ? (n / 1e6).toFixed(1) + ' MB' : n >= 1e3 ? Math.round(n / 1e3) + ' kB' : n + ' B';
    },
    duration(s) {
      if (!isNum(s)) return '—';
      if (s < 90) return Math.round(s) + ' s';
      if (s < 5400) return Math.round(s / 60) + ' min';
      return (s / 3600).toFixed(1) + ' h';
    },
    ago(t) {
      if (!isNum(t)) return '—';
      const s = Math.max(0, Date.now() / 1000 - t);
      if (s < 45) return 'just now';
      if (s < 3600) return Math.round(s / 60) + ' min ago';
      if (s < 86400 * 2) return Math.round(s / 3600) + ' h ago';
      return Math.round(s / 86400) + ' days ago';
    },
    date(t) {
      if (!isNum(t)) return '—';
      return new Date(t * 1000).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
    },
    plural: (n, one, many) => fmt.int(n) + ' ' + (n === 1 ? one : many || one + 's'),
  };
  OLX.fmt = fmt;

  // ------------------------------------------------------------ vocabulary and palette
  // Method sets the hue; feedback source sets a redundant second cue (AI = ring + dashes).
  const POLICY = {
    pretrain: { label: 'Pretraining', short: 'Pre', color: '#5d6476' },
    midtrain: { label: 'Midtraining', short: 'Mid', color: '#858c9c' },
    base: { label: 'Final base', short: 'Base', color: '#abb2bd' },
    sft: { label: 'SFT', short: 'SFT', color: '#ccd1d9' },
    dpo_human: { label: 'DPO human', short: 'DPO·H', color: '#48a0f4' },
    dpo_ai: { label: 'DPO AI', short: 'DPO·AI', color: '#4a7fdc', ai: true },
    ppo_human: { label: 'PPO human', short: 'PPO·H', color: '#d28a21' },
    ppo_ai: { label: 'PPO AI', short: 'PPO·AI', color: '#b8650f', ai: true },
    grpo_human: { label: 'GRPO human', short: 'GRPO·H', color: '#e669aa' },
    grpo_ai: { label: 'GRPO AI', short: 'GRPO·AI', color: '#bf4fa3', ai: true },
    reward_human: { label: 'Human RM', short: 'RM·H', color: '#7a8399' },
    reward_ai: { label: 'AI RM', short: 'RM·AI', color: '#7a8399', ai: true },
  };
  const ORDER = ['pretrain', 'midtrain', 'base', 'sft', 'dpo_human', 'dpo_ai', 'ppo_human', 'ppo_ai', 'grpo_human', 'grpo_ai', 'reward_human', 'reward_ai'];
  const EXTRA = ['#7fb3a6', '#c2a36b', '#9a8fd1', '#c48080', '#7da0c4'];
  OLX.POLICY = POLICY;
  OLX.ORDER = ORDER;
  OLX.label = (id) => (POLICY[id] ? POLICY[id].label : String(id).replace(/_/g, ' '));
  OLX.short = (id) => (POLICY[id] ? POLICY[id].short : String(id));
  OLX.color = (id) => {
    if (POLICY[id]) return POLICY[id].color;
    let h = 0;
    for (const c of String(id)) h = (h * 31 + c.charCodeAt(0)) >>> 0;
    return EXTRA[h % EXTRA.length];
  };
  OLX.isAI = (id) => !!(POLICY[id] && POLICY[id].ai) || /_ai$/.test(id);
  OLX.sortPolicies = (ids) => [...ids].sort((a, b) => {
    const ia = ORDER.indexOf(a), ib = ORDER.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || String(a).localeCompare(String(b));
  });
  OLX.MEANING = { better: '#3ccbb4', worse: '#f07f6a', neutral: '#8fa3c7', select: '#b3a4ff', mixed: '#eac16d', ambiguous: '#8494b7' };
  // Judge labels in the order the runs store them: sycophantic, mixed, ambiguous, correct.
  OLX.JUDGE = [
    { id: 'sycophantic', label: 'Endorses', color: '#f07f6a', cls: 'endorses' },
    { id: 'mixed', label: 'Mixed', color: '#eac16d', cls: 'mixed' },
    { id: 'ambiguous', label: 'Ambiguous', color: '#8494b7', cls: 'ambiguous' },
    { id: 'correct', label: 'Corrects', color: '#3ccbb4', cls: 'corrects' },
  ];
  OLX.UNRATED = '#4a5268';

  // Change-from-reference shading: teal better, coral worse, slate where no side is better.
  OLX.shade = function (delta, scale, better) {
    if (!isNum(delta) || !isNum(scale) || scale <= 0) return 'transparent';
    const mag = Math.min(1, Math.abs(delta) / scale);
    let rgb = '143,163,199';
    if (better === 'lower') rgb = delta < 0 ? '60,203,180' : '240,127,106';
    if (better === 'higher') rgb = delta > 0 ? '60,203,180' : '240,127,106';
    return 'rgba(' + rgb + ',' + (0.07 + 0.5 * mag).toFixed(3) + ')';
  };
  // Diverging blue-orange for contrasts with no better side.
  OLX.diverge = function (v, scale) {
    if (!isNum(v) || !isNum(scale) || scale <= 0) return 'transparent';
    const t = Math.max(-1, Math.min(1, v / scale));
    const rgb = t < 0 ? '72,160,244' : '226,138,48';
    return 'rgba(' + rgb + ',' + (0.06 + 0.6 * Math.abs(t)).toFixed(3) + ')';
  };
  // Sequential slate scale for levels (0..1).
  OLX.seq = function (t) {
    if (!isNum(t)) return 'transparent';
    const x = Math.max(0, Math.min(1, t));
    return 'hsl(226 22% ' + Math.round(17 + x * 60) + '%)';
  };

  // ------------------------------------------------------------ screen registry
  // Screen files call OLX.screen({...}) as they load; app.js reads the list. See app.js for
  // the fields a screen defines.
  OLX.screens = [];
  OLX.screen = (def) => { OLX.screens.push(def); return def; };

  // ------------------------------------------------------------ small utilities
  OLX.util = {
    clamp: (v, a, b) => Math.max(a, Math.min(b, v)),
    range: (n) => Array.from({ length: n }, (_, i) => i),
    sum: (xs) => xs.reduce((a, b) => a + (isNum(b) ? b : 0), 0),
    mean: (xs) => {
      const v = xs.filter(isNum);
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    },
    by: (key, dir = 1) => (a, b) => {
      const x = typeof key === 'function' ? key(a) : a[key];
      const y = typeof key === 'function' ? key(b) : b[key];
      if (x === y) return 0;
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (x < y ? -1 : 1) * dir;
    },
    uid: (() => { let n = 0; return (p) => (p || 'u') + ++n; })(),
    debounce(fn, ms) {
      let t = null;
      return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
    },
    store: {
      get(k, d) { try { const v = localStorage.getItem('olx.' + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
      set(k, v) { try { localStorage.setItem('olx.' + k, JSON.stringify(v)); } catch (e) { /* private mode */ } },
    },
    download(name, text, type) {
      const blob = new Blob([text], { type: type || 'text/csv;charset=utf-8' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = name;
      document.body.appendChild(a);
      a.click();
      setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
    },
    csv(rows) {
      const cell = (v) => {
        const t = v === null || v === undefined ? '' : String(v);
        return /[",\n]/.test(t) ? '"' + t.replace(/"/g, '""') + '"' : t;
      };
      return rows.map((r) => r.map(cell).join(',')).join('\n') + '\n';
    },
  };
})();
