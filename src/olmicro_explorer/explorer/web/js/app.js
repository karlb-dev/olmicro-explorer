/* The application: shell, router, data loading, live updates, palette and shortcuts.

   A screen registers itself with OLX.screen({...}):
     id        route segment and nav key
     title     nav and page title
     group     nav group: 'Workspace' | 'Run' | 'Behavior' | 'Inside the model' | 'Training' | 'Context'
     scope     'run' (default) or 'workspace' (needs no open run)
     module    catalog module whose state gates the screen (default: id; null for none)
     files     ctx => data file names to load before render (default: the module's first file)
     defaults  initial view state; query lists the keys mirrored into the URL
     toolbar   ctx => markup for the top bar (pair and judge controls)
     render    ctx => markup
     actions   {name: (arg, ctx, event, element) => void}, looked up before the app's own
     keys      {key: ctx => void} single-key shortcuts while the screen is open
*/
(function () {
  'use strict';
  const OLX = window.OLX;
  const { html, raw, fmt, ui, util } = OLX;
  const D = OLX.data;
  const store = util.store;
  const GROUPS = ['Workspace', 'Run', 'Labs', 'Behavior', 'Inside the model', 'Training', 'Context'];
  const learningMode = () => Boolean(D.site?.provenance);
  const screenTitle = screen => screen?.id === 'runs' && learningMode() ? 'Models' : screen?.title;
  const byId = {};
  OLX.screens.forEach((s) => { byId[s.id] = s; });
  const runScreens = () => OLX.screens.filter((s) => (s.scope || 'run') === 'run');

  const S = {
    fatal: null,
    sets: [],
    setId: null,
    runs: [],
    runId: null,
    catalog: null,
    status: null,
    runError: null,
    screen: 'overview',
    view: {},
    files: {},
    pair: store.get('pair', null),
    judge: store.get('judge', null),
    live: { connected: false, auto: store.get('auto', true), pending: false, refreshing: false, updated: null },
    ui: { menu: null, palette: null, help: false, navOpen: false },
  };
  OLX.state = S; // for debugging from the console

  // ------------------------------------------------------------ helpers
  const enc = encodeURIComponent;
  const currentSet = () => S.sets.find((s) => s.id === S.setId) || null;
  const runStatus = (id) => S.runs.find((r) => r.id === id) || null;
  function runLabel(id) {
    if (!id) return '';
    if (id === S.runId && S.catalog && S.catalog.run && S.catalog.run.label) return S.catalog.run.label;
    const s = currentSet();
    if (s && s.labels && s.labels[id]) return s.labels[id];
    const r = runStatus(id);
    return (r && (r.label || r.rel)) || id;
  }
  function phaseDot(phase, active) {
    const c = active || phase === 'training' || phase === 'evaluating' || phase === 'starting' ? 'active' : phase === 'complete' ? 'on' : phase === 'failed' || phase === 'error' || phase === 'stalled' || phase === 'interrupted' ? 'warn' : 'off';
    return html`<span class="live-dot ${c}" aria-hidden="true"></span>`;
  }
  OLX.phaseDot = phaseDot;
  function coerce(v, d) {
    if (typeof d === 'number') { const n = Number(v); return isFinite(n) ? n : d; }
    if (typeof d === 'boolean') return v === '1' || v === 'true';
    return v;
  }
  function hrefFor(screen, query, runId) {
    const scr = byId[screen];
    if (scr && scr.scope === 'workspace') return '#/' + screen + qs(query);
    return '#/' + enc(runId || S.runId || '') + '/' + screen + qs(query);
  }
  function qs(query) {
    if (!query) return '';
    const p = new URLSearchParams();
    Object.keys(query).forEach((k) => {
      const v = query[k];
      if (v !== undefined && v !== null && v !== '') p.set(k, v === true ? '1' : v === false ? '0' : String(v));
    });
    const t = p.toString();
    return t ? '?' + t : '';
  }
  function urlQuery(scr) {
    const st = S.view[scr.id] || {};
    const d = scr.defaults || {};
    const out = {};
    (scr.query || []).forEach((k) => { if (st[k] !== undefined && st[k] !== d[k]) out[k] = st[k]; });
    return out;
  }

  // ------------------------------------------------------------ toasts
  function toast(msg, { action, label } = {}) {
    const box = document.getElementById('toasts');
    if (!box) return;
    const el = document.createElement('div');
    el.className = 'toast';
    const t = document.createElement('span');
    t.textContent = msg;
    el.appendChild(t);
    if (action) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'btn sm';
      b.textContent = label || 'Open';
      b.onclick = () => { el.remove(); action(); };
      el.appendChild(b);
    }
    box.appendChild(el);
    while (box.children.length > 4) box.firstChild.remove();
    setTimeout(() => el.remove(), 7000);
  }
  OLX.toast = toast;

  // ------------------------------------------------------------ data files for the open run
  function startLoad(name) {
    const runId = S.runId;
    if (!runId || !name) return null;
    const f = S.files[name];
    if (f && (f.loading || !f.stale)) return f;
    const pending = S.files[name] = { ...(f || {}), loading: true, stale: false };
    D.file(runId, name, S.setId).then(
      (data) => { if (S.files[name] === pending) { S.files[name] = { data }; schedule(); } },
      (err) => { if (S.files[name] === pending) { S.files[name] = { error: err.message, code: err.status }; schedule(); } },
    );
    return S.files[name];
  }
  function moduleOf(scr) {
    const id = scr.module === undefined ? scr.id : scr.module;
    if (!id || !S.catalog) return null;
    return (S.catalog.modules || []).find((m) => m.id === id) || null;
  }
  function filesFor(scr, ctx) {
    if (scr.files) {
      try { return scr.files(ctx) || []; } catch (e) { return []; }
    }
    const m = moduleOf(scr);
    return m && m.files && m.files.length ? [m.files[0]] : [];
  }
  function ensureFiles() {
    const scr = byId[S.screen];
    if (!scr || (scr.scope || 'run') !== 'run' || !S.catalog) return;
    const m = moduleOf(scr);
    if (m && m.state !== 'built') return;
    filesFor(scr, makeCtx(scr)).forEach(startLoad);
  }

  // ------------------------------------------------------------ context passed to screens
  function makeCtx(scr) {
    const cat = S.catalog;
    const d = scr.defaults || {};
    if (!S.view[scr.id]) S.view[scr.id] = { ...d };
    const st = S.view[scr.id];
    const pols = cat && cat.run ? cat.run.policies || [] : [];
    const pair = currentPair(pols);
    const ctx = {
      screen: scr,
      mode: D.mode,
      live: S.live,
      run: S.runId,
      runLabel: runLabel(S.runId),
      runInfo: cat ? cat.run : null,
      catalog: cat,
      status: S.status,
      module: moduleOf(scr),
      setInfo: currentSet(),
      sets: S.sets,
      runs: S.runs,
      policies: pols,
      pair,
      state: st,
      data: {},
      label: OLX.label,
      short: OLX.short,
      color: OLX.color,
      runLabelOf: runLabel,
    };
    ctx.update = (patch, { replace = true } = {}) => {
      Object.assign(st, patch);
      if (scr.query && Object.keys(patch).some((k) => scr.query.includes(k))) {
        const h = hrefFor(scr.id, urlQuery(scr));
        if (replace) history.replaceState(null, '', h);
        else history.pushState(null, '', h);
      }
      schedule();
    };
    ctx.load = (name) => {
      const f = startLoad(name) || {};
      return { data: f.data, loading: !!f.loading && f.data === undefined, error: f.error };
    };
    ctx.href = (screen, query, runId) => hrefFor(screen, query, runId);
    ctx.go = (screen, query, runId) => { location.hash = hrefFor(screen, query, runId); };
    ctx.has = (moduleId) => !!(cat && (cat.modules || []).find((m) => m.id === moduleId && m.state === 'built'));
    ctx.part = (title, fn) => {
      try { return fn(); } catch (e) {
        console.error(e);
        return ui.card({ title, body: ui.error('This part could not be drawn', String(e && e.stack || e)) });
      }
    };
    ctx.judgeOf = (ids) => (ids && ids.length ? (ids.includes(S.judge) ? S.judge : ids[0]) : null);
    ctx.judgeControl = (judges) => {
      if (!judges || judges.length < 2) return '';
      return html`<span class="field"><span>Judge</span>${ui.seg('app.judge', judges, ctx.judgeOf(judges.map((j) => j.id)), { small: true, label: 'Judge' })}</span>`;
    };
    ctx.pairControl = (options) => {
      S.pairOptions = options || pols; // the pair actions resolve over what this control lists
      const opts = (options || pols).map((id) => ({ id, label: OLX.label(id) }));
      if (opts.length < 2) return '';
      const p = currentPair(options || pols);
      return html`<span class="field pair" role="group" aria-label="Compared pair, A and B"><span>Compare</span>${ui.select('app.pairA', opts, p[0], { small: true, cls: 'pair-a' })}<button type="button" class="icon-btn sm" data-click="app.swap" aria-label="Swap the pair" data-tip="Swap A and B">⇄</button>${ui.select('app.pairB', opts, p[1], { small: true, cls: 'pair-b' })}</span>`;
    };
    ctx.pairOf = (options) => currentPair(options || pols);
    ctx.classic = (page) => D.classicUrl(S.runId, page, S.status);
    ctx.toast = toast;
    ctx.render = schedule;
    ctx.saveSet = saveSet;
    ctx.refresh = refreshRun;
    ctx.reloadLists = reloadLists;
    return ctx;
  }
  function pairOptions() {
    return S.pairOptions || (S.catalog && S.catalog.run.policies) || [];
  }
  function currentPair(pols) {
    const p = S.pair || [];
    let a = pols.includes(p[0]) ? p[0] : pols.includes('sft') ? 'sft' : pols[0];
    let b = pols.includes(p[1]) && p[1] !== a ? p[1] : pols.includes('dpo_ai') && a !== 'dpo_ai' ? 'dpo_ai' : pols.find((x) => x !== a);
    return [a, b];
  }

  // ------------------------------------------------------------ routing
  function parseHash() {
    const h = location.hash.replace(/^#\/?/, '');
    const i = h.indexOf('?');
    const path = i < 0 ? h : h.slice(0, i);
    const parts = path.split('/').filter(Boolean).map((p) => { try { return decodeURIComponent(p); } catch (e) { return p; } });
    const query = {};
    new URLSearchParams(i < 0 ? '' : h.slice(i + 1)).forEach((v, k) => { query[k] = v; });
    return { parts, query };
  }
  function defaultRun() {
    const s = currentSet();
    const ids = s ? s.runs : [];
    if (s && s.default && ids.includes(s.default)) return s.default;
    const last = store.get('run.' + S.setId, null);
    if (last && ids.includes(last)) return last;
    if (learningMode()) return ids[0] || null;
    // Otherwise the run written most recently: the one training, as in a training dashboard.
    const updated = (id) => (runStatus(id) || {}).updated || 0;
    return ids.length ? ids.reduce((a, b) => (updated(b) > updated(a) ? b : a)) : null;
  }
  async function onRoute() {
    const { parts, query } = parseHash();
    S.ui.navOpen = false;
    S.ui.menu = null;
    if (parts[0] === 'set' && parts[1]) {
      await useSet(parts[1], { navigate: false });
      const r = defaultRun();
      history.replaceState(null, '', r ? hrefFor('overview', null, r) : '#/runs');
      return onRoute();
    }
    const ws = byId[parts[0]];
    if (ws && ws.scope === 'workspace') {
      setScreen(ws, query);
      render();
      return;
    }
    let [runId, screen] = parts;
    if (!runId) {
      runId = defaultRun();
      if (!runId) {
        history.replaceState(null, '', '#/runs');
        return onRoute();
      }
      history.replaceState(null, '', hrefFor('overview', null, runId));
      screen = 'overview';
    }
    const scr = byId[screen] && (byId[screen].scope || 'run') === 'run' ? byId[screen] : byId.overview;
    // A link to a run outside the current set moves to a set that holds it, so the
    // sidebar, findings and labels describe the run in view.
    const set = currentSet();
    if (set && !set.runs.includes(runId)) {
      const home = S.sets.find((s) => s.runs.includes(runId));
      if (home) {
        S.setId = home.id;
        store.set('set', home.id);
        if (runId === S.runId) { S.catalog = null; delete S.files.findings; }
      }
    }
    if (runId !== S.runId) {
      S.runId = runId;
      S.view = {};
      S.files = {};
      S.catalog = null;
      S.status = runStatus(runId);
      S.runError = null;
      store.set('run.' + S.setId, runId);
    }
    setScreen(scr, query);
    if (!S.catalog) await openRun(runId);
    ensureFiles();
    render();
  }
  function setScreen(scr, query) {
    const changed = S.screen !== scr.id;
    if (changed) S.pairOptions = null;
    S.screen = scr.id;
    const d = scr.defaults || {};
    const st = (S.view[scr.id] = S.view[scr.id] || { ...d });
    // A URL represents the full linkable state, including omitted defaults.
    for (const key of scr.query || []) {
      st[key] = Object.hasOwn(query, key) ? coerce(query[key], d[key]) : d[key];
    }
    if (changed) window.scrollTo(0, 0);
  }
  let requestId = 0;
  async function openRun(runId) {
    const request = ++requestId;
    S.live.refreshing = false;
    render();
    try {
      const [cat, st] = await Promise.all([D.file(runId, 'catalog', S.setId), D.status(runId).catch(() => null)]);
      if (S.runId !== runId || request !== requestId) return;
      S.catalog = cat;
      if (st) S.status = st;
      S.runError = null;
    } catch (e) {
      if (S.runId === runId && request === requestId) S.runError = e.message;
    }
  }

  // ------------------------------------------------------------ sets and run lists
  async function reloadLists() {
    try {
      const [sets, runs] = await Promise.all([D.sets(), D.runs()]);
      S.sets = sets;
      S.runs = runs;
      if (!currentSet()) S.setId = (sets[0] || {}).id || null;
    } catch (e) {
      toast('Could not read the run list: ' + e.message);
    }
    schedule();
  }
  async function useSet(id, { navigate = true } = {}) {
    if (!S.sets.find((s) => s.id === id)) {
      await reloadLists();
      if (!S.sets.find((s) => s.id === id)) { toast('There is no run set called ' + id); return; }
    }
    if (S.setId !== id) {
      S.setId = id;
      store.set('set', id);
      delete S.files.findings;
      if (S.runId) {
        S.catalog = null;
        await openRun(S.runId);
      }
    }
    if (navigate) {
      const s = currentSet();
      if (S.runId && s.runs.includes(S.runId)) location.hash = hrefFor(S.screen === 'runs' ? 'overview' : S.screen);
      else {
        const r = defaultRun();
        location.hash = r ? hrefFor('overview', null, r) : '#/runs';
      }
    }
    ensureFiles();
    schedule();
  }
  async function saveSet(id, body) {
    const saved = await D.saveSet(id, body);
    await reloadLists();
    return saved;
  }

  // ------------------------------------------------------------ live updates
  let lastRefresh = 0, refreshTimer = null;
  function queueRefresh() {
    if (refreshTimer) return;
    const wait = Math.max(600, 5000 - (Date.now() - lastRefresh));
    refreshTimer = setTimeout(() => {
      refreshTimer = null;
      if (S.live.auto) refreshRun();
      else { S.live.pending = true; schedule(); }
    }, wait);
  }
  async function refreshRun() {
    const runId = S.runId;
    if (!runId) return;
    const request = ++requestId;
    lastRefresh = Date.now();
    S.live.pending = false;
    S.live.refreshing = true;
    schedule();
    D.forget(runId);
    try {
      const [cat, st] = await Promise.all([D.file(runId, 'catalog', S.setId), D.status(runId).catch(() => S.status)]);
      if (S.runId !== runId || request !== requestId) return;
      S.catalog = cat;
      S.status = st;
      S.runError = null;
      Object.keys(S.files).forEach((k) => { S.files[k] = { ...S.files[k], stale: true, loading: false }; });
      ensureFiles();
    } catch (e) {
      if (request !== requestId) return;
      if (S.runId === runId) toast('Could not refresh ' + runLabel(runId) + ': ' + e.message);
    }
    S.live.refreshing = false;
    S.live.updated = Date.now() / 1000;
    schedule();
  }
  function onEvent(ev) {
    if (ev.type === 'run' && ev.status) {
      D.forget(ev.id);
      const old = runStatus(ev.id);
      const i = S.runs.findIndex((r) => r.id === ev.id);
      if (i >= 0) S.runs[i] = { ...S.runs[i], ...ev.status };
      else S.runs.push(ev.status);
      const s = currentSet();
      if (old && old.phase !== ev.status.phase && s && s.runs.includes(ev.id)) {
        toast(runLabel(ev.id) + ': ' + old.phase + ' → ' + ev.status.phase, ev.id !== S.runId ? { label: 'Open', action: () => { location.hash = hrefFor('overview', null, ev.id); } } : {});
      }
      if (ev.id === S.runId) {
        S.status = { ...(S.status || {}), ...ev.status };
        if (S.live.auto) queueRefresh();
        else S.live.pending = true;
      }
      schedule();
    } else if (ev.type === 'runs' || ev.type === 'sets') {
      D.clear();
      reloadLists().then(() => {
        if (ev.type === 'runs') toast('The run folders changed.');
        if (!S.runId) return;
        if (!runStatus(S.runId)) {
          S.runId = S.catalog = S.status = null;
          S.files = {};
          location.hash = '#/runs';
        } else if (S.live.auto) queueRefresh();
        else { S.live.pending = true; schedule(); }
      });
    }
  }
  function onLiveState(connected) {
    const was = S.live.connected;
    S.live.connected = connected;
    if (connected && !was && S.live.everConnected) { reloadLists(); refreshRun(); }
    if (connected) S.live.everConnected = true;
    schedule();
  }

  // ------------------------------------------------------------ rendering
  let queued = false;
  function schedule() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; render(); });
  }
  OLX.render = schedule;

  function render() {
    const root = document.getElementById('app');
    if (!root) return;
    root.className = 'app' + (S.ui.navOpen ? ' nav-open' : '');
    let markup;
    try {
      markup = shell();
    } catch (e) {
      console.error(e);
      markup = html`<main class="page">${ui.error('The explorer failed to draw this view', String(e && e.stack || e))}</main>`;
    }
    OLX.morph(root, markup);
    OLX.checkTip();
    const scr = byId[S.screen];
    document.title = (scr ? screenTitle(scr) : 'Explorer') + (S.runId && (scr || {}).scope !== 'workspace' ? ' · ' + runLabel(S.runId) : '') + ' · Olmicro Explorer';
    if (S.ui.palette && S.ui.palette.focus) {
      S.ui.palette.focus = false;
      const q = document.getElementById('pal-q');
      if (q) { q.focus(); q.select(); }
    }
  }

  function shell() {
    return html`
      <nav class="nav" aria-label="Screens">${nav()}</nav>
      <div class="main">
        <header class="top">${topbar()}</header>
        <main class="page" id="main" data-key="${S.runId || ''}/${S.screen}">${phone.matches ? screenTools() : ""}${page()}</main>
      </div>
      ${S.ui.navOpen ? html`<div class="scrim" data-click="app.navToggle"></div>` : ''}
      ${S.ui.palette ? palette() : ''}
      ${S.ui.help ? help() : ''}`;
  }

  function nav() {
    const cat = S.catalog;
    const s = currentSet();
    const order = learningMode() ? [...GROUPS.slice(1), 'Workspace'] : GROUPS;
    const groups = order.map((g) => {
      const items = OLX.screens.filter((x) => x.group === g && (!(x.optional || learningMode()) || !moduleOf(x) || moduleOf(x).state === 'built'));
      if (!items.length) return '';
      return html`<div class="nav-group">${g !== 'Run' ? html`<span>${learningMode() && g === 'Workspace' ? 'Collection' : g}</span>` : ''}
        ${items.map((x) => {
          const ws = x.scope === 'workspace';
          const m = ws ? null : moduleOf(x);
          let meta = '';
          let cls = '';
          if (ws) {
            const n = s ? s.runs.length : S.runs.length;
            const active = S.runs.filter((r) => r.active && (!s || s.runs.includes(r.id))).length;
            meta = active ? html`${phaseDot('training', true)} ${active}` : String(n);
          } else if (cat && x.id === 'studies') {
            const n = OLX.studyIndex(cat).length;
            meta = n ? String(n) : 'none';
            if (!n) cls = 'off';
          } else if (m) {
            if (m.state === 'failed') { meta = html`<span class="bad" data-tip="${m.error || 'Build failed'}">failed</span>`; }
            else if (m.state === 'missing') { cls = 'off'; meta = 'none'; }
            else if (m.meta && m.meta.count) meta = m.meta.count;
          } else if (!cat && !ws) cls = 'off';
          const href = ws ? '#/' + x.id : hrefFor(x.id);
          const cur = S.screen === x.id;
          return html`<a class="nav-link ${cls}" href="${href}" ${cur ? raw('aria-current="page"') : ''}><span>${screenTitle(x)}</span><span class="meta">${meta}</span></a>`;
        })}
      </div>`;
    });
    return html`
      <a class="brand" href="${S.runId ? hrefFor('overview') : '#/runs'}"><img src="favicon.svg" width="24" height="24" alt=""><span><b>Olmicro Explorer</b><small>${s ? s.title : 'Run explorer'}</small></span></a>
      ${groups}
      <div class="nav-foot">${navFoot()}</div>`;
  }

  function navFoot() {
    const st = S.status || {};
    const cat = S.catalog;
    if (learningMode()) {
      const repo = currentSet()?.repo;
      return html`<a href="research.html">Research guide ${ui.icon('next', 12)}</a>
        ${repo ? html`<a href="${repo}/blob/main/docs/reports/report.pdf" target="_blank" rel="noopener">Research report · PDF ${ui.icon('external', 12)}</a>
          <a href="${repo}" target="_blank" rel="noopener">Source and data ${ui.icon('external', 12)}</a>` : ''}`;
    }
    const lines = [];
    if (S.runId && (byId[S.screen] || {}).scope !== 'workspace') {
      lines.push(html`<div><b>${runLabel(S.runId)}</b></div>`);
      const facts = [st.model || (cat && cat.run.model), st.seed !== undefined && st.seed !== null ? 'seed ' + st.seed : null, st.device].filter(Boolean);
      if (facts.length) lines.push(html`<div class="faint">${facts.join(' · ')}</div>`);
      if (st.phase) lines.push(html`<div class="row" style="gap:6px">${ui.chip(st.phase, st.phase)}${st.updated ? html`<span class="faint" data-tip="${fmt.date(st.updated)}">${fmt.ago(st.updated)}</span>` : ''}</div>`);
      const classic = st.files && st.files['index.html'] ? D.classicUrl(S.runId, 'index.html', st) : null;
      if (classic) lines.push(html`<a href="${classic}" target="_blank" rel="noopener">Classic run report ${ui.icon('external', 12)}</a>`);
    }
    const mode = D.mode === 'live'
      ? html`Live from <b>${(D.info && D.info.workspace) || 'workspace'}</b>`
      : D.mode === 'static' ? html`Exported ${D.site && D.site.built ? fmt.date(Date.parse(D.site.built) / 1000) : ''}` : html`Opened from disk`;
    lines.push(html`<div class="faint">${mode}</div>`);
    const s = currentSet();
    if (s && s.repo) lines.push(html`<a href="${s.repo}" target="_blank" rel="noopener">Repository ${ui.icon('external', 12)}</a>`);
    return lines;
  }

  const phone = window.matchMedia('(max-width: 600px)');
  phone.addEventListener('change', schedule);

  function screenTools() {
    const scr = byId[S.screen];
    if (!scr?.toolbar || scr.scope === 'workspace' || !S.catalog) return '';
    try { return scr.toolbar(makeCtx(scr)); } catch (e) { console.error(e); return ''; }
  }

  function topbar() {
    const scr = byId[S.screen];
    const ws = scr && scr.scope === 'workspace';
    const tools = phone.matches ? '' : screenTools();
    const shared = learningMode() && ['answers','methods','compare'].includes(S.screen);
    return html`
      <button type="button" class="icon-btn menu-btn" data-click="app.navToggle" aria-label="Open navigation">${ui.icon('menu')}</button>
      ${setSwitcher()}
      ${ws ? '' : shared ? html`<a class="btn sm" href="${hrefFor('overview')}">Overview</a><span class="top-label">Across model sizes</span>` : runSwitcher()}
      ${tools ? html`<span class="top-sep" aria-hidden="true"></span>${tools}` : ''}
      <span class="grow"></span>
      ${S.live.pending ? ui.button('app.refresh', 'New data', { small: true, primary: true, icon: 'refresh', tip: 'The run changed. Load the new data.' }) : ''}
      <button type="button" class="btn ghost sm" data-click="app.palette" aria-label="Search" data-tip="Search studies, models, findings and measures">${ui.icon('search')}<span class="hide-md">Search</span> ${ui.kbd(navigator.platform && /Mac/.test(navigator.platform) ? '⌘K' : 'Ctrl K')}</button>
      ${liveIndicator()}
      ${ui.iconButton('app.help', 'keyboard', 'Keyboard shortcuts and help')}`;
  }

  function setSwitcher() {
    const s = currentSet();
    if (!s) return '';
    if (learningMode()) return '';
    if (S.sets.length < 2) return html`<span class="top-label" data-tip="${s.description || ''}">${ui.icon('folder')} ${s.title}</span>`;
    const open = S.ui.menu === 'set';
    return html`<div class="drop">
      <button type="button" class="btn sm" data-click="app.menu:set" aria-expanded="${String(open)}" aria-haspopup="true">${ui.icon('folder')}<span class="clip">${s.title}</span>${ui.icon('chevron', 12)}</button>
      ${open ? html`<div class="menu" role="menu">
        ${S.sets.map((x) => html`<button type="button" role="menuitem" class="${x.id === S.setId ? 'on' : ''}" data-click="app.useSet:${x.id}">
          <span class="t">${x.title}<span class="faint" style="font-weight:400">${fmt.plural(x.runs.length, 'run')}${x.findings ? ', ' + fmt.plural(x.findings, 'finding') : ''}</span></span>
          ${x.error ? html`<span class="d bad">${x.error}</span>` : x.description ? html`<span class="d">${x.description}</span>` : ''}
          ${x.missing && x.missing.length ? html`<span class="d bad">${fmt.plural(x.missing.length, 'run')} not found</span>` : ''}
        </button>`)}
        <hr><a href="#/runs" role="menuitem"><span class="t">Manage runs and sets</span><span class="d">See every run's progress and save a selection as a set.</span></a>
      </div>` : ''}
    </div>`;
  }

  function runSwitcher() {
    const s = currentSet();
    const ids = s ? [...s.runs] : S.runs.map((r) => r.id);
    if (S.runId && !ids.includes(S.runId)) ids.unshift(S.runId);
    if (!S.runId && !ids.length) return '';
    const open = S.ui.menu === 'run';
    const st = runStatus(S.runId) || S.status || {};
    return html`<div class="drop">
      <button type="button" class="btn sm" data-click="app.menu:run" aria-expanded="${String(open)}" aria-haspopup="true">${learningMode() ? '' : phaseDot(st.phase, st.active)}<span class="clip">${runLabel(S.runId) || 'Choose a run'}</span>${ui.icon('chevron', 12)}</button>
      ${open ? html`<div class="menu" role="menu">
        ${ids.map((id) => {
          const r = runStatus(id) || {};
          const facts = learningMode() ? [r.model, 'seed ' + r.seed] : [r.size || r.model, r.seed !== undefined && r.seed !== null ? 'seed ' + r.seed : null, r.phase, r.updated ? fmt.ago(r.updated) : null].filter(Boolean);
          return html`<button type="button" role="menuitem" class="${id === S.runId ? 'on' : ''}" data-click="app.run:${id}">
            <span class="t">${learningMode() ? '' : phaseDot(r.phase, r.active)}${runLabel(id)}</span><span class="d">${facts.join(' · ')}</span></button>`;
        })}
        <hr><a href="#/runs" role="menuitem"><span class="t">${learningMode() ? 'Models' : 'All runs'}</span><span class="d">${learningMode() ? 'Explore each model and its training policies.' : 'Progress, stages and jobs for every run in the set.'}</span></a>
      </div>` : ''}
    </div>`;
  }

  function liveIndicator() {
    if (D.mode === 'live') {
      const on = S.live.connected;
      const tip = on
        ? (S.live.auto ? 'Connected. The open run refreshes when its folder changes. Click to pause.' : 'Connected, auto-refresh paused. Click to resume.')
        : 'The live server is not answering; retrying.';
      return html`<button type="button" class="btn ghost sm" data-click="app.auto" data-tip="${tip}">${html`<span class="live-dot ${on ? (S.live.refreshing ? 'active' : S.live.auto ? 'on' : 'warn') : 'off'}"></span>`}${on ? (S.live.auto ? 'Live' : 'Paused') : 'Reconnecting'}</button>`;
    }
    if (learningMode()) return '';
    const tip = D.mode === 'static' ? 'A snapshot exported from run folders; it does not change.' : 'An exported snapshot opened from disk.';
    return html`<span class="chip" data-tip="${tip}">Snapshot</span>`;
  }

  function page() {
    if (S.fatal) return ui.error('The explorer could not start', S.fatal);
    const scr = byId[S.screen];
    if (!scr) return ui.empty('Unknown screen', 'Pick a screen from the navigation.');
    if (scr.scope === 'workspace') return safe(scr, makeCtx(scr));
    if (!S.runId) return html`${ui.head({ title: scr.title })}${ui.empty('No run is open', html`This set has no runs yet. Open <a href="#/runs">Runs</a> to choose one.`)}`;
    if (S.runError) return html`${ui.head({ title: runLabel(S.runId), crumbs: [html`<a href="#/runs">Runs</a>`] })}${ui.error('This run could not be opened', S.runError)}`;
    if (!S.catalog) return ui.loading('Opening ' + runLabel(S.runId) + '…');
    const m = moduleOf(scr);
    if (m && m.state === 'failed') {
      return html`${ui.head({ title: scr.title, lead: m.question })}${ui.error(scr.title + ' could not be built for this run', m.error || 'No detail was recorded.')}
        ${S.catalog.traces && S.catalog.traces[m.id] ? html`<details class="card"><summary>Traceback</summary><pre class="mono">${S.catalog.traces[m.id]}</pre></details>` : ''}
        ${ui.note('Every other screen is built separately and still works. Fix the study output and the live app rebuilds this screen on its own.')}`;
    }
    if (m?.state === 'missing' && m.id === 'findings') {
      return html`${ui.head({title:scr.title})}${ui.empty('No findings in this set are about this run','Open the study library or select another run set.')}`;
    }
    if (m && m.state === 'missing') {
      return html`${ui.head({ title: scr.title, lead: m.question })}${ui.empty(
        'This run has no ' + scr.title.toLowerCase() + ' data yet',
        D.mode === 'live'
          ? 'The screen fills in when the run writes the study results it reads. It appears here on its own when they land.'
          : 'The run had not written the study results this screen reads when the site was exported.',
      )}`;
    }
    const ctx = makeCtx(scr);
    const names = filesFor(scr, ctx);
    for (const n of names) {
      const f = S.files[n] || startLoad(n) || {};
      if (f.error) return html`${ui.head({ title: scr.title })}${ui.error('Could not load ' + n, f.error)}`;
      if (f.data === undefined) return html`${ui.head({ title: scr.title, lead: m ? m.question : '' })}${ui.loading('Loading ' + n + '…')}`;
      ctx.data[n] = f.data;
    }
    return html`${safe(scr, ctx)}${OLX.studyLinks(ctx)}`;
  }
  function safe(scr, ctx) {
    try {
      return scr.render(ctx);
    } catch (e) {
      console.error(e);
      return html`${ui.head({ title: scr.title })}${ui.error('This screen failed to draw', String(e && e.stack || e))}`;
    }
  }

  // ------------------------------------------------------------ palette and help
  function paletteItems() {
    const items = [];
    const s = currentSet();
    OLX.screens.forEach((x) => {
      const m = x.scope === 'workspace' ? null : moduleOf(x);
      if (m && m.state !== 'built') return;
      if (x.scope !== 'workspace' && !S.runId) return;
      items.push({ kind: 'Screen', label: screenTitle(x), hint: m ? m.question : learningMode() ? 'Choose a model size' : 'Every run and its progress', go: () => { location.hash = x.scope === 'workspace' ? '#/' + x.id : hrefFor(x.id); } });
    });
    (s ? s.runs : S.runs.map((r) => r.id)).forEach((id) => {
      const r = runStatus(id) || {};
      items.push({ kind: learningMode() ? 'Model' : 'Run', label: runLabel(id), hint: [r.size, learningMode() ? r.model : r.phase].filter(Boolean).join(' · '), go: () => { location.hash = hrefFor(S.screen === 'runs' ? 'overview' : S.screen, null, id); } });
    });
    if (S.sets.length > 1) S.sets.forEach((x) => items.push({ kind: 'Run set', label: x.title, hint: fmt.plural(x.runs.length, 'run'), go: () => useSet(x.id) }));
    if (S.runId) {
      for (const topic of OLX.studyIndex(S.catalog)) {
        if (!topic.screen) continue;
        items.push({kind:topic.group, label:topic.title, hint:topic.description,
          go:() => { location.hash = hrefFor(topic.screen, {tab:topic.tab}); }});
      }
    }
    const f = S.files.findings;
    if (f && f.data && f.data.claims) f.data.claims.forEach((c) => items.push({ kind: 'Finding', label: c.title, hint: c.topic || '', go: () => { location.hash = hrefFor('findings', { sel: c.id }); } }));
    const o = S.files.overview;
    if (o && o.data && o.data.atlas) o.data.atlas.forEach((a) => items.push({ kind: 'Measure', label: a.label, hint: a.group, go: () => { location.hash = hrefFor('overview', { metric: a.id }); } }));
    if (!learningMode()) items.push({ kind: 'Action', label: 'Refresh run data', hint: 'r', go: refreshRun });
    if (D.mode === 'live') items.push({ kind: 'Action', label: S.live.auto ? 'Pause auto-refresh' : 'Resume auto-refresh', hint: '', go: toggleAuto });
    items.push({ kind: 'Action', label: 'Keyboard shortcuts', hint: '?', go: () => { S.ui.help = true; schedule(); } });
    items.push({ kind: 'Action', label: 'Copy a link to this view', hint: '', go: copyLink });
    return items;
  }
  function filterPalette() {
    const p = S.ui.palette;
    const words = p.q.toLowerCase().split(/\s+/).filter(Boolean);
    p.items = p.all.filter((it) => {
      const t = (it.label + ' ' + it.kind + ' ' + (it.hint || '')).toLowerCase();
      return words.every((w) => t.includes(w));
    }).slice(0, 60);
    p.i = Math.min(p.i, Math.max(0, p.items.length - 1));
  }
  function openPalette() {
    if (S.catalog) {
      const fm = (S.catalog.modules || []).find((m) => m.id === 'findings' && m.state === 'built');
      if (fm) startLoad('findings');
      startLoad('overview');
    }
    S.ui.menu = null;
    S.ui.palette = { q: '', i: 0, focus: true, all: paletteItems(), items: [] };
    filterPalette();
    schedule();
  }
  function palette() {
    const p = S.ui.palette;
    if (p.all.length < 2 || (S.files.findings && S.files.findings.data && !p.all.some((x) => x.kind === 'Finding'))) { p.all = paletteItems(); filterPalette(); }
    return html`<div class="overlay" data-click="app.close"><div class="dialog palette" role="dialog" aria-modal="true" aria-label="Search" data-click="app.noop">
      <input id="pal-q" type="text" value="${p.q}" placeholder="Search studies, models, findings and measures" data-input="app.palQ" autocomplete="off" spellcheck="false" role="combobox" aria-expanded="true" aria-controls="pal-list">
      <ul id="pal-list" role="listbox">${p.items.length ? p.items.map((it, i) => html`<li><button type="button" role="option" aria-selected="${String(i === p.i)}" data-click="app.palGo:${i}" data-hover="app.palHover:${i}"><span>${it.label}${it.hint ? html` <span class="faint">${it.hint}</span>` : ''}</span><span class="kind">${it.kind}</span></button></li>`) : html`<li class="faint" style="padding:12px">Nothing matches.</li>`}</ul>
    </div></div>`;
  }
  function help() {
    const k = (keys, text) => html`<tr><td class="nowrap">${keys.map((x) => ui.kbd(x))}</td><td>${text}</td></tr>`;
    const scr = byId[S.screen];
    return html`<div class="overlay" data-click="app.close"><div class="dialog" role="dialog" aria-modal="true" aria-label="Help" data-click="app.noop">
      <div class="dialog-head"><b>Keyboard and help</b>${ui.iconButton('app.close', 'close', 'Close')}</div>
      <div class="dialog-body">
        <table class="tbl"><tbody>
          ${k(['⌘K'], 'Search studies, models, findings and measures (also /)')}
          ${k(['[', ']'], 'Previous or next screen')}
          ${k(['r'], 'Reload the selected model data')}
          ${k(['?'], 'This help')}
          ${k(['Esc'], 'Close menus and dialogs')}
          ${scr && scr.help ? scr.help.map((h) => k(h[0], h[1])) : ''}
        </tbody></table>
        <p class="note"><b>Reading the colors.</b> Hue marks the training method (DPO blue, PPO amber, GRPO magenta). AI feedback draws as a ring or a dashed line. Teal means better and coral worse where a measure has a better direction; slate where it has none. Lavender marks only your selection and the compared pair.</p>
        <p class="note"><b>Where the data comes from.</b> ${D.mode === 'live' ? 'This page is served by olexp serve, which reads run folders on this machine and rebuilds a run when its files change.' : 'The explorer uses recorded model predictions and measured interventions. Changing a filter selects observations.'} Estimates show 95% intervals. Differences in rates use percentage points (pp).</p>
      </div>
    </div></div>`;
  }
  function copyLink() {
    const url = location.href;
    if (navigator.clipboard) navigator.clipboard.writeText(url).then(() => toast('Link copied.'), () => toast(url));
    else toast(url);
  }
  function toggleAuto() {
    S.live.auto = !S.live.auto;
    store.set('auto', S.live.auto);
    if (S.live.auto && S.live.pending) refreshRun();
    toast(S.live.auto ? 'Auto-refresh on.' : 'Auto-refresh paused. A button appears when the run changes.');
    schedule();
  }
  function stepScreen(dir) {
    const list = runScreens().filter((x) => { const m = moduleOf(x); return !m || m.state === 'built'; });
    const i = list.findIndex((x) => x.id === S.screen);
    const next = list[(i + dir + list.length) % list.length];
    if (next && S.runId) location.hash = hrefFor(next.id);
  }

  // ------------------------------------------------------------ actions
  const actions = {
    'app.noop': () => {},
    'app.navToggle': () => { S.ui.navOpen = !S.ui.navOpen; },
    'app.menu': (which) => { S.ui.menu = S.ui.menu === which ? null : which; },
    'app.useSet': (id) => { S.ui.menu = null; useSet(id); },
    'app.run': (id) => {
      S.ui.menu = null;
      const scr = byId[S.screen];
      location.hash = hrefFor(scr && scr.scope !== 'workspace' ? S.screen : 'overview', null, id);
    },
    'app.pairA': (v) => { const p = currentPair(pairOptions()); S.pair = [v, v === p[1] ? p[0] : p[1]]; store.set('pair', S.pair); },
    'app.pairB': (v) => { const p = currentPair(pairOptions()); S.pair = [v === p[0] ? p[1] : p[0], v]; store.set('pair', S.pair); },
    'app.pair': (arg) => { if (Array.isArray(arg)) { S.pair = arg; store.set('pair', S.pair); } },
    'app.swap': () => { const p = currentPair(pairOptions()); S.pair = [p[1], p[0]]; store.set('pair', S.pair); },
    'app.judge': (id) => { S.judge = id; store.set('judge', id); },
    'app.palette': () => openPalette(),
    'app.palQ': (v) => { S.ui.palette.q = v; S.ui.palette.i = 0; filterPalette(); },
    'app.palHover': (i) => { if (S.ui.palette) S.ui.palette.i = Number(i); },
    'app.palGo': (i) => { const it = S.ui.palette && S.ui.palette.items[Number(i)]; S.ui.palette = null; if (it) it.go(); },
    'app.help': () => { S.ui.help = !S.ui.help; },
    'app.close': () => { S.ui.palette = null; S.ui.help = false; S.ui.menu = null; },
    'app.refresh': () => refreshRun(),
    'app.auto': () => toggleAuto(),
    csv: (id) => { if (!ui.downloadCsv(id)) toast('Nothing to download yet.'); },
  };

  OLX.dispatch = function (name, arg, ev, el) {
    const scr = byId[S.screen];
    if (scr && scr.actions && scr.actions[name]) {
      try {
        scr.actions[name](arg, makeCtx(scr), ev, el);
      } catch (e) {
        console.error(e);
        toast('That did not work: ' + e.message);
      }
      schedule();
      return;
    }
    const fn = actions[name];
    if (fn) {
      if (name !== 'app.palHover' && ev && ev.type === 'click' && el && el.tagName === 'A') ev.preventDefault();
      fn(arg, ev, el);
      schedule();
    } else if (name) {
      console.warn('No action', name);
    }
  };

  document.addEventListener('click', (ev) => {
    if (S.ui.menu && !ev.target.closest('.drop')) { S.ui.menu = null; schedule(); }
  });
  document.addEventListener('keydown', (ev) => {
    const tag = (document.activeElement && document.activeElement.tagName) || '';
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(tag);
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === 'k') {
      ev.preventDefault();
      if (S.ui.palette) S.ui.palette = null;
      else openPalette();
      schedule();
      return;
    }
    if (S.ui.palette) {
      const p = S.ui.palette;
      if (ev.key === 'ArrowDown') { ev.preventDefault(); p.i = Math.min(p.items.length - 1, p.i + 1); schedule(); }
      else if (ev.key === 'ArrowUp') { ev.preventDefault(); p.i = Math.max(0, p.i - 1); schedule(); }
      else if (ev.key === 'Enter') { ev.preventDefault(); const it = p.items[p.i]; S.ui.palette = null; schedule(); if (it) it.go(); }
      else if (ev.key === 'Escape') { S.ui.palette = null; schedule(); }
      return;
    }
    if (ev.key === 'Escape') {
      if (S.ui.help || S.ui.menu || S.ui.navOpen) { S.ui.help = false; S.ui.menu = null; S.ui.navOpen = false; schedule(); }
      else if (typing) document.activeElement.blur();
      return;
    }
    if (typing || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const scr = byId[S.screen];
    if (ev.key === '/') { ev.preventDefault(); openPalette(); }
    else if (ev.key === '?') { S.ui.help = !S.ui.help; schedule(); }
    else if (ev.key === '[') stepScreen(-1);
    else if (ev.key === ']') stepScreen(1);
    else if (ev.key === 'r' && S.runId && scr && scr.scope !== 'workspace') refreshRun();
    else if (scr && scr.keys && scr.keys[ev.key]) {
      ev.preventDefault();
      try { scr.keys[ev.key](makeCtx(scr), ev); } catch (e) { console.error(e); }
      schedule();
    }
  });
  window.addEventListener('hashchange', () => { onRoute(); });

  // ------------------------------------------------------------ start
  async function start() {
    try {
      await D.init();
    } catch (e) {
      S.fatal = e.message;
      document.getElementById('app').className = 'app';
      OLX.morph(document.getElementById('app'), html`<main class="page" style="grid-column:1/-1">${ui.head({ title: 'Olmicro Explorer' })}${ui.error('No data to show', e.message)}${ui.note(html`Serve run folders with <code>olexp serve</code>, or export a run set with <code>olexp export &lt;set&gt; &lt;folder&gt;</code> and open its index.html.`)}</main>`);
      return;
    }
    await reloadLists();
    const { parts } = parseHash();
    const want = parts[0] === 'set' ? parts[1] : store.get('set', null);
    const saved = S.sets.find((s) => s.saved && s.runs.length);
    S.setId = (S.sets.find((s) => s.id === want) || saved || S.sets[0] || {}).id || null;
    if (D.mode === 'live') {
      D.listen(onEvent, onLiveState);
      setInterval(schedule, 30000); // keep "updated n min ago" honest
    }
    await onRoute();
  }
  start();
})();
