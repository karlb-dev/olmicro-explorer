/* Data sources. One API for three ways the app can be opened:
     live    served by `olexp serve`: /api/... builds from run folders and streams changes
     static  an exported site over HTTP (GitHub Pages): explorer.json + data/<run>/<file>.json
     file    an exported site opened from disk: the same files loaded as <script> twins */
(function () {
  'use strict';
  const OLX = window.OLX;
  const cache = new Map();
  const D = {
    mode: null,
    site: null,
    info: null,
    error: null,
  };

  function script(src) {
    return new Promise((ok, fail) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = () => { s.remove(); ok(); };
      s.onerror = () => { s.remove(); fail(new Error('Missing ' + src)); };
      document.head.appendChild(s);
    });
  }
  async function getJSON(url) {
    const r = await fetch(url, { cache: 'no-store' });
    if (!r.ok) {
      let msg = r.status + ' ' + r.statusText;
      try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
      const err = new Error(msg);
      err.status = r.status;
      throw err;
    }
    return r.json();
  }

  D.init = async function () {
    if (location.protocol !== 'file:') {
      // One request tells the modes apart: an exported site serves its explorer.json; the
      // live server answers the same path with {mode: 'live', ...}.
      try {
        const got = await getJSON('explorer.json');
        if (got && got.mode === 'live') {
          D.mode = 'live';
          D.info = got;
        } else {
          D.site = got;
          D.mode = 'static';
        }
        return D;
      } catch (e) { /* fall through */ }
      try {
        const info = await getJSON('api/info'); // a live server from before explorer.json
        if (info && info.mode === 'live') {
          D.mode = 'live';
          D.info = info;
          return D;
        }
      } catch (e) { /* fall through */ }
    }
    try {
      await script('explorer.js');
      D.site = window.__OLX_SITE;
      D.mode = 'file';
      return D;
    } catch (e) {
      D.error = 'No explorer data found. Start the live app with olexp serve, or open an exported site.';
      throw new Error(D.error);
    }
  };

  // Run sets: [{id, title, description, runs: [ids], labels, findings, saved}]
  D.sets = async function () {
    if (D.mode === 'live') return getJSON('api/sets');
    const s = D.site.set || {};
    const labels = {};
    D.site.runs.forEach((r) => { labels[r.id] = r.label; });
    return [{ id: s.id || 'site', title: s.title || 'Exported runs', description: s.description || '', runs: D.site.runs.map((r) => r.id), labels, saved: true, default: D.site.legacyRun, repo: s.repo, headline: s.headline || [] }];
  };

  // Run states for the Runs screen.
  D.runs = async function () {
    if (D.mode === 'live') return getJSON('api/runs');
    return Promise.all(D.site.runs.map(async (r) => {
      try {
        const st = await D.file(r.id, 'status');
        return { ...st, id: r.id, label: r.label, snapshot: true, active: false };
      } catch (e) {
        return { id: r.id, label: r.label, phase: r.phase, model: r.model, size: r.size, seed: r.seed, updated: r.updated, snapshot: true };
      }
    }));
  };

  D.status = async function (runId) {
    if (D.mode === 'live') return getJSON('api/runs/' + encodeURIComponent(runId) + '/status');
    return D.file(runId, 'status');
  };

  // One data file for one run; cached until the run changes.
  D.file = function (runId, name, setId) {
    const key = runId + '/' + name + (name === 'findings' || name === 'catalog' ? '@' + (setId || '') : '');
    if (cache.has(key)) return cache.get(key);
    let p;
    if (D.mode === 'live') {
      p = getJSON('api/runs/' + encodeURIComponent(runId) + '/data/' + encodeURIComponent(name) + '.json' + (setId ? '?set=' + encodeURIComponent(setId) : ''));
    } else if (D.mode === 'static') {
      p = getJSON('data/' + encodeURIComponent(runId) + '/' + encodeURIComponent(name) + '.json');
    } else {
      const k = runId + '/' + name;
      const have = window.__olx && window.__olx[k];
      p = have ? Promise.resolve(have) : script('data/' + runId + '/' + name + '.js').then(() => {
        const v = window.__olx && window.__olx[k];
        if (v === undefined) throw new Error(name + ' is not available for this run');
        return v;
      });
    }
    p = p.catch((e) => { cache.delete(key); throw e; });
    cache.set(key, p);
    return p;
  };
  D.peek = function (runId, name, setId) {
    const key = runId + '/' + name + (name === 'findings' || name === 'catalog' ? '@' + (setId || '') : '');
    return cache.get(key);
  };
  D.clear = () => cache.clear();
  D.forget = function (runId) {
    for (const k of Array.from(cache.keys())) if (k.startsWith(runId + '/')) cache.delete(k);
    if (D.mode === 'file' && window.__olx) {
      for (const k of Object.keys(window.__olx)) if (k.startsWith(runId + '/')) delete window.__olx[k];
    }
  };

  D.saveSet = async function (id, body) {
    if (D.mode !== 'live') throw new Error('Run sets can be saved only from the live app');
    const r = await fetch('api/sets/' + encodeURIComponent(id), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const out = await r.json();
    if (!r.ok) throw new Error(out.error || r.statusText);
    return out;
  };

  D.classicUrl = function (runId, page, status) {
    if (D.mode === 'live' && page === 'index.html' && !status?.files?.[page]) return null;
    if (D.mode === 'live') return 'classic/' + encodeURIComponent(runId) + '/' + page;
    const run = D.site.runs.find((r) => r.id === runId);
    return run && (run.assets || []).includes(page) ? 'studies/' + encodeURIComponent(runId) + '/' + page : null;
  };

  // Live events: {type: 'run', id, status} | {type: 'runs'} | {type: 'sets'}; onState(connected)
  D.listen = function (onEvent, onState) {
    if (D.mode !== 'live' || !window.EventSource) return () => {};
    const es = new EventSource('api/events');
    ['run', 'runs', 'sets'].forEach((t) => es.addEventListener(t, (ev) => {
      try { onEvent(JSON.parse(ev.data)); } catch (e) { /* ignore malformed */ }
    }));
    es.onopen = () => onState(true);
    es.onerror = () => onState(false);
    return () => es.close();
  };

  OLX.data = D;
})();
