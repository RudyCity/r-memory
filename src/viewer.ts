#!/usr/bin/env node
/**
 * Read-only browser viewer (`r-memory view`).
 *
 * Serves a small self-contained page on loopback guarded by a
 * per-launch token: the token arrives in the `?token=` query the CLI
 * prints, is kept in sessionStorage, and is sent back as the
 * `x-rmem-token` header. All `/api/*` routes are read-only engine
 * calls (stats, list, search, get); nothing here can mutate the store.
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import type { RMemory } from './core/engine.js';
import type { TenantManager } from './core/tenants.js';
import type { SkillRegistry } from './core/registry.js';

export interface ViewerOptions {
  /** Per-launch token; when empty, every request is refused. */
  token: string;
  /** Multi-tenancy manager for the tenants panel; unset panels show as not configured. */
  tenants?: TenantManager | null;
  /** Skill registry for the registry panel; unset panels show as not configured. */
  registry?: SkillRegistry | null;
}

const PAGE = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>r-memory viewer</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 880px; padding: 0 1rem; background: #11151a; color: #e6edf3; }
  h1 { font-size: 1.3rem; margin-bottom: .25rem; }
  .sub { color: #8b98a5; margin-bottom: 1rem; font-size: .9rem; }
  .stats { display: flex; gap: .75rem; flex-wrap: wrap; margin-bottom: 1.25rem; }
  .card { background: #1b222c; border: 1px solid #2b3644; border-radius: 8px; padding: .6rem .9rem; min-width: 110px; }
  .card b { display: block; font-size: 1.25rem; }
  .card span { color: #8b98a5; font-size: .8rem; }
  input[type=search] { width: 100%; padding: .55rem .7rem; border-radius: 6px; border: 1px solid #2b3644; background: #1b222c; color: inherit; margin-bottom: 1rem; }
  .hit { background: #1b222c; border: 1px solid #2b3644; border-radius: 8px; padding: .7rem .9rem; margin-bottom: .6rem; cursor: pointer; }
  .hit:hover { border-color: #3d5a80; }
  .hit .meta { color: #8b98a5; font-size: .8rem; margin-top: .3rem; }
  pre.detail { background: #0d1117; border: 1px solid #2b3644; border-radius: 8px; padding: .8rem; overflow: auto; white-space: pre-wrap; }
  .err { color: #ff7b72; }
</style>
</head>
<body>
<h1>r-memory viewer</h1>
<div class="sub">Read-only · token-guarded · loopback only</div>
<div class="stats" id="stats"></div>
<input type="search" id="q" placeholder="Search memories (semantic + keyword)...">
<div id="results"></div>
<pre class="detail" id="detail" hidden></pre>
<h2 style="font-size:1rem;margin-top:1.5rem">Capture sessions</h2>
<div id="sessions" class="sub">loading sessions…</div>
<pre class="detail" id="session-detail" hidden></pre>
<h2 style="font-size:1rem;margin-top:1.5rem">Sync</h2>
<div id="sync-panel" class="sub">loading sync state…</div>
<div style="margin-bottom:.6rem"><input type="search" id="sync-since" placeholder="sinceSeq (watermark to preview delta from)" style="width:60%;margin-bottom:0"> <button id="sync-load" type="button">Preview delta</button></div>
<pre class="detail" id="sync-detail" hidden></pre>
<h2 style="font-size:1rem;margin-top:1.5rem">Tenants</h2>
<div id="tenants" class="sub">loading tenants…</div>
<h2 style="font-size:1rem;margin-top:1.5rem">Skill registry</h2>
<input type="search" id="reg-q" placeholder="Search registry by name, description, or file path...">
<div id="registry" class="sub">loading registry…</div>
<script>
  const params = new URLSearchParams(location.search);
  const fromUrl = params.get('token');
  if (fromUrl) { sessionStorage.setItem('rmem-token', fromUrl); history.replaceState({}, '', location.pathname); }
  const token = sessionStorage.getItem('rmem-token') || '';
  async function api(path) {
    const res = await fetch(path, { headers: { 'x-rmem-token': token } });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    return res.json();
  }
  function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
  async function loadStats() {
    const s = await api('/api/stats');
    const box = document.getElementById('stats');
    for (const [k, v] of Object.entries(s)) {
      const card = el('div', 'card'); card.append(el('b', '', String(v)), el('span', '', k)); box.append(card);
    }
  }
  async function runSearch() {
    const q = document.getElementById('q').value.trim();
    const box = document.getElementById('results'); box.replaceChildren();
    const data = q ? await api('/api/search?q=' + encodeURIComponent(q)) : await api('/api/memories?limit=50');
    const rows = data.results || data.memories || [];
    if (!rows.length) { box.append(el('div', 'sub', '(no memories)')); return; }
    for (const row of rows) {
      const m = row.memory || row;
      const hit = el('div', 'hit');
      hit.append(el('div', '', m.content));
      hit.append(el('div', 'meta', [m.memoryType, (m.tags||[]).join(', '), m.category || '', (m.entities||[]).join(' ')].filter(Boolean).join(' · ')));
      hit.onclick = async () => {
        const detail = document.getElementById('detail');
        detail.hidden = false;
        detail.textContent = JSON.stringify(await api('/api/memory?id=' + encodeURIComponent(m.id)), null, 2);
      };
      box.append(hit);
    }
  }
  let searchTimer;
  document.getElementById('q').addEventListener('input', () => {
    // Debounce: every search runs a full model inference + recall, so
    // firing per keystroke pins CPU/GPU while the user is still typing.
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => { runSearch().catch(showErr); }, 250);
  });
  function showErr(e) { const box = document.getElementById('results'); box.replaceChildren(el('div', 'err', String(e.message || e))); }
  async function loadSessions() {
    const box = document.getElementById('sessions');
    const data = await api('/api/capture-sessions');
    box.replaceChildren();
    if (!data.sessions.length) { box.textContent = '(no captured sessions)'; return; }
    for (const s of data.sessions) {
      const row = el('div', 'hit');
      const when = new Date(s.lastCapturedAt).toISOString();
      row.append(el('div', '', s.sessionId));
      row.append(el('div', 'meta', when + ' · ' + s.turns + ' turns · done ' + s.done + ' · pending ' + s.pending + ' · failed ' + s.failed));
      row.onclick = async () => {
        const detail = document.getElementById('session-detail');
        detail.hidden = false;
        const turns = await api('/api/capture-session?id=' + encodeURIComponent(s.sessionId));
        detail.textContent = turns.turns.map(t => '[' + new Date(t.capturedAt).toISOString() + '] ' + t.role + ' (' + t.status + '): ' + t.content).join('\\n');
      };
      box.append(row);
    }
  }
  async function loadSync() {
    const sinceRaw = (document.getElementById('sync-since').value || '').trim();
    const since = sinceRaw === '' ? 0 : Number(sinceRaw);
    const box = document.getElementById('sync-panel');
    const detail = document.getElementById('sync-detail');
    const data = await api('/api/sync/delta?since=' + encodeURIComponent(String(Number.isFinite(since) && since >= 0 ? since : 0)));
    box.textContent = 'watermark ' + data.watermark + ' · delta since ' + data.sinceSeq + ' → until ' + data.untilSeq + ': ' + data.upserts + ' upserts, ' + data.deletes + ' deletes' + (data.truncated ? ' (id list truncated)' : '');
    detail.hidden = false;
    detail.textContent = 'upserts: ' + data.upsertIds.join('\\n') + (data.deleteIds.length ? '\\ndeletes: ' + data.deleteIds.join('\\n') : '');
  }
  document.getElementById('sync-load').addEventListener('click', () => { loadSync().catch(showErr); });
  async function loadTenants() {
    const box = document.getElementById('tenants');
    const data = await api('/api/tenants');
    box.replaceChildren();
    if (!data.configured) { box.textContent = '(tenancy not configured — set RMEM_TENANT_DIR)'; return; }
    if (!data.tenants.length) { box.textContent = '(no tenants)'; return; }
    for (const t of data.tenants) {
      const row = el('div', 'hit');
      const counts = t.memories === null ? 'stats unavailable (suspended)' : t.memories + ' memories · ' + t.deprecated + ' deprecated';
      row.append(el('div', '', t.slug));
      row.append(el('div', 'meta', t.status + ' · quota ' + (t.quotaMaxMemories === null ? 'unlimited' : t.quotaMaxMemories) + ' · ' + counts));
      box.append(row);
    }
  }
  async function loadRegistry() {
    const q = document.getElementById('reg-q').value.trim();
    const box = document.getElementById('registry');
    const data = await api('/api/registry?q=' + encodeURIComponent(q));
    box.replaceChildren();
    if (!data.configured) { box.textContent = '(registry not configured — set RMEM_REGISTRY_DIR)'; return; }
    if (!data.results.length) { box.textContent = '(no registry entries)'; return; }
    for (const r of data.results) {
      const row = el('div', 'hit');
      row.append(el('div', '', r.name + '@' + r.version + (r.yanked ? ' (yanked)' : '')));
      row.append(el('div', 'meta', r.description));
      box.append(row);
    }
  }
  let regTimer;
  document.getElementById('reg-q').addEventListener('input', () => {
    clearTimeout(regTimer);
    regTimer = setTimeout(() => { loadRegistry().catch(showErr); }, 250);
  });
  loadStats().catch(showErr);
  runSearch().catch(showErr);
  loadSessions().catch(showErr);
  loadSync().catch(showErr);
  loadTenants().catch(showErr);
  loadRegistry().catch(showErr);
</script>
</body>
</html>`;

function sendJson(res: ServerResponse, status: number, value: unknown): void {
  const body = JSON.stringify(value);
  res.writeHead(status, { 'content-type': 'application/json' });
  res.end(body);
}

export function createViewerServer(mem: RMemory, options: ViewerOptions): Server {
  const token = options.token;
  const tenants = options.tenants ?? null;
  const registry = options.registry ?? null;
  const authorized = (req: IncomingMessage): boolean => {
    if (!token) return false;
    const header = req.headers['x-rmem-token'];
    const urlToken = new URL(req.url ?? '/', 'http://localhost').searchParams.get('token');
    return header === token || urlToken === token;
  };
  return createServer(async (req: IncomingMessage, res: ServerResponse) => {
    try {
      const url = new URL(req.url ?? '/', 'http://localhost');
      const path = url.pathname;
      if (!authorized(req)) {
        res.writeHead(401, { 'content-type': 'text/plain' });
        res.end('r-memory viewer: missing or invalid token. Relaunch with: r-memory view');
        return;
      }
      if (req.method === 'GET' && path === '/') {
        res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
        res.end(PAGE);
        return;
      }
      if (req.method === 'GET' && path === '/api/stats') {
        sendJson(res, 200, mem.stats());
        return;
      }
      if (req.method === 'GET' && path === '/api/memories') {
        const limit = Number(url.searchParams.get('limit') ?? '50');
        const offset = Number(url.searchParams.get('offset') ?? '0');
        sendJson(res, 200, { memories: mem.list({ limit: Number.isFinite(limit) && limit > 0 ? limit : 50, offset: Number.isFinite(offset) && offset >= 0 ? offset : 0 }) });
        return;
      }
      if (req.method === 'GET' && path === '/api/search') {
        const q = url.searchParams.get('q') ?? '';
        const limit = Number(url.searchParams.get('limit') ?? '20');
        const hits = q ? await mem.search(q, { limit: Number.isFinite(limit) && limit > 0 ? limit : 20 }) : [];
        sendJson(res, 200, { results: hits });
        return;
      }
      if (req.method === 'GET' && path === '/api/capture-sessions') {
        sendJson(res, 200, { sessions: mem.captureSessions() });
        return;
      }
      if (req.method === 'GET' && path === '/api/capture-session') {
        const id = url.searchParams.get('id') ?? '';
        const limit = Number(url.searchParams.get('limit') ?? '200');
        sendJson(res, 200, { turns: mem.captureSessionTurns(id, Number.isFinite(limit) && limit > 0 ? limit : 200) });
        return;
      }
      if (req.method === 'GET' && path === '/api/sync/watermark') {
        sendJson(res, 200, { watermark: mem.syncWatermark() });
        return;
      }
      if (req.method === 'GET' && path === '/api/sync/delta') {
        const sinceRaw = Number(url.searchParams.get('since') ?? '0');
        const sinceSeq = Number.isSafeInteger(sinceRaw) && sinceRaw >= 0 ? sinceRaw : 0;
        const delta = mem.exportDelta({ sinceSeq });
        const cap = 100;
        sendJson(res, 200, {
          watermark: mem.syncWatermark(),
          sinceSeq: delta.sinceSeq,
          untilSeq: delta.untilSeq,
          upserts: delta.upserts.length,
          deletes: delta.deletes.length,
          upsertIds: delta.upserts.slice(0, cap).map((u) => u.entry.id),
          deleteIds: delta.deletes.slice(0, cap).map((d) => d.id),
          truncated: delta.upserts.length > cap || delta.deletes.length > cap,
        });
        return;
      }
      if (req.method === 'GET' && path === '/api/tenants') {
        if (!tenants) {
          sendJson(res, 200, { configured: false, tenants: [] });
          return;
        }
        const rows = tenants.listTenants().map((record) => {
          let memories: number | null = null;
          let deprecated: number | null = null;
          if (record.status !== 'suspended') {
            try {
              const stats = tenants.tenantStats(record.slug).stats;
              memories = stats.memories;
              deprecated = stats.deprecated;
            } catch {
              /* engine unavailable: counts stay null */
            }
          }
          return {
            slug: record.slug,
            status: record.status,
            quotaMaxMemories: record.quotaMaxMemories,
            createdAt: record.createdAt,
            memories,
            deprecated,
          };
        });
        sendJson(res, 200, { configured: true, tenants: rows });
        return;
      }
      if (req.method === 'GET' && path === '/api/registry') {
        if (!registry) {
          sendJson(res, 200, { configured: false, results: [] });
          return;
        }
        sendJson(res, 200, { configured: true, results: await registry.search(url.searchParams.get('q') ?? '') });
        return;
      }
      if (req.method === 'GET' && path === '/api/memory') {
        const id = url.searchParams.get('id') ?? '';
        const memory = mem.get(id);
        if (!memory) {
          sendJson(res, 404, { error: `Memory not found: ${id}` });
          return;
        }
        sendJson(res, 200, memory);
        return;
      }
      sendJson(res, 404, { error: `Route not found: ${req.method ?? 'GET'} ${path}` });
    } catch (error) {
      sendJson(res, 500, { error: error instanceof Error ? error.message : String(error) });
    }
  });
}
