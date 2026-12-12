#!/usr/bin/env node
/**
 * r-memory CLI. Thin wrapper over the RMemory engine: parse flags, call
 * the library, print human-readable or JSON output.
 *
 * Global flags (anywhere): --db <path> (env RMEM_DB, default r-memory.db),
 * --collection <name> (env RMEM_COLLECTION, default memories),
 * --provider local|siglip|openai|fake (env RMEM_PROVIDER, default local),
 * --json, --help.
 */

import { randomBytes } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, extname, join, relative } from 'node:path';
import { pathToFileURL } from 'node:url';
import { makeSurfaceProvider, openSurfaceMemory, parseMemoryType, parseStrategy } from './surfaces/provider.js';
import { TenantManager } from './core/tenants.js';
import { RemoteSkillRegistry, SkillRegistry } from './core/registry.js';
import { FileSyncTransport, FileSyncWatermarkStore, HttpSyncTransport } from './core/sync.js';
import type { SyncConflictPolicy, SyncDelta } from './core/types.js';
import { createViewerServer } from './viewer.js';
import { AGENT_NAMES, connectAgent, detectAgents, disconnectAgent, type AgentName } from './surfaces/agent-config.js';
import { applyUpgrade, checkForUpgrade } from './surfaces/upgrade.js';
import { llmExtractorFromEnv } from './surfaces/llm-extract.js';
import { claudeHookOutput, sessionStartContext, userPromptContext, type HookInput } from './surfaces/hook.js';
import type { RMemory } from './core/engine.js';
import type { SourceType } from './core/types.js';

const HELP = `r-memory — long-term memory for AI agents

Usage: r-memory <command> [args] [flags]

Global flags: --db <path>  --collection <name>  --provider <local|siglip|openai|fake>  --json  --help
Env: RMEM_DB, RMEM_COLLECTION, RMEM_PROVIDER, RMEM_FAKE_DIMS

Memory:
  remember <content...> [--tags a,b] [--type T] [--room R] [--author A] [--pinned] [--importance N] [--entities a,b] [--category C] [--defer-embed] [--timestamp ISO|epochms]
  recall <query...> [--limit N] [--strategy fusion|vector|fts5|hybrid|graph|auto] [--room R] [--tags a,b] [--explain] [--min-trust N] [--entity a,b] [--category C] [--enrich] [--mmr-lambda F] [--jaccard-weight F]
  search <query...> [--limit N]
  list [--limit N] [--tag T] [--include-deprecated]
  get <id>
  update <id> [--content TEXT] [--tags a,b] [--pinned|--unpin] [--importance N] [--type T]
  forget <id> [--hard] [--reason wrong]
  restore <id>
  pin <id> | unpin <id>
  stats | count | timeline <id> | provenance <id>
  tags [list] | tag rename <a> <b> | tag delete <t>

Rooms:
  room create <slug> [title...] | room list | room recall <slug> <query...> | room rename <old> <new>

Documents:
  doc add <path> [--type pdf|docx|xlsx|txt] [--parent <id>]
  doc list | doc get <id> | doc delete <id> | doc search <query...>

Skills:
  skill index <dir> | skill list | skill search <query...> | skill lint [slug] | skill similar <target> | skill ledger [slug]

Capture:
  capture <text...> --session <id>
  capture status
  extract [--budget N]

Maintenance:
  doctor | verify | repair [--reembed]
  dream | orphans | prune [--ttl <days>] [--dry-run]
  recompute | aging [--dry-run]

Sync (delta replication):
  sync watermark
  sync export [--since N] [--out <file>] [--with-embeddings]
  sync import <file> [--on-conflict newer-wins|incoming-wins|local-wins|error] [--defer-embed]
  sync push (--dir <mailbox> | --peer-url <url>) [--with-embeddings] [--state <file>]
  sync pull (--dir <mailbox> | --peer-url <url>) [--on-conflict <policy>] [--defer-embed] [--state <file>]
  sync run (--dir <mailbox> | --peer-url <url>) [--on-conflict <policy>] [--state <file>]

Tenants (one isolated DB file per tenant; dir via --tenant-dir or RMEM_TENANT_DIR):
  tenant create <slug> [--quota N] | tenant list | tenant suspend <slug> | tenant reactivate <slug>
  tenant delete <slug> | tenant stats <slug> | tenant remember <slug> <content...>

Skill registry (directory registry; root via --registry-dir or RMEM_REGISTRY_DIR):
  registry publish <dir> [--name N] [--version V] [--force] [--sign-key <pem-file>] [--remote-url <url>]
  registry search <query...> | registry list [name] [--remote-url <url>]
  registry install <name> <version> <target-dir> [--allow-yanked] [--trusted-key <pem-file,...>] [--require-signature] [--remote-url <url>]
  registry yank <name> <version>

Portability:
  export [--out <file>]   (JSONL)
  import <file>           (JSONL) [--defer-embed] [--skip-deprecated-copies]
  import <text-file> --extract [--llm]   extract facts into memories (offline, or LLM via RMEM_LLM_*)
  import-dir <dir> [--no-recursive] [--dry-run] [--defer-embed] [--as-doc|--as-memory]
  embed-pending [--limit N]

Viewer / agents / upgrade:
  view [--port N]         read-only browser viewer on loopback (token printed)
  onboard [--agent claude-code|cursor|codex] [--dry-run]
  connect <agent> [--hooks] | disconnect <agent>
  hook claude-session-start | hook claude-user-prompt   (agent lifecycle hooks, JSON stdin/stdout)
  upgrade [--apply]       check the latest GitHub release (apply via npm/bun -g)
`;

interface ParsedArgs {
  positional: string[];
  flags: Map<string, string | true>;
  db?: string;
  collection?: string;
  provider?: string;
  json: boolean;
  help: boolean;
}

function parseArgs(argv: string[]): ParsedArgs {
  const parsed: ParsedArgs = { positional: [], flags: new Map(), json: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--json') parsed.json = true;
    else if (arg === '--help' || arg === '-h') parsed.help = true;
    else if (arg === '--db') parsed.db = argv[++i];
    else if (arg === '--collection') parsed.collection = argv[++i];
    else if (arg === '--provider') parsed.provider = argv[++i];
    else if (arg.startsWith('--')) {
      const eq = arg.indexOf('=');
      if (eq >= 0) parsed.flags.set(arg.slice(2, eq), arg.slice(eq + 1));
      else if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) parsed.flags.set(arg.slice(2), argv[++i]);
      else parsed.flags.set(arg.slice(2), true);
    } else {
      parsed.positional.push(arg);
    }
  }
  return parsed;
}

function flagStr(parsed: ParsedArgs, name: string): string | undefined {
  const value = parsed.flags.get(name);
  return typeof value === 'string' ? value : undefined;
}

function flagBool(parsed: ParsedArgs, name: string): boolean {
  return parsed.flags.get(name) === true || parsed.flags.get(name) === 'true';
}

function flagInt(parsed: ParsedArgs, name: string, fallback?: number): number | undefined {
  const raw = flagStr(parsed, name);
  if (raw === undefined) return fallback;
  const num = Number(raw);
  if (!Number.isSafeInteger(num)) throw new Error(`--${name} must be an integer`);
  return num;
}

function flagTags(parsed: ParsedArgs): string[] | undefined {
  const raw = flagStr(parsed, 'tags') ?? flagStr(parsed, 'tag');
  return raw ? raw.split(',').map((t) => t.trim()).filter(Boolean) : undefined;
}

function flagEntities(parsed: ParsedArgs): string[] | undefined {
  const raw = flagStr(parsed, 'entities') ?? flagStr(parsed, 'entity');
  return raw ? raw.split(',').map((t) => t.trim()).filter(Boolean) : undefined;
}

function flagNum(parsed: ParsedArgs, name: string): number | undefined {
  const v = flagStr(parsed, name);
  return v === undefined ? undefined : Number(v);
}

/** Ingest timestamp anchor: epoch-ms integer or any Date.parse-able date string. */
function flagTimestamp(parsed: ParsedArgs): number | undefined {
  const raw = flagStr(parsed, 'timestamp') ?? flagStr(parsed, 'created-at');
  if (raw === undefined) return undefined;
  if (/^\d+$/.test(raw)) return Number(raw);
  const ms = Date.parse(raw);
  if (Number.isNaN(ms)) throw new Error(`--timestamp must be epoch ms or a date string, got: ${raw}`);
  return ms;
}

function inferDocType(path: string): 'pdf' | 'docx' | 'xlsx' | 'txt' {
  const ext = extname(path).toLowerCase();
  if (ext === '.pdf') return 'pdf';
  if (ext === '.docx') return 'docx';
  if (ext === '.xlsx' || ext === '.xls') return 'xlsx';
  return 'txt';
}

async function main(argv: string[]): Promise<number> {
  const parsed = parseArgs(argv);
  const command = parsed.positional[0];
  if (parsed.help || !command || command === 'help') {
    console.log(HELP);
    return 0;
  }

  const mem: RMemory = openSurfaceMemory({ dbPath: parsed.db, collectionName: parsed.collection, provider: parsed.provider });
  const out = (value: unknown, human: string): void => {
    if (parsed.json) console.log(JSON.stringify(value, null, 2));
    else console.log(human);
  };

  try {
    switch (command) {
      case 'remember': {
        const content = flagStr(parsed, 'content') ?? parsed.positional.slice(1).join(' ');
        if (!content.trim()) throw new Error('remember requires content text');
        const id = await mem.remember({
          content,
          tags: flagTags(parsed),
          type: parseMemoryType(flagStr(parsed, 'type')),
          room: flagStr(parsed, 'room'),
          author: flagStr(parsed, 'author'),
          pinned: flagBool(parsed, 'pinned') || undefined,
          importance: (() => { const v = flagStr(parsed, 'importance'); return v === undefined ? undefined : Number(v); })(),
          sourceType: flagStr(parsed, 'source-type') as SourceType | undefined,
          entities: flagEntities(parsed),
          category: flagStr(parsed, 'category'),
          deferEmbed: flagBool(parsed, 'defer-embed') || undefined,
          createdAt: flagTimestamp(parsed),
        });
        out({ id }, `remembered: ${id}`);
        return 0;
      }
      case 'recall': {
        const query = parsed.positional.slice(1).join(' ');
        if (!query.trim()) throw new Error('recall requires a query');
        const hits = await mem.recall({
          query,
          limit: flagInt(parsed, 'limit', 5),
          strategy: parseStrategy(flagStr(parsed, 'strategy')),
          room: flagStr(parsed, 'room'),
          tags: flagTags(parsed),
          explain: flagBool(parsed, 'explain') || undefined,
          relatedDepth: flagInt(parsed, 'related-depth'),
          minTrust: flagNum(parsed, 'min-trust'),
          entities: flagEntities(parsed),
          category: flagStr(parsed, 'category'),
          enrich: flagBool(parsed, 'enrich') || undefined,
          mmrLambda: flagNum(parsed, 'mmr-lambda'),
          jaccardWeight: flagNum(parsed, 'jaccard-weight'),
        });
        out(hits, hits.map((h, i) => `[${i + 1}] score=${h.score?.toFixed(4)} ${h.memory.content}`).join('\n') || '(no results)');
        return 0;
      }
      case 'search': {
        const query = parsed.positional.slice(1).join(' ');
        if (!query.trim()) throw new Error('search requires a query');
        const hits = await mem.search(query, { limit: flagInt(parsed, 'limit', 5) });
        out(hits, hits.map((h, i) => `[${i + 1}] ${h.memory.content}`).join('\n') || '(no results)');
        return 0;
      }
      case 'list': {
        const rows = mem.list({
          limit: flagInt(parsed, 'limit', 100),
          tags: flagTags(parsed),
          type: parseMemoryType(flagStr(parsed, 'type')),
          includeDeprecated: flagBool(parsed, 'include-deprecated') || undefined,
        });
        out(rows, rows.map((m) => `${m.id.slice(0, 8)}  ${m.memoryType.padEnd(10)} ${m.content}`).join('\n') || '(empty)');
        return 0;
      }
      case 'get': {
        const id = requireArg(parsed, 1, 'get <id>');
        const memory = mem.get(id);
        if (!memory) throw new Error(`Memory not found: ${id}`);
        out(memory, `${memory.id}\n${memory.content}\ntype=${memory.memoryType} tags=[${memory.tags.join(',')}]`);
        return 0;
      }
      case 'update': {
        const id = requireArg(parsed, 1, 'update <id>');
        const updated = await mem.update(id, {
          content: flagStr(parsed, 'content'),
          tags: flagTags(parsed),
          pinned: flagBool(parsed, 'pinned') ? true : flagBool(parsed, 'unpin') ? false : undefined,
          importance: (() => { const v = flagStr(parsed, 'importance'); return v === undefined ? undefined : Number(v); })(),
          type: parseMemoryType(flagStr(parsed, 'type')),
          entities: flagEntities(parsed),
          category: flagStr(parsed, 'category'),
        });
        if (!updated) throw new Error(`Memory not found: ${id}`);
        out(updated, `updated: ${updated.id}`);
        return 0;
      }
      case 'forget': {
        const id = requireArg(parsed, 1, 'forget <id>');
        const ok = mem.forget(id, { hard: flagBool(parsed, 'hard') || undefined, reason: flagStr(parsed, 'reason') });
        if (!ok) throw new Error(`Memory not found: ${id}`);
        out({ id, forgotten: true }, `forgotten: ${id}`);
        return 0;
      }
      case 'restore': {
        const id = requireArg(parsed, 1, 'restore <id>');
        const restored = mem.restore(id);
        out({ id, restored }, restored ? `restored: ${id}` : `not deprecated or missing: ${id}`);
        return 0;
      }
      case 'pin':
      case 'unpin': {
        const id = requireArg(parsed, 1, `${command} <id>`);
        out({ id, ok: await mem.pin(id, command === 'pin') }, `${command === 'pin' ? 'pinned' : 'unpinned'}: ${id}`);
        return 0;
      }
      case 'stats': {
        const stats = mem.stats();
        out(stats, Object.entries(stats).map(([k, v]) => `${k}: ${v}`).join('\n'));
        return 0;
      }
      case 'count': {
        const count = mem.count();
        out({ count }, `count: ${count}`);
        return 0;
      }
      case 'timeline': {
        const id = requireArg(parsed, 1, 'timeline <id>');
        const events = mem.timeline(id, flagInt(parsed, 'limit', 50));
        out(events, events.map((e) => `${new Date(e.createdAt).toISOString()} ${e.type}`).join('\n') || '(no events)');
        return 0;
      }
      case 'tags': {
        const rows = mem.listTags();
        out(rows, rows.map((t) => `${t.name} (${t.count})`).join('\n') || '(no tags)');
        return 0;
      }
      case 'tag': {
        const sub = parsed.positional[1];
        if (sub === 'rename') {
          const from = requireArg(parsed, 2, 'tag rename <from> <to>');
          const to = requireArg(parsed, 3, 'tag rename <from> <to>');
          out({ renamed: mem.renameTag(from, to) }, `renamed ${from} -> ${to}`);
        } else if (sub === 'delete') {
          const tag = requireArg(parsed, 2, 'tag delete <tag>');
          out({ deleted: mem.deleteTag(tag) }, `deleted tag: ${tag}`);
        } else {
          throw new Error('Usage: tag rename <from> <to> | tag delete <tag>');
        }
        return 0;
      }
      case 'room': {
        const sub = parsed.positional[1];
        if (sub === 'create') {
          const slug = requireArg(parsed, 2, 'room create <slug>');
          const room = mem.createRoom(slug, parsed.positional.slice(3).join(' ') || undefined);
          out(room, `room: ${room.slug}`);
        } else if (sub === 'list') {
          const rooms = mem.listRooms();
          out(rooms, rooms.map((r) => `${r.slug}  ${r.title}  (${r.memoryCount ?? 0} memories)`).join('\n') || '(no rooms)');
        } else if (sub === 'recall') {
          const slug = requireArg(parsed, 2, 'room recall <slug> <query>');
          const query = parsed.positional.slice(3).join(' ');
          const hits = await mem.recall({ query, room: slug, limit: flagInt(parsed, 'limit', 5) });
          out(hits, hits.map((h, i) => `[${i + 1}] ${h.memory.content}`).join('\n') || '(no results)');
        } else if (sub === 'rename') {
          const from = requireArg(parsed, 2, 'room rename <old> <new>');
          const to = requireArg(parsed, 3, 'room rename <old> <new>');
          out({ renamed: mem.renameRoom(from, to) }, `renamed room ${from} -> ${to} (old slug kept as alias)`);
        } else {
          throw new Error('Usage: room create <slug> | room list | room recall <slug> <query> | room rename <old> <new>');
        }
        return 0;
      }
      case 'doc': {
        const sub = parsed.positional[1];
        if (sub === 'add') {
          const path = requireArg(parsed, 2, 'doc add <path>');
          const type = (flagStr(parsed, 'type') as 'pdf' | 'docx' | 'xlsx' | 'txt' | undefined) ?? inferDocType(path);
          const ids = await mem.addDocument({ pathOrBuffer: path, type, parentId: flagStr(parsed, 'parent') ?? null });
          out({ chunks: ids.length, ids }, `indexed ${ids.length} chunks from ${path}`);
        } else if (sub === 'list') {
          const docs = mem.listDocuments({ limit: flagInt(parsed, 'limit', 100) });
          out(docs, docs.map((d) => `${d.id}  ${d.title}  (${d.chunkCount ?? 0} chunks)`).join('\n') || '(no documents)');
        } else if (sub === 'get') {
          const id = requireArg(parsed, 2, 'doc get <id>');
          const doc = mem.getDocument(id);
          if (!doc) throw new Error(`Document not found: ${id}`);
          out(doc, `${doc.title}\n${doc.content.slice(0, 500)}`);
        } else if (sub === 'delete') {
          const id = requireArg(parsed, 2, 'doc delete <id>');
          out({ deleted: mem.deleteDocument(id) }, `deleted: ${id}`);
        } else if (sub === 'search') {
          const query = parsed.positional.slice(2).join(' ');
          const hits = await mem.searchDocuments(query, { limit: flagInt(parsed, 'limit', 5) });
          out(hits, hits.map((h, i) => `[${i + 1}] ${h.document.title}: ${h.chunk.content}`).join('\n') || '(no results)');
        } else {
          throw new Error('Usage: doc add|list|get|delete|search ...');
        }
        return 0;
      }
      case 'skill': {
        const sub = parsed.positional[1];
        if (sub === 'index') {
          const dir = requireArg(parsed, 2, 'skill index <dir>');
          const result = await mem.indexSkillDirectory(dir);
          out(result, `indexed skill ${result.slug}: ${result.fileCount} files, ${result.contentHash}`);
        } else if (sub === 'list') {
          const skills = mem.listSkills();
          out(skills, skills.map((s) => `${s.slug}  ${s.fileCount} files  ${s.contentHash.slice(0, 19)}...`).join('\n') || '(no skills)');
        } else if (sub === 'search') {
          const query = parsed.positional.slice(2).join(' ');
          const hits = await mem.searchSkills(query, { limit: flagInt(parsed, 'limit', 5) });
          out(hits, hits.map((h, i) => `[${i + 1}] ${h.document.title}: ${h.chunk.content}`).join('\n') || '(no results)');
        } else if (sub === 'lint') {
          const slug = parsed.positional[2];
          const issues = mem.skillLint(slug);
          out(issues, issues.map((i) => `[${i.kind}] ${i.slug} ${i.path ?? ''}: ${i.message}`).join('\n') || '(no issues)');
        } else if (sub === 'similar') {
          const target = parsed.positional.slice(2).join(' ');
          if (!target.trim()) throw new Error('Usage: skill similar <slug-or-text>');
          const results = await mem.skillSimilar(target, { limit: flagInt(parsed, 'limit', 5), threshold: flagNum(parsed, 'threshold') });
          out(results, results.map((r, i) => `[${i + 1}] ${r.slug} similarity=${r.similarity.toFixed(3)}`).join('\n') || '(no similar skills)');
        } else if (sub === 'ledger') {
          const slug = parsed.positional[2];
          const entries = mem.skillLedger(slug, flagInt(parsed, 'limit', 100) ?? 100);
          out(entries, entries.map((e) => `${new Date(e.createdAt).toISOString()} ${e.slug} ${e.action}`).join('\n') || '(empty ledger)');
        } else {
          throw new Error('Usage: skill index <dir> | skill list | skill search <query> | skill lint [slug] | skill similar <target> | skill ledger [slug]');
        }
        return 0;
      }
      case 'capture': {
        if (parsed.positional[1] === 'status') {
          const status = mem.captureStatus();
          out(status, Object.entries(status).map(([k, v]) => `${k}: ${v}`).join('\n'));
          return 0;
        }
        const text = parsed.positional.slice(1).join(' ');
        if (!text.trim()) throw new Error('capture requires turn text (or `capture status`)');
        const id = mem.capture({ sessionId: flagStr(parsed, 'session') ?? 'cli', role: flagStr(parsed, 'role') ?? 'user', content: text });
        out({ id }, `captured: ${id}`);
        return 0;
      }
      case 'extract': {
        const result = await mem.extractQueueRun({ budget: flagInt(parsed, 'budget', 10) });
        out(result, `processed=${result.processed} memories=${result.memoriesCreated} failed=${result.failed}`);
        return 0;
      }
      case 'doctor': {
        const report = mem.doctor();
        out(report, report.checks.map((c) => `[${c.status}] ${c.name}: ${c.detail}`).join('\n'));
        return report.status === 'error' ? 1 : 0;
      }
      case 'verify': {
        const report = mem.verify();
        out(report, report.ok ? 'verify: ok' : `verify: FAILED\n${report.issues.join('\n')}`);
        return report.ok ? 0 : 1;
      }
      case 'repair': {
        const report = await mem.repair({ reembedMissing: flagBool(parsed, 'reembed') || undefined });
        out(report, `repaired: vec+${report.vecRowsAdded} chunkVec+${report.chunkVecRowsAdded} orphans-${report.orphanVectorRowsRemoved + report.orphanChunkVectorRowsRemoved} reembedded=${report.reembedded}`);
        return 0;
      }
      case 'dream': {
        const report = await mem.dream();
        out(report, report.phases.map((p) => `[${p.status}] ${p.name}`).join('\n'));
        return 0;
      }
      case 'orphans': {
        const found = mem.orphans({ limit: flagInt(parsed, 'limit', 20) });
        out(found, found.map((o) => `${o.memory.id.slice(0, 8)} score=${o.score.toFixed(2)} ${o.memory.content}`).join('\n') || '(none)');
        return 0;
      }
      case 'prune': {
        const result = mem.prune({ deprecatedTtlDays: flagInt(parsed, 'ttl', 30), dryRun: flagBool(parsed, 'dry-run') || undefined });
        out(result, `pruned: ${result.ids.length} (dry=${flagBool(parsed, 'dry-run')})`);
        return 0;
      }
      case 'recompute': {
        const result = mem.recomputeImportance();
        out(result, `updated=${result.updated} considered=${result.considered}`);
        return 0;
      }
      case 'aging': {
        const preview = mem.agingPreview({});
        out(preview, preview.candidates.map((m) => `${m.id.slice(0, 8)} ${m.content}`).join('\n') || '(no candidates)');
        return 0;
      }
      case 'export': {
        const jsonl = mem.exportJSONL();
        const outFile = flagStr(parsed, 'out');
        if (outFile) await writeFile(outFile, jsonl, 'utf8');
        out({ bytes: Buffer.byteLength(jsonl, 'utf8'), lines: jsonl.trim() ? jsonl.trim().split('\n').length : 0 }, outFile ? `exported to ${outFile}` : jsonl);
        return 0;
      }
      case 'import': {
        const file = requireArg(parsed, 1, 'import <file>');
        const text = await readFile(file, 'utf8');
        if (flagBool(parsed, 'extract')) {
          const extractor = flagBool(parsed, 'llm') ? llmExtractorFromEnv() : undefined;
          const extracted = await mem.extractAndRemember(text, {
            extractor,
            source: `file:${file}`,
            sourceType: 'file',
            deferEmbed: flagBool(parsed, 'defer-embed') || undefined,
            autoLink: flagBool(parsed, 'defer-embed') ? false : undefined,
          });
          out(extracted, `extracted=${extracted.memoriesCreated} memories from ${file}`);
          return 0;
        }
        const result = await mem.importJSONL(text, {
          deferEmbed: flagBool(parsed, 'defer-embed') || undefined,
          skipDeprecatedCopies: flagBool(parsed, 'skip-deprecated-copies') || undefined,
        });
        out(result, `imported=${result.imported} skippedDuplicates=${result.skippedDuplicates} skippedTombstoned=${result.skippedTombstoned} skippedDeprecated=${result.skippedDeprecated} errors=${result.errors.length}`);
        return 0;
      }
      case 'import-dir': {
        const dir = requireArg(parsed, 1, 'import-dir <dir>');
        const result = await mem.importDirectory(dir, {
          recursive: !flagBool(parsed, 'no-recursive'),
          dryRun: flagBool(parsed, 'dry-run') || undefined,
          deferEmbed: flagBool(parsed, 'defer-embed') || undefined,
          asDoc: flagBool(parsed, 'as-doc') || undefined,
          asMemory: flagBool(parsed, 'as-memory') || undefined,
          room: flagStr(parsed, 'room'),
          author: flagStr(parsed, 'author'),
        });
        out(
          result,
          `documents=${result.documents} memoryFiles=${result.memoryFiles} memoriesCreated=${result.memoriesCreated} deferred=${result.deferredEmbeddings} skipped=${result.skipped} errors=${result.errors.length}`,
        );
        return 0;
      }
      case 'embed-pending': {
        const result = await mem.embedPending(flagInt(parsed, 'limit', 100));
        out(result, `embedded=${result.embedded} remaining=${result.remaining}`);
        return 0;
      }
      case 'provenance': {
        const id = requireArg(parsed, 1, 'provenance <id>');
        const report = mem.provenance(id);
        if (!report) throw new Error(`Memory not found: ${id}`);
        out(
          report,
          `hashMatches=${report.hashMatches} trust=${report.memory.trustTier} (${report.memory.trustScore}) wikilinks=${report.wikilinks.length} rooms=[${report.rooms.join(',')}]`,
        );
        return 0;
      }
      case 'view': {
        const token = process.env.RMEM_VIEW_TOKEN ?? randomBytes(24).toString('hex');
        const port = flagInt(parsed, 'port', 8768) ?? 8768;
        const tenantDir = flagStr(parsed, 'tenant-dir') ?? process.env.RMEM_TENANT_DIR;
        const tenants = tenantDir ? new TenantManager({ dir: tenantDir, embeddingProvider: () => makeSurfaceProvider(parsed.provider) }) : null;
        const registryDir = flagStr(parsed, 'registry-dir') ?? process.env.RMEM_REGISTRY_DIR;
        const registry = registryDir ? new SkillRegistry(registryDir) : null;
        const server = createViewerServer(mem, { token, tenants, registry });
        await new Promise<void>((resolve, reject) => {
          server.once('error', reject);
          server.listen(port, '127.0.0.1', () => resolve());
        });
        const url = `http://127.0.0.1:${port}/?token=${token}`;
        console.log(`r-memory viewer (read-only): ${url}`);
        console.log('Press Ctrl-C to stop.');
        await new Promise<void>((resolve) => {
          const stop = (): void => {
            server.close(() => resolve());
          };
          process.once('SIGINT', stop);
          process.once('SIGTERM', stop);
        });
        tenants?.close();
        return 0;
      }
      case 'connect':
      case 'disconnect': {
        const agentRaw = requireArg(parsed, 1, `${command} <claude-code|cursor|codex>`);
        if (!(AGENT_NAMES as string[]).includes(agentRaw)) {
          throw new Error(`Unknown agent '${agentRaw}'. Valid values: ${AGENT_NAMES.join(', ')}`);
        }
        const home = flagStr(parsed, 'home') ?? homedir();
        const opts = { home, dryRun: flagBool(parsed, 'dry-run') || undefined, command: flagStr(parsed, 'command'), hooks: flagBool(parsed, 'hooks') || undefined };
        const result = command === 'connect'
          ? connectAgent(agentRaw as AgentName, opts)
          : disconnectAgent(agentRaw as AgentName, opts);
        out(result, `${command} ${agentRaw}: ${result.path} changed=${result.changed}${result.backup ? ` backup=${result.backup}` : ''}${result.dryRun ? ' (dry-run)' : ''}`);
        return 0;
      }
      case 'onboard': {
        const home = flagStr(parsed, 'home') ?? homedir();
        const dryRun = flagBool(parsed, 'dry-run') || undefined;
        const agentFlag = flagStr(parsed, 'agent');
        let targets = detectAgents(home);
        if (agentFlag !== undefined) {
          if (!(AGENT_NAMES as string[]).includes(agentFlag)) {
            throw new Error(`Unknown agent '${agentFlag}'. Valid values: ${AGENT_NAMES.join(', ')}`);
          }
          targets = targets.filter((t) => t.agent === agentFlag);
        } else {
          const detected = targets.filter((t) => t.configExists || t.dirExists);
          if (detected.length > 0) targets = detected;
        }
        const results = targets.map((t) => connectAgent(t.agent, { home, dryRun, command: flagStr(parsed, 'command') }));
        const snippet = JSON.stringify({ mcpServers: { 'r-memory': { command: 'r-memory-mcp', args: [] } } }, null, 2);
        out(
          { results, manualSnippet: snippet },
          results.length > 0
            ? results.map((r) => `${r.dryRun ? '[dry-run] ' : ''}wired ${r.agent} -> ${r.path} (changed=${r.changed})`).join('\n')
            : `No agent config detected. Add this MCP snippet to your agent:\n${snippet}`,
        );
        return 0;
      }
      case 'hook': {
        const sub = parsed.positional[1];
        if (sub !== 'claude-session-start' && sub !== 'claude-user-prompt') {
          throw new Error('Usage: r-memory hook claude-session-start | claude-user-prompt');
        }
        let raw = '';
        process.stdin.setEncoding('utf8');
        for await (const chunk of process.stdin) raw += chunk as string;
        let input: HookInput = {};
        try {
          input = raw.trim() ? (JSON.parse(raw) as HookInput) : {};
        } catch {
          input = {};
        }
        const isStart = sub === 'claude-session-start';
        try {
          const context = isStart ? await sessionStartContext(mem, input) : await userPromptContext(mem, input);
          console.log(JSON.stringify(claudeHookOutput(isStart ? 'SessionStart' : 'UserPromptSubmit', context)));
        } catch {
          console.log(JSON.stringify(claudeHookOutput(isStart ? 'SessionStart' : 'UserPromptSubmit', '')));
        }
        return 0;
      }
      case 'upgrade': {
        const info = await checkForUpgrade(packageVersion());
        if (!info.updateAvailable) {
          out(info, `r-memory ${info.currentVersion} is up to date (latest ${info.latestVersion}).`);
          return 0;
        }
        if (!flagBool(parsed, 'apply')) {
          out(info, `Update available: ${info.currentVersion} -> ${info.latestVersion}. Re-run with --apply to install via your package manager.\n${info.releaseUrl}`);
          return 0;
        }
        await applyUpgrade();
        out(info, `upgraded: ${info.currentVersion} -> ${info.latestVersion} (restart your agents to pick it up).`);
        return 0;
      }
      case 'sync': {
        const sub = parsed.positional[1];
        if (sub === 'watermark') {
          const watermark = mem.syncWatermark();
          out({ watermark }, `watermark: ${watermark}`);
          return 0;
        }
        if (sub === 'export') {
          const delta = mem.exportDelta({
            sinceSeq: flagInt(parsed, 'since', 0),
            withEmbeddings: flagBool(parsed, 'with-embeddings') || undefined,
          });
          const text = JSON.stringify(delta);
          const outFile = flagStr(parsed, 'out');
          if (outFile) {
            await writeFile(outFile, `${text}\n`, 'utf-8');
            out(
              { untilSeq: delta.untilSeq, upserts: delta.upserts.length, deletes: delta.deletes.length, outFile },
              `delta exported: upserts=${delta.upserts.length} deletes=${delta.deletes.length} untilSeq=${delta.untilSeq} -> ${outFile}`,
            );
          } else {
            console.log(text);
          }
          return 0;
        }
        if (sub === 'import') {
          const file = requireArg(parsed, 2, 'sync import <file>');
          const delta = JSON.parse(await readFile(file, 'utf-8')) as SyncDelta;
          const policy = (flagStr(parsed, 'on-conflict') ?? 'newer-wins') as SyncConflictPolicy;
          const result = await mem.importDelta(delta, {
            onConflict: policy,
            deferEmbed: flagBool(parsed, 'defer-embed') || undefined,
          });
          out(
            result,
            `applied=${result.applied} updated=${result.updated} deleted=${result.deleted} skipped=${result.skipped} conflicts=${result.conflicts}` +
              (result.errors.length > 0 ? `\nerrors:\n${result.errors.join('\n')}` : ''),
          );
          return 0;
        }
        if (sub === 'push' || sub === 'pull' || sub === 'run') {
          const peerUrl = flagStr(parsed, 'peer-url') ?? process.env.RMEM_SYNC_PEER_URL;
          const dir = flagStr(parsed, 'dir') ?? process.env.RMEM_SYNC_DIR;
          if (!peerUrl && !dir) throw new Error(`sync ${sub} requires --dir <mailbox> or --peer-url <url>`);
          const transport = peerUrl
            ? new HttpSyncTransport({ baseUrl: peerUrl, token: flagStr(parsed, 'peer-token') ?? process.env.RMEM_SYNC_PEER_TOKEN ?? undefined })
            : new FileSyncTransport(dir as string);
          const dbPath = parsed.db ?? process.env.RMEM_DB ?? 'r-memory.db';
          const watermarkStore = new FileSyncWatermarkStore(flagStr(parsed, 'state') ?? `${dbPath}.sync-state.json`);
          const policy = (flagStr(parsed, 'on-conflict') ?? 'newer-wins') as SyncConflictPolicy;
          if (sub === 'push') {
            const result = await mem.syncPushOnce(transport, watermarkStore, {
              withEmbeddings: flagBool(parsed, 'with-embeddings') || undefined,
            });
            out(result, `pushed=${result.pushed} pushedSeq=${result.state.pushedSeq}`);
            return 0;
          }
          if (sub === 'pull') {
            const result = await mem.syncPullOnce(transport, watermarkStore, {
              onConflict: policy,
              deferEmbed: flagBool(parsed, 'defer-embed') || undefined,
            });
            out(
              result,
              result.pulled
                ? `received=${result.received} applied=${result.pulled.applied} updated=${result.pulled.updated} deleted=${result.pulled.deleted} skipped=${result.pulled.skipped} conflicts=${result.pulled.conflicts} pulledSeq=${result.state.pulledSeq}`
                : 'nothing to pull',
            );
            return 0;
          }
          const result = await mem.syncOnce(transport, watermarkStore, {
            onConflict: policy,
            deferEmbed: flagBool(parsed, 'defer-embed') || undefined,
            withEmbeddings: flagBool(parsed, 'with-embeddings') || undefined,
          });
          out(
            result,
            `pushed=${result.pushed}` +
              (result.pulled
                ? ` received applied=${result.pulled.applied} updated=${result.pulled.updated} deleted=${result.pulled.deleted} conflicts=${result.pulled.conflicts}`
                : ' pulled=none'),
          );
          return 0;
        }
        throw new Error('Usage: sync watermark | sync export [--since N] [--out <file>] | sync import <file> | sync push|pull|run (--dir <mailbox>|--peer-url <url>)');
      }
      case 'tenant': {
        const sub = parsed.positional[1];
        const dir = flagStr(parsed, 'tenant-dir') ?? process.env.RMEM_TENANT_DIR ?? 'rmemory-tenants';
        const manager = new TenantManager({ dir, embeddingProvider: () => makeSurfaceProvider(parsed.provider) });
        try {
          if (sub === 'create') {
            const slug = requireArg(parsed, 2, 'tenant create <slug>');
            const record = manager.createTenant(slug, { quotaMaxMemories: flagInt(parsed, 'quota') ?? null });
            out(record, `tenant created: ${record.slug} (quota=${record.quotaMaxMemories ?? 'unlimited'})`);
            return 0;
          }
          if (sub === 'list') {
            const tenants = manager.listTenants();
            out(tenants, tenants.map((t) => `${t.slug}  ${t.status}  quota=${t.quotaMaxMemories ?? '-'}`).join('\n') || '(no tenants)');
            return 0;
          }
          if (sub === 'suspend' || sub === 'reactivate') {
            const slug = requireArg(parsed, 2, `tenant ${sub} <slug>`);
            const record = sub === 'suspend' ? manager.suspendTenant(slug) : manager.reactivateTenant(slug);
            out(record, `tenant ${record.slug}: ${record.status}`);
            return 0;
          }
          if (sub === 'delete') {
            const slug = requireArg(parsed, 2, 'tenant delete <slug>');
            await manager.deleteTenant(slug);
            out({ slug, deleted: true }, `tenant deleted: ${slug}`);
            return 0;
          }
          if (sub === 'stats') {
            const slug = requireArg(parsed, 2, 'tenant stats <slug>');
            const stats = manager.tenantStats(slug);
            out(stats, `${stats.tenant.slug} (${stats.tenant.status}): memories=${stats.stats.memories} deprecated=${stats.stats.deprecated}`);
            return 0;
          }
          if (sub === 'remember') {
            const slug = requireArg(parsed, 2, 'tenant remember <slug> <content...>');
            const content = parsed.positional.slice(3).join(' ');
            if (!content.trim()) throw new Error('tenant remember requires content text');
            const id = await manager.remember(slug, { content, tags: flagTags(parsed) });
            out({ id, tenant: slug }, `remembered in ${slug}: ${id}`);
            return 0;
          }
          throw new Error('Usage: tenant create|list|suspend|reactivate|delete|stats|remember ...');
        } finally {
          manager.close();
        }
      }
      case 'registry': {
        const sub = parsed.positional[1];
        const root = flagStr(parsed, 'registry-dir') ?? process.env.RMEM_REGISTRY_DIR ?? 'rmemory-registry';
        const registry = new SkillRegistry(root);
        const remoteUrl = flagStr(parsed, 'remote-url') ?? process.env.RMEM_REGISTRY_URL;
        const remote = remoteUrl
          ? new RemoteSkillRegistry({ baseUrl: remoteUrl, token: flagStr(parsed, 'remote-token') ?? process.env.RMEM_REGISTRY_TOKEN ?? undefined })
          : null;
        const readPemList = async (flagName: string): Promise<string[] | undefined> => {
          const raw = flagStr(parsed, flagName);
          if (!raw) return undefined;
          const paths = raw.split(',').map((p) => p.trim()).filter(Boolean);
          return Promise.all(paths.map((p) => readFile(p, 'utf-8')));
        };
        const signKeyFile = flagStr(parsed, 'sign-key');
        const signingKeyPem = signKeyFile ? await readFile(signKeyFile, 'utf-8') : undefined;
        if (sub === 'publish') {
          const dir = requireArg(parsed, 2, 'registry publish <dir>');
          if (remote) {
            const entries: Array<{ path: string; contentBase64: string }> = [];
            for (const rel of readdirSync(dir, { recursive: true }) as string[]) {
              const full = join(dir, rel);
              if (statSync(full).isFile()) entries.push({ path: relative(dir, full).split('\\').join('/'), contentBase64: (await readFile(full)).toString('base64') });
            }
            const name = flagStr(parsed, 'name') ?? dir.split(/[\\/]+/).filter(Boolean).pop() ?? '';
            const res = await fetch(`${remoteUrl}/registry/upload`, {
              method: 'POST',
              headers: {
                'content-type': 'application/json',
                ...(flagStr(parsed, 'remote-token') ?? process.env.RMEM_REGISTRY_TOKEN
                  ? { authorization: `Bearer ${flagStr(parsed, 'remote-token') ?? process.env.RMEM_REGISTRY_TOKEN}` }
                  : {}),
              },
              body: JSON.stringify({
                name,
                version: flagStr(parsed, 'version') ?? '0.1.0',
                files: entries,
                force: flagBool(parsed, 'force') || undefined,
                signingKeyPem,
              }),
            });
            if (!res.ok) throw new Error(`remote publish failed: HTTP ${res.status} ${await res.text()}`);
            const manifest = (await res.json()) as { name: string; version: string; files: unknown[] };
            out(manifest, `published remotely: ${manifest.name}@${manifest.version} (${manifest.files.length} files)`);
            return 0;
          }
          const manifest = await registry.publish(dir, {
            name: flagStr(parsed, 'name'),
            version: flagStr(parsed, 'version'),
            force: flagBool(parsed, 'force') || undefined,
            signingKeyPem,
          });
          out(manifest, `published: ${manifest.name}@${manifest.version} (${manifest.files.length} files)`);
          return 0;
        }
        if (sub === 'search') {
          const query = parsed.positional.slice(2).join(' ');
          const hits = remote ? await remote.search(query) : await registry.search(query);
          out(hits, hits.map((h) => `${h.name}@${h.version}${h.yanked ? ' (yanked)' : ''}  ${h.description}`).join('\n') || '(no results)');
          return 0;
        }
        if (sub === 'list') {
          const manifests = remote ? await remote.list(parsed.positional[2]) : await registry.list(parsed.positional[2]);
          out(manifests, manifests.map((m) => `${m.name}@${m.version}${m.yanked ? ' (yanked)' : ''}`).join('\n') || '(empty)');
          return 0;
        }
        if (sub === 'install') {
          const name = requireArg(parsed, 2, 'registry install <name> <version> <target-dir>');
          const version = requireArg(parsed, 3, 'registry install <name> <version> <target-dir>');
          const target = requireArg(parsed, 4, 'registry install <name> <version> <target-dir>');
          const installOptions = {
            allowYanked: flagBool(parsed, 'allow-yanked') || undefined,
            requireSignature: flagBool(parsed, 'require-signature') || undefined,
            trustedPublicKeys: await readPemList('trusted-key'),
          };
          const installed = remote
            ? await remote.install(name, version, target, installOptions)
            : await registry.install(name, version, target, installOptions);
          out(installed, `installed ${installed.manifest.name}@${installed.manifest.version}: ${installed.installedFiles.join(', ')}`);
          return 0;
        }
        if (sub === 'yank') {
          const name = requireArg(parsed, 2, 'registry yank <name> <version>');
          const version = requireArg(parsed, 3, 'registry yank <name> <version>');
          const manifest = await registry.yank(name, version);
          out(manifest, `yanked: ${manifest.name}@${manifest.version}`);
          return 0;
        }
        throw new Error('Usage: registry publish|search|list|install|yank ...');
      }
      default:
        throw new Error(`Unknown command '${command}'. Run with --help for usage.`);
    }
  } finally {
    mem.close();
  }
}

function packageVersion(): string {
  try {
    const raw = readFileSync(new URL('../package.json', import.meta.url), 'utf8');
    const parsedPkg = JSON.parse(raw) as { version?: unknown };
    return typeof parsedPkg.version === 'string' ? parsedPkg.version : '0.0.0';
  } catch {
    return '0.0.0';
  }
}

function requireArg(parsed: ParsedArgs, index: number, usage: string): string {
  const value = parsed.positional[index];
  if (!value) throw new Error(`Usage: r-memory ${usage}`);
  return value;
}

const isMain = process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) {
  main(process.argv.slice(2))
    .then((code) => {
      process.exitCode = code;
    })
    .catch((error: unknown) => {
      console.error(`Error: ${error instanceof Error ? error.message : String(error)}`);
      process.exitCode = 1;
    });
}
