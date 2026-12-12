/**
 * Agent wiring helpers behind `r-memory connect|disconnect|onboard`.
 *
 * Connect registers this package's MCP server (`r-memory-mcp`) in an
 * agent's user-level MCP configuration; disconnect removes exactly
 * that entry and nothing else. Supported agents:
 *
 * - claude-code: `~/.claude.json` (`mcpServers`)
 * - cursor:      `~/.cursor/mcp.json` (`mcpServers`)
 * - codex:       `~/.codex/config.toml` (`[mcp_servers.r-memory]` block)
 *
 * Existing files are backed up to `<file>.bak` before a JSON write.
 * The Codex TOML block is managed between marker comments so user
 * content outside it is preserved byte-for-byte.
 */

import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

export type AgentName = 'claude-code' | 'cursor' | 'codex';

export const AGENT_NAMES: AgentName[] = ['claude-code', 'cursor', 'codex'];

export interface AgentTarget {
  agent: AgentName;
  configPath: string;
  format: 'json' | 'toml';
}

export function agentTarget(agent: AgentName, home: string): AgentTarget {
  switch (agent) {
    case 'claude-code':
      return { agent, configPath: join(home, '.claude.json'), format: 'json' };
    case 'cursor':
      return { agent, configPath: join(home, '.cursor', 'mcp.json'), format: 'json' };
    case 'codex':
      return { agent, configPath: join(home, '.codex', 'config.toml'), format: 'toml' };
  }
}

export function detectAgents(home: string): Array<AgentTarget & { configExists: boolean; dirExists: boolean }> {
  return AGENT_NAMES.map((agent) => {
    const target = agentTarget(agent, home);
    return {
      ...target,
      configExists: existsSync(target.configPath),
      dirExists: existsSync(dirname(target.configPath)),
    };
  });
}

export interface ConnectResult {
  agent: AgentName;
  path: string;
  /** True when the file content changed. */
  changed: boolean;
  /** Backup path written before modification, if any. */
  backup: string | null;
  dryRun: boolean;
  /** Claude Code settings file touched by hook wiring, when applicable. */
  hooksPath?: string | null;
  hooksChanged?: boolean;
}

export function claudeSettingsPath(home: string): string {
  return join(home, '.claude', 'settings.json');
}

const HOOK_EVENTS = [
  { event: 'SessionStart', suffix: 'claude-session-start' },
  { event: 'UserPromptSubmit', suffix: 'claude-user-prompt' },
] as const;

function hookCommandFor(mcpCommand: string, suffix: string): string {
  const stem = mcpCommand.endsWith('-mcp') ? mcpCommand.slice(0, -4) : mcpCommand;
  return `${stem} hook ${suffix}`;
}

function hasHookCommand(list: unknown, command: string): boolean {
  if (!Array.isArray(list)) return false;
  return list.some((entry) => {
    if (!entry || typeof entry !== 'object') return false;
    const hooks = (entry as { hooks?: unknown }).hooks;
    return Array.isArray(hooks) && hooks.some((h) => h && typeof h === 'object' && (h as { command?: unknown }).command === command);
  });
}

function stripHookCommand(list: unknown, command: string): unknown[] {
  if (!Array.isArray(list)) return [];
  const out: unknown[] = [];
  for (const entry of list) {
    if (!entry || typeof entry !== 'object') {
      out.push(entry);
      continue;
    }
    const hooks = (entry as { hooks?: unknown }).hooks;
    if (!Array.isArray(hooks)) {
      out.push(entry);
      continue;
    }
    const kept = hooks.filter((h) => !(h && typeof h === 'object' && (h as { command?: unknown }).command === command));
    if (kept.length === 0) continue;
    out.push({ ...(entry as Record<string, unknown>), hooks: kept });
  }
  return out;
}

/** Adds (idempotently) our SessionStart/UserPromptSubmit hooks to Claude settings. Returns true when changed. */
export function mergeClaudeHooks(settings: Record<string, unknown>, mcpCommand: string): boolean {
  const hooks = (settings.hooks && typeof settings.hooks === 'object' && !Array.isArray(settings.hooks)
    ? (settings.hooks as Record<string, unknown>)
    : {}) as Record<string, unknown>;
  let changed = false;
  for (const { event, suffix } of HOOK_EVENTS) {
    const command = hookCommandFor(mcpCommand, suffix);
    const list = Array.isArray(hooks[event]) ? (hooks[event] as unknown[]) : [];
    if (!hasHookCommand(list, command)) {
      list.push({ matcher: '', hooks: [{ type: 'command', command }] });
      hooks[event] = list;
      changed = true;
    }
  }
  if (changed) settings.hooks = hooks;
  return changed;
}

/** Removes only our hook commands from Claude settings. Returns true when changed. */
export function stripClaudeHooks(settings: Record<string, unknown>, mcpCommand: string): boolean {
  const hooks = settings.hooks as Record<string, unknown> | undefined;
  if (!hooks || typeof hooks !== 'object') return false;
  let changed = false;
  for (const { event, suffix } of HOOK_EVENTS) {
    const command = hookCommandFor(mcpCommand, suffix);
    const before = hooks[event];
    const after = stripHookCommand(before, command);
    if (JSON.stringify(before) !== JSON.stringify(after)) {
      changed = true;
      if (after.length === 0) delete hooks[event];
      else hooks[event] = after;
    }
  }
  if (changed && Object.keys(hooks).length === 0) delete settings.hooks;
  return changed;
}

const SERVER_NAME = 'r-memory';
const TOML_BEGIN = '# >>> r-memory (managed by r-memory connect; remove with: r-memory disconnect codex)';
const TOML_END = '# <<< r-memory';

function readJsonObject(path: string): Record<string, unknown> {
  if (!existsSync(path)) return {};
  const text = readFileSync(path, 'utf8');
  if (!text.trim()) return {};
  const parsed = JSON.parse(text) as unknown;
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`Cannot parse ${path}: expected a JSON object`);
  }
  return parsed as Record<string, unknown>;
}

function backup(path: string): string | null {
  if (!existsSync(path)) return null;
  const backupPath = `${path}.bak`;
  renameSync(path, backupPath);
  return backupPath;
}

function tomlBlock(command: string, args: string[]): string {
  const quoted = (v: string): string => JSON.stringify(v);
  const argsLine = args.length > 0 ? `args = [${args.map(quoted).join(', ')}]\n` : '';
  return `${TOML_BEGIN}\n[mcp_servers.${SERVER_NAME}]\ncommand = ${quoted(command)}\n${argsLine}${TOML_END}\n`;
}

function stripTomlBlock(text: string): string {
  const begin = text.indexOf(TOML_BEGIN);
  if (begin < 0) return text;
  const end = text.indexOf(TOML_END, begin);
  if (end < 0) return text;
  const after = end + TOML_END.length;
  const rest = text.slice(after).replace(/^\n/, '');
  return (text.slice(0, begin).replace(/\n+$/, '\n') + rest).replace(/\n{3,}/g, '\n\n');
}

export interface ConnectOptions {
  home: string;
  command?: string;
  args?: string[];
  dryRun?: boolean;
  /** Claude Code only: also install SessionStart/UserPromptSubmit recall hooks. */
  hooks?: boolean;
}

export function connectAgent(agent: AgentName, options: ConnectOptions): ConnectResult {
  const target = agentTarget(agent, options.home);
  const command = options.command ?? 'r-memory-mcp';
  const args = options.args ?? [];
  const dryRun = options.dryRun === true;
  const path = target.configPath;

  if (target.format === 'json') {
    const config = readJsonObject(path);
    const servers = (config.mcpServers && typeof config.mcpServers === 'object' && !Array.isArray(config.mcpServers)
      ? (config.mcpServers as Record<string, unknown>)
      : {}) as Record<string, unknown>;
    const next = { command, args };
    const current = servers[SERVER_NAME] as Record<string, unknown> | undefined;
    const mcpChanged = JSON.stringify(current) !== JSON.stringify(next);

    let hooksPath: string | null = null;
    let hooksChanged = false;
    let settings: Record<string, unknown> | null = null;
    if (options.hooks === true) {
      if (agent !== 'claude-code') throw new Error('hooks are only supported for claude-code');
      hooksPath = claudeSettingsPath(options.home);
      settings = readJsonObject(hooksPath);
      hooksChanged = mergeClaudeHooks(settings, command);
    }
    const changed = mcpChanged || hooksChanged;
    if (!changed || dryRun) {
      return { agent, path, changed, backup: null, dryRun, hooksPath, hooksChanged };
    }
    let backupPath: string | null = null;
    if (mcpChanged) {
      backupPath = backup(path);
      servers[SERVER_NAME] = next;
      config.mcpServers = servers;
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, `${JSON.stringify(config, null, 2)}\n`, 'utf8');
    }
    if (hooksChanged && settings && hooksPath) {
      backup(hooksPath);
      mkdirSync(dirname(hooksPath), { recursive: true });
      writeFileSync(hooksPath, `${JSON.stringify(settings, null, 2)}\n`, 'utf8');
    }
    return { agent, path, changed: true, backup: backupPath, dryRun, hooksPath, hooksChanged };
  }

  const existing = existsSync(path) ? readFileSync(path, 'utf8') : '';
  const stripped = stripTomlBlock(existing);
  const nextText = `${stripped}${stripped && !stripped.endsWith('\n') ? '\n' : ''}${tomlBlock(command, args)}`;
  const changed = nextText !== existing;
  if (!changed || dryRun) {
    return { agent, path, changed, backup: null, dryRun };
  }
  const backupPath = backup(path);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, nextText, 'utf8');
  return { agent, path, changed: true, backup: backupPath, dryRun };
}

export function disconnectAgent(agent: AgentName, options: ConnectOptions): ConnectResult {
  const target = agentTarget(agent, options.home);
  const dryRun = options.dryRun === true;
  const path = target.configPath;

  if (target.format === 'json') {
    const command = options.command ?? 'r-memory-mcp';
    let hooksPath: string | null = null;
    let hooksChanged = false;
    let settings: Record<string, unknown> | null = null;
    if (agent === 'claude-code') {
      hooksPath = claudeSettingsPath(options.home);
      if (existsSync(hooksPath)) {
        settings = readJsonObject(hooksPath);
        hooksChanged = stripClaudeHooks(settings, command);
      }
    }
    if (!existsSync(path)) {
      if (hooksChanged && !dryRun && settings && hooksPath) {
        backup(hooksPath);
        writeFileSync(hooksPath, `${JSON.stringify(settings, null, 2)}\n`, 'utf8');
      }
      return { agent, path, changed: hooksChanged, backup: null, dryRun, hooksPath, hooksChanged };
    }
    const config = readJsonObject(path);
    const servers = config.mcpServers as Record<string, unknown> | undefined;
    const mcpChanged = !!(servers && typeof servers === 'object' && SERVER_NAME in servers);
    const changed = mcpChanged || hooksChanged;
    if (!changed || dryRun) {
      return { agent, path, changed, backup: null, dryRun, hooksPath, hooksChanged };
    }
    let backupPath: string | null = null;
    if (mcpChanged && servers) {
      backupPath = backup(path);
      delete servers[SERVER_NAME];
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, `${JSON.stringify(config, null, 2)}\n`, 'utf8');
    }
    if (hooksChanged && settings && hooksPath) {
      backup(hooksPath);
      writeFileSync(hooksPath, `${JSON.stringify(settings, null, 2)}\n`, 'utf8');
    }
    return { agent, path, changed: true, backup: backupPath, dryRun, hooksPath, hooksChanged };
  }

  if (!existsSync(path)) return { agent, path, changed: false, backup: null, dryRun };
  const existing = readFileSync(path, 'utf8');
  const stripped = stripTomlBlock(existing);
  const changed = stripped !== existing;
  if (!changed || dryRun) {
    return { agent, path, changed, backup: null, dryRun };
  }
  const backupPath = backup(path);
  writeFileSync(path, stripped, 'utf8');
  return { agent, path, changed: true, backup: backupPath, dryRun };
}
