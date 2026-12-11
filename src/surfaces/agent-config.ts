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
    const changed = JSON.stringify(current) !== JSON.stringify(next);
    if (!changed || dryRun) {
      return { agent, path, changed, backup: null, dryRun };
    }
    const backupPath = backup(path);
    servers[SERVER_NAME] = next;
    config.mcpServers = servers;
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, `${JSON.stringify(config, null, 2)}\n`, 'utf8');
    return { agent, path, changed: true, backup: backupPath, dryRun };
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
    if (!existsSync(path)) return { agent, path, changed: false, backup: null, dryRun };
    const config = readJsonObject(path);
    const servers = config.mcpServers as Record<string, unknown> | undefined;
    if (!servers || typeof servers !== 'object' || !(SERVER_NAME in servers)) {
      return { agent, path, changed: false, backup: null, dryRun };
    }
    if (dryRun) return { agent, path, changed: true, backup: null, dryRun };
    const backupPath = backup(path);
    delete servers[SERVER_NAME];
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, `${JSON.stringify(config, null, 2)}\n`, 'utf8');
    return { agent, path, changed: true, backup: backupPath, dryRun };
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
