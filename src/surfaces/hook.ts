/**
 * Agent lifecycle hook handlers behind `r-memory hook …`.
 *
 * Claude Code SessionStart/UserPromptSubmit hooks receive a JSON
 * payload on stdin and print a JSON object whose
 * `hookSpecificOutput.additionalContext` is injected into the agent's
 * context. We fill it with the top recalled memories for the project
 * directory (SessionStart) or the user prompt (UserPromptSubmit), so a
 * fresh session starts already knowing durable facts.
 *
 * Handlers never throw into the agent: any failure degrades to an
 * empty context and exit 0.
 */

import { basename } from 'node:path';
import type { RMemory } from '../core/engine.js';

export interface HookInput {
  cwd?: string;
  prompt?: string;
  session_id?: string;
  source?: string;
  [key: string]: unknown;
}

function formatHits(hits: Awaited<ReturnType<RMemory['recall']>>): string {
  return hits
    .map((h) => {
      const tags = h.memory.tags.length > 0 ? ` [${h.memory.tags.join(', ')}]` : '';
      return `- (${h.memory.memoryType}) ${h.memory.content}${tags}`;
    })
    .join('\n');
}

/** Recalled context for a fresh session in `cwd` (project-scoped query). */
export async function sessionStartContext(mem: RMemory, input: HookInput): Promise<string> {
  const project = input.cwd ? basename(input.cwd) : '';
  const query = project.trim() ? `${project} project decisions facts` : 'important facts decisions preferences';
  const hits = await mem.recall({ query, limit: 5 });
  return hits.length > 0 ? `Relevant long-term memories:\n${formatHits(hits)}` : '';
}

/** Recalled context for the current user prompt. */
export async function userPromptContext(mem: RMemory, input: HookInput): Promise<string> {
  const prompt = (input.prompt ?? '').trim();
  if (!prompt) return '';
  const hits = await mem.recall({ query: prompt, limit: 3 });
  return hits.length > 0 ? `Relevant memories for this prompt:\n${formatHits(hits)}` : '';
}

export function claudeHookOutput(eventName: 'SessionStart' | 'UserPromptSubmit', additionalContext: string): Record<string, unknown> {
  return {
    hookSpecificOutput: {
      hookEventName: eventName,
      additionalContext,
    },
  };
}
