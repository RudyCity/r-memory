/**
 * LLM-backed fact extraction for `r-memory import --llm` (and library
 * callers passing the returned function as `extractAndRemember`'s
 * extractor). Talks to any OpenAI-compatible chat-completions
 * endpoint configured via env:
 *
 *   RMEM_LLM_MODEL    (required) e.g. gpt-4o-mini
 *   RMEM_LLM_BASE_URL (default https://api.openai.com/v1)
 *   RMEM_LLM_API_KEY  (fallback OPENAI_API_KEY)
 *
 * Each text chunk is sent separately; the model is instructed to
 * reply with a JSON array of atomic fact strings. Parsing is tolerant
 * (extracts the first [...] span); unparseable replies degrade to the
 * offline sentence extractor for that chunk rather than failing.
 */

import { offlineExtract } from '../core/capture.js';

export type FactExtractor = (texts: string[]) => Promise<string[]>;

type FetchFn = (url: string, init?: { method?: string; headers?: Record<string, string>; body?: string }) => Promise<{
  ok: boolean;
  status: number;
  json(): Promise<unknown>;
}>;

export function llmExtractorFromEnv(fetchFn: FetchFn = fetch as never): FactExtractor {
  const model = process.env.RMEM_LLM_MODEL;
  const baseURL = (process.env.RMEM_LLM_BASE_URL || 'https://api.openai.com/v1').replace(/\/$/, '');
  const apiKey = process.env.RMEM_LLM_API_KEY || process.env.OPENAI_API_KEY || '';
  return async (texts: string[]): Promise<string[]> => {
    if (!model) {
      throw new Error('RMEM_LLM_MODEL is not set; cannot run LLM extraction. Unset --llm to use the offline extractor.');
    }
    const facts: string[] = [];
    for (const text of texts) {
      const res = await fetchFn(`${baseURL}/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          ...(apiKey ? { authorization: `Bearer ${apiKey}` } : {}),
        },
        body: JSON.stringify({
          model,
          temperature: 0,
          messages: [
            {
              role: 'system',
              content:
                'Extract atomic facts from the user text. Reply with ONLY a JSON array of short fact strings, no prose, no markdown fences.',
            },
            { role: 'user', content: text },
          ],
        }),
      });
      if (!res.ok) throw new Error(`LLM extraction request failed: HTTP ${res.status}`);
      const body = (await res.json()) as { choices?: Array<{ message?: { content?: unknown } }> };
      const content = body.choices?.[0]?.message?.content;
      const parsed = typeof content === 'string' ? parseFactArray(content) : null;
      if (parsed) facts.push(...parsed);
      else facts.push(...offlineExtract(text));
    }
    return [...new Set(facts.map((f) => f.trim()).filter((f) => f.length > 0))];
  };
}

function parseFactArray(content: string): string[] | null {
  const start = content.indexOf('[');
  const end = content.lastIndexOf(']');
  if (start < 0 || end <= start) return null;
  try {
    const parsed = JSON.parse(content.slice(start, end + 1)) as unknown;
    if (!Array.isArray(parsed)) return null;
    return parsed.filter((v): v is string => typeof v === 'string');
  } catch {
    return null;
  }
}
