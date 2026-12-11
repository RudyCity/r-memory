import { describe, expect, it } from 'bun:test';
import { LocalSiglipEmbeddingProvider, LocalTextEmbeddingProvider, OpenAIEmbeddingProvider } from '../src/index.js';

describe('OpenAIEmbeddingProvider', () => {
  it('orders batched results by returned index', async () => {
    const provider = new OpenAIEmbeddingProvider({
      dimensions: 3,
      fetchFn: async () =>
        new Response(
          JSON.stringify({
            data: [
              { index: 1, embedding: [0, 1, 0] },
              { index: 0, embedding: [1, 0, 0] },
            ],
          }),
          { status: 200 },
        ),
    });
    const result = await provider.embedTexts(['first', 'second']);
    expect(result).toEqual([
      [1, 0, 0],
      [0, 1, 0],
    ]);
  });

  it('truncates and normalizes over-long vectors, rejects short ones', async () => {
    const longProvider = new OpenAIEmbeddingProvider({
      dimensions: 2,
      fetchFn: async () =>
        new Response(JSON.stringify({ data: [{ index: 0, embedding: [3, 4, 999] }] }), { status: 200 }),
    });
    expect(await longProvider.embedText('x')).toEqual([0.6, 0.8]);

    const shortProvider = new OpenAIEmbeddingProvider({
      dimensions: 3,
      fetchFn: async () => new Response(JSON.stringify({ data: [{ index: 0, embedding: [1, 0] }] }), { status: 200 }),
    });
    await expect(shortProvider.embedText('x')).rejects.toThrow(/refusing to store a truncated vector/);
  });

  it('times out a hanging request', async () => {
    const provider = new OpenAIEmbeddingProvider({
      dimensions: 2,
      timeoutMs: 20,
      fetchFn: (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new Error('aborted')));
        }),
    });
    await expect(provider.embedText('x')).rejects.toThrow(/timed out/);
  });

  it('surfaces non-2xx responses with status and body', async () => {
    const provider = new OpenAIEmbeddingProvider({
      dimensions: 2,
      fetchFn: async () => new Response('rate limited, slow down', { status: 429 }),
    });
    await expect(provider.embedText('x')).rejects.toThrow(/OpenAI API Error \(429\): rate limited/);
  });

  it('rejects malformed success payloads', async () => {
    const provider = new OpenAIEmbeddingProvider({
      dimensions: 2,
      fetchFn: async () => new Response(JSON.stringify({ data: [] }), { status: 200 }),
    });
    await expect(provider.embedText('x')).rejects.toThrow(/expected 1 embedding/);
  });

  it('rejects image embedding with a pointer to the multimodal provider', async () => {
    const provider = new OpenAIEmbeddingProvider({ dimensions: 2 });
    await expect(provider.embedImage('x.png')).rejects.toThrow(/LocalSiglipEmbeddingProvider/);
  });
});

describe('local provider defaults', () => {
  it('text provider defaults to 768 dimensions and rejects images without loading a model', async () => {
    const provider = new LocalTextEmbeddingProvider();
    expect(provider.dimensions).toBe(768);
    await expect(provider.embedImage('x.png')).rejects.toThrow(/LocalSiglipEmbeddingProvider/);
  });

  it('image provider defaults to 768 dimensions', () => {
    expect(new LocalSiglipEmbeddingProvider().dimensions).toBe(768);
  });
});
