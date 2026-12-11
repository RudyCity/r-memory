import type { EmbeddingProvider } from '../core/types.js';
import { normalizeVector, assertFiniteVector } from './shared.js';

interface EmbeddingItem {
  index?: number;
  embedding?: number[];
}

interface EmbeddingsResponse {
  data?: EmbeddingItem[];
}

export interface OpenAIEmbeddingConfig {
  baseURL?: string;
  apiKey?: string;
  model?: string;
  dimensions?: number;
  /** Send the "dimensions" parameter in the request body (text-embedding-3 models). */
  sendDimensionsParam?: boolean;
  /** Per-request timeout in milliseconds (default: 30000; 0 disables). */
  timeoutMs?: number;
  /** Max inputs per HTTP request (default: 2048, the OpenAI limit). */
  maxBatchSize?: number;
  /** Injectable fetch implementation, primarily for tests. */
  fetchFn?: typeof fetch;
}

export class OpenAIEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions: number;
  readonly identity: string;
  readonly maxSeqLen: number;
  private baseURL: string;
  private apiKey: string;
  private model: string;
  private sendDimensionsParam: boolean;
  private timeoutMs: number;
  private maxBatchSize: number;
  private fetchFn: typeof fetch;

  constructor(config: OpenAIEmbeddingConfig = {}) {
    this.baseURL = (config.baseURL || 'https://api.openai.com/v1').replace(/\/$/, '');
    this.apiKey = config.apiKey || process.env.OPENAI_API_KEY || '';
    this.model = config.model || 'text-embedding-3-small';
    this.dimensions = config.dimensions || 1536;
    this.sendDimensionsParam = config.sendDimensionsParam !== false;
    this.timeoutMs = config.timeoutMs ?? 30000;
    this.maxBatchSize = config.maxBatchSize && config.maxBatchSize > 0 ? Math.floor(config.maxBatchSize) : 2048;
    this.fetchFn = config.fetchFn || fetch;
    this.identity = `openai-compatible:${this.baseURL}:${this.model}:${this.dimensions}:${this.sendDimensionsParam}`;
    this.maxSeqLen = this.model.includes('ada-002') ? 1536 : 8191;
  }

  async embedText(text: string, _context?: 'query' | 'passage'): Promise<number[]> {
    const [embedding] = await this.requestEmbeddings([text]);
    return embedding;
  }

  async embedTexts(texts: string[], _context?: 'query' | 'passage'): Promise<number[][]> {
    if (texts.length === 0) return [];
    return this.requestEmbeddings(texts);
  }

  async embedImage(_image: string | Buffer | Uint8Array): Promise<number[]> {
    throw new Error('OpenAIEmbeddingProvider does not support image embeddings natively. Please use LocalSiglipEmbeddingProvider or a custom multimodal provider for image data.');
  }

  private async requestEmbeddings(inputs: string[]): Promise<number[][]> {
    const results: number[][] = new Array(inputs.length);
    for (let start = 0; start < inputs.length; start += this.maxBatchSize) {
      const chunk = inputs.slice(start, start + this.maxBatchSize);
      const embeddings = await this.requestChunk(chunk);
      for (let i = 0; i < chunk.length; i++) results[start + i] = embeddings[i];
    }
    return results;
  }

  private async requestChunk(inputs: string[]): Promise<number[][]> {
    const body: Record<string, unknown> = { input: inputs, model: this.model };
    if (this.sendDimensionsParam && this.dimensions !== 1536 && this.model.includes('text-embedding-3')) {
      body.dimensions = this.dimensions;
    }

    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (this.apiKey) headers['Authorization'] = `Bearer ${this.apiKey}`;

    const controller = this.timeoutMs > 0 ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), this.timeoutMs) : null;
    let response: Response;
    try {
      response = await this.fetchFn(`${this.baseURL}/embeddings`, {
        method: 'POST',
        headers,
        body: JSON.stringify(body),
        signal: controller?.signal,
      });
    } catch (error) {
      if (controller?.signal.aborted) {
        throw new Error(`OpenAI embeddings request timed out after ${this.timeoutMs}ms`);
      }
      throw error;
    } finally {
      if (timer) clearTimeout(timer);
    }

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenAI API Error (${response.status}): ${errorText}`);
    }

    const resJson = (await response.json()) as EmbeddingsResponse;
    if (!resJson?.data || resJson.data.length !== inputs.length) {
      throw new Error(`Invalid response format from OpenAI embeddings API: expected ${inputs.length} embedding(s)`);
    }

    // Honour the returned index when present so ordering matches inputs.
    const ordered = resJson.data.every((item) => typeof item.index === 'number')
      ? [...resJson.data].sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
      : resJson.data;

    return ordered.map((item) => this.adjustEmbedding(item.embedding));
  }

  private adjustEmbedding(embedding: unknown): number[] {
    if (!Array.isArray(embedding) || embedding.length === 0) {
      throw new Error('Invalid response format from OpenAI embeddings API: missing embedding vector');
    }
    assertFiniteVector(embedding, 'remote embedding');
    if (embedding.length < this.dimensions) {
      throw new Error(
        `Embedding provider returned ${embedding.length} dimensions but ${this.dimensions} were configured; ` +
        'refusing to store a truncated vector. Check the model/dimensions configuration.'
      );
    }
    // Matryoshka-style truncation is only meaningful when the provider was
    // asked (or known) to return at least the configured size.
    if (embedding.length > this.dimensions) {
      return normalizeVector(embedding.slice(0, this.dimensions));
    }
    return embedding as number[];
  }
}
