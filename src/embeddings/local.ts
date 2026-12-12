import type { EmbeddingProvider, LocalEmbeddingConfig } from '../core/types.js';
import { normalizeVector, splitBatchEmbeddings, assertFiniteVector } from './shared.js';

/** Minimal structural view of the transformers.js surface used below. */
interface DisposableTensor {
  data: Float32Array;
  dims?: number[];
  /** Frees the underlying ONNX tensor (native heap / GPU buffer). */
  dispose?: () => void;
}
interface FeatureExtractionOutput extends DisposableTensor {}
type FeatureExtractorModel = (inputs: Record<string, unknown>) => Promise<Record<string, unknown>>;
type FeatureExtractor = ((
  input: string[],
  options: { pooling: 'mean'; normalize: true },
) => Promise<FeatureExtractionOutput>) & {
  dispose?: () => Promise<void>;
  /** The pipeline's model/tokenizer, exposed so callers can run inference directly and dispose every intermediate tensor. */
  model?: FeatureExtractorModel;
  tokenizer?: (
    texts: string[],
    options: { padding: boolean | 'max_length'; truncation: boolean },
  ) => Record<string, DisposableTensor>;
};
type TokenizerFn = (
  texts: string[],
  options: { padding: boolean | 'max_length'; truncation: boolean }
) => { input_ids: DisposableTensor; attention_mask: DisposableTensor };
type ProcessorFn = (image: unknown) => Promise<{ pixel_values: DisposableTensor }>;
interface SiglipOutputs {
  text_embeds: DisposableTensor;
  image_embeds: DisposableTensor;
}
type SiglipModelFn = ((inputs: {
  input_ids: unknown;
  attention_mask: unknown;
  pixel_values: unknown;
}) => Promise<SiglipOutputs>) & { dispose?: () => Promise<unknown[]> };
interface Pretrained<T> {
  from_pretrained(model: string, options?: { device: string; dtype: string; session_options?: Record<string, unknown> }): Promise<T>;
}

/**
 * Max texts per ONNX session run. Document ingest and embedPending can
 * hand us thousands of texts at once; a single run would allocate a
 * batch×seq×hidden tensor of many GB (an apparent OOM/leak). Sub-batching
 * bounds the peak to one batch's activations.
 */
const MAX_EMBED_BATCH = 32;

/** Best-effort tensor release: dispose errors (e.g. double-dispose) never fail an embed. */
function disposeTensor(tensor: unknown): void {
  try {
    const dispose = (tensor as { dispose?: unknown } | null | undefined)?.dispose;
    if (typeof dispose === 'function') dispose.call(tensor);
  } catch {
    /* already released */
  }
}

/** Disposes every tensor reachable from a model/tokenizer IO object (values or nested groups). */
function disposeDeep(value: unknown, seen = new Set<object>()): void {
  if (!value || typeof value !== 'object' || seen.has(value)) return;
  seen.add(value);
  const disp = (value as { dispose?: unknown }).dispose;
  if (typeof disp === 'function') {
    disposeTensor(value);
    return;
  }
  if (Array.isArray(value)) {
    for (const entry of value) disposeDeep(entry, seen);
  } else {
    for (const entry of Object.values(value as Record<string, unknown>)) disposeDeep(entry, seen);
  }
}
interface TransformersModule {
  pipeline(
    task: 'feature-extraction',
    model: string,
    options: { device: string; dtype: string; session_options?: Record<string, unknown> },
  ): Promise<FeatureExtractor>;
  AutoTokenizer: Pretrained<TokenizerFn>;
  AutoProcessor: Pretrained<ProcessorFn>;
  SiglipModel: Pretrained<SiglipModelFn>;
  RawImage: {
    read(input: string | Blob): Promise<unknown>;
    create?(width: number, height: number): Promise<unknown>;
    new (data: Float32Array, width: number, height: number, channels: number): unknown;
  };
}

// Loaded on first use so text-only consumers never pay the import cost.
let transformersModule: TransformersModule | null = null;

async function getTransformers(): Promise<TransformersModule> {
  if (!transformersModule) {
    transformersModule = (await import('@huggingface/transformers')) as unknown as TransformersModule;
  }
  return transformersModule;
}

/** E5-family models (small/base/large, multilingual or not) require a prefix. */
function needsE5Prefix(modelName: string): boolean {
  return /e5/i.test(modelName);
}

export class LocalTextEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions: number;
  readonly identity: string;
  /** EmbeddingGemma accepts 2048 tokens. */
  readonly maxSeqLen = 2048;
  private modelName: string;
  private device: string;
  private dtype: string;
  private threads?: number;
  private extractorPromise: Promise<FeatureExtractor> | null = null;

  constructor(config: LocalEmbeddingConfig = {}) {
    this.modelName = config.modelName || 'onnx-community/embeddinggemma-300m-ONNX';
    this.device = config.device || 'cpu';
    this.dtype = config.dtype || 'q4';
    if (config.threads !== undefined) {
      if (!Number.isSafeInteger(config.threads) || config.threads < 1) {
        throw new RangeError('threads must be a positive integer');
      }
      this.threads = config.threads;
    }
    this.dimensions = config.dimensions ?? 768;
    if (!Number.isSafeInteger(this.dimensions) || this.dimensions < 1) {
      throw new RangeError('dimensions must be a positive integer');
    }
    this.identity = `local-text:${this.modelName}:${this.device}:${this.dtype}:${this.dimensions}`;
  }

  private getExtractor(): Promise<FeatureExtractor> {
    // Memoize the promise itself so concurrent first calls share one load.
    if (!this.extractorPromise) {
      this.extractorPromise = (async () => {
        const { pipeline } = await getTransformers();
        return pipeline('feature-extraction', this.modelName, {
          device: this.device,
          dtype: this.dtype,
          ...(this.threads !== undefined
            ? { session_options: { intraOpNumThreads: this.threads, interOpNumThreads: 1 } }
            : {}),
        });
      })();
      // A failed load must not poison later calls.
      this.extractorPromise.catch(() => { this.extractorPromise = null; });
    }
    return this.extractorPromise;
  }

  private withPrefix(texts: string[], context: 'query' | 'passage'): string[] {
    return needsE5Prefix(this.modelName) ? texts.map((t) => `${context}: ${t}`) : texts;
  }

  async embedText(text: string, context: 'query' | 'passage' = 'passage'): Promise<number[]> {
    const embeddings = await this.embedTexts([text], context);
    return embeddings[0];
  }

  /**
   * Direct tokenizer→model inference with JS-side mean pooling.
   *
   * The pipeline's `_call` never disposes its intermediate tensors
   * (tokenizer inputs, `last_hidden_state`, the pooled tensor), each of
   * which is a native/GPU allocation retained by the runtime — measured
   * at ~4 MB per long text, growing linearly for the life of the
   * process. Owning the inference here lets us dispose every tensor.
   * Returns null when the pipeline object does not expose model/tokenizer
   * or the output shape is unexpected, so the caller can fall back to
   * the pipeline call.
   */
  private async embedTextsDirect(
    extractor: FeatureExtractor,
    texts: string[],
    context: 'query' | 'passage',
  ): Promise<number[][] | null> {
    const { model, tokenizer } = extractor;
    if (!model || !tokenizer) return null;
    const inputs = tokenizer(this.withPrefix(texts, context), { padding: true, truncation: true });
    let outputs: Record<string, unknown> | null = null;
    try {
      outputs = await model(inputs);
      const hidden = (outputs.last_hidden_state ?? outputs.logits ?? outputs.token_embeddings) as DisposableTensor | undefined;
      const mask = inputs.attention_mask;
      if (!hidden?.data || !hidden.dims || hidden.dims.length !== 3 || !mask?.data) return null;
      const [batch, seq, hiddenSize] = hidden.dims;
      if (batch !== texts.length) return null;
      if (hiddenSize !== this.dimensions) {
        throw new Error(
          `Embedding model returned ${hiddenSize} dimensions per token; expected ${this.dimensions}. ` +
          'The configured model dimensions do not match this provider.',
        );
      }
      const data = hidden.data;
      const maskData = mask.data as ArrayLike<number | bigint>;
      const results: number[][] = new Array<number[]>(batch);
      for (let b = 0; b < batch; b++) {
        const pooled = new Array<number>(hiddenSize).fill(0);
        let count = 0;
        for (let t = 0; t < seq; t++) {
          const attn = Number(maskData[b * seq + t]);
          if (attn === 0) continue;
          count += attn;
          const base = (b * seq + t) * hiddenSize;
          for (let h = 0; h < hiddenSize; h++) pooled[h] += data[base + h] * attn;
        }
        for (let h = 0; h < hiddenSize; h++) pooled[h] /= count;
        results[b] = normalizeVector(pooled);
      }
      results.forEach((r) => assertFiniteVector(r, 'local text embedding'));
      return results;
    } finally {
      if (outputs) disposeDeep(outputs);
      disposeDeep(inputs);
    }
  }

  async embedTexts(texts: string[], context: 'query' | 'passage' = 'passage'): Promise<number[][]> {
    if (texts.length === 0) return [];
    if (texts.length > MAX_EMBED_BATCH) {
      const out: number[][] = new Array<number[]>(texts.length);
      for (let start = 0; start < texts.length; start += MAX_EMBED_BATCH) {
        const part = await this.embedTexts(texts.slice(start, start + MAX_EMBED_BATCH), context);
        for (let i = 0; i < part.length; i++) out[start + i] = part[i];
      }
      return out;
    }
    const extractor = await this.getExtractor();
    const direct = await this.embedTextsDirect(extractor, texts, context);
    if (direct) return direct;
    const output = await extractor(this.withPrefix(texts, context), {
      pooling: 'mean',
      normalize: true,
    });
    try {
      const results = splitBatchEmbeddings(output.data, this.dimensions, texts.length);
      results.forEach((r) => assertFiniteVector(r, 'local text embedding'));
      return results;
    } finally {
      // The ONNX output tensor holds native (or GPU) memory until disposed;
      // without this every embed leaks until GC finalizes it.
      disposeTensor(output);
    }
  }

  /**
   * Releases the ONNX session (weights, thread pools, GPU buffers).
   * The next embed reloads the model lazily, so a disposed provider
   * stays usable. Safe to call when no model was ever loaded.
   */
  async dispose(): Promise<void> {
    const pending = this.extractorPromise;
    this.extractorPromise = null;
    if (!pending) return;
    try {
      const extractor = await pending;
      await extractor.dispose?.();
    } catch {
      /* load failed or already disposed: nothing to release */
    }
  }

  async embedImage(_image: string | Buffer | Uint8Array): Promise<number[]> {
    throw new Error('LocalTextEmbeddingProvider does not support image embeddings. Use LocalSiglipEmbeddingProvider for multimodal memories.');
  }
}

interface SiglipRuntime {
  tokenizer: TokenizerFn;
  processor: ProcessorFn;
  model: SiglipModelFn;
  dummyPixelValues: unknown;
  dummyTextInputs: { input_ids: unknown; attention_mask: unknown };
  RawImage: TransformersModule['RawImage'];
}

export class LocalSiglipEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions: number;
  readonly identity: string;
  /** SigLIP text tower truncates at 64 tokens. */
  readonly maxSeqLen = 64;
  private modelId: string;
  private device: string;
  private dtype: string;
  private threads?: number;
  private initPromise: Promise<SiglipRuntime> | null = null;

  constructor(config: LocalEmbeddingConfig = {}) {
    this.modelId = config.modelName || 'Xenova/siglip-base-patch16-224';
    this.device = config.device || 'cpu';
    this.dtype = config.dtype || 'fp32';
    if (config.threads !== undefined) {
      if (!Number.isSafeInteger(config.threads) || config.threads < 1) {
        throw new RangeError('threads must be a positive integer');
      }
      this.threads = config.threads;
    }
    this.dimensions = config.dimensions ?? 768;
    if (!Number.isSafeInteger(this.dimensions) || this.dimensions < 1) {
      throw new RangeError('dimensions must be a positive integer');
    }
    this.identity = `local-image:${this.modelId}:${this.device}:${this.dtype}:${this.dimensions}`;
  }

  private init(): Promise<SiglipRuntime> {
    if (!this.initPromise) {
      this.initPromise = (async () => {
        const { AutoTokenizer, AutoProcessor, SiglipModel, RawImage } = await getTransformers();
        const tokenizer = await AutoTokenizer.from_pretrained(this.modelId);
        const processor = await AutoProcessor.from_pretrained(this.modelId);
        const model = await SiglipModel.from_pretrained(this.modelId, {
          device: this.device,
          dtype: this.dtype,
          ...(this.threads !== undefined
            ? { session_options: { intraOpNumThreads: this.threads, interOpNumThreads: 1 } }
            : {}),
        });
        // SiglipModel requires both towers in every call in this runtime,
        // so cache dummy counterpart inputs for single-modality embeds.
        const dummyImage = typeof RawImage.create === 'function'
          ? await RawImage.create(224, 224)
          : new RawImage(new Float32Array(224 * 224 * 3), 224, 224, 3);
        const { pixel_values: dummyPixelValues } = await processor(dummyImage);
        const dummyTextInputs = tokenizer(['image'], { padding: 'max_length', truncation: true });
        return { tokenizer, processor, model, dummyPixelValues, dummyTextInputs, RawImage };
      })();
      this.initPromise.catch(() => { this.initPromise = null; });
    }
    return this.initPromise;
  }

  async embedText(text: string, context?: 'query' | 'passage'): Promise<number[]> {
    const embeddings = await this.embedTexts([text], context);
    return embeddings[0];
  }

  async embedTexts(texts: string[], _context?: 'query' | 'passage'): Promise<number[][]> {
    if (texts.length === 0) return [];
    if (texts.length > MAX_EMBED_BATCH) {
      const out: number[][] = new Array<number[]>(texts.length);
      for (let start = 0; start < texts.length; start += MAX_EMBED_BATCH) {
        const part = await this.embedTexts(texts.slice(start, start + MAX_EMBED_BATCH), _context);
        for (let i = 0; i < part.length; i++) out[start + i] = part[i];
      }
      return out;
    }
    const { tokenizer, model, dummyPixelValues } = await this.init();
    const inputs = tokenizer(texts, { padding: 'max_length', truncation: true });
    let out: SiglipOutputs | null = null;
    try {
      out = await model({
        input_ids: inputs.input_ids,
        attention_mask: inputs.attention_mask,
        // dummyPixelValues is cached and reused across calls: never dispose it.
        pixel_values: dummyPixelValues,
      });
      const results = splitBatchEmbeddings(out.text_embeds.data, this.dimensions, texts.length)
        .map((vector) => normalizeVector(vector));
      results.forEach((r) => assertFiniteVector(r, 'local image-provider text embedding'));
      return results;
    } finally {
      if (out) {
        disposeTensor(out.text_embeds);
        disposeTensor(out.image_embeds);
      }
      disposeTensor(inputs.input_ids);
      disposeTensor(inputs.attention_mask);
    }
  }

  async embedImage(imageInput: string | Buffer | Uint8Array): Promise<number[]> {
    const { processor, model, dummyTextInputs, RawImage } = await this.init();
    let rawImage: unknown;
    if (typeof imageInput === 'string') {
      rawImage = await RawImage.read(imageInput);
    } else {
      rawImage = await RawImage.read(new Blob([imageInput]));
    }
    const { pixel_values } = await processor(rawImage);
    let out: SiglipOutputs | null = null;
    try {
      out = await model({
        // dummyTextInputs is cached and reused across calls: never dispose it.
        input_ids: dummyTextInputs.input_ids,
        attention_mask: dummyTextInputs.attention_mask,
        pixel_values,
      });
      assertFiniteVector(out.image_embeds.data, 'local image embedding');
      return normalizeVector(out.image_embeds.data);
    } finally {
      if (out) {
        disposeTensor(out.image_embeds);
        disposeTensor(out.text_embeds);
      }
      disposeTensor(pixel_values);
    }
  }

  /**
   * Releases the SigLIP ONNX sessions (weights, thread pools, GPU
   * buffers) and the cached dummy counterpart inputs. The next embed
   * reloads lazily; safe to call when nothing was ever loaded.
   */
  async dispose(): Promise<void> {
    const pending = this.initPromise;
    this.initPromise = null;
    if (!pending) return;
    let runtime: SiglipRuntime | null = null;
    try {
      runtime = await pending;
    } catch {
      return;
    }
    disposeTensor(runtime.dummyPixelValues);
    disposeTensor(runtime.dummyTextInputs.input_ids);
    disposeTensor(runtime.dummyTextInputs.attention_mask);
    try {
      await runtime.model.dispose?.();
    } catch {
      /* already disposed */
    }
  }
}
