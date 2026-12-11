import type { EmbeddingProvider, LocalEmbeddingConfig } from '../core/types.js';
import { normalizeVector, splitBatchEmbeddings, assertFiniteVector } from './shared.js';

/** Minimal structural view of the transformers.js surface used below. */
interface FeatureExtractionOutput { data: Float32Array }
type FeatureExtractor = (input: string[], options: { pooling: 'mean'; normalize: true }) => Promise<FeatureExtractionOutput>;
type TokenizerFn = (
  texts: string[],
  options: { padding: boolean | 'max_length'; truncation: boolean }
) => { input_ids: unknown; attention_mask: unknown };
type ProcessorFn = (image: unknown) => Promise<{ pixel_values: unknown }>;
interface SiglipOutputs {
  text_embeds: { data: Float32Array };
  image_embeds: { data: Float32Array };
}
type SiglipModelFn = (inputs: {
  input_ids: unknown;
  attention_mask: unknown;
  pixel_values: unknown;
}) => Promise<SiglipOutputs>;
interface Pretrained<T> {
  from_pretrained(model: string, options?: { device: string; dtype: string }): Promise<T>;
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

  async embedTexts(texts: string[], context: 'query' | 'passage' = 'passage'): Promise<number[][]> {
    if (texts.length === 0) return [];
    const extractor = await this.getExtractor();
    const output = await extractor(this.withPrefix(texts, context), {
      pooling: 'mean',
      normalize: true,
    });
    const results = splitBatchEmbeddings(output.data, this.dimensions, texts.length);
    results.forEach((r) => assertFiniteVector(r, 'local text embedding'));
    return results;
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
  private initPromise: Promise<SiglipRuntime> | null = null;

  constructor(config: LocalEmbeddingConfig = {}) {
    this.modelId = config.modelName || 'Xenova/siglip-base-patch16-224';
    this.device = config.device || 'cpu';
    this.dtype = config.dtype || 'fp32';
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
    const { tokenizer, model, dummyPixelValues } = await this.init();
    const inputs = tokenizer(texts, { padding: 'max_length', truncation: true });
    const out = await model({
      input_ids: inputs.input_ids,
      attention_mask: inputs.attention_mask,
      pixel_values: dummyPixelValues,
    });
    const results = splitBatchEmbeddings(out.text_embeds.data, this.dimensions, texts.length)
      .map((vector) => normalizeVector(vector));
    results.forEach((r) => assertFiniteVector(r, 'local image-provider text embedding'));
    return results;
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
    const out = await model({
      input_ids: dummyTextInputs.input_ids,
      attention_mask: dummyTextInputs.attention_mask,
      pixel_values,
    });
    assertFiniteVector(out.image_embeds.data, 'local image embedding');
    return normalizeVector(out.image_embeds.data);
  }
}
