import type { EmbeddingProvider, LocalEmbeddingConfig } from '../types.js';
import { normalizeVector, splitBatchEmbeddings, assertFiniteVector } from './shared.js';

/** Minimal structural view of the transformers.js surface used below. */
interface FeatureExtractionOutput { data: Float32Array }
type FeatureExtractor = (input: string[], options: { pooling: 'mean'; normalize: true }) => Promise<FeatureExtractionOutput>;
type TokenizerFn = (texts: string[], options: { padding: true; truncation: true }) => unknown;
type TextModelFn = (inputs: unknown) => Promise<{ text_embeds: { data: Float32Array } }>;
type ProcessorFn = (image: unknown) => Promise<unknown>;
type VisionModelFn = (inputs: unknown) => Promise<{ image_embeds: { data: Float32Array } }>;
interface Pretrained<T> {
  from_pretrained(model: string, options?: { device: string; dtype: string }): Promise<T>;
}
interface TransformersModule {
  pipeline(task: 'feature-extraction', model: string, options: { device: string; dtype: string }): Promise<FeatureExtractor>;
  AutoTokenizer: Pretrained<TokenizerFn>;
  AutoProcessor: Pretrained<ProcessorFn>;
  CLIPTextModelWithProjection: Pretrained<TextModelFn>;
  CLIPVisionModelWithProjection: Pretrained<VisionModelFn>;
  RawImage: { read(input: string | Blob): Promise<unknown> };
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
  private modelName: string;
  private device: string;
  private dtype: string;
  private extractorPromise: Promise<FeatureExtractor> | null = null;

  constructor(config: LocalEmbeddingConfig = {}) {
    this.modelName = config.modelName || 'onnx-community/embeddinggemma-300m-ONNX';
    this.device = config.device || 'cpu';
    this.dtype = config.dtype || 'q4';
    this.dimensions = config.dimensions ?? 768;
    if (!Number.isSafeInteger(this.dimensions) || this.dimensions < 1) {
      throw new RangeError('dimensions must be a positive integer');
    }
  }

  private getExtractor(): Promise<FeatureExtractor> {
    // Memoize the promise itself so concurrent first calls share one load.
    if (!this.extractorPromise) {
      this.extractorPromise = (async () => {
        const { pipeline } = await getTransformers();
        return pipeline('feature-extraction', this.modelName, {
          device: this.device,
          dtype: this.dtype,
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

  async embedImage(image: string | Buffer | Uint8Array): Promise<number[]> {
    throw new Error('LocalTextEmbeddingProvider does not support image embeddings. Use LocalCLIPEmbeddingProvider for multimodal memories.');
  }
}

export class LocalCLIPEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions: number;
  private modelId: string;
  private device: string;
  private dtype: string;
  private textInitPromise: Promise<{ tokenizer: TokenizerFn; textModel: TextModelFn }> | null = null;
  private visionInitPromise: Promise<{ processor: ProcessorFn; visionModel: VisionModelFn }> | null = null;

  constructor(config: LocalEmbeddingConfig = {}) {
    this.modelId = config.modelName || 'Xenova/clip-vit-base-patch16';
    this.device = config.device || 'cpu';
    this.dtype = config.dtype || 'fp32';
    this.dimensions = config.dimensions ?? 512;
    if (!Number.isSafeInteger(this.dimensions) || this.dimensions < 1) {
      throw new RangeError('dimensions must be a positive integer');
    }
  }

  private initTextModel(): Promise<{ tokenizer: TokenizerFn; textModel: TextModelFn }> {
    if (!this.textInitPromise) {
      this.textInitPromise = (async () => {
        const { AutoTokenizer, CLIPTextModelWithProjection } = await getTransformers();
        const tokenizer = await AutoTokenizer.from_pretrained(this.modelId);
        const textModel = await CLIPTextModelWithProjection.from_pretrained(this.modelId, {
          device: this.device,
          dtype: this.dtype,
        });
        return { tokenizer, textModel };
      })();
      this.textInitPromise.catch(() => { this.textInitPromise = null; });
    }
    return this.textInitPromise;
  }

  private initVisionModel(): Promise<{ processor: ProcessorFn; visionModel: VisionModelFn }> {
    if (!this.visionInitPromise) {
      this.visionInitPromise = (async () => {
        const { AutoProcessor, CLIPVisionModelWithProjection } = await getTransformers();
        const processor = await AutoProcessor.from_pretrained(this.modelId);
        const visionModel = await CLIPVisionModelWithProjection.from_pretrained(this.modelId, {
          device: this.device,
          dtype: this.dtype,
        });
        return { processor, visionModel };
      })();
      this.visionInitPromise.catch(() => { this.visionInitPromise = null; });
    }
    return this.visionInitPromise;
  }

  async embedText(text: string, context?: 'query' | 'passage'): Promise<number[]> {
    const embeddings = await this.embedTexts([text], context);
    return embeddings[0];
  }

  async embedTexts(texts: string[], context?: 'query' | 'passage'): Promise<number[][]> {
    if (texts.length === 0) return [];
    const { tokenizer, textModel } = await this.initTextModel();
    const textInputs = tokenizer(texts, { padding: true, truncation: true });
    const { text_embeds } = await textModel(textInputs);
    return splitBatchEmbeddings(text_embeds.data, this.dimensions, texts.length)
      .map((vector) => normalizeVector(vector));
  }

  async embedImage(imageInput: string | Buffer | Uint8Array): Promise<number[]> {
    const { processor, visionModel } = await this.initVisionModel();
    const { RawImage } = await getTransformers();

    let rawImage: unknown;
    if (typeof imageInput === 'string') {
      rawImage = await RawImage.read(imageInput);
    } else {
      rawImage = await RawImage.read(new Blob([imageInput]));
    }

    const imageInputs = await processor(rawImage);
    const { image_embeds } = await visionModel(imageInputs);
    return normalizeVector(image_embeds.data);
  }
}
