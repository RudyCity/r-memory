import type { EmbeddingProvider, LocalEmbeddingConfig } from '../types.js';
import { normalizeVector, splitBatchEmbeddings, assertFiniteVector } from './shared.js';

// Lazy load transformers.js to avoid loading it if only remote providers are used
let transformersModule: any = null;

async function getTransformers() {
  if (!transformersModule) {
    transformersModule = await import('@huggingface/transformers');
  }
  return transformersModule;
}

/** E5-family models (small/base/large, multilingual or not) require a prefix. */
function needsE5Prefix(modelName: string): boolean {
  return /e5/i.test(modelName);
}

export class LocalTextEmbeddingProvider implements EmbeddingProvider {
  readonly dimensions = 384;
  private modelName: string;
  private device: string;
  private dtype: string;
  private extractorPromise: Promise<any> | null = null;

  constructor(config: LocalEmbeddingConfig = {}) {
    this.modelName = config.modelName || 'Xenova/multilingual-e5-small';
    this.device = config.device || 'cpu';
    this.dtype = config.dtype || 'fp32';
  }

  private getExtractor(): Promise<any> {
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
  readonly dimensions = 512;
  private modelId: string;
  private device: string;
  private dtype: string;
  private textInitPromise: Promise<void> | null = null;
  private visionInitPromise: Promise<void> | null = null;
  private tokenizer: any = null;
  private textModel: any = null;
  private processor: any = null;
  private visionModel: any = null;

  constructor(config: LocalEmbeddingConfig = {}) {
    this.modelId = config.modelName || 'Xenova/clip-vit-base-patch32';
    this.device = config.device || 'cpu';
    this.dtype = config.dtype || 'fp32';
  }

  private initTextModel(): Promise<void> {
    if (!this.textInitPromise) {
      this.textInitPromise = (async () => {
        const { AutoTokenizer, CLIPTextModelWithProjection } = await getTransformers();
        this.tokenizer = await AutoTokenizer.from_pretrained(this.modelId);
        this.textModel = await CLIPTextModelWithProjection.from_pretrained(this.modelId, {
          device: this.device,
          dtype: this.dtype,
        });
      })();
      this.textInitPromise.catch(() => { this.textInitPromise = null; });
    }
    return this.textInitPromise;
  }

  private initVisionModel(): Promise<void> {
    if (!this.visionInitPromise) {
      this.visionInitPromise = (async () => {
        const { AutoProcessor, CLIPVisionModelWithProjection } = await getTransformers();
        this.processor = await AutoProcessor.from_pretrained(this.modelId);
        this.visionModel = await CLIPVisionModelWithProjection.from_pretrained(this.modelId, {
          device: this.device,
          dtype: this.dtype,
        });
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
    await this.initTextModel();
    const textInputs = this.tokenizer(texts, { padding: true, truncation: true });
    const { text_embeds } = await this.textModel(textInputs);
    return splitBatchEmbeddings(text_embeds.data, this.dimensions, texts.length)
      .map((vector) => normalizeVector(vector));
  }

  async embedImage(imageInput: string | Buffer | Uint8Array): Promise<number[]> {
    await this.initVisionModel();
    const { RawImage } = await getTransformers();

    let rawImage;
    if (typeof imageInput === 'string') {
      rawImage = await RawImage.read(imageInput);
    } else {
      const blob = new Blob([imageInput]);
      rawImage = await RawImage.read(blob as any);
    }

    const imageInputs = await this.processor(rawImage);
    const { image_embeds } = await this.visionModel(imageInputs);
    return normalizeVector(Array.from(image_embeds.data) as number[]);
  }
}
