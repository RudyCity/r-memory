/**
 * Optional HNSW approximate-nearest-neighbour index (usearch).
 *
 * The SQLite embedding BLOBs remain the source of truth; this index is a
 * rebuildable derivative keyed by memory rowid, persisted next to the
 * database file (`<dbPath>.<collection>.usearch`) and rebuilt from the
 * BLOBs whenever it is missing, corrupt, or the wrong size. When the
 * native module cannot be loaded, every operation degrades to the exact
 * vec0/JS paths — ANN is strictly opt-in via store/engine config.
 */

import { existsSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import type { AnnQuantization } from './types.js';

interface UsearchIndex {
  add(key: bigint | number, vector: Float32Array): void;
  remove(key: bigint | number | Array<bigint | number>): number | number[];
  search(query: Float32Array, count: number): { keys: Iterable<bigint | number>; distances: Iterable<number> };
  save(path: string): void;
  load(path: string): void;
  size(): number;
  // NOTE: the usearch JS binding exposes neither clear() nor dispose();
  // a discarded Index's native arena is only reclaimed by GC finalizers,
  // which runtimes may not run promptly. Rebuilds therefore reuse the
  // same native index (remove-all + re-add) instead of allocating a new
  // one per rebuild — allocating fresh leaked ~index-size per rebuild.
}

interface UsearchModule {
  Index: new (options: { dimensions: number; metric: 'cos'; quantization: AnnQuantization; efConstruction?: number }) => UsearchIndex;
}

/**
 * Lazily loaded usearch binding; null until `loadUsearchModule()`
 * resolves (and permanently null when unavailable). Loading is
 * deliberately NOT a top-level await: it deadlocks `bun build
 * --compile` binaries at startup and taxes every CLI invocation
 * (e.g. `--help`) with a native-module import it may not need.
 * Callers that need the binding await `loadUsearchModule()` first;
 * `AnnIndex.open` returns null while it is still null.
 */
export let usearchModule: UsearchModule | null = null;
let usearchLoadPromise: Promise<UsearchModule | null> | null = null;

export function loadUsearchModule(): Promise<UsearchModule | null> {
  usearchLoadPromise ??= import('usearch')
    .then((m) => {
      usearchModule = m as unknown as UsearchModule;
      return usearchModule;
    })
    .catch(() => {
      usearchModule = null;
      return null;
    });
  return usearchLoadPromise;
}

export interface AnnSearchHit {
  rowid: bigint;
  distance: number;
}

interface AnnMeta {
  version: 1;
  dimensions: number;
  quantization: string;
  size: number;
  /** SQLite data_version at save time (foreign-write detector); null when unknown. */
  dataVersion: number | null;
}

export class AnnIndex {
  private index: UsearchIndex | null = null;
  private dirty = 0;
  private readonly saveEveryOps: number;
  private loadedVersion: number | null = null;
  /**
   * Keys currently in the native index, when known. Tracked so rebuilds
   * and clears can empty the SAME native index via remove() instead of
   * allocating a fresh one (the binding has no dispose/clear, and a
   * discarded index's arena is only reclaimed by GC finalizers).
   * Unknown after loading from disk (keys are not persisted separately);
   * the first rebuild then falls back to a fresh index and starts
   * tracking.
   */
  private keys = new Set<bigint>();
  private keysKnown = false;

  private constructor(
    readonly dimensions: number,
    private readonly filePath: string | null,
    private readonly dataVersionProvider: (() => number) | null,
    private readonly quantization: AnnQuantization = 'i8',
    saveEveryOps = 16384,
  ) {
    this.saveEveryOps = saveEveryOps;
  }

  private metaPath(): string | null {
    return this.filePath ? `${this.filePath}.meta.json` : null;
  }

  private readMeta(): AnnMeta | null {
    const metaPath = this.metaPath();
    if (!metaPath || !existsSync(metaPath)) return null;
    try {
      const parsed = JSON.parse(readFileSync(metaPath, 'utf8')) as AnnMeta;
      return parsed && parsed.version === 1 ? parsed : null;
    } catch {
      return null;
    }
  }

  /**
   * Opens (or rebuilds) the index for a collection. `loadAll` supplies
   * every stored embedding rowid+vector for rebuilds. Any failure to
   * load the native module or a corrupt/mismatched file falls back to a
   * fresh rebuild; total failure returns null (exact paths take over).
   */
  static open(options: {
    dimensions: number;
    filePath: string | null;
    /** Streams every stored embedding row (bounded peak memory on rebuilds). */
    loadAll: () => Iterable<{ rowid: bigint; vector: Float32Array }>;
    expectedCount: number;
    readOnly?: boolean;
    /** SQLite data_version probe; enables cross-connection staleness detection. */
    dataVersion?: () => number;
    /** Vector quantization for the index (default: 'i8'). */
    quantization?: AnnQuantization;
  }): AnnIndex | null {
    const module = usearchModule;
    if (!module) return null;
    const quantization = options.quantization ?? 'i8';
    const ann = new AnnIndex(options.dimensions, options.filePath, options.dataVersion ?? null, quantization);
    try {
      let loaded = false;
      if (options.readOnly && !options.filePath) return null;
      if (options.filePath && existsSync(options.filePath)) {
        // Sanity-guard before handing bytes to the native loader: tiny or
        // implausibly large files are treated as corrupt and rebuilt,
        // never parsed natively (a garbage file must not crash the host).
        let plausible = false;
        try {
          const size = statSync(options.filePath).size;
          const maxBytes = options.expectedCount * (options.dimensions + 1024) + 1_000_000;
          plausible = size >= 256 && size <= maxBytes;
        } catch {
          plausible = false;
        }
        if (plausible && options.dataVersion) {
          // Sidecar must agree with the live database: same shape, same
          // entry count, and no foreign writes since the index was saved.
          const meta = ann.readMeta();
          plausible =
            meta !== null &&
            meta.dimensions === options.dimensions &&
            meta.quantization === quantization &&
            meta.size === options.expectedCount &&
            meta.dataVersion === options.dataVersion();
        }
        if (plausible) {
        try {
          const candidate = new module.Index({ dimensions: options.dimensions, metric: 'cos', quantization, efConstruction: 128 });
          candidate.load(options.filePath);
          if (candidate.size() === options.expectedCount) {
            ann.index = candidate;
            loaded = true;
          }
        } catch {
          loaded = false;
        }
        }
      }
      if (!loaded) {
        if (options.readOnly) return null;
        const fresh = new module.Index({ dimensions: options.dimensions, metric: 'cos', quantization, efConstruction: 128 });
        for (const row of options.loadAll()) {
          fresh.add(row.rowid, row.vector);
          ann.keys.add(row.rowid);
        }
        ann.keysKnown = true;
        ann.index = fresh;
        ann.dirty = 1;
        ann.flush(true);
      }
      ann.loadedVersion = options.dataVersion?.() ?? null;
      return ann;
    } catch {
      return null;
    }
  }

  get size(): number {
    return this.index?.size() ?? 0;
  }

  /** True when another connection committed writes since this index was loaded/built. */
  isStale(): boolean {
    return (
      this.dataVersionProvider !== null &&
      this.loadedVersion !== null &&
      this.dataVersionProvider() !== this.loadedVersion
    );
  }

  /** Removes many keys from the native index (batched; the binding accepts key arrays). */
  private removeKeys(keys: bigint[]): void {
    if (!this.index || keys.length === 0) return;
    for (let i = 0; i < keys.length; i += 8192) {
      try {
        this.index.remove(keys.slice(i, i + 8192));
      } catch {
        /* best effort: missing keys are fine */
      }
    }
  }

  /**
   * Rebuilds the in-memory index from stored rows and persists it.
   * Reuses the existing native index (remove-all + re-add) when its keys
   * are tracked: allocating a fresh Index per rebuild leaked roughly
   * one index-size of native memory each time, because the usearch JS
   * binding offers no dispose/clear to release the discarded index.
   */
  rebuild(rows: Iterable<{ rowid: bigint; vector: Float32Array }>): void {
    if (!usearchModule || !this.index) return;
    if (this.keysKnown) {
      this.removeKeys([...this.keys]);
      this.keys.clear();
      for (const row of rows) {
        this.index.add(row.rowid, row.vector);
        this.keys.add(row.rowid);
      }
    } else {
      const fresh = new usearchModule.Index({ dimensions: this.dimensions, metric: 'cos', quantization: this.quantization, efConstruction: 128 });
      const keys = new Set<bigint>();
      for (const row of rows) {
        fresh.add(row.rowid, row.vector);
        keys.add(row.rowid);
      }
      this.index = fresh;
      this.keys = keys;
      this.keysKnown = true;
    }
    this.dirty = 1;
    this.loadedVersion = this.dataVersionProvider?.() ?? null;
    this.flush(true);
  }

  add(rowid: bigint, vector: Float32Array): void {
    if (!this.index) return;
    try {
      this.index.remove(rowid);
    } catch {
      /* not present yet */
    }
    this.index.add(rowid, vector);
    if (this.keysKnown) this.keys.add(rowid);
    this.markDirty();
  }

  remove(rowid: bigint): void {
    if (!this.index) return;
    try {
      const result = this.index.remove(rowid);
      const removed = Array.isArray(result) ? result.reduce((sum, n) => sum + n, 0) : result;
      if (removed > 0) {
        this.markDirty();
        if (this.keysKnown) this.keys.delete(rowid);
      }
    } catch {
      /* absent */
    }
  }

  clear(): void {
    if (!this.index) return;
    if (this.keysKnown) {
      this.removeKeys([...this.keys]);
      this.keys.clear();
    } else if (usearchModule) {
      // Keys unknown (loaded from disk): no way to empty in place, so
      // swap in a fresh empty index (a rare path; one arena per clear).
      this.index = new usearchModule.Index({ dimensions: this.dimensions, metric: 'cos', quantization: this.quantization, efConstruction: 128 });
      this.keys = new Set();
      this.keysKnown = true;
    }
    this.markDirty();
    this.flush(true);
  }

  search(query: Float32Array, count: number): AnnSearchHit[] {
    if (!this.index || this.index.size() === 0 || count < 1) return [];
    const result = this.index.search(query, count);
    const keys = [...result.keys];
    const distances = [...result.distances];
    return keys.map((key, i) => ({ rowid: BigInt(key), distance: distances[i] ?? 1 }));
  }

  private markDirty(): void {
    this.dirty++;
    if (this.dirty >= this.saveEveryOps) this.flush(false);
  }

  /** Persists the index atomically (tmp + rename). No-op without a file path. */
  flush(force: boolean): void {
    if (!this.index || !this.filePath) return;
    if (!force && this.dirty === 0) return;
    const tmp = `${this.filePath}.tmp`;
    try {
      this.index.save(tmp);
      renameSync(tmp, this.filePath);
      this.dirty = 0;
      this.loadedVersion = this.dataVersionProvider?.() ?? this.loadedVersion;
      const metaPath = this.metaPath();
      if (metaPath) {
        const meta: AnnMeta = {
          version: 1,
          dimensions: this.dimensions,
          quantization: this.quantization,
          size: this.index.size(),
          dataVersion: this.loadedVersion,
        };
        const metaTmp = `${metaPath}.tmp`;
        writeFileSync(metaTmp, JSON.stringify(meta), 'utf8');
        renameSync(metaTmp, metaPath);
      }
    } catch {
      try {
        unlinkSync(tmp);
      } catch {
        /* best effort */
      }
    }
  }
}
