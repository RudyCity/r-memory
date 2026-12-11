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

import { existsSync, renameSync, statSync, unlinkSync } from 'node:fs';

interface UsearchIndex {
  add(key: bigint | number, vector: Float32Array): void;
  remove(key: bigint | number): number;
  search(query: Float32Array, count: number): { keys: Iterable<bigint | number>; distances: Iterable<number> };
  save(path: string): void;
  load(path: string): void;
  size(): number;
  clear(): void;
}

interface UsearchModule {
  Index: new (options: { dimensions: number; metric: 'cos'; quantization: 'i8'; efConstruction?: number }) => UsearchIndex;
}

/** Loaded once at module init (top-level await, same pattern as the SQLite driver); null when unavailable. */
export const usearchModule: UsearchModule | null = await import('usearch')
  .then((m) => m as unknown as UsearchModule)
  .catch(() => null);

export interface AnnSearchHit {
  rowid: bigint;
  distance: number;
}

export class AnnIndex {
  private index: UsearchIndex | null = null;
  private dirty = 0;
  private readonly saveEveryOps: number;

  private constructor(
    readonly dimensions: number,
    private readonly filePath: string | null,
    saveEveryOps = 16384,
  ) {
    this.saveEveryOps = saveEveryOps;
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
    loadAll: () => Array<{ rowid: bigint; vector: Float32Array }>;
    expectedCount: number;
    readOnly?: boolean;
  }): AnnIndex | null {
    const module = usearchModule;
    if (!module) return null;
    const ann = new AnnIndex(options.dimensions, options.filePath);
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
        if (plausible) {
        try {
          const candidate = new module.Index({ dimensions: options.dimensions, metric: 'cos', quantization: 'i8', efConstruction: 128 });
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
        const fresh = new module.Index({ dimensions: options.dimensions, metric: 'cos', quantization: 'i8', efConstruction: 128 });
        for (const row of options.loadAll()) {
          fresh.add(row.rowid, row.vector);
        }
        ann.index = fresh;
        ann.dirty = 1;
        ann.flush(true);
      }
      return ann;
    } catch {
      return null;
    }
  }

  get size(): number {
    return this.index?.size() ?? 0;
  }

  add(rowid: bigint, vector: Float32Array): void {
    if (!this.index) return;
    try {
      this.index.remove(rowid);
    } catch {
      /* not present yet */
    }
    this.index.add(rowid, vector);
    this.markDirty();
  }

  remove(rowid: bigint): void {
    if (!this.index) return;
    try {
      if (this.index.remove(rowid) > 0) this.markDirty();
    } catch {
      /* absent */
    }
  }

  clear(): void {
    if (!this.index) return;
    this.index.clear();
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
    } catch {
      try {
        unlinkSync(tmp);
      } catch {
        /* best effort */
      }
    }
  }
}
