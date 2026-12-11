import { describe, it, expect, afterEach } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { RMemory, OpenAIEmbeddingProvider } from "../src/index.js";
import { SQLiteAdapter } from "../src/database/sqlite.js";
import { chunkText } from "../src/utils/document.js";
import type { EmbeddingProvider } from "../src/types.js";

const dirs: string[] = [];
function tempDb(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "rmemory-rewrite-"));
  dirs.push(dir);
  return path.join(dir, "memory.db");
}
afterEach(() => {
  for (const dir of dirs.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});

const simpleProvider: EmbeddingProvider = {
  dimensions: 3,
  embedText: async (value: string) => value.includes("beta") ? [0, 1, 0] : [1, 0, 0],
  embedTexts: async (values: string[]) => values.map((v) => v.includes("beta") ? [0, 1, 0] : [1, 0, 0]),
  embedImage: async () => [1, 0, 0],
};

describe("v2 rewrite behaviour", () => {
  it("native filtered query finds matches beyond the top-k window", () => {
    const db = new SQLiteAdapter(tempDb(), "filteredbeyondk", 3);
    try {
      for (let i = 0; i < 50; i++) db.insert("other-" + i, "nearby " + i, [1, 0.01 * (i % 5), 0], { g: "other" });
      for (let i = 0; i < 10; i++) db.insert("target-" + i, "target " + i, [0.9, 0.2, 0], { g: "target" });
      const results = db.query([1, 0, 0], 5, { g: "target" });
      expect(results).toHaveLength(5);
      expect(results.every((r) => r.memory.id.startsWith("target-"))).toBe(true);
    } finally { db.close(); }
  });

  it("native vec distances are cosine, matching the fallback exactly", () => {
    const db = new SQLiteAdapter(tempDb(), "metric", 3);
    try {
      if (!db.getIsVectorExtensionLoaded()) return; // metric only exists in native mode
      db.insert("scaled", "x", [2, 0, 0], {});
      const [hit] = db.query([1, 0, 0], 1);
      expect(hit.memory.id).toBe("scaled");
      expect(hit.distance).toBeCloseTo(0, 6); // cosine, not L2 (=1 here)
    } finally { db.close(); }
  });

  it("parent chunks never appear in semantic or lexical results", () => {
    const db = new SQLiteAdapter(tempDb(), "parents", 3);
    try {
      db.insert("parent", "parent context", [0, 0, 0], { _isParent: true });
      db.insert("child", "child searchable apple", [1, 0, 0], { _parentId: "parent" });
      expect(db.query([1, 0, 0], 5).map((r) => r.memory.id)).toEqual(["child"]);
      expect(db.queryLexical("parent", 5).map((r) => r.memory.id)).toEqual([]);
      expect(db.queryLexical("apple", 5).map((r) => r.memory.id)).toEqual(["child"]);
      // Adapter-level listing still sees every row (internal consumers rely on it).
      expect(db.getAll()).toHaveLength(2);
      expect(db.count()).toBe(2);
    } finally { db.close(); }
  });

  it("migrates a fallback-created database to native and back", () => {
    const dbPath = tempDb();
    const fallback = new SQLiteAdapter(dbPath, "modeswitch", 3, { disableNativeVector: true });
    fallback.insert("one", "alpha content", [1, 0, 0], {});
    fallback.close();

    const native = new SQLiteAdapter(dbPath, "modeswitch", 3);
    try {
      expect(native.getIsVectorExtensionLoaded()).toBe(true);
      expect(native.query([1, 0, 0], 5).map((r) => r.memory.id)).toEqual(["one"]);
      expect(native.getById("one")?.embedding).toEqual([1, 0, 0]);
    } finally { native.close(); }

    const back = new SQLiteAdapter(dbPath, "modeswitch", 3, { disableNativeVector: true });
    try {
      expect(back.query([1, 0, 0], 5).map((r) => r.memory.id)).toEqual(["one"]);
    } finally { back.close(); }
  });

  it("hybrid decay re-ranks by decayed RRF score, not by distance", async () => {
    const provider: EmbeddingProvider = {
      dimensions: 3,
      embedText: async (value: string) => {
        if (value.includes("plain")) return [0.9, 0.1, 0];
        if (value.includes("zebra") && value.length > 5) return [0, 1, 0];
        return [1, 0, 0];
      },
      embedTexts: async (values: string[]) => Promise.all(values.map((v) => provider.embedText(v))),
      embedImage: async () => [1, 0, 0],
    };
    const memory = new RMemory({ dbPath: tempDb(), collectionName: "hybriddecay", embeddingProvider: provider });
    try {
      await memory.addMemory({ id: "lex", content: "zebra stripes animal" });
      await memory.addMemory({ id: "sem", content: "plain stuff" });
      const internal = (memory as any).db;
      internal.db.prepare(`UPDATE ${internal.tableName} SET created_at = ? WHERE id = ?`)
        .run(Date.now() - 24 * 3600 * 1000, "sem");

      const plain = await memory.query({ query: "zebra", hybrid: true, limit: 2 });
      expect(plain[0].memory.id).toBe("lex");

      const decayed = await memory.query({ query: "zebra", hybrid: true, limit: 2, decayFactor: 0.1 });
      expect(decayed[0].memory.id).toBe("lex");
      expect(decayed[0].score ?? 0).toBeGreaterThanOrEqual(decayed[1].score ?? 0);
      // The aged semantic match must lose most of its RRF score.
      const semScore = decayed.find((r) => r.memory.id === "sem")?.score ?? 0;
      const semPlainScore = plain.find((r) => r.memory.id === "sem")?.score ?? 0;
      expect(semScore).toBeLessThan(semPlainScore * 0.2);
    } finally { memory.close(); }
  });

  it("lexical search tokenizes hostile input instead of injecting FTS syntax", () => {
    const db = new SQLiteAdapter(tempDb(), "fts", 3);
    try {
      db.insert("doc", "apple banana cherry", [1, 0, 0], {});
      expect(db.queryLexical('apple - *":( banana', 5).map((r) => r.memory.id)).toEqual(["doc"]);
      expect(db.queryLexical("-apple banana", 5).map((r) => r.memory.id)).toEqual(["doc"]);
      expect(db.queryLexical("!!! ???", 5)).toEqual([]);
    } finally { db.close(); }
  });

  it("cache lookup skips an expired nearest neighbour", () => {
    const db = new SQLiteAdapter(tempDb(), "cacheexp", 3);
    try {
      db.setCache("stale-query", "stale", [1, 0, 0], 3600);
      db.setCache("fresh-query", "fresh", [0.99, 0.01, 0], 3600);
      const internal = (db as any);
      internal.db.prepare(`UPDATE ${internal.cacheTableName} SET created_at = ? WHERE query_text = ?`)
        .run(Math.floor(Date.now() / 1000) - 7200, "stale-query");
      expect(db.getCache([1, 0, 0], 0.01)).toBe("fresh");
    } finally { db.close(); }
  });

  it("insertMany is atomic: one bad row rejects the whole batch", () => {
    const db = new SQLiteAdapter(tempDb(), "batch", 3);
    try {
      expect(() => db.insertMany([
        { id: "ok", content: "fine", embedding: [1, 0, 0], metadata: {} },
        { id: "bad", content: "wrong dims", embedding: [1, 0], metadata: {} },
      ])).toThrow(RangeError);
      expect(db.count()).toBe(0);

      db.insertMany([
        { id: "a", content: "one", embedding: [1, 0, 0], metadata: {} },
        { id: "b", content: "two", embedding: [0, 1, 0], metadata: {} },
      ]);
      expect(db.count()).toBe(2);
    } finally { db.close(); }
  });

  it("validates public inputs", async () => {
    const memory = new RMemory({ dbPath: tempDb(), collectionName: "validation", embeddingProvider: simpleProvider });
    try {
      await expect(memory.query({ query: "x", limit: 0 })).rejects.toThrow(RangeError);
      await expect(memory.query({ query: "x", limit: 2.5 })).rejects.toThrow(RangeError);
      await expect(memory.addMemory({ content: "   " })).rejects.toThrow(TypeError);
      await memory.addMemory({ id: "m1", content: "alpha", metadata: { scope: "project" } });
      expect(() => memory.count({ scope: { nested: true } } as any)).toThrow(TypeError);
    } finally { memory.close(); }
  });

  it("exposes getById/count without leaking embeddings", async () => {
    const memory = new RMemory({ dbPath: tempDb(), collectionName: "accessors", embeddingProvider: simpleProvider });
    try {
      await memory.addMemory({ id: "m1", content: "alpha", metadata: { scope: "project" } });
      const found = memory.getById("m1");
      expect(found?.content).toBe("alpha");
      expect((found as any)?.embedding).toBeUndefined();
      expect(memory.getById("missing")).toBeNull();
      expect(memory.count()).toBe(1);
      expect(memory.count({ scope: "project" })).toBe(1);
      expect(memory.count({ scope: "other" })).toBe(0);
    } finally { memory.close(); }
  });

  it("addDocument of empty text is a no-op", async () => {
    const memory = new RMemory({ dbPath: tempDb(), collectionName: "emptydoc", embeddingProvider: simpleProvider });
    try {
      const ids = await memory.addDocument({ pathOrBuffer: Buffer.from("  \n  "), type: "txt" });
      expect(ids).toEqual([]);
      expect(memory.count()).toBe(0);
    } finally { memory.close(); }
  });

  it("consolidate keeps sources when the summarizer fails and reports stats on success", async () => {
    const memory = new RMemory({ dbPath: tempDb(), collectionName: "consol", embeddingProvider: simpleProvider });
    try {
      await memory.addMemory({ content: "Budi suka rendang" });
      await memory.addMemory({ content: "Budi suka nasi padang" });

      let errorSeen: unknown = null;
      const failed = await memory.consolidate(
        async () => { throw new Error("llm down"); },
        { threshold: 0.05, onError: (e) => { errorSeen = e; } }
      );
      expect(failed.clustersMerged).toBe(0);
      expect(errorSeen).toBeInstanceOf(Error);
      expect(memory.count()).toBe(2);

      const ok = await memory.consolidate(async () => "Budi suka masakan Padang", { threshold: 0.05 });
      expect(ok).toEqual({ clustersMerged: 1, memoriesRemoved: 2, memoriesAdded: 1 });
      expect(memory.count()).toBe(1);
    } finally { memory.close(); }
  });
});

describe("chunkText hardening", () => {
  it("terminates promptly when overlap is close to chunkSize", () => {
    const text = ("word ".repeat(2000)).trim();
    const t0 = performance.now();
    const chunks = chunkText(text, 100, 90);
    expect(performance.now() - t0).toBeLessThan(1000);
    expect(chunks.length).toBeLessThan(200);
    expect(chunks.every((c) => c.length > 0 && c.length <= 100)).toBe(true);
  });

  it("preserves newlines so CSV rows stay intact", () => {
    expect(chunkText("bun run\nbun test\nbun build", 500, 100)).toEqual(["bun run\nbun test\nbun build"]);
  });

  it("returns no chunks for whitespace-only text and validates params", () => {
    expect(chunkText("   \n  ", 100, 10)).toEqual([]);
    expect(() => chunkText("abc", 0, 0)).toThrow(RangeError);
    expect(() => chunkText("abc", 100, 100)).toThrow(RangeError);
    expect(() => chunkText("abc", 100.5, 10)).toThrow(RangeError);
  });
});

describe("OpenAIEmbeddingProvider", () => {
  function jsonResponse(body: unknown): Response {
    return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  }

  it("orders batched results by returned index", async () => {
    const provider = new OpenAIEmbeddingProvider({
      dimensions: 3,
      fetchFn: async () => jsonResponse({
        data: [
          { index: 1, embedding: [0, 1, 0] },
          { index: 0, embedding: [1, 0, 0] },
        ],
      }),
    });
    await expect(provider.embedTexts(["a", "b"])).resolves.toEqual([[1, 0, 0], [0, 1, 0]]);
  });

  it("truncates and normalizes over-long vectors, rejects short ones", async () => {
    const long = new OpenAIEmbeddingProvider({
      dimensions: 2,
      fetchFn: async () => jsonResponse({ data: [{ index: 0, embedding: [3, 4, 99] }] }),
    });
    const embedding = await long.embedText("x");
    expect(embedding).toHaveLength(2);
    expect(Math.hypot(embedding[0], embedding[1])).toBeCloseTo(1, 6);

    const short = new OpenAIEmbeddingProvider({
      dimensions: 3,
      fetchFn: async () => jsonResponse({ data: [{ index: 0, embedding: [1, 0] }] }),
    });
    await expect(short.embedText("x")).rejects.toThrow(/refusing to store/);
  });

  it("times out a hanging request", async () => {
    const provider = new OpenAIEmbeddingProvider({
      dimensions: 3,
      timeoutMs: 20,
      fetchFn: (_url, init) => new Promise((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new Error("aborted")));
      }) as unknown as Promise<Response>,
    });
    await expect(provider.embedText("x")).rejects.toThrow(/timed out/);
  });
});

describe("consolidate at scale (r-rewrite component)", () => {
  function rng(seedValue: number): () => number {
    let a = seedValue >>> 0;
    return () => {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
    };
  }
  const dims = 384;
  const bigProvider: EmbeddingProvider = {
    dimensions: dims,
    embedText: async () => new Array(dims).fill(0),
    embedTexts: async (ts: string[]) => Promise.all(ts.map((t) => bigProvider.embedText(t))),
    embedImage: async () => new Array(dims).fill(0),
  };
  function randomVec(seedValue: number): number[] {
    const r = rng(seedValue);
    return Array.from({ length: dims }, () => r());
  }

  it("merges duplicate pairs and leaves singletons at scale", async () => {
    const memory = new RMemory({ dbPath: tempDb(), collectionName: "consolbig", embeddingProvider: bigProvider });
    try {
      const rows: { id: string; content: string; embedding: number[]; metadata: Record<string, unknown> }[] = [];
      for (let i = 0; i < 100; i++) {
        rows.push({ id: `s${i}`, content: `singleton ${i}`, embedding: randomVec(i + 1), metadata: {} });
      }
      for (let p = 0; p < 10; p++) {
        const base = randomVec(1000 + p);
        rows.push({ id: `pa${p}`, content: `pair ${p} a`, embedding: base, metadata: {} });
        rows.push({ id: `pb${p}`, content: `pair ${p} b`, embedding: base.map((v) => v + 0.0005), metadata: {} });
      }
      (memory as any).db.insertMany(rows);
      const res = await memory.consolidate(async (texts) => texts.join(" + "), { threshold: 0.01 });
      expect(res.clustersMerged).toBe(10);
      expect(res.memoriesRemoved).toBe(20);
      expect(res.memoriesAdded).toBe(10);
      expect(memory.count()).toBe(110);
    } finally { memory.close(); }
  });

  it("consolidates 600 singletons within the rewrite budget", async () => {
    const memory = new RMemory({ dbPath: tempDb(), collectionName: "consol600", embeddingProvider: bigProvider });
    try {
      (memory as any).db.insertMany(Array.from({ length: 600 }, (_, i) => ({
        id: `m${i}`, content: `unique fact ${i}`, embedding: randomVec(i + 1), metadata: {},
      })));
      const t0 = performance.now();
      const res = await memory.consolidate(async () => "merged", { threshold: 0.05 });
      const elapsed = performance.now() - t0;
      expect(res.clustersMerged).toBe(0);
      expect(memory.count()).toBe(600);
      // Pre-rewrite loop measured ~1460-1700ms here; pairwise path is ~180ms.
      expect(elapsed).toBeLessThan(1000);
    } finally { memory.close(); }
  });

  it("maxNeighbors=1 disables merging (previous cap semantics)", async () => {
    const memory = new RMemory({ dbPath: tempDb(), collectionName: "consolcap", embeddingProvider: simpleProvider });
    try {
      await memory.addMemory({ content: "Budi suka rendang" });
      await memory.addMemory({ content: "Budi suka nasi padang" });
      const res = await memory.consolidate(async () => "merged", { threshold: 0.15, maxNeighbors: 1 });
      expect(res.clustersMerged).toBe(0);
      expect(memory.count()).toBe(2);
    } finally { memory.close(); }
  });

  it("getAllWithEmbeddings returns embeddings in one pass", () => {
    const db = new SQLiteAdapter(tempDb(), "withboth", 3);
    try {
      db.insert("one", "alpha", [1, 0, 0], { scope: "project" });
      db.insert("two", "beta", [0, 1, 0], { scope: "global" });
      const all = db.getAllWithEmbeddings();
      expect(all).toHaveLength(2);
      expect(all.find((m) => m.id === "one")?.embedding).toEqual([1, 0, 0]);
      expect(db.getAllWithEmbeddings({ scope: "global" }).map((m) => m.id)).toEqual(["two"]);
    } finally { db.close(); }
  });
});
