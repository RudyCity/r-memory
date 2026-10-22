import { describe, it, expect, afterEach } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { RMemory } from "../src/index.js";
import { SQLiteAdapter, cosineDistance } from "../src/database/sqlite.js";

const dirs: string[] = [];
function tempDb(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "rmemory-regression-"));
  dirs.push(dir);
  return path.join(dir, "memory.db");
}
afterEach(() => {
  for (const dir of dirs.splice(0)) fs.rmSync(dir, { recursive: true, force: true });
});
const provider = {
  dimensions: 3,
  embedText: async (value: string) => value.includes("beta") ? [0, 1, 0] : [1, 0, 0],
  embedTexts: async (values: string[]) => values.map((v) => v.includes("beta") ? [0, 1, 0] : [1, 0, 0]),
  embedImage: async () => [1, 0, 0],
};

describe("SQLite memory P0/P1 hardening", () => {
  it("updates stable ID, vector, metadata, FTS without duplicate memory", async () => {
    const db = new SQLiteAdapter(tempDb(), "update_test", 3);
    try {
      expect(db.getIsVectorExtensionLoaded()).toBe(true);
      db.insert("same", "alpha old content", [1, 0, 0], { scope: "project" });
      db.insert("other", "beta", [0, 1, 0], { scope: "global" });
      db.insert("same", "alpha new content", [0, 1, 0], { scope: "project", updated: true });
      expect(db.getAll()).toHaveLength(2);
      expect(db.getById("same")?.content).toBe("alpha new content");
      expect(db.getById("same")?.embedding).toEqual([0, 1, 0]);
      expect(db.queryLexical("new")[0]?.memory.id).toBe("same");
      expect(db.queryLexical("old")).toHaveLength(0);
    } finally { db.close(); }
  });
  it("updates semantic cache value and vector for the same query", () => {
    const db = new SQLiteAdapter(tempDb(), "cache_test", 3);
    try {
      db.setCache("same-query", "first", [1, 0, 0], 3600);
      db.setCache("same-query", "second", [0, 1, 0], 3600);
      expect(db.getCache([0, 1, 0], 0.01)).toBe("second");
      db.setCache("same-query", "third", [1, 0, 0], 3600);
      expect(db.getCache([1, 0, 0], 0.01)).toBe("third");
    } finally { db.close(); }
  });
  it("rejects hostile collection names and invalid embedding dimensions", () => {
    for (const name of ["a'; DROP TABLE users;--", "a-b", "a.b", "a x", ""]) {
      expect(() => new SQLiteAdapter(tempDb(), name, 3)).toThrow(TypeError);
    }
    for (const dims of [0, 8193, 2.5, NaN]) {
      expect(() => new SQLiteAdapter(tempDb(), "valid", dims)).toThrow(RangeError);
    }
  });
  it("binds metadata query paths and rejects hostile keys in semantic/lexical/getAll", () => {
    const db = new SQLiteAdapter(tempDb(), "filters", 3);
    try {
      db.insert("one", "unique important", [1, 0, 0], { scope: "project" });
      db.insert("two", "ordinary", [0, 1, 0], { scope: "global" });
      expect(db.query([1, 0, 0], 5, { scope: "project" }).map((r) => r.memory.id)).toEqual(["one"]);
      expect(db.queryLexical("important", 5, { scope: "project" }).map((r) => r.memory.id)).toEqual(["one"]);
      expect(db.getAll({ scope: "global" }).map((m) => m.id)).toEqual(["two"]);
      const invalid = { ["scope') OR 1=1 --"]: "project" };
      expect(() => db.query([1, 0, 0], 5, invalid)).toThrow(TypeError);
      expect(() => db.queryLexical("important", 5, invalid)).toThrow(TypeError);
      expect(() => db.getAll(invalid)).toThrow(TypeError);
      expect(db.getAll()).toHaveLength(2);
    } finally { db.close(); }
  });
  it("calculates real cosine distance for nonnormalized, zero and opposite vectors", () => {
    expect(cosineDistance([10, 0], [2, 0])).toBeCloseTo(0, 8);
    expect(cosineDistance([10, 0], [0, 100])).toBeCloseTo(1, 8);
    expect(cosineDistance([10, 0], [-2, 0])).toBeCloseTo(2, 8);
    expect(cosineDistance([0, 0], [1, 0])).toBe(1);
    expect(cosineDistance([1], [1, 0])).toBe(1);
    expect(cosineDistance([NaN], [1])).toBe(1);
  });
  it("rejects invalid vectors without corrupting the DB", () => {
    const db = new SQLiteAdapter(tempDb(), "dimension", 3);
    try {
      expect(() => db.insert("x", "bad", [1, 2], {})).toThrow(RangeError);
      expect(() => db.insert("x", "bad", [1, NaN, 3], {})).toThrow(RangeError);
      expect(() => db.query([1, 2])).toThrow(RangeError);
      expect(() => db.setCache("x", "bad", [1, Infinity, 0], 30)).toThrow(RangeError);
      expect(db.getAll()).toHaveLength(0);
    } finally { db.close(); }
  });
  it("rolls back an upsert when writing its vec0 row fails", () => {
    const db = new SQLiteAdapter(tempDb(), "rollback", 3);
    try {
      db.insert("same", "original", [1, 0, 0], {});
      const internal = (db as any).db;
      const originalPrepare = internal.prepare.bind(internal);
      internal.prepare = (sql: string) => sql.includes("INSERT INTO vec_memories_rollback") ?
        { run: () => { throw new Error("forced vector failure"); } } : originalPrepare(sql);
      expect(() => db.insert("same", "changed", [0, 1, 0], {})).toThrow("forced vector failure");
      internal.prepare = originalPrepare;
      expect(db.getById("same")?.content).toBe("original");
      expect(db.getById("same")?.embedding).toEqual([1, 0, 0]);
    } finally { db.close(); }
  });
  it("supports 80 repeated upserts with stable ID and latest revision", () => {
    const db = new SQLiteAdapter(tempDb(), "repeat", 3);
    try {
      for (let i = 0; i < 80; i++) db.insert("same", "revision-" + i, [1, i / 80, 0], { version: i });
      expect(db.getAll()).toHaveLength(1);
      expect(db.getById("same")?.content).toBe("revision-79");
    } finally { db.close(); }
  });
  it("actual Bun SQLite fallback without sqlite-vec ranks cosine and supports cache", () => {
    const adapter = new SQLiteAdapter(tempDb(), "fallback", 3, { disableNativeVector: true });
    try {
      expect(adapter.getIsVectorExtensionLoaded()).toBe(false);
      adapter.insert("similar", "small same direction", [1, 0, 0], {});
      adapter.insert("orthogonal", "huge perpendicular", [0, 99, 0], {});
      const result = adapter.query([2, 0, 0], 2);
      expect(result.map((r) => r.memory.id)).toEqual(["similar", "orthogonal"]);
      expect(result[0].distance).toBeCloseTo(0, 8);
      expect(result[1].distance).toBeCloseTo(1, 8);
      adapter.setCache("same", "first", [10, 0, 0], 3600);
      adapter.setCache("same", "second", [0, 10, 0], 3600);
      expect(adapter.getCache([0, 2, 0], 0.01)).toBe("second");
      expect(adapter.getById("similar")?.embedding).toEqual([1, 0, 0]);
    } finally { adapter.close(); }
  });
  it("high-level RMemory hybrid retrieval returns updated records", async () => {
    const mem = new RMemory({ dbPath: tempDb(), collectionName: "higher", embeddingProvider: provider });
    try {
      await mem.addMemory({ id: "same", content: "alpha outdated" });
      await mem.addMemory({ id: "same", content: "alpha revised" });
      const found = await mem.query({ query: "alpha revised", limit: 4, hybrid: true });
      expect(found.some((r) => r.memory.id === "same" && r.memory.content === "alpha revised")).toBe(true);
    } finally { mem.close(); }
  });
});
