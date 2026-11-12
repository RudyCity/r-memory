import { describe, expect, it } from "bun:test";
import { readFileSync } from "node:fs";

const manifest = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8"));

describe("Bun installation without native Node SQLite addon", () => {
  it("does not force better-sqlite3 on Bun consumers", () => {
    expect(manifest.dependencies).not.toHaveProperty("better-sqlite3");
    expect(manifest.peerDependencies["better-sqlite3"]).toContain("11.1.2");
    expect(manifest.peerDependenciesMeta["better-sqlite3"]).toEqual({ optional: true });
  });
});
