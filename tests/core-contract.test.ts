import { describe, expect, it } from 'bun:test';
import { readFileSync } from 'node:fs';
import { ROUTES } from '../src/server.js';
import { TOOLS } from '../src/mcp.js';

interface CoreContract {
  routes: string[];
  mcpTools: Array<{ name: string; readOnly: boolean }>;
}

const contract = JSON.parse(readFileSync(new URL('../core-contract.json', import.meta.url), 'utf8')) as CoreContract;

describe('core contract conformance', () => {
  it('HTTP routes in the contract match the live server registry exactly', () => {
    expect([...contract.routes].sort()).toEqual([...ROUTES].sort());
  });

  it('MCP tools in the contract match the live registry (names + readOnly flags)', () => {
    const live = TOOLS.map((t) => ({ name: t.name, readOnly: t.readOnly === true })).sort((a, b) => (a.name < b.name ? -1 : 1));
    expect(contract.mcpTools.map((t) => ({ name: t.name, readOnly: t.readOnly }))).toEqual(live);
  });

  it('every route is METHOD /path shaped', () => {
    for (const route of contract.routes) {
      expect(route).toMatch(/^(GET|POST|PUT|DELETE) \/\S+$/);
    }
  });
});
