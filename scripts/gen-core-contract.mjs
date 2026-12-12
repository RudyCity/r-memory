/**
 * Generates core-contract.json from the live surface registries
 * (HTTP ROUTES in src/server.ts, MCP TOOLS in src/mcp.ts) so the
 * contract artifact can never silently drift from the code.
 * Run after `bun run build`:  bun run gen:contract
 */
import { writeFileSync } from 'node:fs';
import { ROUTES } from '../dist/server.js';
import { TOOLS } from '../dist/mcp.js';

const contract = {
  generatedFrom: 'src/server.ts ROUTES + src/mcp.ts TOOLS (scripts/gen-core-contract.mjs)',
  versionPrefix: '/api/v1',
  routes: [...ROUTES].sort(),
  mcpTools: TOOLS.map((t) => ({
    name: t.name,
    readOnly: t.readOnly === true,
    inputSchema: t.inputSchema,
  })).sort((a, b) => (a.name < b.name ? -1 : 1)),
};

writeFileSync(new URL('../core-contract.json', import.meta.url), `${JSON.stringify(contract, null, 2)}\n`);
console.log(`core-contract.json: ${contract.routes.length} routes, ${contract.mcpTools.length} MCP tools`);
