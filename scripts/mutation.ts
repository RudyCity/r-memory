/**
 * Lightweight mutation testing for pure modules.
 *
 * Applies single textual operator mutations (comparison flips) to a
 * target source file, runs the targeted test files against each
 * mutant, restores the original, and reports killed vs survived.
 * This is deliberately small (no framework dependency): it covers
 * `src/core/scoring.ts` by default, the highest-value pure logic.
 *
 *   bun run scripts/mutation.ts [--target src/core/scoring.ts] [--tests tests/scoring.test.ts] [--limit 40]
 *
 * Exit code 0 when there are no survivors, 1 otherwise.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const args = process.argv.slice(2);
const flag = (name: string, fallback: string): string => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};

const target = flag('target', 'src/core/scoring.ts');
const testFiles = flag('tests', 'tests/scoring.test.ts').split(',').map((s) => s.trim()).filter(Boolean);
const limit = Number(flag('limit', '40'));

const SWAPS: Array<[string, string]> = [
  ['>=', '>'],
  ['<=', '<'],
  ['===', '!=='],
  ['!==', '==='],
  ['>', '>='],
  ['<', '<='],
];

interface Mutation {
  line: number;
  from: string;
  to: string;
  offset: number;
}

function findMutations(source: string): Mutation[] {
  const out: Mutation[] = [];
  const lines = source.split('\n');
  let offset = 0;
  lines.forEach((line, idx) => {
    // Skip comment lines: operators inside JSDoc prose are not code.
    const trimmed = line.trim();
    if (trimmed.startsWith('*') || trimmed.startsWith('//') || trimmed.startsWith('/*')) {
      offset += line.length + 1;
      return;
    }
    // Longest-first so '>=' is not double-counted by '>'.
    const ordered = [...SWAPS].sort((a, b) => b[0].length - a[0].length);
    const taken: Array<[number, number]> = [];
    for (const [from, to] of ordered) {
      let at = line.indexOf(from);
      while (at >= 0) {
        if (!taken.some(([s, e]) => at >= s && at < e)) {
          taken.push([at, at + from.length]);
          out.push({ line: idx + 1, from, to, offset: offset + at });
          if (out.length >= limit * 3) break;
        }
        at = line.indexOf(from, at + from.length);
      }
      if (out.length >= limit * 3) break;
    }
    offset += line.length + 1;
  });
  return out.slice(0, limit);
}

function runTests(): 'killed' | 'survived' | 'invalid' {
  const res = spawnSync('bun', ['test', ...testFiles], { encoding: 'utf8', timeout: 120_000 });
  const output = `${res.stdout ?? ''}\n${res.stderr ?? ''}`;
  if (/[1-9]\d* fail/.test(output)) return 'killed';
  if (res.status === 0 && /\b0 fail\b/.test(output)) return 'survived';
  return 'invalid';
}

function main(): number {
  const original = readFileSync(target, 'utf8');
  const mutations = findMutations(original);
  console.log(`mutation-lite: ${mutations.length} mutants for ${target} (tests: ${testFiles.join(', ')})`);
  let killed = 0;
  let survived = 0;
  let invalid = 0;
  try {
    for (const [i, m] of mutations.entries()) {
      const mutated = original.slice(0, m.offset) + m.to + original.slice(m.offset + m.from.length);
      writeFileSync(target, mutated, 'utf8');
      const verdict = runTests();
      if (verdict === 'killed') killed++;
      else if (verdict === 'survived') {
        survived++;
        console.log(`  SURVIVED line ${m.line}: ${m.from} -> ${m.to}`);
      } else invalid++;
      console.log(`  [${i + 1}/${mutations.length}] line ${m.line}: ${m.from} -> ${m.to} = ${verdict}`);
    }
  } finally {
    writeFileSync(target, original, 'utf8');
  }
  const scored = killed + survived;
  const score = scored > 0 ? ((killed / scored) * 100).toFixed(1) : 'n/a';
  console.log(`\nmutation score: ${killed}/${scored} killed (${score}%), survived=${survived}, invalid=${invalid}`);
  return survived === 0 ? 0 : 1;
}

process.exitCode = main();
