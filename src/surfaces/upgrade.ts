/**
 * Self-upgrade check/apply helpers behind `r-memory upgrade`.
 *
 * The CLI is distributed via npm/bun, so "upgrade" means: check the
 * latest GitHub release for this repository, and (only with --apply)
 * run the matching global package-manager install. No binary is
 * replaced silently; the manager owns the installation.
 */

import { spawn } from 'node:child_process';

export interface UpgradeInfo {
  currentVersion: string;
  latestVersion: string;
  updateAvailable: boolean;
  releaseUrl: string;
}

export type FetchFn = (url: string, init?: { headers?: Record<string, string> }) => Promise<{
  ok: boolean;
  status: number;
  json(): Promise<unknown>;
}>;

export function compareVersions(a: string, b: string): number {
  const pa = a.replace(/^v/, '').split('.').map((n) => Number.parseInt(n, 10) || 0);
  const pb = b.replace(/^v/, '').split('.').map((n) => Number.parseInt(n, 10) || 0);
  for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
    const d = (pa[i] ?? 0) - (pb[i] ?? 0);
    if (d !== 0) return d;
  }
  return 0;
}

export async function checkForUpgrade(
  currentVersion: string,
  fetchFn: FetchFn = fetch as never,
  repo = 'RudyCity/r-memory',
): Promise<UpgradeInfo> {
  const res = await fetchFn(`https://api.github.com/repos/${repo}/releases/latest`, {
    headers: { accept: 'application/vnd.github+json' },
  });
  if (!res.ok) throw new Error(`GitHub release check failed: HTTP ${res.status}`);
  const body = (await res.json()) as { tag_name?: unknown; html_url?: unknown };
  const latestVersion = typeof body.tag_name === 'string' ? body.tag_name.replace(/^v/, '') : '';
  if (!latestVersion) throw new Error('GitHub latest release has no tag_name');
  return {
    currentVersion,
    latestVersion,
    updateAvailable: compareVersions(latestVersion, currentVersion) > 0,
    releaseUrl: typeof body.html_url === 'string' ? body.html_url : `https://github.com/${repo}/releases/latest`,
  };
}

export type ExecFn = (file: string, args: string[]) => Promise<unknown>;

const defaultExec: ExecFn = async (file, args) =>
  new Promise<void>((resolve, reject) => {
    const child = spawn(file, args, { stdio: 'inherit' });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`${file} exited with code ${code}`));
    });
  });

/** Runs the global install for the detected package manager. */
export async function applyUpgrade(execFn: ExecFn = defaultExec, useBun = typeof (globalThis as { Bun?: unknown }).Bun !== 'undefined'): Promise<void> {
  if (useBun) {
    await execFn('bun', ['add', '-g', 'r-memory@latest']);
  } else {
    await execFn('npm', ['install', '-g', 'r-memory@latest']);
  }
}
