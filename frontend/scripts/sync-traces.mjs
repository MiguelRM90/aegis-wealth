import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const currentDir = dirname(fileURLToPath(import.meta.url));
const sourcePath = resolve(currentDir, '../../backend/data/trace_replay_catalog.json');
const targetPath = resolve(currentDir, '../public/traces/trace_replay_catalog.json');

mkdirSync(dirname(targetPath), { recursive: true });

if (existsSync(sourcePath)) {
  copyFileSync(sourcePath, targetPath);
  console.log('[sync:traces] Synced trace_replay_catalog.json -> public/traces/trace_replay_catalog.json');
} else if (!existsSync(targetPath)) {
  console.error('[sync:traces] Missing trace_replay_catalog.json in both backend/data and public/traces.');
  process.exit(1);
}
