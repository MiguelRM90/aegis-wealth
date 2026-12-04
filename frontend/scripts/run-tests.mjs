import { spawnSync } from 'node:child_process';
import { mkdirSync, readdirSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptsDir = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(scriptsDir, '..');
const srcDir = join(rootDir, 'src');
const outDir = join(rootDir, 'dist', 'test-dist');

function collectSpecFiles(dir) {
  const found = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const fullPath = join(dir, entry.name);
    if (entry.isDirectory()) {
      found.push(...collectSpecFiles(fullPath));
    } else if (entry.isFile() && entry.name.endsWith('.spec.ts')) {
      found.push(fullPath);
    }
  }
  return found.sort();
}

const specFiles = collectSpecFiles(srcDir);
if (specFiles.length === 0) {
  console.error('No .spec.ts files found under src/.');
  process.exit(1);
}

const rootReq = createRequire(join(rootDir, 'package.json'));
const angularBuildReq = createRequire(rootReq.resolve('@angular/build/package.json'));
const esbuild = angularBuildReq('esbuild');

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

await esbuild.build({
  entryPoints: specFiles,
  outdir: outDir,
  outbase: srcDir,
  bundle: true,
  platform: 'node',
  format: 'esm',
  packages: 'external',
  outExtension: { '.js': '.mjs' },
  banner: { js: 'import "@angular/compiler";' },
  sourcemap: 'inline',
  tsconfig: join(rootDir, 'tsconfig.spec.json'),
});

const builtSpecs = specFiles.map((file) =>
  join(outDir, relative(srcDir, file).replace(/\.ts$/, '.mjs')),
);

const runResult = spawnSync(process.execPath, ['--test', ...builtSpecs], {
  cwd: rootDir,
  stdio: 'inherit',
});

process.exit(runResult.status ?? 1);
