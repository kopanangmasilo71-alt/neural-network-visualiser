import { execSync } from 'child_process';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import esbuild from 'esbuild';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, '..');
const outDir = path.join(rootDir, 'dist-win');

function copyRecursive(src, dest) {
  if (!fs.existsSync(src)) return;
  const stat = fs.statSync(src);
  if (stat.isDirectory()) {
    fs.mkdirSync(dest, { recursive: true });
    for (const item of fs.readdirSync(src)) {
      copyRecursive(path.join(src, item), path.join(dest, item));
    }
  } else {
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.copyFileSync(src, dest);
  }
}

console.log('1/4 Building production frontend bundle (dist/)...');
execSync('npm run build', { cwd: rootDir, stdio: 'inherit' });

console.log('2/4 Bundling standalone Express server (dist-win/server.cjs)...');
fs.rmSync(outDir, { recursive: true, force: true });
fs.mkdirSync(outDir, { recursive: true });

await esbuild.build({
  entryPoints: [path.join(rootDir, 'server.ts')],
  bundle: true,
  platform: 'node',
  target: 'node20',
  format: 'cjs',
  outfile: path.join(outDir, 'server.cjs'),
  external: ['vite', '@tailwindcss/vite', '@vitejs/plugin-react', 'lightningcss', 'fsevents'],
  define: {
    'import.meta.url': '__importMetaUrl',
  },
  banner: {
    js: 'const __importMetaUrl = require("url").pathToFileURL(process.pkg ? process.execPath : __filename).href;',
  },
  logLevel: 'info',
});

console.log('3/4 Copying dist/, cli/, and launcher artifacts into dist-win/...');
copyRecursive(path.join(rootDir, 'dist'), path.join(outDir, 'dist'));
copyRecursive(path.join(rootDir, 'cli'), path.join(outDir, 'cli'));

const batContent = `@echo off
title Chromatic Neural Lab
cd /d "%~dp0"
where node >nul 2>nul
if errorlevel 1 (
  echo [Error] Node.js is not installed or not in PATH.
  pause
  exit /b 1
)
echo Starting Chromatic Neural Lab (Standalone Portable Mode)...
node server.cjs --prod --port 3456 --auto-port --open
if errorlevel 1 pause
`;
fs.writeFileSync(path.join(outDir, 'Start-Chromatic-Lab.bat'), batContent, 'utf8');

const seaConfig = {
  main: 'server.cjs',
  output: 'sea-prep.blob',
  disableExperimentalSEAWarning: true,
  useSnapshot: false,
  useCodeCache: true,
};
fs.writeFileSync(path.join(outDir, 'sea-config.json'), JSON.stringify(seaConfig, null, 2), 'utf8');

console.log('4/4 Done! Standalone portable folder created at dist-win/');
