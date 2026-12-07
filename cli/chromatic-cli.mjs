#!/usr/bin/env node
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const urlFile = path.resolve(__dirname, '..', '.chromatic-url');

const args = process.argv.slice(2);
if (args.length === 0 || args.includes('--help') || args.includes('-h')) {
  console.log('Chromatic Neural Lab CLI Loader (Windows / macOS / Linux)');
  console.log('Usage: node cli/chromatic-cli.mjs <path-to-model> [server-url]');
  console.log('Supported: .h5, .keras, .pt, .pth, .onnx, .json');
  process.exit(args.length === 0 ? 1 : 0);
}

const filePath = path.resolve(args[0]);
let defaultUrl = 'http://localhost:3456';
if (fs.existsSync(urlFile)) {
  const saved = fs.readFileSync(urlFile, 'utf8').trim();
  if (saved) defaultUrl = saved;
}
const serverUrl = (args[1] || process.env.CHROMATIC_URL || defaultUrl).replace(/\/+$/, '');

if (!fs.existsSync(filePath)) {
  console.error(`Error: File not found: ${filePath}`);
  process.exit(1);
}

const fileName = path.basename(filePath);
const bytes = fs.readFileSync(filePath);
const endpoint = `${serverUrl}/api/models/import?filename=${encodeURIComponent(fileName)}`;

try {
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: bytes,
  });
  const json = await res.json();
  if (!res.ok || !json.ok) {
    console.error(`Import failed: ${json.error || res.statusText}`);
    process.exit(1);
  }
  console.log(`Loaded: ${json.modelName} [${json.format}]`);
  console.log(`Architecture: ${json.architecture.join(' -> ')}`);
  console.log(`Connected browser viewers: ${json.connectedViewers}`);
} catch (err) {
  console.error(`Connection error to ${serverUrl}:`, err.message);
  process.exit(1);
}
