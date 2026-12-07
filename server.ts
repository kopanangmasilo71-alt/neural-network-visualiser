import express from 'express';
import { execFile } from 'child_process';
import fs from 'fs';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { parseModelBuffer } from './src/core/parsers/index';
import type { ParsedNetworkModel } from './src/core/types';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ALLOWED_EXTENSIONS = new Set(['.h5', '.keras', '.pt', '.pth', '.onnx', '.json']);
const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;

interface CliModelPayload {
  id: number;
  fileName: string;
  receivedAt: string;
  parsed: ParsedNetworkModel;
}

let latestCliModel: CliModelPayload | null = null;
let cliSequence = 1;
const sseClients = new Set<express.Response>();

function sanitizeFileName(raw: unknown): string {
  const base = path.basename(String(raw || 'model.json')).replace(/[^a-zA-Z0-9._-]/g, '_');
  return base || 'model.json';
}

function broadcastModel(payload: CliModelPayload): void {
  const data = `event: model-loaded\ndata: ${JSON.stringify(payload)}\n\n`;
  for (const res of sseClients) {
    try {
      res.write(data);
    } catch {
      sseClients.delete(res);
    }
  }
}

async function startServer() {
  const app = express();
  const port = Number(process.env.PORT) || 3000;

  // Health endpoint
  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'chromatic-neural-lab', clients: sseClients.size });
  });

  // SSE stream for live CLI / PowerShell model push into the browser UI
  app.get('/api/models/stream', (req, res) => {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    res.write(`event: connected\ndata: ${JSON.stringify({ ok: true })}\n\n`);
    sseClients.add(res);

    const keepAlive = setInterval(() => {
      try {
        res.write(': keepalive\n\n');
      } catch {
        clearInterval(keepAlive);
        sseClients.delete(res);
      }
    }, 25000);

    req.on('close', () => {
      clearInterval(keepAlive);
      sseClients.delete(res);
    });
  });

  app.get('/api/models/latest', (_req, res) => {
    if (!latestCliModel) {
      res.status(204).end();
      return;
    }
    res.json(latestCliModel);
  });

  // Binary or JSON model import endpoint (used by Windows PowerShell, CMD, Node CLI, and cURL)
  app.post(
    '/api/models/import',
    express.raw({ type: '*/*', limit: MAX_UPLOAD_BYTES }),
    (req, res) => {
      try {
        const rawQueryName = req.query.filename || req.headers['x-filename'];
        let safeName = sanitizeFileName(rawQueryName);
        const rawBody = req.body;

        if (!Buffer.isBuffer(rawBody) || rawBody.length === 0) {
          res.status(400).json({ ok: false, error: 'Empty request body. Provide raw model bytes or JSON payload.' });
          return;
        }

        let bytes = new Uint8Array(rawBody.buffer, rawBody.byteOffset, rawBody.byteLength);

        // Support JSON wrapper { fileName, base64 } when posted with application/json
        const contentType = String(req.headers['content-type'] || '').toLowerCase();
        if (contentType.includes('application/json') && !rawQueryName) {
          const text = new TextDecoder().decode(bytes);
          const maybeWrapper = JSON.parse(text);
          if (maybeWrapper && typeof maybeWrapper.base64 === 'string' && maybeWrapper.fileName) {
            safeName = sanitizeFileName(maybeWrapper.fileName);
            const decoded = Buffer.from(maybeWrapper.base64, 'base64');
            bytes = new Uint8Array(decoded.buffer, decoded.byteOffset, decoded.byteLength);
          }
        }

        const ext = path.extname(safeName).toLowerCase();
        if (ext && !ALLOWED_EXTENSIONS.has(ext)) {
          res.status(400).json({
            ok: false,
            error: `Unsupported extension "${ext}". Supported formats: .h5, .keras, .pt, .pth, .onnx, .json`,
          });
          return;
        }

        const parsed = parseModelBuffer(safeName, bytes);
        const payload: CliModelPayload = {
          id: cliSequence++,
          fileName: safeName,
          receivedAt: new Date().toISOString(),
          parsed,
        };

        latestCliModel = payload;
        broadcastModel(payload);

        const architecture = [
          parsed.layers[0].inSize,
          ...parsed.layers.map((l) => l.outSize),
        ];

        res.json({
          ok: true,
          id: payload.id,
          modelName: parsed.name,
          format: parsed.format,
          fileName: safeName,
          architecture,
          layers: parsed.layers.map((l) => ({
            name: l.name,
            inSize: l.inSize,
            outSize: l.outSize,
            activation: l.activation,
          })),
          connectedViewers: sseClients.size,
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Failed to parse uploaded model.';
        res.status(400).json({ ok: false, error: message });
      }
    }
  );

  // Serve Windows CLI helper scripts and launchers securely from confined folders
  const cliDir = path.resolve(__dirname, 'cli');
  const rootDir = path.resolve(__dirname);
  app.get('/api/cli/:scriptName', (req, res) => {
    const allowedScripts: Record<string, { dir: string; mime: string }> = {
      'load-model.ps1': { dir: cliDir, mime: 'text/plain; charset=utf-8' },
      'load-model.cmd': { dir: cliDir, mime: 'text/plain; charset=utf-8' },
      'chromatic-cli.mjs': { dir: cliDir, mime: 'application/javascript; charset=utf-8' },
      'Start-Chromatic-Lab.bat': { dir: rootDir, mime: 'text/plain; charset=utf-8' },
      'Start-Chromatic-Lab.ps1': { dir: rootDir, mime: 'text/plain; charset=utf-8' },
    };
    const scriptName = req.params.scriptName;
    const entry = allowedScripts[scriptName];
    if (!entry) {
      res.status(404).json({ ok: false, error: 'Script not found.' });
      return;
    }
    const resolved = path.resolve(entry.dir, scriptName);
    if (!resolved.startsWith(entry.dir + path.sep) || !fs.existsSync(resolved)) {
      res.status(404).json({ ok: false, error: 'Script file missing.' });
      return;
    }
    res.setHeader('Content-Type', entry.mime);
    res.setHeader('Content-Disposition', `attachment; filename="${scriptName}"`);
    res.sendFile(resolved);
  });

  const isProd = process.env.NODE_ENV === 'production' || process.argv.includes('--prod');
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: process.env.DISABLE_HMR !== 'true' },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const portArgIdx = process.argv.indexOf('--port');
  const cliPort = portArgIdx !== -1 ? Number(process.argv[portArgIdx + 1]) : NaN;
  const startPort = Number.isFinite(cliPort) && cliPort > 0 ? cliPort : port;
  const autoPort = process.env.AUTO_PORT === '1' || process.argv.includes('--auto-port');
  const openBrowser = process.env.OPEN_BROWSER === '1' || process.argv.includes('--open');

  const listenOnPort = (targetPort: number, attemptsLeft: number) => {
    const server = http.createServer(app);
    server.once('error', (err: NodeJS.ErrnoException) => {
      if (err.code === 'EADDRINUSE' && autoPort && attemptsLeft > 0) {
        listenOnPort(targetPort + 1, attemptsLeft - 1);
      } else {
        console.error(`Failed to start server on port ${targetPort}:`, err.message);
        process.exit(1);
      }
    });
    server.listen(targetPort, '0.0.0.0', () => {
      const localUrl = `http://localhost:${targetPort}`;
      console.log(`Chromatic Neural Lab listening on ${localUrl}`);
      if (autoPort) {
        try {
          fs.writeFileSync(path.join(__dirname, '.chromatic-url'), localUrl, 'utf8');
        } catch {
          // ignore write error on read-only fs
        }
      }
      if (openBrowser && process.platform === 'win32') {
        execFile('cmd.exe', ['/c', 'start', '', localUrl]);
      }
    });
  };

  listenOnPort(startPort, autoPort ? 25 : 0);
}

startServer();
