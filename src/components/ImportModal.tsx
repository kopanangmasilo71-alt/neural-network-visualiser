import React, { useEffect, useRef, useState } from 'react';
import { Upload, Terminal, Download, Check, Copy, X } from 'lucide-react';
import { exportModelBuffer, type ExportableFormat } from '../core/parsers';
import type { NetworkState } from '../core/types';

interface ImportModalProps {
  isOpen: boolean;
  initialTab?: 'upload' | 'cli';
  activeState: NetworkState;
  activeMode: 'faithful' | 'optical';
  cliConnected: boolean;
  onClose: () => void;
  onFileImport: (fileName: string, bytes: Uint8Array) => Promise<void>;
}

export const ImportModal: React.FC<ImportModalProps> = ({
  isOpen,
  initialTab = 'upload',
  activeState,
  activeMode,
  cliConnected,
  onClose,
  onFileImport,
}) => {
  const [tab, setTab] = useState<'upload' | 'cli'>(initialTab);
  useEffect(() => {
    if (isOpen) setTab(initialTab);
  }, [isOpen, initialTab]);
  const [dragging, setDragging] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  if (!isOpen) return null;

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    setErrorMsg(null);
    setLoading(true);
    try {
      const buf = new Uint8Array(await file.arrayBuffer());
      await onFileImport(file.name, buf);
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to parse model file.');
    } finally {
      setLoading(false);
    }
  };

  const downloadSample = (fmt: ExportableFormat) => {
    const { bytes, fileName, mime } = exportModelBuffer(activeState, fmt, activeMode);
    const ab = new ArrayBuffer(bytes.byteLength);
    new Uint8Array(ab).set(bytes);
    const blob = new Blob([ab], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fileName;
    a.click();
    URL.revokeObjectURL(url);
  };

  const copyCommand = (key: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1800);
  };

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000';
  const psCommand = `Invoke-RestMethod -Uri "${origin}/api/models/import?filename=model.onnx" -Method Post -InFile "C:\\path\\to\\model.onnx" -ContentType "application/octet-stream"`;
  const cmdCommand = `curl.exe -X POST "${origin}/api/models/import?filename=model.pt" -H "Content-Type: application/octet-stream" --data-binary "@C:\\path\\to\\model.pt"`;
  const nodeCommand = `node cli/chromatic-cli.mjs C:\\path\\to\\model.h5 ${origin}`;

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4">
      <div className="bg-[#0e121d] border border-[#26304a] rounded-xl w-full max-w-2xl overflow-hidden shadow-2xl flex flex-col max-h-[90vh]">
        {/* Modal Header */}
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-[#26304a]">
          <div className="flex items-center gap-4">
            <h2 className="text-base font-semibold text-[#e9eefb]">
              Import &amp; Export Neural Models
            </h2>
            <div className="flex items-center gap-1 p-1 bg-[#07090f] border border-[#26304a] rounded-lg">
              <button
                type="button"
                onClick={() => setTab('upload')}
                className={`px-3 py-1 rounded text-xs font-medium transition-colors flex items-center gap-1.5 ${
                  tab === 'upload'
                    ? 'bg-[#17355c] text-white'
                    : 'text-[#8b98b8] hover:text-white'
                }`}
              >
                <Upload className="w-3.5 h-3.5" />
                UI File Upload
              </button>
              <button
                type="button"
                onClick={() => setTab('cli')}
                className={`px-3 py-1 rounded text-xs font-medium transition-colors flex items-center gap-1.5 ${
                  tab === 'cli'
                    ? 'bg-[#17355c] text-white'
                    : 'text-[#8b98b8] hover:text-white'
                }`}
              >
                <Terminal className="w-3.5 h-3.5" />
                Windows CMD / PowerShell
              </button>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-md text-[#8b98b8] hover:text-white hover:bg-[#151b2b]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-5 overflow-y-auto flex flex-col gap-4">
          {tab === 'upload' ? (
            <>
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  handleFiles(e.dataTransfer.files);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
                  dragging
                    ? 'border-[#38bdf8] bg-[#17355c]/30'
                    : 'border-[#26304a] bg-[#07090f] hover:border-[#3d4d75]'
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".h5,.keras,.pt,.pth,.onnx,.json"
                  className="hidden"
                  onChange={(e) => handleFiles(e.target.files)}
                />
                <Upload className="w-8 h-8 text-[#38bdf8] mx-auto mb-3" />
                <div className="text-sm font-semibold text-[#e9eefb]">
                  {loading
                    ? 'Parsing binary tensor graph...'
                    : 'Drop a trained model file here or click to browse'}
                </div>
                <p className="text-xs text-[#8b98b8] mt-1.5">
                  Supported formats: TensorFlow / Keras (.h5, .keras) · PyTorch (.pt, .pth) · ONNX (.onnx) · Custom JSON (.json)
                </p>
              </div>

              {errorMsg && (
                <div className="bg-[#241118] border border-[#5a2634] rounded-md px-3.5 py-2.5 text-xs text-[#ff9aab]">
                  {errorMsg}
                </div>
              )}

              {/* Export Active Model in Real Binary Formats */}
              <div className="bg-[#151b2b] border border-[#26304a] rounded-lg p-4 flex flex-col gap-2.5">
                <div className="text-xs font-semibold text-[#e9eefb]">
                  Export Current Model ({activeState.meta.name})
                </div>
                <p className="text-xs text-[#8b98b8]">
                  Save your edited model as a standard binary or JSON artifact for Python, Windows CLI testing, or re-import.
                </p>
                <div className="flex flex-wrap gap-2 pt-1">
                  {(
                    [
                      { fmt: 'onnx', label: 'Export .onnx' },
                      { fmt: 'pt', label: 'Export .pt (PyTorch)' },
                      { fmt: 'h5', label: 'Export .h5 (HDF5)' },
                      { fmt: 'keras', label: 'Export .keras' },
                      { fmt: 'json', label: 'Export .json' },
                    ] as Array<{ fmt: ExportableFormat; label: string }>
                  ).map(({ fmt, label }) => (
                    <button
                      key={fmt}
                      type="button"
                      onClick={() => downloadSample(fmt)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#0e121d] border border-[#26304a] hover:border-[#38bdf8] text-xs font-medium text-[#cbd5e1]"
                    >
                      <Download className="w-3.5 h-3.5 text-[#38bdf8]" />
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <div className="flex flex-col gap-4">
              <div className="flex items-center justify-between bg-[#07090f] border border-[#26304a] rounded-md px-3.5 py-2.5 text-xs">
                <span className="text-[#cbd5e1]">
                  Live CLI Bridge Status:{' '}
                  <span className={cliConnected ? 'text-[#38e59c] font-semibold' : 'text-[#f59e0b]'}>
                    {cliConnected ? '● Connected (auto-updates canvas)' : '▲ Reconnecting'}
                  </span>
                </span>
                <div className="flex items-center gap-2">
                  <a
                    href="/api/cli/load-model.ps1"
                    className="text-[#38bdf8] hover:underline font-mono"
                  >
                    load-model.ps1
                  </a>
                  <span className="text-[#475569]">·</span>
                  <a
                    href="/api/cli/load-model.cmd"
                    className="text-[#38bdf8] hover:underline font-mono"
                  >
                    load-model.cmd
                  </a>
                </div>
              </div>

              {/* Double-Click Windows Executable Launcher */}
              <div className="bg-[#151b2b] border border-[#26304a] rounded-md p-3.5 flex flex-col gap-2 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-[#e9eefb]">
                    Windows Double-Click Launcher (No Port 3000 Conflict)
                  </span>
                  <div className="flex items-center gap-2">
                    <a
                      href="/api/cli/Start-Chromatic-Lab.bat"
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#2563eb] hover:bg-[#1d4ed8] text-white font-medium"
                    >
                      <Download className="w-3 h-3" />
                      Start-Chromatic-Lab.bat
                    </a>
                    <a
                      href="/api/cli/Start-Chromatic-Lab.ps1"
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#0e121d] border border-[#26304a] hover:border-[#38bdf8] text-[#cbd5e1]"
                    >
                      <Download className="w-3 h-3" />
                      .ps1
                    </a>
                  </div>
                </div>
                <p className="text-[#8b98b8]">
                  Double-click <span className="font-mono text-[#cbd5e1]">Start-Chromatic-Lab.bat</span> to install once, prebuild <span className="font-mono text-[#cbd5e1]">dist/</span> for instant subsequent launches, bind a free port from <span className="font-mono text-[#cbd5e1]">3456</span>, and open your browser. Run <span className="font-mono text-[#cbd5e1]">npm run bundle:win</span> (or <span className="font-mono text-[#cbd5e1]">scripts\build-win-exe.ps1</span>) to build a standalone portable bundle or <span className="font-mono text-[#cbd5e1]">ChromaticNeuralLab.exe</span>.
                </p>
              </div>

              {/* PowerShell */}
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs font-medium text-[#cbd5e1]">
                  <span>Windows PowerShell (built-in, zero dependencies)</span>
                  <button
                    type="button"
                    onClick={() => copyCommand('ps', psCommand)}
                    className="inline-flex items-center gap-1 text-[11px] text-[#38bdf8] hover:underline"
                  >
                    {copiedKey === 'ps' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                    {copiedKey === 'ps' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="bg-[#07090f] border border-[#26304a] rounded-md p-3 text-[11px] font-mono text-[#a5f3fc] overflow-x-auto whitespace-pre-wrap break-all">
                  {psCommand}
                </pre>
              </div>

              {/* Windows CMD */}
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs font-medium text-[#cbd5e1]">
                  <span>Windows Command Prompt (CMD)</span>
                  <button
                    type="button"
                    onClick={() => copyCommand('cmd', cmdCommand)}
                    className="inline-flex items-center gap-1 text-[11px] text-[#38bdf8] hover:underline"
                  >
                    {copiedKey === 'cmd' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                    {copiedKey === 'cmd' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="bg-[#07090f] border border-[#26304a] rounded-md p-3 text-[11px] font-mono text-[#fde68a] overflow-x-auto whitespace-pre-wrap break-all">
                  {cmdCommand}
                </pre>
              </div>

              {/* Node / Helper Script */}
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs font-medium text-[#cbd5e1]">
                  <span>Cross-Platform CLI Script (after downloading or cloning repo)</span>
                  <button
                    type="button"
                    onClick={() => copyCommand('node', nodeCommand)}
                    className="inline-flex items-center gap-1 text-[11px] text-[#38bdf8] hover:underline"
                  >
                    {copiedKey === 'node' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                    {copiedKey === 'node' ? 'Copied' : 'Copy'}
                  </button>
                </div>
                <pre className="bg-[#07090f] border border-[#26304a] rounded-md p-3 text-[11px] font-mono text-[#cbd5e1] overflow-x-auto whitespace-pre-wrap break-all">
                  {nodeCommand}
                </pre>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
