import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Layers, ZoomIn, ZoomOut, RotateCcw, Hash, GitCompare } from 'lucide-react';
import { contrastText, DIVERGING_SCALES, encodeScalarToColor, hexToRgb } from '../core/colorEncoding';
import type { NetworkState, NetworkWeight, SimulationMode } from '../core/types';

export interface DiffSourceOption {
  id: string;
  label: string;
  state: NetworkState;
}

interface MatrixVisualizerProps {
  state: NetworkState;
  mode: SimulationMode;
  focusedLayerIdx: number | null;
  onFocusLayer: (idx: number | null) => void;
  onSelectNeuron: (id: string) => void;
  onSelectWeight: (id: string) => void;
  diffSources: DiffSourceOption[];
  activeDiffId: string;
  onChangeDiffId: (id: string) => void;
}

interface LayerMatrixBlock {
  layerIdx: number;
  title: string;
  activation: string;
  prevLayerName: string;
  inIds: string[];
  outIds: string[];
  refInIds?: string[];
  refOutIds?: string[];
  weightLookup: Map<string, NetworkWeight>;
}

interface HoverInfo {
  layerTitle: string;
  kind: 'weight' | 'bias' | 'activation' | 'input';
  label: string;
  color: string;
  numValue?: number;
  refValue?: number;
  deltaValue?: number;
  clientX: number;
  clientY: number;
}

const GAP = 1;

function formatCompactCellNumber(val: number, cellSize: number): string {
  if (!Number.isFinite(val)) return '0';
  const abs = Math.abs(val);
  let str: string;
  if (abs >= 100) str = val.toFixed(0);
  else if (abs >= 10) str = val.toFixed(1);
  else if (cellSize < 30) str = val.toFixed(1);
  else str = val.toFixed(2);
  // Keep compact to 5 chars max so it never dominates the color cell
  if (str.length > 5) {
    str = val.toPrecision(3);
  }
  return str;
}

interface MatrixCanvasBlockProps {
  block: LayerMatrixBlock;
  state: NetworkState;
  refState: NetworkState | null;
  refWeightLookup: Map<string, NetworkWeight> | null;
  diffRangeMax: number;
  mode: SimulationMode;
  cellSize: number;
  showNumbers: boolean;
  onHover: (info: HoverInfo | null) => void;
  onSelectNeuron: (id: string) => void;
  onSelectWeight: (id: string) => void;
}

function opticalColorDelta(curHex: string, refHex: string): number {
  const a = hexToRgb(curHex);
  const b = hexToRgb(refHex);
  const meanA = (a[0] + a[1] + a[2]) / 3;
  const meanB = (b[0] + b[1] + b[2]) / 3;
  const dist = Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) / Math.sqrt(3);
  return meanA >= meanB ? dist : -dist;
}

const MatrixCanvasBlock: React.FC<MatrixCanvasBlockProps> = ({
  block,
  state,
  refState,
  refWeightLookup,
  diffRangeMax,
  mode,
  cellSize,
  showNumbers,
  onHover,
  onSelectNeuron,
  onSelectWeight,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rows = block.outIds.length;
  const cols = block.inIds.length;
  const step = cellSize + GAP;
  const isDiff = Boolean(refState && refWeightLookup);

  const sep = Math.max(10, Math.round(cellSize * 0.6));
  const xPrev = 0;
  const xWeights = step + sep;
  const xBias = xWeights + cols * step + sep;
  const xOut = xBias + step + sep;
  const totalW = Math.max(1, xOut + step);
  const totalH = Math.max(1, rows * step);
  const prevTotalH = cols * step;
  const canvasH = Math.max(totalH, prevTotalH);

  const getDiffColor = (delta: number) =>
    encodeScalarToColor(delta, diffRangeMax, state.calibration.scaleId);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.ceil(totalW * dpr);
    canvas.height = Math.ceil(canvasH * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#0c0f17';
    ctx.fillRect(0, 0, totalW, canvasH);

    const drawSubtleNumber = (x: number, y: number, bgHex: string, val: number) => {
      if (!showNumbers || cellSize < 20) return;
      const fontSize = Math.max(8, Math.min(10.5, Math.floor(cellSize * 0.28)));
      ctx.font = `500 ${fontSize}px "IBM Plex Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.save();
      ctx.globalAlpha = 0.72;
      ctx.fillStyle = contrastText(bgHex);
      ctx.fillText(
        formatCompactCellNumber(val, cellSize),
        x + cellSize / 2,
        y + cellSize / 2 + 0.5,
        cellSize - 4
      );
      ctx.restore();
    };

    // 1. Prev Layer Activation Strip
    block.inIds.forEach((inId, c) => {
      const n = state.neurons[inId];
      if (!n) return;
      const refIn = refState && block.refInIds?.[c] ? refState.neurons[block.refInIds[c]] : null;
      const delta = refIn
        ? mode === 'faithful'
          ? n.numOut - refIn.numOut
          : opticalColorDelta(n.outColor, refIn.outColor)
        : 0;
      const fillHex = isDiff ? getDiffColor(delta) : n.outColor;
      const numVal = isDiff ? delta : n.numOut;

      const isSel = state.selected?.kind === 'neuron' && state.selected.id === inId;
      ctx.fillStyle = fillHex;
      ctx.fillRect(xPrev, c * step, cellSize, cellSize);
      drawSubtleNumber(xPrev, c * step, fillHex, numVal);
      if (isSel) {
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.strokeRect(xPrev + 1, c * step + 1, cellSize - 2, cellSize - 2);
      }
    });

    // 2. Weight Matrix W[row][col]
    for (let r = 0; r < rows; r++) {
      const outId = block.outIds[r];
      const refOutId = block.refOutIds?.[r];
      for (let c = 0; c < cols; c++) {
        const inId = block.inIds[c];
        const refInId = block.refInIds?.[c];
        const w = block.weightLookup.get(`${inId}->${outId}`);
        const refW =
          refWeightLookup && refInId && refOutId
            ? refWeightLookup.get(`${refInId}->${refOutId}`)
            : undefined;
        const x = xWeights + c * step;
        const y = r * step;

        if (w) {
          const delta =
            isDiff
              ? mode === 'faithful'
                ? w.numValue - (refW?.numValue ?? 0)
                : opticalColorDelta(w.displayColor, refW?.displayColor ?? '#000000')
              : 0;
          const fillHex = isDiff ? getDiffColor(delta) : w.displayColor;
          const numVal = isDiff ? delta : mode === 'faithful' ? w.numValue : w.gain;

          ctx.fillStyle = fillHex;
          ctx.fillRect(x, y, cellSize, cellSize);
          drawSubtleNumber(x, y, fillHex, numVal);
          if (state.selected?.kind === 'weight' && state.selected.id === w.id) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.strokeRect(x + 1, y + 1, cellSize - 2, cellSize - 2);
          }
        } else {
          ctx.fillStyle = '#141923';
          ctx.fillRect(x, y, cellSize, cellSize);
          ctx.strokeStyle = '#252c3b';
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);
        }
      }

      // 3. Bias Vector Strip b[row]
      const outN = state.neurons[outId];
      if (outN) {
        const refOut = refState && refOutId ? refState.neurons[refOutId] : null;
        const deltaBias = refOut
          ? mode === 'faithful'
            ? outN.numBias - refOut.numBias
            : opticalColorDelta(outN.biasDisplayColor, refOut.biasDisplayColor)
          : 0;
        const deltaOut = refOut
          ? mode === 'faithful'
            ? outN.numOut - refOut.numOut
            : opticalColorDelta(outN.outColor, refOut.outColor)
          : 0;

        const biasHex = isDiff ? getDiffColor(deltaBias) : outN.biasDisplayColor;
        const outHex = isDiff ? getDiffColor(deltaOut) : outN.outColor;

        const isSel = state.selected?.kind === 'neuron' && state.selected.id === outId;
        ctx.fillStyle = biasHex;
        ctx.fillRect(xBias, r * step, cellSize, cellSize);
        drawSubtleNumber(xBias, r * step, biasHex, isDiff ? deltaBias : outN.numBias);

        // 4. Output Activation Vector Strip a[row]
        ctx.fillStyle = outHex;
        ctx.fillRect(xOut, r * step, cellSize, cellSize);
        drawSubtleNumber(xOut, r * step, outHex, isDiff ? deltaOut : outN.numOut);

        if (isSel) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 2;
          ctx.strokeRect(xOut + 1, r * step + 1, cellSize - 2, cellSize - 2);
        }
      }
    }
  }, [
    block,
    state,
    refState,
    refWeightLookup,
    isDiff,
    diffRangeMax,
    mode,
    cellSize,
    showNumbers,
    totalW,
    canvasH,
    rows,
    cols,
    step,
    xPrev,
    xWeights,
    xBias,
    xOut,
  ]);

  const hitTest = (ev: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * totalW;
    const y = ((ev.clientY - rect.top) / rect.height) * canvasH;

    if (x >= xPrev && x <= xPrev + cellSize) {
      const c = Math.floor(y / step);
      if (c >= 0 && c < cols) {
        const n = state.neurons[block.inIds[c]];
        if (n) {
          const refN = refState && block.refInIds?.[c] ? refState.neurons[block.refInIds[c]] : null;
          const delta = refN
            ? mode === 'faithful'
              ? n.numOut - refN.numOut
              : opticalColorDelta(n.outColor, refN.outColor)
            : undefined;
          return {
            kind: 'input' as const,
            neuron: n,
            label: `${n.label} (Layer Input)`,
            color: isDiff && delta !== undefined ? getDiffColor(delta) : n.outColor,
            numValue: n.numOut,
            refValue: refN?.numOut,
            deltaValue: delta,
          };
        }
      }
    }

    if (x >= xWeights && x < xWeights + cols * step) {
      const c = Math.floor((x - xWeights) / step);
      const r = Math.floor(y / step);
      if (r >= 0 && r < rows && c >= 0 && c < cols) {
        const inId = block.inIds[c];
        const outId = block.outIds[r];
        const w = block.weightLookup.get(`${inId}->${outId}`);
        if (w) {
          const src = state.neurons[inId];
          const dst = state.neurons[outId];
          const refInId = block.refInIds?.[c];
          const refOutId = block.refOutIds?.[r];
          const refW =
            refWeightLookup && refInId && refOutId
              ? refWeightLookup.get(`${refInId}->${refOutId}`)
              : undefined;
          const delta = isDiff
            ? mode === 'faithful'
              ? w.numValue - (refW?.numValue ?? 0)
              : opticalColorDelta(w.displayColor, refW?.displayColor ?? '#000000')
            : undefined;
          return {
            kind: 'weight' as const,
            weight: w,
            label: `W[${r + 1},${c + 1}]: ${src?.label} → ${dst?.label}`,
            color: isDiff && delta !== undefined ? getDiffColor(delta) : w.displayColor,
            numValue: w.numValue,
            refValue: refW?.numValue,
            deltaValue: delta,
          };
        }
      }
    }

    if (x >= xBias && x <= xBias + cellSize) {
      const r = Math.floor(y / step);
      if (r >= 0 && r < rows) {
        const n = state.neurons[block.outIds[r]];
        if (n) {
          const refN = refState && block.refOutIds?.[r] ? refState.neurons[block.refOutIds[r]] : null;
          const delta = refN
            ? mode === 'faithful'
              ? n.numBias - refN.numBias
              : opticalColorDelta(n.biasDisplayColor, refN.biasDisplayColor)
            : undefined;
          return {
            kind: 'bias' as const,
            neuron: n,
            label: `Bias[${r + 1}]: ${n.label}`,
            color: isDiff && delta !== undefined ? getDiffColor(delta) : n.biasDisplayColor,
            numValue: n.numBias,
            refValue: refN?.numBias,
            deltaValue: delta,
          };
        }
      }
    }

    if (x >= xOut && x <= xOut + cellSize) {
      const r = Math.floor(y / step);
      if (r >= 0 && r < rows) {
        const n = state.neurons[block.outIds[r]];
        if (n) {
          const refN = refState && block.refOutIds?.[r] ? refState.neurons[block.refOutIds[r]] : null;
          const delta = refN
            ? mode === 'faithful'
              ? n.numOut - refN.numOut
              : opticalColorDelta(n.outColor, refN.outColor)
            : undefined;
          return {
            kind: 'activation' as const,
            neuron: n,
            label: `Out[${r + 1}]: ${n.label}`,
            color: isDiff && delta !== undefined ? getDiffColor(delta) : n.outColor,
            numValue: n.numOut,
            refValue: refN?.numOut,
            deltaValue: delta,
          };
        }
      }
    }

    return null;
  };

  return (
    <div className="bg-[#181b22] border border-[#2d3340] rounded p-3.5 flex flex-col gap-2.5 shrink-0">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-xs font-semibold text-[#e2e8f0]">
            {block.prevLayerName} → {block.title}
          </h3>
          <p className="text-[11px] text-[#8e97a8] font-mono">
            W {rows}×{cols} · b {rows}×1 · {block.activation.toUpperCase()}
          </p>
        </div>

        <div className="flex items-center gap-3 text-[10px] font-mono text-[#8e97a8]">
          <span>[In]</span>
          <span>[W: {rows}×{cols}]</span>
          <span>[b]</span>
          <span>[Out]</span>
        </div>
      </div>

      <div className="overflow-auto max-w-full pb-1">
        <canvas
          ref={canvasRef}
          style={{ width: totalW, height: canvasH }}
          className="cursor-crosshair block"
          onMouseMove={(ev) => {
            const hit = hitTest(ev);
            if (!hit) {
              onHover(null);
              return;
            }
            onHover({
              layerTitle: block.title,
              kind: hit.kind,
              label: hit.label,
              color: hit.color,
              numValue: mode === 'faithful' ? hit.numValue : undefined,
              refValue: mode === 'faithful' ? hit.refValue : undefined,
              deltaValue: hit.deltaValue,
              clientX: ev.clientX,
              clientY: ev.clientY,
            });
          }}
          onMouseLeave={() => onHover(null)}
          onClick={(ev) => {
            const hit = hitTest(ev);
            if (!hit) return;
            if (hit.kind === 'weight') onSelectWeight(hit.weight.id);
            else onSelectNeuron(hit.neuron.id);
          }}
        />
      </div>
    </div>
  );
};

export const MatrixVisualizer: React.FC<MatrixVisualizerProps> = ({
  state,
  mode,
  focusedLayerIdx,
  onFocusLayer,
  onSelectNeuron,
  onSelectWeight,
  diffSources,
  activeDiffId,
  onChangeDiffId,
}) => {
  const [cellSize, setCellSize] = useState(32);
  const [showNumbers, setShowNumbers] = useState(false);
  const [hoverInfo, setHoverInfo] = useState<HoverInfo | null>(null);

  const activeDiffSource = useMemo(() => {
    if (activeDiffId === 'none') return null;
    const found = diffSources.find((s) => s.id === activeDiffId) || null;
    if (!found) return null;
    // Verify architecture dimensions still match
    if (found.state.layers.length !== state.layers.length) return null;
    for (let i = 0; i < state.layers.length; i++) {
      if (found.state.layers[i].neurons.length !== state.layers[i].neurons.length) return null;
    }
    return found;
  }, [activeDiffId, diffSources, state.layers]);

  const refState = activeDiffSource?.state || null;

  const weightLookup = useMemo(() => {
    const map = new Map<string, NetworkWeight>();
    for (const w of state.weights) {
      map.set(`${w.from}->${w.to}`, w);
    }
    return map;
  }, [state.weights]);

  const refWeightLookup = useMemo(() => {
    if (!refState) return null;
    const map = new Map<string, NetworkWeight>();
    for (const w of refState.weights) {
      map.set(`${w.from}->${w.to}`, w);
    }
    return map;
  }, [refState]);

  const blocks = useMemo<LayerMatrixBlock[]>(() => {
    const out: LayerMatrixBlock[] = [];
    for (let li = 1; li < state.layers.length; li++) {
      if (focusedLayerIdx !== null && focusedLayerIdx !== 0 && focusedLayerIdx !== li) {
        continue;
      }
      const prev = state.layers[li - 1];
      const cur = state.layers[li];
      const refPrev = refState?.layers[li - 1];
      const refCur = refState?.layers[li];
      out.push({
        layerIdx: li,
        title: cur.name,
        activation: cur.activation,
        prevLayerName: prev.name,
        inIds: prev.neurons,
        outIds: cur.neurons,
        refInIds: refPrev?.neurons,
        refOutIds: refCur?.neurons,
        weightLookup,
      });
    }
    return out;
  }, [state.layers, refState, focusedLayerIdx, weightLookup]);

  const diffRangeMax = useMemo(() => {
    if (!refState || !refWeightLookup) return state.calibration.weightRange;
    let maxAbs = 0.05;
    for (let li = 1; li < state.layers.length; li++) {
      const prev = state.layers[li - 1];
      const cur = state.layers[li];
      const refPrev = refState.layers[li - 1];
      const refCur = refState.layers[li];
      if (!refPrev || !refCur) continue;
      for (let r = 0; r < cur.neurons.length; r++) {
        const outId = cur.neurons[r];
        const refOutId = refCur.neurons[r];
        for (let c = 0; c < prev.neurons.length; c++) {
          const inId = prev.neurons[c];
          const refInId = refPrev.neurons[c];
          const w = weightLookup.get(`${inId}->${outId}`);
          const refW = refWeightLookup.get(`${refInId}->${refOutId}`);
          if (w) {
            const d =
              mode === 'faithful'
                ? Math.abs(w.numValue - (refW?.numValue ?? 0))
                : Math.abs(opticalColorDelta(w.displayColor, refW?.displayColor ?? '#000000'));
            if (d > maxAbs) maxAbs = d;
          }
        }
      }
    }
    return maxAbs;
  }, [refState, refWeightLookup, state.layers, state.calibration.weightRange, weightLookup, mode]);

  const displayRange = refState ? diffRangeMax : state.calibration.weightRange;

  const scaleGradient = useMemo(() => {
    const M = displayRange;
    const stops: string[] = [];
    for (let i = 0; i <= 10; i++) {
      const v = -M + (2 * M * i) / 10;
      const col = encodeScalarToColor(v, M, state.calibration.scaleId);
      stops.push(`${col} ${i * 10}%`);
    }
    return `linear-gradient(to right, ${stops.join(', ')})`;
  }, [displayRange, state.calibration.scaleId]);

  const scaleSpec = DIVERGING_SCALES[state.calibration.scaleId];

  useEffect(() => {
    const maxDim = Math.max(1, ...state.layers.map((l) => l.neurons.length));
    if (maxDim > 64) setCellSize(8);
    else if (maxDim > 24) setCellSize(16);
    else if (maxDim > 10) setCellSize(24);
    else setCellSize(34);
  }, [state.meta.importedAt, state.layers.length]);

  const toggleNumbers = () => {
    setShowNumbers((prev) => {
      const next = !prev;
      if (next && cellSize < 28) {
        setCellSize(30);
      }
      return next;
    });
  };

  return (
    <div className="relative flex-1 flex flex-col min-w-0 min-h-0 bg-[#12141a] overflow-hidden">
      {/* Matrix Sub-Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-3 py-1.5 border-b border-[#2a303c] bg-[#181b22] text-xs shrink-0">
        <div className="flex items-center gap-1.5 overflow-x-auto">
          <span className="flex items-center gap-1.5 text-[#8e97a8] font-medium whitespace-nowrap shrink-0">
            <Layers className="w-3.5 h-3.5 text-[#60a5fa]" />
            Matrix:
          </span>
          <button
            type="button"
            onClick={() => onFocusLayer(null)}
            className={`px-2 py-0.5 rounded text-xs transition-colors whitespace-nowrap shrink-0 ${
              focusedLayerIdx === null
                ? 'bg-[#2563eb]/25 text-[#93c5fd] border border-[#3b82f6]/50'
                : 'text-[#94a3b8] hover:text-white border border-transparent hover:border-[#333b4a]'
            }`}
          >
            All ({Math.max(0, state.layers.length - 1)})
          </button>
          {state.layers.slice(1).map((layer, idx) => {
            const li = idx + 1;
            return (
              <button
                key={layer.id}
                type="button"
                onClick={() => onFocusLayer(li)}
                className={`px-2 py-0.5 rounded text-xs transition-colors whitespace-nowrap shrink-0 ${
                  focusedLayerIdx === li
                    ? 'bg-[#2563eb]/25 text-[#93c5fd] border border-[#3b82f6]/50'
                    : 'text-[#94a3b8] hover:text-white border border-transparent hover:border-[#333b4a]'
                }`}
              >
                W{li}: {layer.name}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {/* Model Diffing selector */}
          <div className="inline-flex items-center gap-1.5 bg-[#111318] border border-[#333b4a] rounded px-2 py-0.5">
            <GitCompare className={`w-3.5 h-3.5 shrink-0 ${refState ? 'text-[#38bdf8]' : 'text-[#8e97a8]'}`} />
            <select
              value={activeDiffSource ? activeDiffSource.id : 'none'}
              onChange={(e) => onChangeDiffId(e.target.value)}
              aria-label="Matrix Diff Comparison"
              className="bg-transparent text-xs text-[#e2e8f0] focus:outline-none cursor-pointer"
            >
              <option value="none" className="bg-[#181b22]">
                View: Live Values
              </option>
              {diffSources.map((src) => (
                <option key={src.id} value={src.id} className="bg-[#181b22]">
                  {src.label}
                </option>
              ))}
            </select>
          </div>

          {/* Toggle compact weights inside color cells */}
          <button
            type="button"
            onClick={toggleNumbers}
            title="Show compact numerical values inside matrix color cells"
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded border text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
              showNumbers
                ? 'bg-[#1e3a5f] border-[#38bdf8] text-[#e0f2fe]'
                : 'bg-[#1f232c] border-[#333b4a] text-[#cbd5e1] hover:bg-[#282d38]'
            }`}
          >
            <Hash className="w-3.5 h-3.5" />
            Cell Numbers: {showNumbers ? 'ON' : 'OFF'}
          </button>

          <div className="flex items-center gap-1 border-l border-[#2d3340] pl-2">
            <button
              type="button"
              onClick={() => setCellSize((s) => Math.max(6, s - 4))}
              className="p-1 rounded bg-[#1f232c] border border-[#333b4a] text-[#cbd5e1] hover:bg-[#282d38]"
              title="Decrease Cell Size"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="font-mono text-[11px] text-[#94a3b8] w-9 text-center">
              {cellSize}px
            </span>
            <button
              type="button"
              onClick={() => setCellSize((s) => Math.min(52, s + 4))}
              className="p-1 rounded bg-[#1f232c] border border-[#333b4a] text-[#cbd5e1] hover:bg-[#282d38]"
              title="Increase Cell Size"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setCellSize(32)}
              className="p-1 rounded bg-[#1f232c] border border-[#333b4a] text-[#cbd5e1] hover:bg-[#282d38]"
              title="Reset Cell Size"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Calibrated Color Scale Bar */}
      <div className="px-3 py-1.5 border-b border-[#2a303c] bg-[#151820] flex flex-wrap items-center justify-between gap-3 shrink-0">
        {mode === 'faithful' || refState ? (
          <div className="flex items-center gap-2.5 flex-1 min-w-[260px]">
            <span className="text-[11px] font-medium text-[#94a3b8] whitespace-nowrap">
              {refState ? `DIFF Δ (${activeDiffSource?.label.replace('Diff vs ', '')})` : scaleSpec.label}
            </span>
            <span className="font-mono text-[11px] text-[#38bdf8] whitespace-nowrap">
              −{displayRange.toFixed(2)}
            </span>
            <div
              className="h-2.5 flex-1 max-w-sm rounded-sm border border-[#333b4a] relative"
              style={{ background: scaleGradient }}
            >
              <div className="absolute left-1/2 -top-0.5 -bottom-0.5 w-px bg-white/60" />
            </div>
            <span className="font-mono text-[11px] text-[#fbbf24] whitespace-nowrap">
              +{displayRange.toFixed(2)}
            </span>
            <span className="text-[11px] text-[#8e97a8] font-mono whitespace-nowrap">
              {refState
                ? 'Center = Zero Δ'
                : `[${state.calibration.weightMin.toFixed(2)}, ${state.calibration.weightMax.toFixed(2)}]`}
            </span>
          </div>
        ) : (
          <div className="text-[11px] text-[#94a3b8]">
            Optical Simulation Mode · Cells encode chromatic weight crystals, bias light, and photon output
          </div>
        )}

        <span className="text-[11px] text-[#8e97a8]">
          Click any cell to edit in Left Dock
        </span>
      </div>

      {/* Matrix Blocks Area */}
      <div className="flex-1 overflow-auto p-4">
        <div className="flex flex-wrap items-start gap-4">
          {blocks.map((block) => (
            <MatrixCanvasBlock
              key={block.layerIdx}
              block={block}
              state={state}
              refState={refState}
              refWeightLookup={refWeightLookup}
              diffRangeMax={diffRangeMax}
              mode={mode}
              cellSize={cellSize}
              showNumbers={showNumbers}
              onHover={setHoverInfo}
              onSelectNeuron={onSelectNeuron}
              onSelectWeight={onSelectWeight}
            />
          ))}
        </div>
      </div>

      {/* Hover Tooltip */}
      {hoverInfo && (
        <div
          className="fixed z-50 pointer-events-none bg-[#181b22]/95 border border-[#3b4454] rounded px-2.5 py-1.5 shadow-xl flex items-center gap-2 text-xs"
          style={{
            left: Math.min(window.innerWidth - 280, hoverInfo.clientX + 14),
            top: Math.min(window.innerHeight - 90, hoverInfo.clientY + 14),
          }}
        >
          <span
            className="w-3.5 h-3.5 rounded-sm border border-white/40 shrink-0"
            style={{ backgroundColor: hoverInfo.color }}
          />
          <div>
            <div className="font-medium text-[#e2e8f0]">{hoverInfo.label}</div>
            <div className="font-mono text-[11px] text-[#94a3b8]">
              {hoverInfo.deltaValue !== undefined ? (
                <>
                  <span>Δ {hoverInfo.deltaValue >= 0 ? '+' : ''}{hoverInfo.deltaValue.toFixed(4)}</span>
                  {hoverInfo.numValue !== undefined && hoverInfo.refValue !== undefined && (
                    <span> · Cur {hoverInfo.numValue.toFixed(3)} / Ref {hoverInfo.refValue.toFixed(3)}</span>
                  )}
                </>
              ) : (
                <>
                  {hoverInfo.color.toUpperCase()}
                  {hoverInfo.numValue !== undefined && ` · ${hoverInfo.numValue.toFixed(4)}`}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
