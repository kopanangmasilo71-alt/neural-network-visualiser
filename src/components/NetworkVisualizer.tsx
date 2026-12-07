import React, { useMemo, useState } from 'react';
import { ZoomIn, ZoomOut, RotateCcw, Layers, ChevronLeft, ChevronRight } from 'lucide-react';
import { contrastText } from '../core/colorEncoding';
import type { NetworkState, SimulationMode } from '../core/types';

interface NetworkVisualizerProps {
  state: NetworkState;
  mode: SimulationMode;
  animatePhotons: boolean;
  connectMode: { active: boolean; fromId: string | null };
  focusedLayerIdx: number | null;
  onFocusLayer: (idx: number | null) => void;
  onSelectNeuron: (id: string) => void;
  onSelectWeight: (id: string) => void;
  onAddNeuron: (layerIdx: number) => void;
  onCancelConnect: () => void;
}

const MAX_NEURONS_PER_LAYER_WINDOW = 16;

function midpoint(a: { x: number; y: number }, b: { x: number; y: number }) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

export const NetworkVisualizer: React.FC<NetworkVisualizerProps> = ({
  state,
  mode,
  animatePhotons,
  connectMode,
  focusedLayerIdx,
  onFocusLayer,
  onSelectNeuron,
  onSelectWeight,
  onAddNeuron,
  onCancelConnect,
}) => {
  const [zoom, setZoom] = useState(1);
  const [layerOffsets, setLayerOffsets] = useState<Record<number, number>>({});

  // Determine which layer indices are visible based on Layer Navigation focus
  const visibleLayerIndices = useMemo(() => {
    if (focusedLayerIdx === null) {
      return state.layers.map((_, idx) => idx);
    }
    const clamped = Math.max(0, Math.min(state.layers.length - 1, focusedLayerIdx));
    const indices = new Set<number>([clamped]);
    if (clamped > 0) indices.add(clamped - 1);
    if (clamped < state.layers.length - 1) indices.add(clamped + 1);
    return Array.from(indices).sort((a, b) => a - b);
  }, [state.layers, focusedLayerIdx]);

  // Slice neurons per visible layer if a layer has > MAX_NEURONS_PER_LAYER_WINDOW
  const slicedNeuronsByLayer = useMemo(() => {
    const map = new Map<number, { ids: string[]; total: number; start: number }>();
    for (const li of visibleLayerIndices) {
      const layer = state.layers[li];
      if (!layer) continue;
      const total = layer.neurons.length;
      const maxWin = MAX_NEURONS_PER_LAYER_WINDOW;
      const start = Math.min(layerOffsets[li] || 0, Math.max(0, total - maxWin));
      const ids = total > maxWin ? layer.neurons.slice(start, start + maxWin) : layer.neurons;
      map.set(li, { ids, total, start });
    }
    return map;
  }, [visibleLayerIndices, state.layers, layerOffsets]);

  const layout = useMemo(() => {
    const numVis = Math.max(1, visibleLayerIndices.length);
    const maxNeurons = Math.max(
      1,
      ...Array.from(slicedNeuronsByLayer.values()).map((v) => v.ids.length)
    );

    const width = Math.max(920, numVis * 270 + 110);
    const height = Math.max(580, maxNeurons * 108 + 150);

    const xPad = 135;
    const yTop = 98;
    const yBottom = 64;
    const usableW = width - xPad * 2;
    const usableH = height - yTop - yBottom;

    const positions: Record<string, { x: number; y: number; layerIdx: number }> = {};
    const layerXs = new Map<number, number>();

    visibleLayerIndices.forEach((li, visIdx) => {
      const x = numVis === 1 ? width / 2 : xPad + (visIdx / (numVis - 1)) * usableW;
      layerXs.set(li, x);
      const slice = slicedNeuronsByLayer.get(li);
      const ids = slice?.ids || [];
      const count = ids.length;
      ids.forEach((nid, ni) => {
        const y =
          count === 1
            ? yTop + usableH / 2
            : yTop + ((ni + 0.5) / count) * usableH;
        positions[nid] = { x, y, layerIdx: li };
      });
    });

    return { width, height, positions, layerXs };
  }, [visibleLayerIndices, slicedNeuronsByLayer]);

  const visibleWeights = useMemo(() => {
    return state.weights.filter(
      (w) => layout.positions[w.from] && layout.positions[w.to]
    );
  }, [state.weights, layout.positions]);

  const shiftWindow = (li: number, delta: number, total: number) => {
    setLayerOffsets((prev) => {
      const cur = prev[li] || 0;
      const next = Math.max(0, Math.min(Math.max(0, total - MAX_NEURONS_PER_LAYER_WINDOW), cur + delta));
      return { ...prev, [li]: next };
    });
  };

  return (
    <div className="relative flex-1 flex flex-col min-w-0 min-h-0 bg-[#12141a] lab-grid-bg overflow-hidden">
      {/* Stage Navigation & Zoom HUD */}
      <div className="flex items-center justify-between gap-3 px-3 py-1.5 border-b border-[#2a303c] bg-[#181b22] text-xs shrink-0">
        <div className="flex items-center gap-1.5 overflow-x-auto">
          <span className="flex items-center gap-1.5 text-[#8e97a8] font-medium whitespace-nowrap shrink-0">
            <Layers className="w-3.5 h-3.5 text-[#60a5fa]" />
            Layer:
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
            All ({state.layers.length})
          </button>
          {state.layers.map((layer, li) => (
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
              {layer.name} ({layer.neurons.length})
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.55, Number((z - 0.15).toFixed(2))))}
            title="Zoom Out"
            className="p-1 rounded bg-[#1f232c] border border-[#333b4a] text-[#cbd5e1] hover:bg-[#282d38]"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="font-mono text-[11px] text-[#94a3b8] w-10 text-center">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(1.85, Number((z + 0.15).toFixed(2))))}
            title="Zoom In"
            className="p-1 rounded bg-[#1f232c] border border-[#333b4a] text-[#cbd5e1] hover:bg-[#282d38]"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              onFocusLayer(null);
            }}
            title="Reset View"
            className="p-1 rounded bg-[#1f232c] border border-[#333b4a] text-[#cbd5e1] hover:bg-[#282d38]"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Connect Mode Banner */}
      {connectMode.active && (
        <div className="absolute top-14 left-1/2 -translate-x-1/2 z-20 flex items-center gap-3 px-4 py-2 rounded-lg bg-[#103026]/95 border border-[#38e59c] text-[#d5ffef] text-xs font-semibold shadow-lg">
          <span>
            {!connectMode.fromId
              ? 'Step 1: Click a SOURCE neuron (any layer except Output)'
              : `Step 2: Click a TARGET neuron in a later layer than "${state.neurons[connectMode.fromId]?.label}"`}
          </span>
          <button
            type="button"
            onClick={onCancelConnect}
            className="px-2.5 py-0.5 rounded bg-[#184838] border border-[#38e59c]/50 hover:bg-[#1f5e49] text-white"
          >
            Cancel
          </button>
        </div>
      )}

      {/* Interactive SVG Canvas */}
      <div className="flex-1 overflow-auto relative">
        <div
          style={{
            width: layout.width * zoom,
            height: layout.height * zoom,
            minWidth: '100%',
            minHeight: '100%',
          }}
          className="flex items-start justify-start"
        >
          <svg
            width={layout.width * zoom}
            height={layout.height * zoom}
            viewBox={`0 0 ${layout.width} ${layout.height}`}
            className="block select-none"
          >
            <defs>
              <filter id="softGlow" x="-50%" y="-50%" width="200%" height="200%">
                <feGaussianBlur stdDeviation="4.5" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {/* Layer Headers & Add Neuron / Slice Controls */}
            {visibleLayerIndices.map((li) => {
              const layer = state.layers[li];
              const x = layout.layerXs.get(li) || 0;
              const slice = slicedNeuronsByLayer.get(li);
              const isFocused = focusedLayerIdx === li;

              return (
                <g key={layer.id}>
                  <text
                    x={x}
                    y={24}
                    textAnchor="middle"
                    fill={isFocused ? '#38bdf8' : '#9aa8c7'}
                    fontSize="12"
                    fontWeight="700"
                    letterSpacing="0.6"
                    className="cursor-pointer"
                    onClick={() => onFocusLayer(isFocused ? null : li)}
                  >
                    {layer.name.toUpperCase()}
                    {layer.type !== 'input' ? ` · ${layer.activation.toUpperCase()}` : ''}
                  </text>

                  {/* + Neuron button */}
                  <g
                    className="cursor-pointer"
                    onClick={() => onAddNeuron(li)}
                  >
                    <rect
                      x={x - 38}
                      y={33}
                      width={76}
                      height={22}
                      rx={6}
                      fill="#151b2b"
                      stroke="#2d3a5c"
                      strokeWidth={1.2}
                    />
                    <text
                      x={x}
                      y={48}
                      textAnchor="middle"
                      fill="#cfe3ff"
                      fontSize="11"
                      fontWeight="600"
                    >
                      + Neuron
                    </text>
                  </g>

                  {/* Windowing indicator for large imported layers */}
                  {slice && slice.total > MAX_NEURONS_PER_LAYER_WINDOW && (
                    <g>
                      <text
                        x={x}
                        y={72}
                        textAnchor="middle"
                        fill="#8b98b8"
                        fontSize="10"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        Showing {slice.start + 1}–{slice.start + slice.ids.length} of {slice.total}
                      </text>
                      <g
                        className="cursor-pointer"
                        onClick={() => shiftWindow(li, -MAX_NEURONS_PER_LAYER_WINDOW, slice.total)}
                      >
                        <rect x={x - 68} y={60} width={16} height={16} rx={3} fill="#151b2b" stroke="#2d3a5c" />
                        <text x={x - 60} y={71} textAnchor="middle" fill="#cbd5e1" fontSize="10">
                          ‹
                        </text>
                      </g>
                      <g
                        className="cursor-pointer"
                        onClick={() => shiftWindow(li, MAX_NEURONS_PER_LAYER_WINDOW, slice.total)}
                      >
                        <rect x={x + 52} y={60} width={16} height={16} rx={3} fill="#151b2b" stroke="#2d3a5c" />
                        <text x={x + 60} y={71} textAnchor="middle" fill="#cbd5e1" fontSize="10">
                          ›
                        </text>
                      </g>
                    </g>
                  )}
                </g>
              );
            })}

            {/* Weight Waveguides & Optical Crystals */}
            <g>
              {visibleWeights.map((w) => {
                const pFrom = layout.positions[w.from];
                const pTo = layout.positions[w.to];
                const srcNeuron = state.neurons[w.from];
                if (!pFrom || !pTo || !srcNeuron) return null;

                const isSelected =
                  state.selected?.kind === 'weight' && state.selected.id === w.id;
                const span = pTo.layerIdx - pFrom.layerIdx;
                const dx = pTo.x - pFrom.x;
                const arch = span > 1 ? -55 * (span - 1) : 0;

                const p0 = { x: pFrom.x + 26, y: pFrom.y };
                const p3 = { x: pTo.x - 26, y: pTo.y };
                const p1 = { x: p0.x + dx * 0.42, y: p0.y + arch };
                const p2 = { x: p0.x + dx * 0.58, y: p3.y + arch };

                const q0 = midpoint(p0, p1);
                const q1 = midpoint(p1, p2);
                const q2 = midpoint(p2, p3);
                const r0 = midpoint(q0, q1);
                const r1 = midpoint(q1, q2);
                const midPt = midpoint(r0, r1);

                const dIn = `M ${p0.x} ${p0.y} C ${q0.x} ${q0.y}, ${r0.x} ${r0.y}, ${midPt.x} ${midPt.y}`;
                const dOut = `M ${midPt.x} ${midPt.y} C ${r1.x} ${r1.y}, ${q2.x} ${q2.y}, ${p3.x} ${p3.y}`;

                const inDim = srcNeuron.outColor === '#000000';
                const outDim = w.outColor === '#000000';
                const crystalColor = w.displayColor;

                const showDetails = visibleWeights.length <= 160 || isSelected;

                return (
                  <g
                    key={w.id}
                    className="cursor-pointer"
                    onClick={(ev) => {
                      ev.stopPropagation();
                      onSelectWeight(w.id);
                    }}
                  >
                    <path
                      d={`${dIn} ${dOut}`}
                      fill="none"
                      stroke="transparent"
                      strokeWidth={14}
                    />

                    {isSelected && (
                      <>
                        <path
                          d={dIn}
                          fill="none"
                          stroke="#ffffff"
                          strokeOpacity={0.45}
                          strokeWidth={9}
                          strokeLinecap="round"
                        />
                        <path
                          d={dOut}
                          fill="none"
                          stroke="#ffffff"
                          strokeOpacity={0.45}
                          strokeWidth={9}
                          strokeLinecap="round"
                        />
                      </>
                    )}

                    <path
                      id={`path-in-${w.id}`}
                      d={dIn}
                      fill="none"
                      stroke={inDim ? '#2b3348' : srcNeuron.outColor}
                      strokeWidth={isSelected ? 4 : showDetails ? 2.6 : 1.5}
                      strokeOpacity={inDim ? 0.5 : 0.8}
                      strokeDasharray={inDim ? '4 4' : undefined}
                    />

                    <path
                      id={`path-out-${w.id}`}
                      d={dOut}
                      fill="none"
                      stroke={outDim ? '#2b3348' : w.outColor}
                      strokeWidth={isSelected ? 4.4 : showDetails ? 3 : 1.6}
                      strokeOpacity={outDim ? 0.5 : 0.9}
                      strokeDasharray={outDim ? '4 4' : undefined}
                      filter={!outDim && showDetails ? 'url(#softGlow)' : undefined}
                    />

                    {animatePhotons && visibleWeights.length <= 80 && (
                      <>
                        {!inDim && (
                          <circle r={3.2} fill={srcNeuron.outColor} filter="url(#softGlow)">
                            <animateMotion dur="1.5s" repeatCount="indefinite">
                              <mpath href={`#path-in-${w.id}`} />
                            </animateMotion>
                          </circle>
                        )}
                        {!outDim && (
                          <circle r={3.6} fill={w.outColor} filter="url(#softGlow)">
                            <animateMotion dur="1.5s" begin="0.75s" repeatCount="indefinite">
                              <mpath href={`#path-out-${w.id}`} />
                            </animateMotion>
                          </circle>
                        )}
                      </>
                    )}

                    {/* Weight Crystal Badge at Midpoint */}
                    {showDetails && (
                      <g transform={`translate(${midPt.x}, ${midPt.y})`}>
                        <polygon
                          points="0,-10 10,0 0,10 -10,0"
                          fill={crystalColor}
                          stroke={isSelected ? '#ffffff' : '#94a3c8'}
                          strokeWidth={isSelected ? 2.4 : 1.3}
                          filter={crystalColor !== '#000000' ? 'url(#softGlow)' : undefined}
                        />
                        {mode === 'optical' && Math.abs(w.gain - 1) > 0.05 && (
                          <text
                            x={0}
                            y={-14}
                            textAnchor="middle"
                            fill="#a8b7d9"
                            fontSize="9"
                            fontFamily="IBM Plex Mono, monospace"
                          >
                            ×{w.gain.toFixed(1)}
                          </text>
                        )}
                      </g>
                    )}
                  </g>
                );
              })}
            </g>

            {/* Neurons */}
            <g>
              {visibleLayerIndices.map((li) => {
                const layer = state.layers[li];
                const slice = slicedNeuronsByLayer.get(li);
                const ids = slice?.ids || [];

                return ids.map((nid) => {
                  const n = state.neurons[nid];
                  const pos = layout.positions[nid];
                  if (!n || !pos) return null;

                  const isSelected =
                    state.selected?.kind === 'neuron' && state.selected.id === nid;
                  const isConnectSource =
                    connectMode.active && connectMode.fromId === nid;
                  const isValidTarget =
                    connectMode.active &&
                    connectMode.fromId !== null &&
                    li >
                      state.layers.findIndex((L) =>
                        L.neurons.includes(connectMode.fromId!)
                      );

                  return (
                    <g
                      key={nid}
                      transform={`translate(${pos.x}, ${pos.y})`}
                      className="cursor-pointer"
                      onClick={(ev) => {
                        ev.stopPropagation();
                        onSelectNeuron(nid);
                      }}
                    >
                      <circle
                        r={31}
                        fill="none"
                        stroke={
                          isConnectSource || isValidTarget ? '#38e59c' : '#ffffff'
                        }
                        strokeWidth={isSelected || isConnectSource ? 2.4 : 1.4}
                        strokeDasharray={isValidTarget ? '4 3' : undefined}
                        opacity={
                          isSelected || isConnectSource || isValidTarget ? 0.95 : 0
                        }
                      />

                      {n.outColor !== '#000000' && (
                        <circle
                          r={26}
                          fill={n.outColor}
                          opacity={0.26}
                          filter="url(#softGlow)"
                        />
                      )}

                      {layer.type === 'input' ? (
                        <>
                          <circle
                            r={23}
                            fill={n.outColor}
                            stroke={isSelected ? '#ffffff' : '#7486b0'}
                            strokeWidth={isSelected ? 2.6 : 1.8}
                          />
                          <text
                            x={0}
                            y={4}
                            textAnchor="middle"
                            fill={contrastText(n.outColor)}
                            fontSize="9"
                            fontWeight="700"
                          >
                            IN
                          </text>
                        </>
                      ) : (
                        <>
                          {/* Outer ring = Sum + Bias */}
                          <circle
                            r={24}
                            fill="#0b0f1a"
                            stroke={
                              n.sumColor === '#000000' ? '#455377' : n.sumColor
                            }
                            strokeWidth={4.2}
                          />
                          {/* Inner core = Output Activation Color */}
                          <circle
                            r={18}
                            fill={n.outColor}
                            stroke="#1c2336"
                            strokeWidth={1.5}
                          />
                          {/* Top-left dot = Bias Color */}
                          <circle
                            cx={-17}
                            cy={-17}
                            r={5.5}
                            fill={n.biasDisplayColor}
                            stroke="#c7d4f2"
                            strokeWidth={1.1}
                          >
                            <title>Bias Color: {n.biasDisplayColor}</title>
                          </circle>
                          {/* Top-right crystal = Nonlinearity Color */}
                          {mode === 'optical' && (
                            <polygon
                              points="17,-23 23,-17 17,-11 11,-17"
                              fill={n.nonlinearityColor}
                              stroke="#c7d4f2"
                              strokeWidth={1.1}
                            >
                              <title>Nonlinearity Crystal: {n.nonlinearityColor}</title>
                            </polygon>
                          )}
                        </>
                      )}

                      <text
                        x={0}
                        y={40}
                        textAnchor="middle"
                        fill="#e7eefc"
                        fontSize="11"
                        fontWeight="600"
                      >
                        {n.label}
                      </text>
                      <text
                        x={0}
                        y={53}
                        textAnchor="middle"
                        fill="#8896b8"
                        fontSize="10"
                        fontFamily="IBM Plex Mono, monospace"
                      >
                        {mode === 'faithful'
                          ? `${n.numOut.toFixed(2)} · ${n.outColor.toUpperCase()}`
                          : n.outColor.toUpperCase()}
                      </text>
                    </g>
                  );
                });
              })}
            </g>
          </svg>
        </div>
      </div>

      {/* Unused icon import suppression if needed */}
      <span className="hidden">
        <ChevronLeft />
        <ChevronRight />
      </span>
    </div>
  );
};
