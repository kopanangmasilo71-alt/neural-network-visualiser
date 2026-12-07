import React, { useState } from 'react';
import {
  PanelLeftClose,
  PanelLeftOpen,
  Sliders,
  FolderTree,
  Palette,
  Activity,
  Play,
  Pause,
  StepForward,
  RotateCcw,
  Plus,
  Trash2,
  ChevronRight,
  ChevronDown,
} from 'lucide-react';
import {
  DIVERGING_SCALES,
  PRESET_SWATCHES,
  describeHue,
  encodeScalarToColor,
  decodeColorToScalar,
  hexToRgb,
  rgbToHex,
} from '../core/colorEncoding';
import type { TrainingSample } from '../core/trainingEngine';
import type {
  DivergingScaleId,
  NetworkState,
  NumericalActivation,
  SimulationMode,
} from '../core/types';

export type SidebarTab = 'inspector' | 'layers' | 'calibrate' | 'train';

interface LeftDockSidebarProps {
  state: NetworkState;
  mode: SimulationMode;
  collapsed: boolean;
  onToggleCollapse: () => void;
  activeTab: SidebarTab;
  onChangeTab: (tab: SidebarTab) => void;
  onUpdateWeightColor: (weightId: string, hex: string) => void;
  onUpdateWeightNumeric: (weightId: string, value: number) => void;
  onUpdateWeightGain: (weightId: string, gain: number) => void;
  onDeleteWeight: (weightId: string) => void;
  onUpdateInputColor: (neuronId: string, hex: string) => void;
  onUpdateInputNumeric: (neuronId: string, value: number) => void;
  onUpdateBiasColor: (neuronId: string, hex: string) => void;
  onUpdateBiasNumeric: (neuronId: string, value: number) => void;
  onUpdateNonlinearityColor: (neuronId: string, hex: string) => void;
  onUpdateLayerActivation: (layerIdx: number, activation: NumericalActivation) => void;
  onAutoConnectNeuron: (neuronId: string) => void;
  onDeleteNeuron: (neuronId: string) => void;
  onSelectWeight: (weightId: string) => void;
  onSelectNeuron: (neuronId: string) => void;
  onFocusLayer: (idx: number | null) => void;
  onUpdateCalibration: (patch: Partial<NetworkState['calibration']>) => void;
  trainingSamples: TrainingSample[];
  onUpdateTrainingSamples: (samples: TrainingSample[]) => void;
  onResetDefaultSamples: () => void;
  onApplySamplePreview: (sample: TrainingSample) => void;
  isTraining: boolean;
  onToggleTraining: () => void;
  onStepEpoch: () => void;
  onRandomizeForTraining: () => void;
  learningRate: number;
  onChangeLearningRate: (lr: number) => void;
  lossHistory: number[];
  currentEpoch: number;
}

const ColorChip: React.FC<{ hex: string; label?: string }> = ({ hex, label }) => (
  <span className="inline-flex items-center gap-1.5 bg-[#1c2029] border border-[#2f3644] rounded px-1.5 py-0.5 text-[11px] font-mono text-[#e2e8f0]">
    <span
      className="w-2.5 h-2.5 rounded-[2px] border border-white/35 shrink-0"
      style={{ backgroundColor: hex }}
    />
    <span>{label || `${hex.toUpperCase()} (${describeHue(hexToRgb(hex))})`}</span>
  </span>
);

interface ColorEditorProps {
  currentHex: string;
  onChangeHex: (hex: string) => void;
  numericProps?: {
    value: number;
    rangeMax: number;
    onChangeNumeric: (val: number) => void;
  };
}

const ColorEditor: React.FC<ColorEditorProps> = ({
  currentHex,
  onChangeHex,
  numericProps,
}) => {
  const rgb = hexToRgb(currentHex).map((v) => Math.round(v * 255));

  const updateChannel = (idx: number, byteVal: number) => {
    const next = [...rgb];
    next[idx] = byteVal;
    onChangeHex(rgbToHex([next[0] / 255, next[1] / 255, next[2] / 255]));
  };

  return (
    <div className="flex flex-col gap-2">
      {numericProps && (
        <div className="bg-[#111318] border border-[#2a303c] rounded p-2 flex flex-col gap-1.5">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="text-[#8e97a8]">Numeric Value</span>
            <input
              type="number"
              step={0.05}
              value={Number(numericProps.value.toFixed(4))}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (!Number.isNaN(v)) numericProps.onChangeNumeric(v);
              }}
              className="w-20 bg-[#1c2029] border border-[#333b4a] rounded px-1.5 py-0.5 text-right font-mono text-xs text-[#e2e8f0]"
            />
          </div>
          <input
            type="range"
            min={-numericProps.rangeMax}
            max={numericProps.rangeMax}
            step={numericProps.rangeMax / 100}
            value={Math.max(
              -numericProps.rangeMax,
              Math.min(numericProps.rangeMax, numericProps.value)
            )}
            onChange={(e) => numericProps.onChangeNumeric(parseFloat(e.target.value))}
            className="w-full accent-[#60a5fa] cursor-pointer"
          />
          <div className="flex justify-between text-[10px] font-mono text-[#7c8698]">
            <span>−{numericProps.rangeMax.toFixed(2)}</span>
            <span>0.00</span>
            <span>+{numericProps.rangeMax.toFixed(2)}</span>
          </div>
        </div>
      )}

      <div className="flex items-center gap-2">
        <input
          type="color"
          value={currentHex}
          onChange={(e) => onChangeHex(e.target.value)}
          className="w-9 h-8 rounded border border-[#333b4a] bg-transparent cursor-pointer p-0.5 shrink-0"
          title="Pick Color"
        />
        <input
          type="text"
          value={currentHex.toUpperCase()}
          onChange={(e) => {
            let v = e.target.value.trim();
            if (!v.startsWith('#')) v = '#' + v;
            if (/^#[0-9a-fA-F]{6}$/.test(v)) onChangeHex(v.toLowerCase());
          }}
          className="flex-1 bg-[#111318] border border-[#2a303c] rounded px-2 py-1 font-mono text-xs text-[#e2e8f0]"
        />
      </div>

      <div className="grid grid-cols-8 gap-1">
        {PRESET_SWATCHES.map((sw) => (
          <button
            key={sw}
            type="button"
            onClick={() => onChangeHex(sw)}
            title={describeHue(hexToRgb(sw))}
            className="h-4 rounded-sm border border-white/20 hover:scale-110 transition-transform"
            style={{ backgroundColor: sw }}
          />
        ))}
      </div>

      {(['R', 'G', 'B'] as const).map((ch, idx) => (
        <div
          key={ch}
          className="grid grid-cols-[16px_1fr_28px] items-center gap-1.5 text-[11px] font-mono text-[#8e97a8]"
        >
          <span>{ch}</span>
          <input
            type="range"
            min={0}
            max={255}
            value={rgb[idx]}
            onChange={(e) => updateChannel(idx, Number(e.target.value))}
            className="w-full accent-[#60a5fa] cursor-pointer"
          />
          <span className="text-right">{rgb[idx]}</span>
        </div>
      ))}
    </div>
  );
};

export const LeftDockSidebar: React.FC<LeftDockSidebarProps> = ({
  state,
  mode,
  collapsed,
  onToggleCollapse,
  activeTab,
  onChangeTab,
  onUpdateWeightColor,
  onUpdateWeightNumeric,
  onUpdateWeightGain,
  onDeleteWeight,
  onUpdateInputColor,
  onUpdateInputNumeric,
  onUpdateBiasColor,
  onUpdateBiasNumeric,
  onUpdateNonlinearityColor,
  onUpdateLayerActivation,
  onAutoConnectNeuron,
  onDeleteNeuron,
  onSelectWeight,
  onSelectNeuron,
  onFocusLayer,
  onUpdateCalibration,
  trainingSamples,
  onUpdateTrainingSamples,
  onResetDefaultSamples,
  onApplySamplePreview,
  isTraining,
  onToggleTraining,
  onStepEpoch,
  onRandomizeForTraining,
  learningRate,
  onChangeLearningRate,
  lossHistory,
  currentEpoch,
}) => {
  const [expandedLayers, setExpandedLayers] = useState<Record<string, boolean>>({});
  const inputLayer = state.layers[0];
  const outputLayer = state.layers[state.layers.length - 1];

  if (collapsed) {
    return (
      <aside className="w-9 shrink-0 bg-[#181b22] border-r border-[#2a303c] flex flex-col items-center py-2 gap-3 select-none">
        <button
          type="button"
          onClick={onToggleCollapse}
          title="Expand Notepad++ Workspace Sidebar"
          className="p-1.5 rounded text-[#94a3b8] hover:text-white hover:bg-[#252a36]"
        >
          <PanelLeftOpen className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={() => {
            onChangeTab('inspector');
            onToggleCollapse();
          }}
          title="Parameter Inspector"
          className={`p-1.5 rounded ${
            activeTab === 'inspector' ? 'text-[#60a5fa] bg-[#252a36]' : 'text-[#8e97a8] hover:text-white'
          }`}
        >
          <Sliders className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={() => {
            onChangeTab('layers');
            onToggleCollapse();
          }}
          title="Layer Tree Explorer"
          className={`p-1.5 rounded ${
            activeTab === 'layers' ? 'text-[#60a5fa] bg-[#252a36]' : 'text-[#8e97a8] hover:text-white'
          }`}
        >
          <FolderTree className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={() => {
            onChangeTab('calibrate');
            onToggleCollapse();
          }}
          title="Color Calibration"
          className={`p-1.5 rounded ${
            activeTab === 'calibrate' ? 'text-[#60a5fa] bg-[#252a36]' : 'text-[#8e97a8] hover:text-white'
          }`}
        >
          <Palette className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={() => {
            onChangeTab('train');
            onToggleCollapse();
          }}
          title="Live Backpropagation & Chromatic Training"
          className={`p-1.5 rounded ${
            activeTab === 'train' ? 'text-[#38e59c] bg-[#252a36]' : 'text-[#8e97a8] hover:text-white'
          }`}
        >
          <Activity className="w-4 h-4" />
        </button>
      </aside>
    );
  }

  const renderInspectorContent = () => {
    if (state.selected?.kind === 'weight') {
      const w = state.weights.find((item) => item.id === state.selected?.id);
      if (w) {
        const src = state.neurons[w.from];
        const dst = state.neurons[w.to];
        return (
          <div className="flex flex-col gap-3">
            <div className="flex items-center justify-between text-xs border-b border-[#2a303c] pb-2">
              <span className="font-semibold text-[#e2e8f0]">Weight Synapse</span>
              <span className="font-mono text-[#60a5fa]">
                {src?.label} → {dst?.label}
              </span>
            </div>

            <div className="bg-[#111318] border border-[#2a303c] rounded p-2 flex flex-col gap-1.5 text-xs">
              <div className="flex items-center flex-wrap gap-1.5">
                <span className="text-[#8e97a8]">In</span>
                <ColorChip
                  hex={src?.outColor || '#000000'}
                  label={
                    mode === 'faithful'
                      ? `${src?.numOut.toFixed(2)}`
                      : undefined
                  }
                />
                <span className="text-[#8e97a8]">× W</span>
                <ColorChip
                  hex={w.displayColor}
                  label={
                    mode === 'faithful'
                      ? `${w.numValue.toFixed(3)}`
                      : undefined
                  }
                />
              </div>
              <div className="flex items-center flex-wrap gap-1.5">
                <span className="text-[#8e97a8]">→ Out</span>
                <ColorChip
                  hex={w.outColor}
                  label={
                    mode === 'faithful'
                      ? `${((src?.numOut || 0) * w.numValue).toFixed(3)}`
                      : undefined
                  }
                />
              </div>
            </div>

            <ColorEditor
              currentHex={w.displayColor}
              onChangeHex={(hex) => onUpdateWeightColor(w.id, hex)}
              numericProps={
                mode === 'faithful'
                  ? {
                      value: w.numValue,
                      rangeMax: state.calibration.weightRange,
                      onChangeNumeric: (val) => onUpdateWeightNumeric(w.id, val),
                    }
                  : undefined
              }
            />

            {mode === 'optical' && (
              <div className="grid grid-cols-[38px_1fr_34px] items-center gap-2 text-xs text-[#8e97a8]">
                <span>Gain</span>
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.05}
                  value={w.gain}
                  onChange={(e) => onUpdateWeightGain(w.id, parseFloat(e.target.value))}
                  className="w-full accent-[#60a5fa]"
                />
                <span className="font-mono text-right">{w.gain.toFixed(2)}</span>
              </div>
            )}

            <button
              type="button"
              onClick={() => onDeleteWeight(w.id)}
              className="px-2.5 py-1.5 rounded border border-[#5a2634] bg-[#241118] hover:bg-[#3a1824] text-[#ff9aab] text-xs font-medium"
            >
              Delete Weight
            </button>
          </div>
        );
      }
    }

    if (state.selected?.kind === 'neuron') {
      const n = state.neurons[state.selected.id];
      if (n) {
        const li = state.layers.findIndex((L) => L.neurons.includes(n.id));
        const layer = state.layers[li];
        const incoming = state.weights.filter((w) => w.to === n.id);

        return (
          <div className="flex flex-col gap-3">
            <div className="flex items-center justify-between text-xs border-b border-[#2a303c] pb-2">
              <span className="font-semibold text-[#e2e8f0]">{n.label}</span>
              <span className="font-mono text-[#60a5fa]">{layer?.name}</span>
            </div>

            {layer?.type === 'input' ? (
              <>
                <div className="bg-[#111318] border border-[#2a303c] rounded p-2 flex items-center justify-between text-xs">
                  <span className="text-[#8e97a8]">Emitting</span>
                  <ColorChip
                    hex={n.outColor}
                    label={
                      mode === 'faithful'
                        ? `${n.numInput.toFixed(3)} · ${n.outColor.toUpperCase()}`
                        : undefined
                    }
                  />
                </div>
                <ColorEditor
                  currentHex={n.inputDisplayColor}
                  onChangeHex={(hex) => onUpdateInputColor(n.id, hex)}
                  numericProps={
                    mode === 'faithful'
                      ? {
                          value: n.numInput,
                          rangeMax: state.calibration.activationRange,
                          onChangeNumeric: (val) => onUpdateInputNumeric(n.id, val),
                        }
                      : undefined
                  }
                />
                {inputLayer && inputLayer.neurons.length >= 2 && mode === 'faithful' && (
                  <div className="pt-2 border-t border-[#2a303c] flex flex-col gap-1.5">
                    <span className="text-[11px] text-[#8e97a8]">Quick Input Vectors</span>
                    <div className="grid grid-cols-4 gap-1">
                      {[
                        [0, 0],
                        [0, 1],
                        [1, 0],
                        [1, 1],
                      ].map((pair) => (
                        <button
                          key={pair.join(',')}
                          type="button"
                          onClick={() => {
                            inputLayer.neurons.forEach((inId, idx) => {
                              onUpdateInputNumeric(inId, pair[idx % 2]);
                            });
                          }}
                          className="px-1.5 py-1 rounded bg-[#111318] border border-[#2a303c] hover:border-[#60a5fa] font-mono text-[11px] text-[#cbd5e1]"
                        >
                          [{pair.join(',')}]
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <>
                <div className="bg-[#111318] border border-[#2a303c] rounded p-2 flex flex-col gap-1.5 text-xs">
                  <div className="flex items-center flex-wrap gap-1.5">
                    <span className="text-[#8e97a8]">Sum+Bias</span>
                    <ColorChip
                      hex={n.sumColor}
                      label={mode === 'faithful' ? `${n.numSum.toFixed(3)}` : undefined}
                    />
                  </div>
                  {mode === 'faithful' ? (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[#8e97a8]">Activation</span>
                      <select
                        value={layer?.activation || 'relu'}
                        onChange={(e) =>
                          onUpdateLayerActivation(li, e.target.value as NumericalActivation)
                        }
                        className="bg-[#1c2029] border border-[#333b4a] rounded px-1.5 py-0.5 text-xs font-mono text-[#e2e8f0]"
                      >
                        <option value="relu">ReLU</option>
                        <option value="sigmoid">Sigmoid</option>
                        <option value="tanh">Tanh</option>
                        <option value="softmax">Softmax</option>
                        <option value="linear">Linear</option>
                      </select>
                    </div>
                  ) : (
                    <div className="flex items-center flex-wrap gap-1.5">
                      <span className="text-[#8e97a8]">⊗ Crystal</span>
                      <ColorChip hex={n.nonlinearityColor} />
                    </div>
                  )}
                  <div className="flex items-center flex-wrap gap-1.5">
                    <span className="text-[#8e97a8]">→ Output</span>
                    <ColorChip
                      hex={n.outColor}
                      label={mode === 'faithful' ? `${n.numOut.toFixed(4)}` : undefined}
                    />
                  </div>
                </div>

                {/* Incoming Connections */}
                <div className="flex flex-col gap-1">
                  <span className="text-[11px] font-medium text-[#cbd5e1]">
                    Incoming ({incoming.length})
                  </span>
                  {incoming.length === 0 ? (
                    <span className="text-[11px] text-[#8e97a8]">
                      No incoming weights. Use + Add Weight or Auto-Connect.
                    </span>
                  ) : (
                    <div className="max-h-32 overflow-y-auto flex flex-col gap-1 pr-0.5">
                      {incoming.map((w) => {
                        const src = state.neurons[w.from];
                        return (
                          <button
                            key={w.id}
                            type="button"
                            onClick={() => onSelectWeight(w.id)}
                            className="flex items-center justify-between bg-[#111318] border border-[#2a303c] hover:border-[#60a5fa] rounded px-2 py-1 text-[11px] font-mono"
                          >
                            <span className="flex items-center gap-1.5 text-[#cbd5e1] truncate">
                              <span
                                className="w-2.5 h-2.5 rounded-sm border border-white/30 shrink-0"
                                style={{ backgroundColor: w.displayColor }}
                              />
                              <span>{src?.label}</span>
                            </span>
                            <span className="text-[#8e97a8]">
                              {mode === 'faithful'
                                ? w.numValue.toFixed(3)
                                : w.displayColor.toUpperCase()}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>

                <div className="pt-2 border-t border-[#2a303c] flex flex-col gap-1.5">
                  <span className="text-xs font-medium text-[#cbd5e1]">Bias Color</span>
                  <ColorEditor
                    currentHex={n.biasDisplayColor}
                    onChangeHex={(hex) => onUpdateBiasColor(n.id, hex)}
                    numericProps={
                      mode === 'faithful'
                        ? {
                            value: n.numBias,
                            rangeMax: state.calibration.biasRange,
                            onChangeNumeric: (val) => onUpdateBiasNumeric(n.id, val),
                          }
                        : undefined
                    }
                  />
                </div>

                {mode === 'optical' && (
                  <div className="pt-2 border-t border-[#2a303c] flex flex-col gap-1.5">
                    <span className="text-xs font-medium text-[#cbd5e1]">
                      Nonlinearity Crystal
                    </span>
                    <ColorEditor
                      currentHex={n.nonlinearityColor}
                      onChangeHex={(hex) => onUpdateNonlinearityColor(n.id, hex)}
                    />
                  </div>
                )}
              </>
            )}

            <div className="flex items-center gap-1.5 pt-2 border-t border-[#2a303c]">
              <button
                type="button"
                onClick={() => onAutoConnectNeuron(n.id)}
                className="flex-1 px-2 py-1.5 rounded bg-[#1f2c44] border border-[#334c7a] hover:bg-[#273856] text-[#dbeafe] text-xs font-medium"
              >
                Auto-Connect
              </button>
              {layer && layer.neurons.length > 1 && (
                <button
                  type="button"
                  onClick={() => onDeleteNeuron(n.id)}
                  className="px-2.5 py-1.5 rounded border border-[#5a2634] bg-[#241118] hover:bg-[#3a1824] text-[#ff9aab] text-xs font-medium"
                >
                  Delete
                </button>
              )}
            </div>
          </div>
        );
      }
    }

    return (
      <div className="flex flex-col gap-3">
        <p className="text-xs text-[#8e97a8] leading-relaxed">
          Click any neuron, weight diamond, or matrix cell to inspect and edit its color and value live.
        </p>
        {inputLayer && (
          <div className="flex flex-col gap-1.5 pt-2 border-t border-[#2a303c]">
            <span className="text-xs font-semibold text-[#e2e8f0]">
              Signal Inputs
            </span>
            {inputLayer.neurons.slice(0, 10).map((nid) => {
              const n = state.neurons[nid];
              if (!n) return null;
              return (
                <div
                  key={nid}
                  className="flex items-center justify-between gap-2 bg-[#111318] border border-[#2a303c] rounded px-2 py-1 text-xs"
                >
                  <button
                    type="button"
                    onClick={() => onSelectNeuron(nid)}
                    className="text-[#cbd5e1] hover:text-white truncate text-left"
                  >
                    {n.label}
                  </button>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {mode === 'faithful' && (
                      <input
                        type="number"
                        step={0.1}
                        value={Number(n.numInput.toFixed(2))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isNaN(v)) onUpdateInputNumeric(nid, v);
                        }}
                        className="w-14 bg-[#1c2029] border border-[#333b4a] rounded px-1 py-0.5 text-right font-mono text-[11px] text-[#e2e8f0]"
                      />
                    )}
                    <input
                      type="color"
                      value={n.inputDisplayColor}
                      onChange={(e) => onUpdateInputColor(nid, e.target.value)}
                      className="w-5 h-5 rounded border border-[#333b4a] bg-transparent cursor-pointer p-0"
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  const renderLayersTree = () => (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between text-[11px] text-[#8e97a8] pb-1 border-b border-[#2a303c]">
        <span>Architecture Tree</span>
        <button
          type="button"
          onClick={() => onFocusLayer(null)}
          className="text-[#60a5fa] hover:underline"
        >
          Show All
        </button>
      </div>
      {state.layers.map((layer, li) => {
        const isOpen = expandedLayers[layer.id] !== false;
        return (
          <div key={layer.id} className="flex flex-col">
            <div className="flex items-center justify-between py-1 px-1 rounded hover:bg-[#1f2430] text-xs">
              <button
                type="button"
                onClick={() =>
                  setExpandedLayers((prev) => ({ ...prev, [layer.id]: !isOpen }))
                }
                className="flex items-center gap-1 text-[#cbd5e1] font-medium flex-1 text-left truncate"
              >
                {isOpen ? (
                  <ChevronDown className="w-3.5 h-3.5 text-[#8e97a8] shrink-0" />
                ) : (
                  <ChevronRight className="w-3.5 h-3.5 text-[#8e97a8] shrink-0" />
                )}
                <span className="truncate">{layer.name}</span>
                <span className="font-mono text-[10px] text-[#7c8698]">
                  ({layer.neurons.length})
                </span>
              </button>
              <button
                type="button"
                onClick={() => onFocusLayer(li)}
                className="text-[10px] font-mono text-[#60a5fa] hover:underline px-1"
              >
                Focus
              </button>
            </div>
            {isOpen && (
              <div className="pl-4 flex flex-col gap-0.5">
                {layer.neurons.slice(0, 24).map((nid) => {
                  const n = state.neurons[nid];
                  if (!n) return null;
                  const active = state.selected?.id === nid;
                  return (
                    <button
                      key={nid}
                      type="button"
                      onClick={() => onSelectNeuron(nid)}
                      className={`flex items-center justify-between px-2 py-1 rounded text-[11px] font-mono transition-colors ${
                        active
                          ? 'bg-[#2563eb]/25 text-white'
                          : 'text-[#94a3b8] hover:bg-[#1f2430] hover:text-[#e2e8f0]'
                      }`}
                    >
                      <span className="flex items-center gap-1.5 truncate">
                        <span
                          className="w-2.5 h-2.5 rounded-sm border border-white/30 shrink-0"
                          style={{ backgroundColor: n.outColor }}
                        />
                        <span className="truncate">{n.label}</span>
                      </span>
                      <span>
                        {mode === 'faithful' ? n.numOut.toFixed(2) : n.outColor.toUpperCase()}
                      </span>
                    </button>
                  );
                })}
                {layer.neurons.length > 24 && (
                  <span className="text-[10px] text-[#7c8698] px-2 py-0.5 font-mono">
                    +{layer.neurons.length - 24} more neurons
                  </span>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );

  const renderCalibrateTab = () => (
    <div className="flex flex-col gap-3 text-xs">
      <div className="flex flex-col gap-1.5">
        <label className="text-[11px] text-[#8e97a8]" htmlFor="nppScaleSelect">
          Diverging Color Scale
        </label>
        <select
          id="nppScaleSelect"
          value={state.calibration.scaleId}
          onChange={(e) =>
            onUpdateCalibration({ scaleId: e.target.value as DivergingScaleId })
          }
          className="bg-[#111318] border border-[#2a303c] rounded px-2 py-1.5 text-xs text-[#e2e8f0]"
        >
          {Object.values(DIVERGING_SCALES).map((s) => (
            <option key={s.id} value={s.id}>
              {s.label}
            </option>
          ))}
        </select>
      </div>

      <label className="flex items-center justify-between text-xs text-[#cbd5e1] cursor-pointer">
        <span>Auto-calibrate weight range</span>
        <input
          type="checkbox"
          checked={state.calibration.autoCalibrate}
          onChange={(e) =>
            onUpdateCalibration({ autoCalibrate: e.target.checked })
          }
          className="accent-[#60a5fa]"
        />
      </label>

      {!state.calibration.autoCalibrate && (
        <div className="flex flex-col gap-1">
          <div className="flex justify-between text-[11px] font-mono text-[#8e97a8]">
            <span>Symmetric Bound ±M</span>
            <span>{state.calibration.weightRange.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.5}
            max={10}
            step={0.25}
            value={state.calibration.weightRange}
            onChange={(e) =>
              onUpdateCalibration({ weightRange: parseFloat(e.target.value) })
            }
            className="w-full accent-[#60a5fa]"
          />
        </div>
      )}

      {outputLayer && (
        <div className="pt-2 border-t border-[#2a303c] flex flex-col gap-1.5">
          <span className="text-[11px] text-[#8e97a8]">Output Vector Readout</span>
          {outputLayer.neurons.slice(0, 10).map((nid) => {
            const n = state.neurons[nid];
            if (!n) return null;
            return (
              <button
                key={nid}
                type="button"
                onClick={() => onSelectNeuron(nid)}
                className="flex items-center justify-between bg-[#111318] border border-[#2a303c] hover:border-[#60a5fa] rounded px-2 py-1 text-xs"
              >
                <span className="text-[#cbd5e1] truncate">{n.label}</span>
                <span className="flex items-center gap-2 font-mono text-[11px]">
                  {mode === 'faithful' && <span>{n.numOut.toFixed(4)}</span>}
                  <span
                    className="w-3 h-3 rounded-sm border border-white/30"
                    style={{ backgroundColor: n.outColor }}
                  />
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );

  const renderTrainTab = () => {
    const latestLoss = lossHistory.length > 0 ? lossHistory[lossHistory.length - 1] : null;
    const maxLoss = lossHistory.length > 0 ? Math.max(0.0001, ...lossHistory) : 1;
    const minLoss = lossHistory.length > 0 ? Math.min(...lossHistory) : 0;

    const svgW = 268;
    const svgH = 74;
    const points =
      lossHistory.length > 1
        ? lossHistory
            .map((v, idx) => {
              const x = 4 + (idx / Math.max(1, lossHistory.length - 1)) * (svgW - 8);
              const norm = (v - minLoss) / Math.max(1e-6, maxLoss - minLoss);
              const y = svgH - 6 - norm * (svgH - 14);
              return `${x.toFixed(1)},${y.toFixed(1)}`;
            })
            .join(' ')
        : lossHistory.length === 1
          ? `4,${(svgH / 2).toFixed(1)} ${svgW - 4},${(svgH / 2).toFixed(1)}`
          : '';

    const inLen = inputLayer?.neurons.length || 1;
    const outLen = outputLayer?.neurons.length || 1;
    const { activationRange, scaleId } = state.calibration;

    const handleAddSample = () => {
      const inputs = new Array(inLen).fill(0);
      const targets = new Array(outLen).fill(0);
      const nextSample: TrainingSample = {
        id: `ts_${Date.now()}`,
        inputs,
        targets,
        inputColors: inputs.map((v) => encodeScalarToColor(v, activationRange, scaleId)),
        targetColors: targets.map((v) => encodeScalarToColor(v, activationRange, scaleId)),
      };
      onUpdateTrainingSamples([...trainingSamples, nextSample]);
    };

    const updateSampleNum = (
      sampleIdx: number,
      field: 'inputs' | 'targets',
      dimIdx: number,
      val: number
    ) => {
      const updated = trainingSamples.map((s, idx) => {
        if (idx !== sampleIdx) return s;
        const arr = [...s[field]];
        arr[dimIdx] = val;
        const colorField = field === 'inputs' ? 'inputColors' : 'targetColors';
        const cols = [...s[colorField]];
        cols[dimIdx] = encodeScalarToColor(val, activationRange, scaleId);
        return { ...s, [field]: arr, [colorField]: cols };
      });
      onUpdateTrainingSamples(updated);
    };

    const updateSampleColor = (
      sampleIdx: number,
      field: 'inputColors' | 'targetColors',
      dimIdx: number,
      hex: string
    ) => {
      const updated = trainingSamples.map((s, idx) => {
        if (idx !== sampleIdx) return s;
        const cols = [...s[field]];
        cols[dimIdx] = hex;
        const numField = field === 'inputColors' ? 'inputs' : 'targets';
        const nums = [...s[numField]];
        nums[dimIdx] = decodeColorToScalar(hex, activationRange, scaleId);
        return { ...s, [field]: cols, [numField]: nums };
      });
      onUpdateTrainingSamples(updated);
    };

    return (
      <div className="flex flex-col gap-3 text-xs">
        <div className="flex items-center justify-between gap-1.5">
          <button
            type="button"
            onClick={onToggleTraining}
            className={`flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded font-semibold text-xs transition-colors whitespace-nowrap ${
              isTraining
                ? 'bg-[#7f1d1d] border border-[#ef4444] text-[#fecaca] hover:bg-[#991b1b]'
                : 'bg-[#14533e] border border-[#38e59c] text-[#d6ffef] hover:bg-[#19664d]'
            }`}
          >
            {isTraining ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {isTraining ? 'Pause' : 'Train Live'}
          </button>

          <button
            type="button"
            onClick={onStepEpoch}
            disabled={isTraining}
            title="Run 1 Training Epoch"
            className="inline-flex items-center gap-1 px-2 py-1.5 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] disabled:opacity-45 text-[#e2e8f0] whitespace-nowrap"
          >
            <StepForward className="w-3.5 h-3.5" />
            Step
          </button>

          <button
            type="button"
            onClick={onRandomizeForTraining}
            disabled={isTraining}
            title="Re-initialize Weights for Fresh Training"
            className="inline-flex items-center gap-1 px-2 py-1.5 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] disabled:opacity-45 text-[#cbd5e1] whitespace-nowrap"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Init
          </button>
        </div>

        {/* Learning Rate */}
        <div className="bg-[#111318] border border-[#2a303c] rounded p-2 flex flex-col gap-1">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-[#8e97a8]">
              {mode === 'faithful' ? 'Learning Rate (η)' : 'Optical Step Gain'}
            </span>
            <span className="font-mono tabular-nums text-[#60a5fa]">
              {learningRate.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min={0.01}
            max={mode === 'faithful' ? 1.5 : 2.0}
            step={0.01}
            value={learningRate}
            onChange={(e) => onChangeLearningRate(parseFloat(e.target.value))}
            className="w-full accent-[#38bdf8] cursor-pointer"
          />
        </div>

        {/* Epoch & Loss Readout + Live Sparkline */}
        <div className="bg-[#111318] border border-[#2a303c] rounded p-2 flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-[11px] font-mono tabular-nums">
            <span className="text-[#94a3b8]">
              Epoch: <strong className="text-[#e2e8f0]">{currentEpoch}</strong>
            </span>
            <span className="text-[#94a3b8]">
              MSE:{' '}
              <strong className={latestLoss !== null && latestLoss < 0.02 ? 'text-[#38e59c]' : 'text-[#fbbf24]'}>
                {latestLoss !== null ? latestLoss.toFixed(5) : '—'}
              </strong>
            </span>
          </div>

          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="w-full h-[74px] bg-[#0c0f16] border border-[#222834] rounded"
          >
            <line x1="0" y1={svgH / 2} x2={svgW} y2={svgH / 2} stroke="#1f2533" strokeDasharray="3 3" />
            {points ? (
              <polyline
                fill="none"
                stroke={mode === 'faithful' ? '#38bdf8' : '#38e59c'}
                strokeWidth="1.8"
                strokeLinejoin="round"
                strokeLinecap="round"
                points={points}
              />
            ) : (
              <text
                x={svgW / 2}
                y={svgH / 2 + 4}
                textAnchor="middle"
                fill="#64748b"
                fontSize="10"
                fontFamily="IBM Plex Mono, monospace"
              >
                Press Train Live or Step to plot loss
              </text>
            )}
          </svg>
        </div>

        {/* Training Dataset Table */}
        <div className="flex flex-col gap-1.5 pt-1 border-t border-[#2a303c]">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-[#cbd5e1]">
              Target Dataset ({trainingSamples.length})
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onResetDefaultSamples}
                className="text-[11px] text-[#8e97a8] hover:text-white"
              >
                Defaults
              </button>
              <button
                type="button"
                onClick={handleAddSample}
                className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] text-[11px] text-[#93c5fd]"
              >
                <Plus className="w-3 h-3" />
                Row
              </button>
            </div>
          </div>

          <div className="flex flex-col gap-1.5 max-h-60 overflow-y-auto pr-0.5">
            {trainingSamples.map((sample, sIdx) => (
              <div
                key={sample.id}
                className="bg-[#111318] border border-[#2a303c] rounded p-1.5 flex flex-col gap-1"
              >
                <div className="flex items-center justify-between gap-1 text-[10px] font-mono text-[#7c8698]">
                  <span>Sample #{sIdx + 1}</span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => onApplySamplePreview(sample)}
                      className="text-[#60a5fa] hover:underline"
                      title="Push this sample's input into the network"
                    >
                      Test
                    </button>
                    {trainingSamples.length > 1 && (
                      <button
                        type="button"
                        onClick={() =>
                          onUpdateTrainingSamples(trainingSamples.filter((_, i) => i !== sIdx))
                        }
                        className="text-[#f87171] hover:text-[#fca5a5]"
                        title="Remove Sample"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    )}
                  </div>
                </div>

                {mode === 'faithful' ? (
                  <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                    <div className="flex items-center gap-1 flex-wrap">
                      <span className="text-[#8e97a8]">In:</span>
                      {sample.inputs.slice(0, 4).map((val, dIdx) => (
                        <input
                          key={dIdx}
                          type="number"
                          step={0.1}
                          value={Number(val.toFixed(2))}
                          onChange={(e) => {
                            const v = parseFloat(e.target.value);
                            if (!Number.isNaN(v)) updateSampleNum(sIdx, 'inputs', dIdx, v);
                          }}
                          className="w-11 bg-[#1c2029] border border-[#333b4a] rounded px-1 py-0.5 text-right text-[#e2e8f0]"
                        />
                      ))}
                      {sample.inputs.length > 4 && (
                        <span className="text-[#64748b]">+{sample.inputs.length - 4}</span>
                      )}
                    </div>
                    <div className="flex items-center gap-1 flex-wrap">
                      <span className="text-[#8e97a8]">→</span>
                      {sample.targets.slice(0, 3).map((val, dIdx) => (
                        <input
                          key={dIdx}
                          type="number"
                          step={0.1}
                          value={Number(val.toFixed(2))}
                          onChange={(e) => {
                            const v = parseFloat(e.target.value);
                            if (!Number.isNaN(v)) updateSampleNum(sIdx, 'targets', dIdx, v);
                          }}
                          className="w-11 bg-[#1c2029] border border-[#333b4a] rounded px-1 py-0.5 text-right text-[#fbbf24]"
                        />
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                    <div className="flex items-center gap-1 flex-wrap">
                      <span className="text-[#8e97a8]">In:</span>
                      {sample.inputColors.slice(0, 5).map((hex, dIdx) => (
                        <input
                          key={dIdx}
                          type="color"
                          value={hex}
                          onChange={(e) =>
                            updateSampleColor(sIdx, 'inputColors', dIdx, e.target.value)
                          }
                          className="w-5 h-5 rounded border border-[#333b4a] bg-transparent cursor-pointer p-0"
                        />
                      ))}
                    </div>
                    <div className="flex items-center gap-1 flex-wrap">
                      <span className="text-[#8e97a8]">→</span>
                      {sample.targetColors.slice(0, 4).map((hex, dIdx) => (
                        <input
                          key={dIdx}
                          type="color"
                          value={hex}
                          onChange={(e) =>
                            updateSampleColor(sIdx, 'targetColors', dIdx, e.target.value)
                          }
                          className="w-5 h-5 rounded border border-[#333b4a] bg-transparent cursor-pointer p-0"
                        />
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  };

  return (
    <aside className="w-[318px] shrink-0 bg-[#181b22] border-r border-[#2a303c] flex flex-col min-h-0 select-none">
      {/* Notepad++ Dock Panel Title Bar */}
      <div className="flex items-center justify-between px-2 py-1.5 bg-[#1e222b] border-b border-[#2a303c]">
        <div className="flex items-center gap-0.5">
          {(
            [
              { id: 'inspector', label: 'Inspector' },
              { id: 'layers', label: 'Workspace' },
              { id: 'calibrate', label: 'Calibrate' },
              { id: 'train', label: 'Train' },
            ] as Array<{ id: SidebarTab; label: string }>
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => onChangeTab(t.id)}
              className={`px-2 py-0.5 rounded text-[11px] font-medium transition-colors whitespace-nowrap ${
                activeTab === t.id
                  ? 'bg-[#2a3140] text-white'
                  : 'text-[#8e97a8] hover:text-white'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={onToggleCollapse}
          title="Collapse Sidebar for Full Canvas Space (Ctrl+B)"
          className="p-1 rounded text-[#8e97a8] hover:text-white hover:bg-[#2a3140] shrink-0"
        >
          <PanelLeftClose className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Scrollable Sidebar Body */}
      <div className="flex-1 overflow-y-auto p-3">
        {activeTab === 'inspector' && renderInspectorContent()}
        {activeTab === 'layers' && renderLayersTree()}
        {activeTab === 'calibrate' && renderCalibrateTab()}
        {activeTab === 'train' && renderTrainTab()}
      </div>
    </aside>
  );
};
