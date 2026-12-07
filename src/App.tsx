import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Save,
  FolderOpen,
  Plus,
  Minus,
  GitBranch,
  Sparkles,
  Shuffle,
  PanelLeft,
  Undo2,
  Redo2,
  X,
} from 'lucide-react';
import { AlgebraReferenceModal } from './components/AlgebraReferenceModal';
import { ImportModal } from './components/ImportModal';
import { LeftDockSidebar, type SidebarTab } from './components/InspectorPanel';
import { MatrixVisualizer, type DiffSourceOption } from './components/MatrixVisualizer';
import { NetworkVisualizer } from './components/NetworkVisualizer';
import { decodeColorToScalar, encodeScalarToColor, rgbToHex } from './core/colorEncoding';
import { buildNetworkStateFromParsed } from './core/modelBuilder';
import { forwardPropagate, syncOpticalColorsFromFaithful } from './core/opticalAlgebra';
import { exportModelBuffer, parseModelBuffer, type ExportableFormat } from './core/parsers';
import { PRESET_CATALOG, loadPresetState, type PresetId } from './core/presets';
import {
  createDefaultDataset,
  randomizeWeightsForTraining,
  trainEpochFaithful,
  trainEpochOptical,
  type TrainingSample,
} from './core/trainingEngine';
import type {
  NetworkState,
  NumericalActivation,
  OpticalMultRule,
  OpticalNonlinearityMode,
  ParsedNetworkModel,
  SimulationMode,
  VisualizerView,
} from './core/types';

interface HistorySnapshot {
  state: NetworkState;
  mode: SimulationMode;
}

interface WorkspaceDocument {
  docId: string;
  title: string;
  state: NetworkState;
  initialState: NetworkState;
  mode: SimulationMode;
  dirty: boolean;
  past: HistorySnapshot[];
  future: HistorySnapshot[];
  dataset: TrainingSample[];
  lossHistory: number[];
  epoch: number;
}

function cloneState(s: NetworkState): NetworkState {
  return structuredClone(s);
}

const MAX_HISTORY = 40;

type OpenMenu = 'file' | 'edit' | 'view' | 'simulate' | null;

export default function App() {
  const initial = loadPresetState('xorTrained', 'cyan-obsidian-amber');
  const [docs, setDocs] = useState<WorkspaceDocument[]>([
    {
      docId: 'doc_1',
      title: initial.state.meta.sourceFileName || 'xor_mlp.json',
      state: initial.state,
      initialState: cloneState(initial.state),
      mode: initial.recommendedMode,
      dirty: false,
      past: [],
      future: [],
      dataset: createDefaultDataset(initial.state, initial.recommendedMode),
      lossHistory: [],
      epoch: 0,
    },
  ]);
  const [activeDocId, setActiveDocId] = useState<string>('doc_1');
  const docCounter = useRef(2);

  const activeDoc = docs.find((d) => d.docId === activeDocId) || docs[0];
  const netState = activeDoc.state;
  const mode = activeDoc.mode;

  const [view, setView] = useState<VisualizerView>('network');
  const [presetId, setPresetId] = useState<PresetId>('xorTrained');
  const [focusedLayerIdx, setFocusedLayerIdx] = useState<number | null>(null);
  const [animatePhotons, setAnimatePhotons] = useState(true);
  const [connectMode, setConnectMode] = useState<{ active: boolean; fromId: string | null }>({
    active: false,
    fromId: null,
  });

  // Notepad++ Left Dock Sidebar State
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>('inspector');

  // Training & Diffing State
  const [isTraining, setIsTraining] = useState(false);
  const [learningRate, setLearningRate] = useState(0.35);
  const [activeDiffId, setActiveDiffId] = useState<string>('none');

  // Menus & Modals
  const [openMenu, setOpenMenu] = useState<OpenMenu>(null);
  const [importModalOpen, setImportModalOpen] = useState(false);
  const [importInitialTab, setImportInitialTab] = useState<'upload' | 'cli'>('upload');
  const [algebraModalOpen, setAlgebraModalOpen] = useState(false);
  const [cliConnected, setCliConnected] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
  }, []);

  useEffect(() => {
    if (!toastMsg) return;
    const t = setTimeout(() => setToastMsg(null), 3400);
    return () => clearTimeout(t);
  }, [toastMsg]);

  // Close dropdown menu on outside click
  useEffect(() => {
    if (!openMenu) return;
    const handler = () => setOpenMenu(null);
    window.addEventListener('click', handler);
    return () => window.removeEventListener('click', handler);
  }, [openMenu]);

  const updateActiveDoc = useCallback(
    (updater: (doc: WorkspaceDocument) => WorkspaceDocument) => {
      setDocs((prev) =>
        prev.map((d) => (d.docId === activeDoc.docId ? updater(d) : d))
      );
    },
    [activeDoc.docId]
  );

  const openParsedAsTab = useCallback(
    (parsed: ParsedNetworkModel, sourceLabel?: string) => {
      const targetMode = parsed.preferredMode || 'faithful';
      const nextState = buildNetworkStateFromParsed(
        parsed,
        targetMode,
        netState.calibration.scaleId
      );
      const newDocId = `doc_${docCounter.current++}`;
      const tabTitle = parsed.sourceFileName || `${parsed.name}.json`;

      setIsTraining(false);
      setDocs((prev) => [
        ...prev,
        {
          docId: newDocId,
          title: tabTitle,
          state: nextState,
          initialState: cloneState(nextState),
          mode: targetMode,
          dirty: false,
          past: [],
          future: [],
          dataset: createDefaultDataset(nextState, targetMode),
          lossHistory: [],
          epoch: 0,
        },
      ]);
      setActiveDocId(newDocId);
      setFocusedLayerIdx(null);
      setActiveDiffId('none');
      setConnectMode({ active: false, fromId: null });
      showToast(
        `${sourceLabel || 'Opened'} "${tabTitle}" (${nextState.layers.length} layers, ${nextState.meta.totalParameters} params)`
      );
    },
    [netState.calibration.scaleId, showToast]
  );

  // Live SSE stream for Windows CMD / PowerShell model push
  useEffect(() => {
    const es = new EventSource('/api/models/stream');
    es.addEventListener('connected', () => setCliConnected(true));
    es.addEventListener('model-loaded', (ev) => {
      try {
        const payload = JSON.parse((ev as MessageEvent).data);
        if (payload?.parsed) {
          openParsedAsTab(payload.parsed, 'CLI Loaded');
        }
      } catch {
        // ignore malformed event
      }
    });
    es.onerror = () => setCliConnected(false);
    return () => es.close();
  }, [openParsedAsTab]);

  const handleDownloadExport = useCallback(
    (fmt: ExportableFormat) => {
      const { bytes, fileName, mime } = exportModelBuffer(netState, fmt, mode);
      const ab = new ArrayBuffer(bytes.byteLength);
      new Uint8Array(ab).set(bytes);
      const blob = new Blob([ab], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = fileName;
      a.click();
      URL.revokeObjectURL(url);
      if (fmt === 'json') {
        updateActiveDoc((d) => ({ ...d, dirty: false }));
      }
      showToast(`Exported "${fileName}" with calibrated parameters.`);
    },
    [netState, mode, showToast, updateActiveDoc]
  );

  const handlePresetOpen = (id: PresetId) => {
    setIsTraining(false);
    setPresetId(id);
    const { state, recommendedMode } = loadPresetState(id, netState.calibration.scaleId);
    const newDocId = `doc_${docCounter.current++}`;
    setDocs((prev) => [
      ...prev,
      {
        docId: newDocId,
        title: state.meta.sourceFileName || `${id}.json`,
        state,
        initialState: cloneState(state),
        mode: recommendedMode,
        dirty: false,
        past: [],
        future: [],
        dataset: createDefaultDataset(state, recommendedMode),
        lossHistory: [],
        epoch: 0,
      },
    ]);
    setActiveDocId(newDocId);
    setFocusedLayerIdx(null);
    setActiveDiffId('none');
    setConnectMode({ active: false, fromId: null });
    showToast(`Opened preset: ${state.meta.name}`);
  };

  const handleCloseTab = (docId: string, ev: React.MouseEvent) => {
    ev.stopPropagation();
    if (docs.length <= 1) return;
    if (docId === activeDoc.docId) setIsTraining(false);
    const idx = docs.findIndex((d) => d.docId === docId);
    const remaining = docs.filter((d) => d.docId !== docId);
    setDocs(remaining);
    if (activeDocId === docId) {
      const fallback = remaining[Math.max(0, idx - 1)];
      setActiveDocId(fallback.docId);
      setFocusedLayerIdx(null);
      setActiveDiffId('none');
    }
  };

  const handleModeSwitch = (nextMode: SimulationMode) => {
    if (nextMode === mode) return;
    setIsTraining(false);
    updateActiveDoc((doc) => {
      const snapshot: HistorySnapshot = { state: cloneState(doc.state), mode: doc.mode };
      const next = cloneState(doc.state);
      if (nextMode === 'optical') {
        syncOpticalColorsFromFaithful(next);
      }
      forwardPropagate(next, nextMode);
      return {
        ...doc,
        state: next,
        mode: nextMode,
        past: [...doc.past.slice(-(MAX_HISTORY - 1)), snapshot],
        future: [],
        dataset: createDefaultDataset(next, nextMode),
      };
    });
  };

  const mutateNetwork = useCallback(
    (fn: (draft: NetworkState) => void, skipHistory = false) => {
      updateActiveDoc((doc) => {
        const snapshot: HistorySnapshot = { state: cloneState(doc.state), mode: doc.mode };
        const draft = cloneState(doc.state);
        fn(draft);
        forwardPropagate(draft, doc.mode);
        return {
          ...doc,
          state: draft,
          dirty: true,
          past: skipHistory ? doc.past : [...doc.past.slice(-(MAX_HISTORY - 1)), snapshot],
          future: skipHistory ? doc.future : [],
        };
      });
    },
    [updateActiveDoc]
  );

  const handleUndo = useCallback(() => {
    setIsTraining(false);
    updateActiveDoc((doc) => {
      if (doc.past.length === 0) return doc;
      const previous = doc.past[doc.past.length - 1];
      const currentSnap: HistorySnapshot = { state: cloneState(doc.state), mode: doc.mode };
      return {
        ...doc,
        state: cloneState(previous.state),
        mode: previous.mode,
        dirty: true,
        past: doc.past.slice(0, -1),
        future: [currentSnap, ...doc.future.slice(0, MAX_HISTORY - 1)],
      };
    });
  }, [updateActiveDoc]);

  const handleRedo = useCallback(() => {
    setIsTraining(false);
    updateActiveDoc((doc) => {
      if (doc.future.length === 0) return doc;
      const nextSnap = doc.future[0];
      const currentSnap: HistorySnapshot = { state: cloneState(doc.state), mode: doc.mode };
      return {
        ...doc,
        state: cloneState(nextSnap.state),
        mode: nextSnap.mode,
        dirty: true,
        past: [...doc.past.slice(-(MAX_HISTORY - 1)), currentSnap],
        future: doc.future.slice(1),
      };
    });
  }, [updateActiveDoc]);

  const executeSingleEpoch = useCallback(
    (pushUndo: boolean) => {
      setDocs((prev) =>
        prev.map((doc) => {
          if (doc.docId !== activeDoc.docId) return doc;
          const snapshot: HistorySnapshot | null = pushUndo
            ? { state: cloneState(doc.state), mode: doc.mode }
            : null;
          const res =
            doc.mode === 'faithful'
              ? trainEpochFaithful(doc.state, doc.dataset, learningRate)
              : trainEpochOptical(doc.state, doc.dataset, learningRate);
          return {
            ...doc,
            state: res.state,
            dirty: true,
            epoch: doc.epoch + 1,
            lossHistory: [...doc.lossHistory.slice(-119), res.loss],
            past: snapshot ? [...doc.past.slice(-(MAX_HISTORY - 1)), snapshot] : doc.past,
            future: snapshot ? [] : doc.future,
          };
        })
      );
    },
    [activeDoc.docId, learningRate]
  );

  // Live training interval loop
  useEffect(() => {
    if (!isTraining) return;
    const intervalMs = mode === 'faithful' ? 85 : 180;
    const timer = setInterval(() => {
      executeSingleEpoch(false);
    }, intervalMs);
    return () => clearInterval(timer);
  }, [isTraining, mode, executeSingleEpoch]);

  const handleToggleTraining = () => {
    if (!isTraining) {
      // Save one undo snapshot before starting live training
      updateActiveDoc((doc) => ({
        ...doc,
        past: [
          ...doc.past.slice(-(MAX_HISTORY - 1)),
          { state: cloneState(doc.state), mode: doc.mode },
        ],
        future: [],
      }));
      setIsTraining(true);
    } else {
      setIsTraining(false);
    }
  };

  const handleRandomizeForTraining = () => {
    setIsTraining(false);
    updateActiveDoc((doc) => {
      const snapshot: HistorySnapshot = { state: cloneState(doc.state), mode: doc.mode };
      const fresh = randomizeWeightsForTraining(doc.state, doc.mode);
      return {
        ...doc,
        state: fresh,
        dirty: true,
        epoch: 0,
        lossHistory: [],
        past: [...doc.past.slice(-(MAX_HISTORY - 1)), snapshot],
        future: [],
      };
    });
    showToast('Initialized fresh weights. Press Train Live to watch backpropagation.');
  };

  const handleApplySamplePreview = (sample: TrainingSample) => {
    mutateNetwork((draft) => {
      const inLayer = draft.layers[0];
      if (!inLayer) return;
      inLayer.neurons.forEach((nid, idx) => {
        const n = draft.neurons[nid];
        if (!n) return;
        if (mode === 'faithful') {
          n.numInput = sample.inputs[idx] ?? 0;
        } else {
          n.opticalInputColor = sample.inputColors[idx] ?? '#000000';
        }
      });
    });
  };

  // Global Notepad++ Keyboard Shortcuts (Ctrl+S, Ctrl+O, Ctrl+B, Ctrl+Z, Ctrl+Y)
  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      const mod = ev.ctrlKey || ev.metaKey;
      if (!mod) return;
      const key = ev.key.toLowerCase();

      if (key === 's') {
        ev.preventDefault();
        handleDownloadExport('json');
        return;
      }
      if (key === 'o') {
        ev.preventDefault();
        setImportInitialTab('upload');
        setImportModalOpen(true);
        return;
      }
      if (key === 'b') {
        ev.preventDefault();
        setSidebarCollapsed((c) => !c);
        return;
      }

      const target = ev.target as HTMLElement | null;
      const isTextInput =
        target &&
        (target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          (target.tagName === 'INPUT' &&
            ['text', 'number', 'search'].includes((target as HTMLInputElement).type)));

      if (isTextInput) return;

      if (key === 'z' && !ev.shiftKey) {
        ev.preventDefault();
        handleUndo();
      } else if (key === 'y' || (key === 'z' && ev.shiftKey)) {
        ev.preventDefault();
        handleRedo();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleDownloadExport, handleUndo, handleRedo]);

  const diffSources = useMemo<DiffSourceOption[]>(() => {
    const curShape = netState.layers.map((l) => l.neurons.length).join(',');
    const list: DiffSourceOption[] = [
      {
        id: 'initial',
        label: 'Diff vs Initial Snapshot',
        state: activeDoc.initialState,
      },
    ];
    for (const d of docs) {
      if (d.docId === activeDoc.docId) continue;
      const shape = d.state.layers.map((l) => l.neurons.length).join(',');
      if (shape === curShape) {
        list.push({
          id: d.docId,
          label: `Diff vs ${d.title}`,
          state: d.state,
        });
      }
    }
    return list;
  }, [activeDoc.docId, activeDoc.initialState, docs, netState.layers]);

  // Weight Mutations
  const handleUpdateWeightColor = (weightId: string, hex: string) => {
    mutateNetwork((draft) => {
      const w = draft.weights.find((item) => item.id === weightId);
      if (!w) return;
      if (mode === 'faithful') {
        w.numValue = decodeColorToScalar(
          hex,
          draft.calibration.weightRange,
          draft.calibration.scaleId
        );
      } else {
        w.opticalColor = hex;
      }
    });
  };

  const handleUpdateWeightNumeric = (weightId: string, value: number) => {
    mutateNetwork((draft) => {
      const w = draft.weights.find((item) => item.id === weightId);
      if (!w) return;
      w.numValue = value;
      w.opticalColor = encodeScalarToColor(
        value,
        draft.calibration.weightRange,
        draft.calibration.scaleId
      );
    });
  };

  const handleUpdateWeightGain = (weightId: string, gain: number) => {
    mutateNetwork((draft) => {
      const w = draft.weights.find((item) => item.id === weightId);
      if (w) w.gain = gain;
    });
  };

  const handleDeleteWeight = (weightId: string) => {
    mutateNetwork((draft) => {
      draft.weights = draft.weights.filter((w) => w.id !== weightId);
      if (draft.selected?.kind === 'weight' && draft.selected.id === weightId) {
        draft.selected = null;
      }
    });
  };

  // Neuron Mutations
  const handleUpdateInputColor = (neuronId: string, hex: string) => {
    mutateNetwork((draft) => {
      const n = draft.neurons[neuronId];
      if (!n) return;
      if (mode === 'faithful') {
        n.numInput = decodeColorToScalar(
          hex,
          draft.calibration.activationRange,
          draft.calibration.scaleId
        );
      } else {
        n.opticalInputColor = hex;
      }
    });
  };

  const handleUpdateInputNumeric = (neuronId: string, value: number) => {
    mutateNetwork((draft) => {
      const n = draft.neurons[neuronId];
      if (!n) return;
      n.numInput = value;
      n.opticalInputColor = encodeScalarToColor(
        value,
        draft.calibration.activationRange,
        draft.calibration.scaleId
      );
    });
  };

  const handleUpdateBiasColor = (neuronId: string, hex: string) => {
    mutateNetwork((draft) => {
      const n = draft.neurons[neuronId];
      if (!n) return;
      if (mode === 'faithful') {
        n.numBias = decodeColorToScalar(
          hex,
          draft.calibration.biasRange,
          draft.calibration.scaleId
        );
      } else {
        n.opticalBiasColor = hex;
      }
    });
  };

  const handleUpdateBiasNumeric = (neuronId: string, value: number) => {
    mutateNetwork((draft) => {
      const n = draft.neurons[neuronId];
      if (!n) return;
      n.numBias = value;
      n.opticalBiasColor = encodeScalarToColor(
        value,
        draft.calibration.biasRange,
        draft.calibration.scaleId
      );
    });
  };

  const handleUpdateNonlinearityColor = (neuronId: string, hex: string) => {
    mutateNetwork((draft) => {
      const n = draft.neurons[neuronId];
      if (n) n.nonlinearityColor = hex;
    });
  };

  const handleUpdateLayerActivation = (
    layerIdx: number,
    activation: NumericalActivation
  ) => {
    mutateNetwork((draft) => {
      if (draft.layers[layerIdx]) {
        draft.layers[layerIdx].activation = activation;
      }
    });
  };

  const handleAddNeuron = (layerIdx: number) => {
    mutateNetwork((draft) => {
      const layer = draft.layers[layerIdx];
      if (!layer) return;
      const idx = layer.neurons.length + 1;
      const prefix =
        layer.type === 'input' ? 'In' : layer.type === 'output' ? 'Out' : `H${layerIdx}`;
      const palette = ['#0000ff', '#ff0000', '#00ff00', '#00ffff', '#ff00ff', '#ffff00'];
      const optCol = palette[(idx - 1) % palette.length];
      const id = `n_${draft.nextId++}`;
      draft.neurons[id] = {
        id,
        label: `${prefix} ${idx}`,
        opticalInputColor: optCol,
        opticalBiasColor: '#000000',
        nonlinearityColor: '#ffffff',
        numInput: 0.5,
        numBias: 0,
        numSum: 0,
        numOut: 0,
        sumColor: '#000000',
        outColor: '#000000',
        biasDisplayColor: '#000000',
        inputDisplayColor: optCol,
      };
      layer.neurons.push(id);
      draft.selected = { kind: 'neuron', id };
    });
    setSidebarCollapsed(false);
    setSidebarTab('inspector');
    showToast('Added neuron. Use "+ Weight" or "Auto-Connect" in Inspector.');
  };

  const handleAutoConnectNeuron = (neuronId: string) => {
    let addedCount = 0;
    mutateNetwork((draft) => {
      const li = draft.layers.findIndex((L) => L.neurons.includes(neuronId));
      if (li === -1) return;
      const ensureWeight = (from: string, to: string) => {
        if (draft.weights.some((w) => w.from === from && w.to === to)) return;
        draft.weights.push({
          id: `w_${draft.nextId++}`,
          from,
          to,
          opticalColor: '#ffffff',
          gain: 1.0,
          numValue: 0.5,
          displayColor: '#ffffff',
          outColor: '#000000',
        });
        addedCount++;
      };
      if (li > 0) {
        for (const prevId of draft.layers[li - 1].neurons) ensureWeight(prevId, neuronId);
      }
      if (li < draft.layers.length - 1) {
        for (const nextId of draft.layers[li + 1].neurons) ensureWeight(neuronId, nextId);
      }
    });
    showToast(
      addedCount > 0
        ? `Connected ${addedCount} weight(s) to neighboring layers.`
        : 'Already connected to all neighboring neurons.'
    );
  };

  const handleDeleteNeuron = (neuronId: string) => {
    mutateNetwork((draft) => {
      const li = draft.layers.findIndex((L) => L.neurons.includes(neuronId));
      if (li === -1 || draft.layers[li].neurons.length <= 1) return;
      draft.layers[li].neurons = draft.layers[li].neurons.filter((id) => id !== neuronId);
      draft.weights = draft.weights.filter(
        (w) => w.from !== neuronId && w.to !== neuronId
      );
      delete draft.neurons[neuronId];
      if (draft.selected?.id === neuronId) {
        draft.selected = { kind: 'neuron', id: draft.layers[li].neurons[0] };
      }
    });
  };

  const handleAddHiddenLayer = () => {
    mutateNetwork((draft) => {
      const insertIdx = Math.max(1, draft.layers.length - 1);
      const nid = `n_${draft.nextId++}`;
      draft.neurons[nid] = {
        id: nid,
        label: `H${insertIdx} 1`,
        opticalInputColor: '#000000',
        opticalBiasColor: '#000000',
        nonlinearityColor: '#ffffff',
        numInput: 0,
        numBias: 0,
        numSum: 0,
        numOut: 0,
        sumColor: '#000000',
        outColor: '#000000',
        biasDisplayColor: '#000000',
        inputDisplayColor: '#000000',
      };
      draft.layers.splice(insertIdx, 0, {
        id: `L_${draft.nextId++}`,
        name: `Hidden ${insertIdx}`,
        type: 'hidden',
        activation: 'tanh',
        neurons: [nid],
      });
      const prevL = draft.layers[insertIdx - 1];
      const nextL = draft.layers[insertIdx + 1];
      if (prevL?.neurons.length) {
        draft.weights.push({
          id: `w_${draft.nextId++}`,
          from: prevL.neurons[0],
          to: nid,
          opticalColor: '#ffffff',
          gain: 1.0,
          numValue: 1.0,
          displayColor: '#ffffff',
          outColor: '#000000',
        });
      }
      if (nextL?.neurons.length) {
        draft.weights.push({
          id: `w_${draft.nextId++}`,
          from: nid,
          to: nextL.neurons[0],
          opticalColor: '#ffffff',
          gain: 1.0,
          numValue: 1.0,
          displayColor: '#ffffff',
          outColor: '#000000',
        });
      }
      draft.selected = { kind: 'neuron', id: nid };
    });
    showToast('Added hidden layer.');
  };

  const handleRemoveHiddenLayer = () => {
    if (!netState.layers.some((l) => l.type === 'hidden')) {
      showToast('No hidden layers left to remove.');
      return;
    }
    mutateNetwork((draft) => {
      const hiddenIndices = draft.layers
        .map((l, idx) => (l.type === 'hidden' ? idx : -1))
        .filter((idx) => idx !== -1);
      if (hiddenIndices.length === 0) return;
      const removeIdx = hiddenIndices[hiddenIndices.length - 1];
      const removed = draft.layers[removeIdx];
      const removedSet = new Set(removed.neurons);
      draft.weights = draft.weights.filter(
        (w) => !removedSet.has(w.from) && !removedSet.has(w.to)
      );
      for (const nid of removed.neurons) delete draft.neurons[nid];
      draft.layers.splice(removeIdx, 1);
      if (draft.selected && removedSet.has(draft.selected.id)) {
        draft.selected = null;
      }
    });
    setFocusedLayerIdx(null);
    showToast('Removed hidden layer.');
  };

  const handleSelectNeuron = (neuronId: string) => {
    if (connectMode.active) {
      const clickedLayer = netState.layers.findIndex((L) =>
        L.neurons.includes(neuronId)
      );
      if (!connectMode.fromId) {
        if (clickedLayer >= netState.layers.length - 1) {
          showToast('Output layer neurons cannot be a weight source.');
          return;
        }
        setConnectMode({ active: true, fromId: neuronId });
        return;
      } else {
        const fromLayer = netState.layers.findIndex((L) =>
          L.neurons.includes(connectMode.fromId!)
        );
        if (clickedLayer <= fromLayer) {
          showToast('Target neuron must be in a later layer (feed-forward).');
          return;
        }
        const fromId = connectMode.fromId;
        setConnectMode({ active: false, fromId: null });
        mutateNetwork((draft) => {
          const existing = draft.weights.find(
            (w) => w.from === fromId && w.to === neuronId
          );
          if (existing) {
            draft.selected = { kind: 'weight', id: existing.id };
            return;
          }
          const newW = {
            id: `w_${draft.nextId++}`,
            from: fromId,
            to: neuronId,
            opticalColor: '#ff0000',
            gain: 1.0,
            numValue: 1.0,
            displayColor: '#ff0000',
            outColor: '#000000',
          };
          draft.weights.push(newW);
          draft.selected = { kind: 'weight', id: newW.id };
        });
        setSidebarTab('inspector');
        showToast('Created new colored weight synapse.');
        return;
      }
    }

    updateActiveDoc((doc) => ({
      ...doc,
      state: { ...doc.state, selected: { kind: 'neuron', id: neuronId } },
    }));
    setSidebarTab('inspector');
  };

  const handleSelectWeight = (weightId: string) => {
    if (connectMode.active) setConnectMode({ active: false, fromId: null });
    updateActiveDoc((doc) => ({
      ...doc,
      state: { ...doc.state, selected: { kind: 'weight', id: weightId } },
    }));
    setSidebarTab('inspector');
  };

  const handleRandomizeColors = () => {
    const palette = ['#ff0000', '#00ff00', '#0000ff', '#00ffff', '#ff00ff', '#ffff00', '#ff6600', '#ffffff'];
    const pick = (arr: string[]) => arr[Math.floor(Math.random() * arr.length)];
    mutateNetwork((draft) => {
      if (mode === 'optical') {
        for (const nid of draft.layers[0]?.neurons || []) {
          draft.neurons[nid].opticalInputColor = pick(palette);
        }
        for (const w of draft.weights) w.opticalColor = pick(palette);
        for (let li = 1; li < draft.layers.length; li++) {
          for (const nid of draft.layers[li].neurons) {
            draft.neurons[nid].opticalBiasColor =
              Math.random() < 0.45
                ? '#000000'
                : rgbToHex([Math.random() * 0.25, Math.random() * 0.25, Math.random() * 0.25]);
            draft.neurons[nid].nonlinearityColor =
              Math.random() < 0.5 ? '#ffffff' : pick(palette);
          }
        }
      } else {
        for (const nid of draft.layers[0]?.neurons || []) {
          draft.neurons[nid].numInput = Number((Math.random() * 2 - 1).toFixed(2));
        }
        for (const w of draft.weights) {
          w.numValue = Number(((Math.random() * 2 - 1) * draft.calibration.weightRange).toFixed(3));
        }
      }
    });
    showToast(mode === 'optical' ? 'Randomized optical colors.' : 'Randomized numerical weights & inputs.');
  };

  const handleFileImport = async (fileName: string, bytes: Uint8Array) => {
    const parsed = parseModelBuffer(fileName, bytes);
    openParsedAsTab(parsed, 'Imported');
  };

  const architectureSummary = netState.layers.map((l) => l.neurons.length).join(' → ');

  return (
    <div className="h-screen w-screen flex flex-col bg-[#12141a] text-[#e2e8f0] overflow-hidden">
      {/* Top 3-Zone Header / Notepad++ Menu Bar */}
      <header className="flex items-center justify-between gap-8 px-4 py-1.5 bg-[#1e222b] border-b border-[#2a303c] shrink-0 relative z-30">
        <span className="text-sm font-bold tracking-tight text-[#f1f5f9] whitespace-nowrap shrink-0">
          Chromatic Neural Lab
        </span>

        {/* Notepad++ Menu Bar Items */}
        <nav className="hidden md:flex items-center gap-5 text-xs font-medium text-[#cbd5e1]">
          <div className="relative">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setOpenMenu((m) => (m === 'file' ? null : 'file'));
              }}
              className="hover:text-white py-0.5 whitespace-nowrap shrink-0"
            >
              File
            </button>
            {openMenu === 'file' && (
              <div className="absolute left-0 top-full mt-1 w-56 bg-[#1e222b] border border-[#333b4a] rounded shadow-xl py-1 z-50 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setImportInitialTab('upload');
                    setImportModalOpen(true);
                  }}
                  className="w-full flex items-center justify-between px-3 py-1.5 hover:bg-[#2a3140] text-[#e2e8f0]"
                >
                  <span>Open / Import Model...</span>
                  <span className="font-mono text-[10px] text-[#7c8698]">Ctrl+O</span>
                </button>
                <button
                  type="button"
                  onClick={() => handleDownloadExport('json')}
                  className="w-full flex items-center justify-between px-3 py-1.5 hover:bg-[#2a3140] text-[#93c5fd] font-medium"
                >
                  <span>Save Network State (.json)</span>
                  <span className="font-mono text-[10px] text-[#7c8698]">Ctrl+S</span>
                </button>
                <div className="my-1 border-t border-[#2a303c]" />
                <button
                  type="button"
                  onClick={() => handleDownloadExport('onnx')}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140] text-[#cbd5e1]"
                >
                  Export as ONNX (.onnx)
                </button>
                <button
                  type="button"
                  onClick={() => handleDownloadExport('pt')}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140] text-[#cbd5e1]"
                >
                  Export as PyTorch (.pt)
                </button>
                <button
                  type="button"
                  onClick={() => handleDownloadExport('keras')}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140] text-[#cbd5e1]"
                >
                  Export as Keras (.keras)
                </button>
                <button
                  type="button"
                  onClick={() => handleDownloadExport('h5')}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140] text-[#cbd5e1]"
                >
                  Export as HDF5 (.h5)
                </button>
                <div className="my-1 border-t border-[#2a303c]" />
                <button
                  type="button"
                  onClick={() => {
                    setImportInitialTab('cli');
                    setImportModalOpen(true);
                  }}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140] text-[#cbd5e1]"
                >
                  Windows CMD / PowerShell Loader...
                </button>
              </div>
            )}
          </div>

          <div className="relative">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setOpenMenu((m) => (m === 'edit' ? null : 'edit'));
              }}
              className="hover:text-white py-0.5 whitespace-nowrap shrink-0"
            >
              Edit
            </button>
            {openMenu === 'edit' && (
              <div className="absolute left-0 top-full mt-1 w-60 bg-[#1e222b] border border-[#333b4a] rounded shadow-xl py-1 z-50 text-xs">
                <button
                  type="button"
                  onClick={handleUndo}
                  disabled={activeDoc.past.length === 0}
                  className="w-full flex items-center justify-between px-3 py-1.5 hover:bg-[#2a3140] disabled:opacity-40"
                >
                  <span>Undo</span>
                  <span className="font-mono text-[10px] text-[#7c8698]">Ctrl+Z</span>
                </button>
                <button
                  type="button"
                  onClick={handleRedo}
                  disabled={activeDoc.future.length === 0}
                  className="w-full flex items-center justify-between px-3 py-1.5 hover:bg-[#2a3140] disabled:opacity-40"
                >
                  <span>Redo</span>
                  <span className="font-mono text-[10px] text-[#7c8698]">Ctrl+Y</span>
                </button>
                <div className="my-1 border-t border-[#2a303c]" />
                <button
                  type="button"
                  onClick={handleAddHiddenLayer}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  + Insert Hidden Layer
                </button>
                <button
                  type="button"
                  onClick={handleRemoveHiddenLayer}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  − Remove Last Hidden Layer
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setView('network');
                    setConnectMode((prev) => ({ active: !prev.active, fromId: null }));
                  }}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  + Add Weight Connection
                </button>
                <div className="my-1 border-t border-[#2a303c]" />
                <button
                  type="button"
                  onClick={handleRandomizeColors}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  Randomize Colors
                </button>
              </div>
            )}
          </div>

          <div className="relative">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setOpenMenu((m) => (m === 'view' ? null : 'view'));
              }}
              className="hover:text-white py-0.5 whitespace-nowrap shrink-0"
            >
              View
            </button>
            {openMenu === 'view' && (
              <div className="absolute left-0 top-full mt-1 w-60 bg-[#1e222b] border border-[#333b4a] rounded shadow-xl py-1 z-50 text-xs">
                <button
                  type="button"
                  onClick={() => setView('network')}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  {view === 'network' ? '✓ ' : '   '}Network Visualizer
                </button>
                <button
                  type="button"
                  onClick={() => setView('matrix')}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  {view === 'matrix' ? '✓ ' : '   '}Matrix Visualizer
                </button>
                <div className="my-1 border-t border-[#2a303c]" />
                <button
                  type="button"
                  onClick={() => setSidebarCollapsed((c) => !c)}
                  className="w-full flex items-center justify-between px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  <span>{sidebarCollapsed ? 'Show Left Sidebar' : 'Collapse Left Sidebar'}</span>
                  <span className="font-mono text-[10px] text-[#7c8698]">Ctrl+B</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSidebarCollapsed(false);
                    setSidebarTab('train');
                  }}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  Live Training Panel...
                </button>
                <button
                  type="button"
                  onClick={() => setAlgebraModalOpen(true)}
                  className="w-full text-left px-3 py-1.5 hover:bg-[#2a3140]"
                >
                  Color Algebra Reference...
                </button>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => setAlgebraModalOpen(true)}
            className="hover:text-white py-0.5 whitespace-nowrap shrink-0"
          >
            Color Algebra
          </button>

          <button
            type="button"
            onClick={() => {
              setImportInitialTab('cli');
              setImportModalOpen(true);
            }}
            className="hover:text-white py-0.5 whitespace-nowrap shrink-0"
          >
            Windows CLI
          </button>
        </nav>

        <div className="shrink-0">
          <button
            type="button"
            onClick={() => handleDownloadExport('json')}
            title="Save Network State JSON (Ctrl+S)"
            className="inline-flex items-center gap-1.5 px-3 py-1 rounded bg-[#2563eb] hover:bg-[#1d4ed8] text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0"
          >
            <Save className="w-3.5 h-3.5" />
            Save JSON
          </button>
        </div>
      </header>

      {/* Notepad++ Compact Icon & Action Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 bg-[#181b22] border-b border-[#2a303c] shrink-0">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            title="Toggle Left Workspace Sidebar (Ctrl+B)"
            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] text-xs text-[#cbd5e1] whitespace-nowrap shrink-0"
          >
            <PanelLeft className="w-3.5 h-3.5 text-[#60a5fa]" />
            Sidebar
          </button>

          <button
            type="button"
            onClick={() => {
              setImportInitialTab('upload');
              setImportModalOpen(true);
            }}
            title="Import Trained Model (.h5, .keras, .pt, .onnx, .json) (Ctrl+O)"
            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] text-xs text-[#e2e8f0] whitespace-nowrap shrink-0"
          >
            <FolderOpen className="w-3.5 h-3.5 text-[#fbbf24]" />
            Import
          </button>

          <button
            type="button"
            onClick={handleUndo}
            disabled={activeDoc.past.length === 0}
            title="Undo (Ctrl+Z)"
            className="p-1.5 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] disabled:opacity-40 text-[#cbd5e1] shrink-0"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={handleRedo}
            disabled={activeDoc.future.length === 0}
            title="Redo (Ctrl+Y)"
            className="p-1.5 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] disabled:opacity-40 text-[#cbd5e1] shrink-0"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>

          {/* Mutual-Exclusive Visualizer Switcher */}
          <div className="flex items-center gap-0.5 p-0.5 bg-[#111318] border border-[#2a303c] rounded ml-1">
            <button
              type="button"
              onClick={() => setView('network')}
              className={`px-2.5 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                view === 'network'
                  ? 'bg-[#2563eb] text-white'
                  : 'text-[#8e97a8] hover:text-white'
              }`}
            >
              Network Visualizer
            </button>
            <button
              type="button"
              onClick={() => setView('matrix')}
              className={`px-2.5 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                view === 'matrix'
                  ? 'bg-[#2563eb] text-white'
                  : 'text-[#8e97a8] hover:text-white'
              }`}
            >
              Matrix Visualizer
            </button>
          </div>

          {/* Dual Mode Switcher */}
          <div className="flex items-center gap-0.5 p-0.5 bg-[#111318] border border-[#2a303c] rounded">
            <button
              type="button"
              onClick={() => handleModeSwitch('faithful')}
              className={`px-2.5 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                mode === 'faithful'
                  ? 'bg-[#0e4a5e] text-[#bae6fd]'
                  : 'text-[#8e97a8] hover:text-white'
              }`}
            >
              Faithful Mode
            </button>
            <button
              type="button"
              onClick={() => handleModeSwitch('optical')}
              className={`px-2.5 py-0.5 rounded text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                mode === 'optical'
                  ? 'bg-[#14533e] text-[#bbf7d0]'
                  : 'text-[#8e97a8] hover:text-white'
              }`}
            >
              Optical Mode
            </button>
          </div>

          <select
            value={presetId}
            onChange={(e) => handlePresetOpen(e.target.value as PresetId)}
            aria-label="Open Preset Tab"
            className="bg-[#111318] border border-[#2a303c] rounded px-2 py-1 text-xs text-[#e2e8f0]"
          >
            {PRESET_CATALOG.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
        </div>

        {/* Architecture & Simulation Action Buttons */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={handleAddHiddenLayer}
            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] text-xs text-[#cbd5e1] whitespace-nowrap shrink-0"
          >
            <Plus className="w-3 h-3" />
            Layer
          </button>
          <button
            type="button"
            onClick={handleRemoveHiddenLayer}
            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] text-xs text-[#cbd5e1] whitespace-nowrap shrink-0"
          >
            <Minus className="w-3 h-3" />
            Layer
          </button>

          {view === 'network' && (
            <>
              <button
                type="button"
                onClick={() =>
                  setConnectMode((prev) => ({
                    active: !prev.active,
                    fromId: null,
                  }))
                }
                className={`inline-flex items-center gap-1 px-2 py-1 rounded border text-xs whitespace-nowrap shrink-0 ${
                  connectMode.active
                    ? 'bg-[#14533e] border-[#38e59c] text-[#d6ffef]'
                    : 'bg-[#1f232c] border-[#333b4a] hover:bg-[#282d38] text-[#cbd5e1]'
                }`}
              >
                <GitBranch className="w-3 h-3" />
                + Weight
              </button>
              <button
                type="button"
                onClick={() => setAnimatePhotons((p) => !p)}
                className={`inline-flex items-center gap-1 px-2 py-1 rounded border text-xs whitespace-nowrap shrink-0 ${
                  animatePhotons
                    ? 'bg-[#14533e] border-[#38e59c]/60 text-[#bbf7d0]'
                    : 'bg-[#1f232c] border-[#333b4a] text-[#8e97a8]'
                }`}
              >
                <Sparkles className="w-3 h-3" />
                Photons
              </button>
            </>
          )}

          {mode === 'optical' && (
            <>
              <select
                value={netState.multRule}
                onChange={(e) =>
                  mutateNetwork((draft) => {
                    draft.multRule = e.target.value as OpticalMultRule;
                  })
                }
                aria-label="Optical Multiplication Rule"
                className="bg-[#111318] border border-[#2a303c] rounded px-2 py-1 text-xs text-[#e2e8f0]"
              >
                <option value="triad">Triad Interference</option>
                <option value="additiveHue">Chromatic Phase Sum</option>
                <option value="subtractive">Dichroic Multiply</option>
              </select>

              <select
                value={netState.nlMode}
                onChange={(e) =>
                  mutateNetwork((draft) => {
                    draft.nlMode = e.target.value as OpticalNonlinearityMode;
                  })
                }
                aria-label="Optical Nonlinearity"
                className="bg-[#111318] border border-[#2a303c] rounded px-2 py-1 text-xs text-[#e2e8f0]"
              >
                <option value="dichroicSigmoid">Dichroic Sigmoid</option>
                <option value="resonantGate">Resonant Hue Gate</option>
                <option value="opticalRelu">Optical ReLU</option>
              </select>
            </>
          )}

          <button
            type="button"
            onClick={handleRandomizeColors}
            title="Randomize Weights & Inputs"
            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#1f232c] border border-[#333b4a] hover:bg-[#282d38] text-xs text-[#cbd5e1] whitespace-nowrap shrink-0"
          >
            <Shuffle className="w-3 h-3" />
            Randomize
          </button>
        </div>
      </div>

      {/* Notepad++ Document Tab Bar */}
      <div className="flex items-center bg-[#14171d] border-b border-[#2a303c] px-1 pt-1 gap-0.5 overflow-x-auto shrink-0">
        {docs.map((doc) => {
          const isActive = doc.docId === activeDoc.docId;
          return (
            <div
              key={doc.docId}
              onClick={() => {
                setIsTraining(false);
                setActiveDocId(doc.docId);
                setFocusedLayerIdx(null);
                setActiveDiffId('none');
                setConnectMode({ active: false, fromId: null });
              }}
              className={`group flex items-center gap-2 px-3 py-1 text-xs cursor-pointer border-t-2 border-x rounded-t transition-colors whitespace-nowrap shrink-0 ${
                isActive
                  ? 'bg-[#12141a] border-t-[#38bdf8] border-x-[#2a303c] text-white font-medium'
                  : 'bg-[#1a1d24] border-t-transparent border-x-[#232833] text-[#8e97a8] hover:text-[#cbd5e1]'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  doc.dirty ? 'bg-[#f59e0b]' : 'bg-[#38bdf8]/70'
                }`}
                title={doc.dirty ? 'Modified (unsaved JSON)' : 'Saved / Clean'}
              />
              <span className="font-mono text-[11px]">{doc.title}</span>
              {docs.length > 1 && (
                <button
                  type="button"
                  onClick={(ev) => handleCloseTab(doc.docId, ev)}
                  className="p-0.5 rounded hover:bg-[#2f3644] text-[#7c8698] hover:text-white"
                  title="Close Tab"
                >
                  <X className="w-3 h-3" />
                </button>
              )}
            </div>
          );
        })}
      </div>

      {/* Notepad++ Main Workspace: Collapsible Left Dock Sidebar + Full-Width Visualizer Canvas */}
      <div className="flex-1 flex min-h-0 relative">
        <LeftDockSidebar
          state={netState}
          mode={mode}
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
          activeTab={sidebarTab}
          onChangeTab={setSidebarTab}
          onUpdateWeightColor={handleUpdateWeightColor}
          onUpdateWeightNumeric={handleUpdateWeightNumeric}
          onUpdateWeightGain={handleUpdateWeightGain}
          onDeleteWeight={handleDeleteWeight}
          onUpdateInputColor={handleUpdateInputColor}
          onUpdateInputNumeric={handleUpdateInputNumeric}
          onUpdateBiasColor={handleUpdateBiasColor}
          onUpdateBiasNumeric={handleUpdateBiasNumeric}
          onUpdateNonlinearityColor={handleUpdateNonlinearityColor}
          onUpdateLayerActivation={handleUpdateLayerActivation}
          onAutoConnectNeuron={handleAutoConnectNeuron}
          onDeleteNeuron={handleDeleteNeuron}
          onSelectWeight={handleSelectWeight}
          onSelectNeuron={handleSelectNeuron}
          onFocusLayer={setFocusedLayerIdx}
          onUpdateCalibration={(patch) =>
            mutateNetwork((draft) => {
              Object.assign(draft.calibration, patch);
            })
          }
          trainingSamples={activeDoc.dataset}
          onUpdateTrainingSamples={(samples) =>
            updateActiveDoc((doc) => ({ ...doc, dataset: samples }))
          }
          onResetDefaultSamples={() =>
            updateActiveDoc((doc) => ({
              ...doc,
              dataset: createDefaultDataset(doc.state, doc.mode),
            }))
          }
          onApplySamplePreview={handleApplySamplePreview}
          isTraining={isTraining}
          onToggleTraining={handleToggleTraining}
          onStepEpoch={() => executeSingleEpoch(true)}
          onRandomizeForTraining={handleRandomizeForTraining}
          learningRate={learningRate}
          onChangeLearningRate={setLearningRate}
          lossHistory={activeDoc.lossHistory}
          currentEpoch={activeDoc.epoch}
        />

        {view === 'network' ? (
          <NetworkVisualizer
            state={netState}
            mode={mode}
            animatePhotons={animatePhotons}
            connectMode={connectMode}
            focusedLayerIdx={focusedLayerIdx}
            onFocusLayer={setFocusedLayerIdx}
            onSelectNeuron={handleSelectNeuron}
            onSelectWeight={handleSelectWeight}
            onAddNeuron={handleAddNeuron}
            onCancelConnect={() => setConnectMode({ active: false, fromId: null })}
          />
        ) : (
          <MatrixVisualizer
            state={netState}
            mode={mode}
            focusedLayerIdx={focusedLayerIdx}
            onFocusLayer={setFocusedLayerIdx}
            onSelectNeuron={handleSelectNeuron}
            onSelectWeight={handleSelectWeight}
            diffSources={diffSources}
            activeDiffId={activeDiffId}
            onChangeDiffId={setActiveDiffId}
          />
        )}

        {/* Toast Notification */}
        {toastMsg && (
          <div className="absolute bottom-4 right-4 z-30 bg-[#1e222b]/95 border border-[#38bdf8] text-[#e2e8f0] px-3.5 py-2 rounded text-xs shadow-xl">
            {toastMsg}
          </div>
        )}
      </div>

      {/* Notepad++ Bottom Status Bar */}
      <footer className="flex items-center justify-between px-3 py-1 bg-[#181b22] border-t border-[#2a303c] text-[11px] font-mono text-[#8e97a8] shrink-0">
        <div className="flex items-center gap-3 truncate">
          <span className="text-[#cbd5e1]">{netState.meta.name}</span>
          <span>|</span>
          <span>Arch: {architectureSummary}</span>
          <span>|</span>
          <span>Weights: {netState.weights.length}</span>
          <span>|</span>
          <span>
            {mode === 'faithful'
              ? `Scale: ±${netState.calibration.weightRange.toFixed(2)}`
              : `Optics: ${netState.multRule}`}
          </span>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <span>{mode === 'faithful' ? 'Mode: Faithful' : 'Mode: Optical'}</span>
          <span>|</span>
          <span className={cliConnected ? 'text-[#38e59c]' : 'text-[#f59e0b]'}>
            {cliConnected ? 'CLI Bridge: Ready' : 'CLI Bridge: Offline'}
          </span>
        </div>
      </footer>

      <ImportModal
        isOpen={importModalOpen}
        initialTab={importInitialTab}
        activeState={netState}
        activeMode={mode}
        cliConnected={cliConnected}
        onClose={() => setImportModalOpen(false)}
        onFileImport={handleFileImport}
      />

      <AlgebraReferenceModal
        isOpen={algebraModalOpen}
        scaleId={netState.calibration.scaleId}
        weightRange={netState.calibration.weightRange}
        multRule={netState.multRule}
        onClose={() => setAlgebraModalOpen(false)}
      />
    </div>
  );
}
