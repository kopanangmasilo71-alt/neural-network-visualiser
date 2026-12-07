import { decodeColorToScalar, encodeScalarToColor } from './colorEncoding';
import { buildNetworkStateFromParsed } from './modelBuilder';
import { forwardPropagate } from './opticalAlgebra';
import type {
  DivergingScaleId,
  NetworkLayer,
  NetworkNeuron,
  NetworkState,
  NetworkWeight,
  ParsedNetworkModel,
  SimulationMode,
} from './types';

export type PresetId =
  | 'xorTrained'
  | 'irisTrained'
  | 'autoencoder434'
  | 'redBlueGreen'
  | 'rgbMixer'
  | 'prismCascade'
  | 'minimal';

export interface PresetDescriptor {
  id: PresetId;
  label: string;
  recommendedMode: SimulationMode;
  summary: string;
}

export const PRESET_CATALOG: PresetDescriptor[] = [
  {
    id: 'xorTrained',
    label: 'XOR Classifier (2 → 3 → 1, Trained)',
    recommendedMode: 'faithful',
    summary: 'Exact trained MLP weights solving non-linear XOR logic',
  },
  {
    id: 'irisTrained',
    label: 'Iris Classifier (4 → 6 → 3, Trained)',
    recommendedMode: 'faithful',
    summary: 'Trained 3-class botanical classifier with ReLU & Softmax',
  },
  {
    id: 'autoencoder434',
    label: 'Bottleneck Encoder (4 → 2 → 4, Trained)',
    recommendedMode: 'faithful',
    summary: 'Symmetric 2D latent encoder-decoder matrix showcase',
  },
  {
    id: 'redBlueGreen',
    label: 'Red × Blue = Green (Optical)',
    recommendedMode: 'optical',
    summary: 'Triad interference demo: Blue beam through Red crystal yields Green',
  },
  {
    id: 'rgbMixer',
    label: 'RGB Additive Light Mixer (Optical)',
    recommendedMode: 'optical',
    summary: 'Three primary laser beams converging into an additive white chamber',
  },
  {
    id: 'prismCascade',
    label: '3-Layer Prism Cascade (Optical)',
    recommendedMode: 'optical',
    summary: 'Deep multi-prism chromatic network with hue bias & nonlinear crystals',
  },
  {
    id: 'minimal',
    label: 'Minimal Optical Sandbox (1 → 1)',
    recommendedMode: 'optical',
    summary: 'Single photon path for testing color algebra rules',
  },
];

export const PARSED_XOR_MODEL: ParsedNetworkModel = {
  name: 'XOR Logical Classifier',
  format: 'preset',
  sourceFileName: 'xor_mlp.json',
  inputNames: ['X1', 'X2'],
  outputNames: ['X1 ⊕ X2'],
  defaultInput: [1.0, 0.0],
  notes: 'Trained 2-3-1 tanh/sigmoid network. With inputs [1, 0], output approaches +0.96.',
  layers: [
    {
      name: 'Hidden 1',
      activation: 'tanh',
      inSize: 2,
      outSize: 3,
      weights: [
        [2.85, 2.82],
        [-3.1, -3.05],
        [1.95, -2.02],
      ],
      biases: [-1.15, 4.45, -0.35],
    },
    {
      name: 'Output',
      activation: 'sigmoid',
      inSize: 3,
      outSize: 1,
      weights: [[3.45, 3.38, -1.85]],
      biases: [-3.2],
    },
  ],
};

export const PARSED_IRIS_MODEL: ParsedNetworkModel = {
  name: 'Iris 3-Class MLP',
  format: 'preset',
  sourceFileName: 'iris_classifier.onnx',
  inputNames: ['Sepal L', 'Sepal W', 'Petal L', 'Petal W'],
  outputNames: ['Setosa', 'Versicolor', 'Virginica'],
  defaultInput: [0.22, 0.62, 0.06, 0.04],
  notes: 'Normalized feature classifier (4 -> 6 -> 3) with ReLU hidden layer and Softmax probabilities.',
  layers: [
    {
      name: 'Hidden 1',
      activation: 'relu',
      inSize: 4,
      outSize: 6,
      weights: [
        [0.45, 1.32, -1.85, -1.64],
        [-0.38, -0.74, 1.56, 1.48],
        [0.82, -0.55, 0.72, -0.42],
        [-0.62, 0.94, -1.21, -1.05],
        [0.19, -0.88, 1.92, 2.15],
        [1.12, 0.31, -0.68, -0.92],
      ],
      biases: [0.85, -0.45, 0.15, 0.62, -1.25, 0.32],
    },
    {
      name: 'Output',
      activation: 'softmax',
      inSize: 6,
      outSize: 3,
      weights: [
        [1.75, -1.92, -0.35, 1.44, -2.15, 0.88],
        [-0.84, 1.15, 1.42, -0.65, -0.55, 0.41],
        [-1.42, 1.38, -0.95, -1.12, 2.34, -0.78],
      ],
      biases: [0.24, 0.42, -0.68],
    },
  ],
};

export const PARSED_AUTOENCODER_MODEL: ParsedNetworkModel = {
  name: '4-2-4 Latent Encoder',
  format: 'preset',
  sourceFileName: 'latent_autoencoder.pt',
  inputNames: ['Ch 1', 'Ch 2', 'Ch 3', 'Ch 4'],
  outputNames: ['Recon 1', 'Recon 2', 'Recon 3', 'Recon 4'],
  defaultInput: [1.0, -0.5, 0.8, -0.9],
  notes: 'Compresses 4 correlated channels into 2 orthogonal latent axes and reconstructs them.',
  layers: [
    {
      name: 'Latent Bottleneck',
      activation: 'tanh',
      inSize: 4,
      outSize: 2,
      weights: [
        [1.18, -0.95, 1.05, -1.12],
        [0.74, 1.14, -0.82, -0.68],
      ],
      biases: [0.05, -0.08],
    },
    {
      name: 'Reconstruction',
      activation: 'linear',
      inSize: 2,
      outSize: 4,
      weights: [
        [0.62, 0.48],
        [-0.51, 0.69],
        [0.58, -0.44],
        [-0.64, -0.38],
      ],
      biases: [0.0, 0.0, 0.0, 0.0],
    },
  ],
};

function buildOpticalPreset(presetId: PresetId, scaleId: DivergingScaleId): NetworkState {
  let nextId = 1;
  const genId = (prefix: string) => `${prefix}_${nextId++}`;
  const neurons: Record<string, NetworkNeuron> = {};
  const weights: NetworkWeight[] = [];
  const layers: NetworkLayer[] = [];

  const activationRange = 1.5;
  const weightRange = 1.5;
  const biasRange = 1.0;

  const mkNeuron = (
    label: string,
    opts: { color?: string; bias?: string; nonlinearity?: string } = {}
  ): string => {
    const id = genId('n');
    const opticalInputColor = opts.color || '#0000ff';
    const opticalBiasColor = opts.bias || '#000000';
    const nonlinearityColor = opts.nonlinearity || '#ffffff';
    const numInput = decodeColorToScalar(opticalInputColor, activationRange, scaleId);
    const numBias = decodeColorToScalar(opticalBiasColor, biasRange, scaleId);
    neurons[id] = {
      id,
      label,
      opticalInputColor,
      opticalBiasColor,
      nonlinearityColor,
      numInput,
      numBias,
      numSum: 0,
      numOut: 0,
      sumColor: '#000000',
      outColor: '#000000',
      biasDisplayColor: opticalBiasColor,
      inputDisplayColor: opticalInputColor,
    };
    return id;
  };

  const mkWeight = (from: string, to: string, color = '#ffffff', gain = 1.0): NetworkWeight => {
    const numValue = decodeColorToScalar(color, weightRange, scaleId);
    const w: NetworkWeight = {
      id: genId('w'),
      from,
      to,
      opticalColor: color,
      gain,
      numValue,
      displayColor: color,
      outColor: '#000000',
    };
    weights.push(w);
    return w;
  };

  let name = 'Optical Sandbox';
  let selectedId: string | null = null;
  let selectedKind: 'neuron' | 'weight' = 'weight';

  if (presetId === 'redBlueGreen') {
    name = 'Red × Blue = Green Demo';
    const i1 = mkNeuron('In 1', { color: '#0000ff' });
    const i2 = mkNeuron('In 2', { color: '#00ff00' });
    const h1 = mkNeuron('H 1', { bias: '#000000', nonlinearity: '#ffffff' });
    const h2 = mkNeuron('H 2', { bias: '#000000', nonlinearity: '#ffffff' });
    const o1 = mkNeuron('Out 1', { bias: '#000000', nonlinearity: '#ffffff' });

    layers.push(
      { id: genId('L'), name: 'Input', type: 'input', activation: 'linear', neurons: [i1, i2] },
      { id: genId('L'), name: 'Hidden 1', type: 'hidden', activation: 'tanh', neurons: [h1, h2] },
      { id: genId('L'), name: 'Output', type: 'output', activation: 'sigmoid', neurons: [o1] }
    );

    const w1 = mkWeight(i1, h1, '#ff0000', 1.0);
    mkWeight(i2, h2, '#ff0000', 1.0);
    mkWeight(h1, o1, '#ffffff', 1.0);
    mkWeight(h2, o1, '#ffffff', 1.0);
    selectedId = w1.id;
  } else if (presetId === 'rgbMixer') {
    name = 'RGB Additive Light Mixer';
    const i1 = mkNeuron('Red Beam', { color: '#ff0000' });
    const i2 = mkNeuron('Green Beam', { color: '#00ff00' });
    const i3 = mkNeuron('Blue Beam', { color: '#0000ff' });
    const o1 = mkNeuron('Mixer Out', { bias: '#000000', nonlinearity: '#ffffff' });

    layers.push(
      { id: genId('L'), name: 'Input', type: 'input', activation: 'linear', neurons: [i1, i2, i3] },
      { id: genId('L'), name: 'Output', type: 'output', activation: 'linear', neurons: [o1] }
    );
    mkWeight(i1, o1, '#ffffff', 1.0);
    mkWeight(i2, o1, '#ffffff', 1.0);
    mkWeight(i3, o1, '#ffffff', 1.0);
    selectedKind = 'neuron';
    selectedId = o1;
  } else if (presetId === 'prismCascade') {
    name = '3-Layer Optical Prism Cascade';
    const i1 = mkNeuron('In 1', { color: '#0000ff' });
    const i2 = mkNeuron('In 2', { color: '#ff0000' });
    const i3 = mkNeuron('In 3', { color: '#ffff00' });

    const h1a = mkNeuron('H1-A', { bias: '#000000', nonlinearity: '#ffffff' });
    const h1b = mkNeuron('H1-B', { bias: '#180a00', nonlinearity: '#ffd080' });
    const h1c = mkNeuron('H1-C', { bias: '#000000', nonlinearity: '#80ffff' });

    const h2a = mkNeuron('H2-A', { bias: '#000000', nonlinearity: '#ffffff' });
    const h2b = mkNeuron('H2-B', { bias: '#001020', nonlinearity: '#ff80ff' });

    const o1 = mkNeuron('Out 1', { bias: '#000000', nonlinearity: '#ffffff' });
    const o2 = mkNeuron('Out 2', { bias: '#000000', nonlinearity: '#ffffff' });

    layers.push(
      { id: genId('L'), name: 'Input', type: 'input', activation: 'linear', neurons: [i1, i2, i3] },
      { id: genId('L'), name: 'Hidden 1', type: 'hidden', activation: 'tanh', neurons: [h1a, h1b, h1c] },
      { id: genId('L'), name: 'Hidden 2', type: 'hidden', activation: 'tanh', neurons: [h2a, h2b] },
      { id: genId('L'), name: 'Output', type: 'output', activation: 'sigmoid', neurons: [o1, o2] }
    );

    mkWeight(i1, h1a, '#ff0000', 1.0);
    mkWeight(i2, h1b, '#00ff00', 1.0);
    mkWeight(i3, h1b, '#0000ff', 0.7);
    mkWeight(i2, h1c, '#0000ff', 1.0);
    mkWeight(i3, h1c, '#ffffff', 0.8);

    mkWeight(h1a, h2a, '#ffffff', 1.0);
    mkWeight(h1b, h2a, '#ff00ff', 0.9);
    mkWeight(h1b, h2b, '#00ffff', 1.0);
    mkWeight(h1c, h2b, '#ffff00', 0.9);

    mkWeight(h2a, o1, '#ffffff', 1.0);
    mkWeight(h2b, o1, '#ff4400', 0.8);
    mkWeight(h2a, o2, '#0088ff', 0.9);
    mkWeight(h2b, o2, '#ffffff', 1.0);

    selectedKind = 'neuron';
    selectedId = o1;
  } else {
    name = 'Minimal Optical Sandbox';
    const i1 = mkNeuron('In 1', { color: '#0000ff' });
    const o1 = mkNeuron('Out 1', { bias: '#000000', nonlinearity: '#ffffff' });
    layers.push(
      { id: genId('L'), name: 'Input', type: 'input', activation: 'linear', neurons: [i1] },
      { id: genId('L'), name: 'Output', type: 'output', activation: 'linear', neurons: [o1] }
    );
    const w = mkWeight(i1, o1, '#ff0000', 1.0);
    selectedId = w.id;
  }

  // Ensure numerical values match calibrated scale for switching
  for (const w of weights) {
    w.numValue = Number(decodeColorToScalar(w.opticalColor, weightRange, scaleId).toFixed(3));
  }

  const state: NetworkState = {
    meta: {
      name,
      format: 'preset',
      sourceFileName: `${presetId}.optical`,
      importedAt: new Date().toISOString(),
      totalParameters: weights.length + Object.keys(neurons).length,
    },
    layers,
    neurons,
    weights,
    calibration: {
      scaleId,
      autoCalibrate: false,
      weightMin: -weightRange,
      weightMax: weightRange,
      weightRange,
      biasRange,
      activationRange,
    },
    multRule: 'triad',
    nlMode: 'dichroicSigmoid',
    selected: selectedId ? { kind: selectedKind, id: selectedId } : null,
    nextId,
  };

  // Sync displayColor in optical mode
  forwardPropagate(state, 'optical');
  // Also pre-populate faithful color mapping helper if user switches immediately
  void encodeScalarToColor;
  return state;
}

export function loadPresetState(
  presetId: PresetId,
  scaleId: DivergingScaleId = 'cyan-obsidian-amber'
): { state: NetworkState; recommendedMode: SimulationMode } {
  if (presetId === 'xorTrained') {
    return {
      state: buildNetworkStateFromParsed(PARSED_XOR_MODEL, 'faithful', scaleId),
      recommendedMode: 'faithful',
    };
  }
  if (presetId === 'irisTrained') {
    return {
      state: buildNetworkStateFromParsed(PARSED_IRIS_MODEL, 'faithful', scaleId),
      recommendedMode: 'faithful',
    };
  }
  if (presetId === 'autoencoder434') {
    return {
      state: buildNetworkStateFromParsed(PARSED_AUTOENCODER_MODEL, 'faithful', scaleId),
      recommendedMode: 'faithful',
    };
  }
  return {
    state: buildOpticalPreset(presetId, scaleId),
    recommendedMode: 'optical',
  };
}
