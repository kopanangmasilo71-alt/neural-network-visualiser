export type VisualizerView = 'network' | 'matrix';
export type SimulationMode = 'faithful' | 'optical';

export type DivergingScaleId = 'cyan-obsidian-amber' | 'cobalt-ivory-crimson' | 'violet-slate-emerald';

export type OpticalMultRule = 'triad' | 'additiveHue' | 'subtractive';
export type OpticalNonlinearityMode = 'dichroicSigmoid' | 'resonantGate' | 'opticalRelu';
export type NumericalActivation = 'linear' | 'relu' | 'sigmoid' | 'tanh' | 'softmax';

export type ModelFormat = 'preset' | 'json' | 'onnx' | 'pytorch' | 'keras-h5' | 'keras-v3';

export interface CalibrationConfig {
  scaleId: DivergingScaleId;
  autoCalibrate: boolean;
  weightMin: number;
  weightMax: number;
  weightRange: number;     // symmetric bound M = max(|min|, |max|)
  biasRange: number;       // symmetric bound for bias color encoding
  activationRange: number; // symmetric bound for input/hidden/output activations
}

export interface NetworkLayer {
  id: string;
  name: string;
  type: 'input' | 'hidden' | 'output';
  activation: NumericalActivation;
  neurons: string[];
}

export interface NetworkNeuron {
  id: string;
  label: string;
  // Optical mode parameters
  opticalInputColor: string;
  opticalBiasColor: string;
  nonlinearityColor: string;
  // Faithful numerical mode parameters
  numInput: number;
  numBias: number;
  // Computed live state (synchronized to active mode)
  numSum: number;
  numOut: number;
  sumColor: string;
  outColor: string;
  biasDisplayColor: string;
  inputDisplayColor: string;
}

export interface NetworkWeight {
  id: string;
  from: string;
  to: string;
  // Optical mode parameter
  opticalColor: string;
  gain: number;
  // Faithful numerical mode parameter
  numValue: number;
  // Computed live state
  displayColor: string;
  outColor: string; // signal color exiting this weight
}

export interface NetworkModelMeta {
  name: string;
  format: ModelFormat;
  sourceFileName: string;
  importedAt: string;
  totalParameters: number;
  notes?: string;
}

export type SelectionTarget =
  | { kind: 'neuron'; id: string }
  | { kind: 'weight'; id: string }
  | null;

export interface NetworkState {
  meta: NetworkModelMeta;
  layers: NetworkLayer[];
  neurons: Record<string, NetworkNeuron>;
  weights: NetworkWeight[];
  calibration: CalibrationConfig;
  multRule: OpticalMultRule;
  nlMode: OpticalNonlinearityMode;
  selected: SelectionTarget;
  nextId: number;
}

/**
 * Intermediate structure produced by all file parsers (ONNX, PyTorch, Keras/HDF5, JSON)
 * before building the interactive NetworkState.
 */
export interface ParsedLayerMatrix {
  name: string;
  activation: NumericalActivation;
  inSize: number;
  outSize: number;
  /** Row-major [outSize][inSize] */
  weights: number[][];
  /** Length outSize */
  biases: number[];
}

export interface ParsedNetworkModel {
  name: string;
  format: ModelFormat;
  sourceFileName: string;
  inputNames?: string[];
  outputNames?: string[];
  defaultInput?: number[];
  layers: ParsedLayerMatrix[];
  notes?: string;
  preferredMode?: SimulationMode;
  restoredState?: NetworkState;
}
