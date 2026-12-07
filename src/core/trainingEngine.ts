import {
  clamp01,
  decodeColorToScalar,
  encodeScalarToColor,
  hexToRgb,
  rgbToHex,
} from './colorEncoding';
import { forwardPropagate } from './opticalAlgebra';
import type { NetworkState, NumericalActivation, SimulationMode } from './types';

export interface TrainingSample {
  id: string;
  inputs: number[];
  targets: number[];
  inputColors: string[];
  targetColors: string[];
}

function cloneState(s: NetworkState): NetworkState {
  return structuredClone(s);
}

function activationDerivative(outVal: number, sumVal: number, fn: NumericalActivation): number {
  switch (fn) {
    case 'relu':
      return sumVal > 0 ? 1 : 0;
    case 'sigmoid':
      return outVal * (1 - outVal);
    case 'tanh':
      return 1 - outVal * outVal;
    case 'softmax':
    case 'linear':
    default:
      return 1;
  }
}

/**
 * Generates sensible training samples matching the active network's dimensions & domain.
 */
export function createDefaultDataset(
  state: NetworkState,
  mode: SimulationMode
): TrainingSample[] {
  const inCount = state.layers[0]?.neurons.length || 1;
  const outCount = state.layers[state.layers.length - 1]?.neurons.length || 1;
  const { activationRange, scaleId } = state.calibration;
  const nameLower = state.meta.name.toLowerCase();

  const makeSample = (id: string, inputs: number[], targets: number[]): TrainingSample => ({
    id,
    inputs,
    targets,
    inputColors: inputs.map((v) => encodeScalarToColor(v, activationRange, scaleId)),
    targetColors: targets.map((v) => encodeScalarToColor(v, activationRange, scaleId)),
  });

  if (mode === 'optical') {
    const curInputs = (state.layers[0]?.neurons || []).map(
      (id) => state.neurons[id]?.opticalInputColor || '#0000ff'
    );
    const curTargets = (state.layers[state.layers.length - 1]?.neurons || []).map(
      (id) => state.neurons[id]?.outColor || '#00ff00'
    );
    const altInputs = curInputs.map((_, idx) =>
      idx % 2 === 0 ? '#00ff00' : '#ff0000'
    );
    const altTargets = curTargets.map(() => '#ff0000');

    return [
      {
        id: 'ts_1',
        inputs: curInputs.map((c) => decodeColorToScalar(c, activationRange, scaleId)),
        targets: curTargets.map((c) => decodeColorToScalar(c, activationRange, scaleId)),
        inputColors: curInputs,
        targetColors: curTargets,
      },
      {
        id: 'ts_2',
        inputs: altInputs.map((c) => decodeColorToScalar(c, activationRange, scaleId)),
        targets: altTargets.map((c) => decodeColorToScalar(c, activationRange, scaleId)),
        inputColors: altInputs,
        targetColors: altTargets,
      },
    ];
  }

  // XOR dataset for 2 -> ... -> 1
  if (inCount === 2 && outCount === 1) {
    return [
      makeSample('xor_00', [0, 0], [0]),
      makeSample('xor_01', [0, 1], [1]),
      makeSample('xor_10', [1, 0], [1]),
      makeSample('xor_11', [1, 1], [0]),
    ];
  }

  // Iris canonical 3-class prototypes for 4 -> ... -> 3
  if (inCount === 4 && outCount === 3 && nameLower.includes('iris')) {
    return [
      makeSample('iris_setosa', [0.22, 0.62, 0.06, 0.04], [1, 0, 0]),
      makeSample('iris_versi', [0.5, 0.33, 0.54, 0.5], [0, 1, 0]),
      makeSample('iris_virg', [0.78, 0.42, 0.85, 0.88], [0, 0, 1]),
    ];
  }

  // Generic identity/contrast samples for any arbitrary model
  const s1In = new Array(inCount).fill(0).map((_, i) => (i % 2 === 0 ? 1 : -0.5));
  const s1Out = new Array(outCount).fill(0).map((_, i) => (i === 0 ? 1 : 0));
  const s2In = new Array(inCount).fill(0).map((_, i) => (i % 2 === 0 ? -0.5 : 1));
  const s2Out = new Array(outCount).fill(0).map((_, i) => (i === outCount - 1 ? 1 : 0));
  return [makeSample('s_1', s1In, s1Out), makeSample('s_2', s2In, s2Out)];
}

/**
 * Randomizes weights & biases (Xavier/He-like initialization) to let users train from scratch.
 */
export function randomizeWeightsForTraining(
  state: NetworkState,
  mode: SimulationMode
): NetworkState {
  const next = cloneState(state);
  for (let li = 1; li < next.layers.length; li++) {
    const fanIn = Math.max(1, next.layers[li - 1].neurons.length);
    const scale = Math.sqrt(2 / fanIn);
    for (const nid of next.layers[li].neurons) {
      const n = next.neurons[nid];
      if (!n) continue;
      n.numBias = Number(((Math.random() * 2 - 1) * 0.25).toFixed(4));
      if (mode === 'optical') {
        n.opticalBiasColor = '#000000';
      }
    }
  }
  for (const w of next.weights) {
    const srcLayerIdx = next.layers.findIndex((L) => L.neurons.includes(w.from));
    const fanIn = Math.max(1, next.layers[Math.max(0, srcLayerIdx)]?.neurons.length || 2);
    const scale = Math.sqrt(2 / fanIn);
    w.numValue = Number(((Math.random() * 2 - 1) * scale).toFixed(4));
    if (mode === 'optical') {
      w.opticalColor = rgbToHex([Math.random(), Math.random(), Math.random()]);
    }
  }
  forwardPropagate(next, mode);
  return next;
}

/**
 * Performs 1 full epoch of exact numerical backpropagation (SGD with gradient clipping)
 * across the active graph topology (supports arbitrary dense, sparse, or skip weights).
 */
export function trainEpochFaithful(
  state: NetworkState,
  dataset: TrainingSample[],
  learningRate: number
): { state: NetworkState; loss: number } {
  if (dataset.length === 0 || state.layers.length < 2) {
    return { state, loss: 0 };
  }

  const next = cloneState(state);
  const weightGrads = new Map<string, number>();
  const biasGrads = new Map<string, number>();

  for (const w of next.weights) weightGrads.set(w.id, 0);
  for (const nid of Object.keys(next.neurons)) biasGrads.set(nid, 0);

  // Build adjacency maps
  const outgoing = new Map<string, typeof next.weights>();
  const incoming = new Map<string, typeof next.weights>();
  for (const w of next.weights) {
    if (!outgoing.has(w.from)) outgoing.set(w.from, []);
    outgoing.get(w.from)!.push(w);
    if (!incoming.has(w.to)) incoming.set(w.to, []);
    incoming.get(w.to)!.push(w);
  }

  let totalLoss = 0;
  const outputLayer = next.layers[next.layers.length - 1];
  const inputLayer = next.layers[0];

  for (const sample of dataset) {
    // 1. Set sample inputs
    inputLayer.neurons.forEach((nid, i) => {
      if (next.neurons[nid]) {
        next.neurons[nid].numInput = sample.inputs[i] ?? 0;
      }
    });

    // 2. Forward pass
    forwardPropagate(next, 'faithful');

    // 3. Output layer deltas
    const deltas = new Map<string, number>();
    let sampleLoss = 0;

    outputLayer.neurons.forEach((nid, i) => {
      const n = next.neurons[nid];
      if (!n) return;
      const target = sample.targets[i] ?? 0;
      const err = n.numOut - target;
      sampleLoss += 0.5 * err * err;

      // Softmax + MSE/CE simplified Jacobian or standard activation derivative
      const deriv =
        outputLayer.activation === 'softmax'
          ? 1
          : activationDerivative(n.numOut, n.numSum, outputLayer.activation);
      deltas.set(nid, err * deriv);
    });
    totalLoss += sampleLoss / Math.max(1, outputLayer.neurons.length);

    // 4. Backpropagate deltas from hidden layers backward
    for (let li = next.layers.length - 2; li >= 1; li--) {
      const layer = next.layers[li];
      for (const nid of layer.neurons) {
        const n = next.neurons[nid];
        if (!n) continue;
        const outEdges = outgoing.get(nid) || [];
        let upstream = 0;
        for (const w of outEdges) {
          upstream += (deltas.get(w.to) || 0) * w.numValue;
        }
        const deriv = activationDerivative(n.numOut, n.numSum, layer.activation);
        deltas.set(nid, upstream * deriv);
      }
    }

    // 5. Accumulate weight & bias gradients
    for (const w of next.weights) {
      const d = deltas.get(w.to) || 0;
      const srcOut = next.neurons[w.from]?.numOut ?? 0;
      weightGrads.set(w.id, (weightGrads.get(w.id) || 0) + d * srcOut);
    }
    for (let li = 1; li < next.layers.length; li++) {
      for (const nid of next.layers[li].neurons) {
        biasGrads.set(nid, (biasGrads.get(nid) || 0) + (deltas.get(nid) || 0));
      }
    }
  }

  const invN = 1 / dataset.length;
  const clip = (g: number) => Math.max(-5, Math.min(5, g));

  for (const w of next.weights) {
    const g = clip((weightGrads.get(w.id) || 0) * invN);
    w.numValue -= learningRate * g;
    w.opticalColor = encodeScalarToColor(
      w.numValue,
      next.calibration.weightRange,
      next.calibration.scaleId
    );
  }

  for (let li = 1; li < next.layers.length; li++) {
    for (const nid of next.layers[li].neurons) {
      const n = next.neurons[nid];
      if (!n) continue;
      const g = clip((biasGrads.get(nid) || 0) * invN);
      n.numBias -= learningRate * g;
      n.opticalBiasColor = encodeScalarToColor(
        n.numBias,
        next.calibration.biasRange,
        next.calibration.scaleId
      );
    }
  }

  // Restore last sample or first sample inputs for display
  const previewSample = dataset[0];
  inputLayer.neurons.forEach((nid, i) => {
    if (next.neurons[nid]) {
      next.neurons[nid].numInput = previewSample.inputs[i] ?? 0;
    }
  });
  forwardPropagate(next, 'faithful');

  return { state: next, loss: totalLoss * invN };
}

/**
 * Optical Chromatic Training Step:
 * Uses RGB finite-difference coordinate perturbations over weight colors & biases
 * to steer optical network output colors toward target colors.
 */
export function trainEpochOptical(
  state: NetworkState,
  dataset: TrainingSample[],
  learningRate: number
): { state: NetworkState; loss: number } {
  if (dataset.length === 0 || state.layers.length < 2) {
    return { state, loss: 0 };
  }

  const next = cloneState(state);
  const inputLayer = next.layers[0];
  const outputLayer = next.layers[next.layers.length - 1];

  const evalLoss = (cand: NetworkState): number => {
    let sum = 0;
    for (const sample of dataset) {
      inputLayer.neurons.forEach((nid, i) => {
        if (cand.neurons[nid]) {
          cand.neurons[nid].opticalInputColor = sample.inputColors[i] || '#000000';
        }
      });
      forwardPropagate(cand, 'optical');
      outputLayer.neurons.forEach((nid, i) => {
        const outRgb = hexToRgb(cand.neurons[nid]?.outColor || '#000000');
        const tgtRgb = hexToRgb(sample.targetColors[i] || '#000000');
        sum +=
          ((outRgb[0] - tgtRgb[0]) ** 2 +
            (outRgb[1] - tgtRgb[1]) ** 2 +
            (outRgb[2] - tgtRgb[2]) ** 2) /
          3;
      });
    }
    return sum / (dataset.length * Math.max(1, outputLayer.neurons.length));
  };

  const eps = 0.04;
  const stepScale = Math.min(0.25, learningRate * 0.4);
  let baseLoss = evalLoss(next);

  for (let wi = 0; wi < next.weights.length; wi++) {
    const origHex = next.weights[wi].opticalColor;
    const origRgb = hexToRgb(origHex);
    const grad: [number, number, number] = [0, 0, 0];

    for (let ch = 0; ch < 3; ch++) {
      const pert: [number, number, number] = [...origRgb] as [number, number, number];
      pert[ch] = clamp01(pert[ch] + eps);
      next.weights[wi].opticalColor = rgbToHex(pert);
      const lPlus = evalLoss(next);
      grad[ch] = (lPlus - baseLoss) / eps;
    }

    const updated: [number, number, number] = [
      clamp01(origRgb[0] - stepScale * grad[0]),
      clamp01(origRgb[1] - stepScale * grad[1]),
      clamp01(origRgb[2] - stepScale * grad[2]),
    ];
    next.weights[wi].opticalColor = rgbToHex(updated);
  }

  baseLoss = evalLoss(next);
  // Preview first sample
  inputLayer.neurons.forEach((nid, i) => {
    if (next.neurons[nid]) {
      next.neurons[nid].opticalInputColor = dataset[0].inputColors[i] || '#000000';
    }
  });
  forwardPropagate(next, 'optical');
  return { state: next, loss: baseLoss };
}
