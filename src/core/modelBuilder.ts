import { decodeColorToScalar, encodeScalarToColor } from './colorEncoding';
import { forwardPropagate, recalibrateBounds } from './opticalAlgebra';
import type {
  CalibrationConfig,
  DivergingScaleId,
  NetworkLayer,
  NetworkNeuron,
  NetworkState,
  NetworkWeight,
  ParsedNetworkModel,
  SimulationMode,
} from './types';

export function buildNetworkStateFromParsed(
  parsed: ParsedNetworkModel,
  mode: SimulationMode = 'faithful',
  scaleId: DivergingScaleId = 'cyan-obsidian-amber'
): NetworkState {
  if (parsed.restoredState) {
    const restored = structuredClone(parsed.restoredState);
    forwardPropagate(restored, parsed.preferredMode || mode);
    return restored;
  }

  if (parsed.layers.length === 0) {
    throw new Error('Model contains no reconstructible dense/linear layers.');
  }

  let nextId = 1;
  const genId = (prefix: string) => `${prefix}_${nextId++}`;

  const neurons: Record<string, NetworkNeuron> = {};
  const layers: NetworkLayer[] = [];
  const weights: NetworkWeight[] = [];

  // Calculate initial bounds
  let wMin = Infinity;
  let wMax = -Infinity;
  let bMax = 0.5;
  let totalParams = 0;

  for (const l of parsed.layers) {
    for (const row of l.weights) {
      for (const v of row) {
        if (v < wMin) wMin = v;
        if (v > wMax) wMax = v;
        totalParams++;
      }
    }
    for (const b of l.biases) {
      if (Math.abs(b) > bMax) bMax = Math.abs(b);
      totalParams++;
    }
  }

  if (!Number.isFinite(wMin) || !Number.isFinite(wMax)) {
    wMin = -1;
    wMax = 1;
  }

  const calibration: CalibrationConfig = {
    scaleId,
    autoCalibrate: true,
    weightMin: wMin,
    weightMax: wMax,
    weightRange: Math.max(Math.abs(wMin), Math.abs(wMax), 0.25),
    biasRange: Math.max(bMax, 0.25),
    activationRange: 1.5,
  };

  // Input Layer
  const inSize = parsed.layers[0].inSize;
  const inputNeuronIds: string[] = [];
  for (let i = 0; i < inSize; i++) {
    const id = genId('n');
    const val = parsed.defaultInput && i < parsed.defaultInput.length ? parsed.defaultInput[i] : 0.75 * Math.cos(i * 0.9);
    const col = encodeScalarToColor(val, calibration.activationRange, scaleId);
    const label = parsed.inputNames?.[i] || `In ${i + 1}`;
    neurons[id] = {
      id,
      label,
      opticalInputColor: col,
      opticalBiasColor: '#000000',
      nonlinearityColor: '#ffffff',
      numInput: val,
      numBias: 0,
      numSum: val,
      numOut: val,
      sumColor: col,
      outColor: col,
      biasDisplayColor: encodeScalarToColor(0, calibration.biasRange, scaleId),
      inputDisplayColor: col,
    };
    inputNeuronIds.push(id);
  }

  layers.push({
    id: genId('L'),
    name: 'Input',
    type: 'input',
    activation: 'linear',
    neurons: inputNeuronIds,
  });

  // Hidden & Output Layers
  let prevNeuronIds = inputNeuronIds;
  for (let li = 0; li < parsed.layers.length; li++) {
    const pLayer = parsed.layers[li];
    const isLast = li === parsed.layers.length - 1;
    const curNeuronIds: string[] = [];

    for (let o = 0; o < pLayer.outSize; o++) {
      const id = genId('n');
      const biasVal = pLayer.biases[o] ?? 0;
      const biasCol = encodeScalarToColor(biasVal, calibration.biasRange, scaleId);
      const label = isLast
        ? parsed.outputNames?.[o] || `Out ${o + 1}`
        : `H${li + 1}-${o + 1}`;

      neurons[id] = {
        id,
        label,
        opticalInputColor: '#000000',
        opticalBiasColor: biasCol,
        nonlinearityColor: '#ffffff',
        numInput: 0,
        numBias: biasVal,
        numSum: 0,
        numOut: 0,
        sumColor: '#000000',
        outColor: '#000000',
        biasDisplayColor: biasCol,
        inputDisplayColor: '#000000',
      };
      curNeuronIds.push(id);

      const row = pLayer.weights[o] || [];
      for (let i = 0; i < prevNeuronIds.length; i++) {
        const numVal = row[i] ?? 0;
        const wCol = encodeScalarToColor(numVal, calibration.weightRange, scaleId);
        weights.push({
          id: genId('w'),
          from: prevNeuronIds[i],
          to: id,
          opticalColor: wCol,
          gain: 1.0,
          numValue: numVal,
          displayColor: wCol,
          outColor: '#000000',
        });
      }
    }

    layers.push({
      id: genId('L'),
      name: isLast ? 'Output' : pLayer.name || `Hidden ${li + 1}`,
      type: isLast ? 'output' : 'hidden',
      activation: pLayer.activation,
      neurons: curNeuronIds,
    });

    prevNeuronIds = curNeuronIds;
  }

  const state: NetworkState = {
    meta: {
      name: parsed.name,
      format: parsed.format,
      sourceFileName: parsed.sourceFileName,
      importedAt: new Date().toISOString(),
      totalParameters: totalParams,
      notes: parsed.notes,
    },
    layers,
    neurons,
    weights,
    calibration,
    multRule: 'triad',
    nlMode: 'dichroicSigmoid',
    selected: weights.length > 0 ? { kind: 'weight', id: weights[0].id } : null,
    nextId,
  };

  recalibrateBounds(state);
  forwardPropagate(state, mode);
  return state;
}

/**
 * Converts current NetworkState into a clean serializable ParsedNetworkModel
 * for exporting to JSON, ONNX, PyTorch (.pt), or Keras (.keras/.h5).
 */
export function exportNetworkStateToParsed(state: NetworkState): ParsedNetworkModel {
  const parsedLayers: ParsedNetworkModel['layers'] = [];

  for (let li = 1; li < state.layers.length; li++) {
    const prevLayer = state.layers[li - 1];
    const curLayer = state.layers[li];
    const inSize = prevLayer.neurons.length;
    const outSize = curLayer.neurons.length;

    const weights: number[][] = [];
    const biases: number[] = [];

    for (let o = 0; o < outSize; o++) {
      const dstId = curLayer.neurons[o];
      const dst = state.neurons[dstId];
      biases.push(dst ? dst.numBias : 0);

      const row: number[] = [];
      for (let i = 0; i < inSize; i++) {
        const srcId = prevLayer.neurons[i];
        const w = state.weights.find((item) => item.from === srcId && item.to === dstId);
        if (w) {
          row.push(w.numValue);
        } else {
          row.push(0);
        }
      }
      weights.push(row);
    }

    parsedLayers.push({
      name: curLayer.name,
      activation: curLayer.activation,
      inSize,
      outSize,
      weights,
      biases,
    });
  }

  const inputNames = state.layers[0]?.neurons.map((id) => state.neurons[id]?.label || id) || [];
  const outputNames =
    state.layers[state.layers.length - 1]?.neurons.map((id) => state.neurons[id]?.label || id) || [];
  const defaultInput =
    state.layers[0]?.neurons.map((id) => {
      const n = state.neurons[id];
      return n ? n.numInput : decodeColorToScalar('#000000', 1, state.calibration.scaleId);
    }) || [];

  return {
    name: state.meta.name,
    format: state.meta.format,
    sourceFileName: state.meta.sourceFileName,
    inputNames,
    outputNames,
    defaultInput,
    layers: parsedLayers,
    notes: state.meta.notes,
  };
}
