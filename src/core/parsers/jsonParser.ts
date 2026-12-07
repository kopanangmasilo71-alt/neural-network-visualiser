import { exportNetworkStateToParsed } from '../modelBuilder';
import { forwardPropagate } from '../opticalAlgebra';
import type {
  NetworkState,
  NumericalActivation,
  ParsedLayerMatrix,
  ParsedNetworkModel,
  SimulationMode,
} from '../types';

function normalizeActivation(raw: unknown): NumericalActivation {
  if (typeof raw !== 'string') return 'relu';
  const s = raw.toLowerCase();
  if (s.includes('sigmoid')) return 'sigmoid';
  if (s.includes('tanh')) return 'tanh';
  if (s.includes('softmax')) return 'softmax';
  if (s.includes('linear') || s.includes('none') || s.includes('identity')) return 'linear';
  return 'relu';
}

function to2DMatrix(arr: unknown, expectedRows?: number, expectedCols?: number): number[][] {
  if (!Array.isArray(arr) || arr.length === 0) return [];
  if (Array.isArray(arr[0])) {
    return (arr as unknown[][]).map((row) => row.map((v) => Number(v) || 0));
  }
  const flat = (arr as unknown[]).map((v) => Number(v) || 0);
  if (expectedRows && expectedCols && flat.length === expectedRows * expectedCols) {
    const mat: number[][] = [];
    for (let r = 0; r < expectedRows; r++) {
      mat.push(flat.slice(r * expectedCols, (r + 1) * expectedCols));
    }
    return mat;
  }
  return [flat];
}

export function parseJsonModel(text: string, fileName: string): ParsedNetworkModel {
  const data = JSON.parse(text);

  // Case 0: Full Chromatic Neural Lab State Export ("chromatic-nn-state-v1")
  if (
    data &&
    data.format === 'chromatic-nn-state-v1' &&
    data.network &&
    Array.isArray(data.network.layers) &&
    data.network.neurons &&
    Array.isArray(data.network.weights)
  ) {
    const net = data.network as NetworkState;
    const prefMode: SimulationMode = data.mode === 'optical' ? 'optical' : 'faithful';
    const cloned = structuredClone(net);
    cloned.meta = {
      ...cloned.meta,
      format: 'json',
      sourceFileName: fileName,
      importedAt: new Date().toISOString(),
    };
    forwardPropagate(cloned, prefMode);

    // Also populate layer matrices summary for CLI/info consumers
    const summaryLayers: ParsedLayerMatrix[] = [];
    for (let li = 1; li < cloned.layers.length; li++) {
      const prev = cloned.layers[li - 1];
      const cur = cloned.layers[li];
      const weights = cur.neurons.map((dstId) =>
        prev.neurons.map((srcId) => {
          const w = cloned.weights.find((item) => item.from === srcId && item.to === dstId);
          return w ? w.numValue : 0;
        })
      );
      const biases = cur.neurons.map((dstId) => cloned.neurons[dstId]?.numBias ?? 0);
      summaryLayers.push({
        name: cur.name,
        activation: cur.activation,
        inSize: prev.neurons.length,
        outSize: cur.neurons.length,
        weights,
        biases,
      });
    }

    return {
      name: cloned.meta.name || fileName.replace(/\.json$/i, ''),
      format: 'json',
      sourceFileName: fileName,
      layers: summaryLayers,
      preferredMode: prefMode,
      restoredState: cloned,
    };
  }

  // Case 1: Custom Chromatic NN JSON or standard { layers: [{ weights, biases, activation, ... }] }
  if (Array.isArray(data.layers) && data.layers.length > 0 && Array.isArray(data.layers[0].weights)) {
    const layers: ParsedLayerMatrix[] = data.layers.map((l: Record<string, unknown>, idx: number) => {
      const mat = to2DMatrix(
        l.weights,
        typeof l.outSize === 'number' ? l.outSize : undefined,
        typeof l.inSize === 'number' ? l.inSize : undefined
      );
      const outSize = mat.length;
      const inSize = mat[0]?.length || 0;
      const biases = Array.isArray(l.biases)
        ? (l.biases as unknown[]).map((v) => Number(v) || 0)
        : new Array(outSize).fill(0);
      return {
        name: typeof l.name === 'string' ? l.name : `Layer ${idx + 1}`,
        activation: normalizeActivation(l.activation),
        inSize,
        outSize,
        weights: mat,
        biases,
      };
    });

    return {
      name: typeof data.name === 'string' ? data.name : fileName.replace(/\.json$/i, ''),
      format: 'json',
      sourceFileName: fileName,
      inputNames: Array.isArray(data.inputNames) ? data.inputNames.map(String) : undefined,
      outputNames: Array.isArray(data.outputNames) ? data.outputNames.map(String) : undefined,
      defaultInput: Array.isArray(data.defaultInput) ? data.defaultInput.map(Number) : undefined,
      layers,
      notes: typeof data.notes === 'string' ? data.notes : undefined,
    };
  }

  // Case 2: { weights: number[][][], biases?: number[][], activations?: string[] }
  if (Array.isArray(data.weights) && data.weights.length > 0) {
    const layers: ParsedLayerMatrix[] = data.weights.map((wMat: unknown, idx: number) => {
      let mat = to2DMatrix(wMat);
      if (Array.isArray(data.architecture) && data.architecture.length > idx + 1) {
        const expectedIn = Number(data.architecture[idx]);
        const expectedOut = Number(data.architecture[idx + 1]);
        if (mat.length === expectedIn && (mat[0]?.length || 0) === expectedOut && expectedIn !== expectedOut) {
          const transposed: number[][] = Array.from({ length: expectedOut }, () => new Array(expectedIn).fill(0));
          for (let r = 0; r < expectedIn; r++) {
            for (let c = 0; c < expectedOut; c++) {
              transposed[c][r] = mat[r][c];
            }
          }
          mat = transposed;
        }
      }
      const outSize = mat.length;
      const inSize = mat[0]?.length || 0;
      const rawBias = Array.isArray(data.biases) ? data.biases[idx] : undefined;
      const biases = Array.isArray(rawBias)
        ? rawBias.map((v: unknown) => Number(v) || 0)
        : new Array(outSize).fill(0);
      const actRaw = Array.isArray(data.activations) ? data.activations[idx] : 'relu';

      return {
        name: idx === data.weights.length - 1 ? 'Output' : `Hidden ${idx + 1}`,
        activation: normalizeActivation(actRaw),
        inSize,
        outSize,
        weights: mat,
        biases,
      };
    });

    return {
      name: typeof data.name === 'string' ? data.name : fileName.replace(/\.json$/i, ''),
      format: 'json',
      sourceFileName: fileName,
      inputNames: Array.isArray(data.inputNames) ? data.inputNames.map(String) : undefined,
      outputNames: Array.isArray(data.outputNames) ? data.outputNames.map(String) : undefined,
      defaultInput: Array.isArray(data.defaultInput) ? data.defaultInput.map(Number) : undefined,
      layers,
    };
  }

  // Case 3: { state_dict: { "fc1.weight": [[...]], "fc1.bias": [...] } }
  const dict = data.state_dict || data.parameters || data;
  if (dict && typeof dict === 'object' && !Array.isArray(dict)) {
    const keys = Object.keys(dict);
    const weightKeys = keys.filter((k) => k.toLowerCase().endsWith('weight') && Array.isArray(dict[k]));
    if (weightKeys.length > 0) {
      const layers: ParsedLayerMatrix[] = weightKeys.map((wk, idx) => {
        const mat = to2DMatrix(dict[wk]);
        const outSize = mat.length;
        const inSize = mat[0]?.length || 0;
        const bk = wk.replace(/weight$/i, 'bias');
        const biases = Array.isArray(dict[bk])
          ? (dict[bk] as unknown[]).map((v) => Number(v) || 0)
          : new Array(outSize).fill(0);
        return {
          name: wk.replace(/\.?weight$/i, '') || `Layer ${idx + 1}`,
          activation: idx === weightKeys.length - 1 ? 'linear' : 'relu',
          inSize,
          outSize,
          weights: mat,
          biases,
        };
      });

      return {
        name: typeof data.name === 'string' ? data.name : fileName.replace(/\.json$/i, ''),
        format: 'json',
        sourceFileName: fileName,
        layers,
      };
    }
  }

  throw new Error(
    'Unrecognized JSON neural network schema. Expected Chromatic Lab JSON, { layers: [{ weights, biases }] }, { weights: [...] }, or { state_dict }.'
  );
}

/**
 * Exports full edited network architecture + color-calibrated parameters (numerical & optical)
 * plus standard matrix arrays so the JSON works both in Chromatic Neural Lab and external Python scripts.
 */
export function encodeModelToJson(state: NetworkState, mode: SimulationMode = 'faithful'): string {
  const parsed = exportNetworkStateToParsed(state);
  return JSON.stringify(
    {
      format: 'chromatic-nn-state-v1',
      exportedAt: new Date().toISOString(),
      mode,
      name: parsed.name,
      architecture: [
        state.layers[0]?.neurons.length || 0,
        ...parsed.layers.map((l) => l.outSize),
      ],
      calibration: state.calibration,
      layers: parsed.layers,
      network: {
        meta: state.meta,
        layers: state.layers,
        neurons: state.neurons,
        weights: state.weights,
        calibration: state.calibration,
        multRule: state.multRule,
        nlMode: state.nlMode,
        selected: state.selected,
        nextId: state.nextId,
      },
    },
    null,
    2
  );
}
