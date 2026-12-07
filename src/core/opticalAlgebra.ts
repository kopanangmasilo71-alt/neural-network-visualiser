import {
  clamp01,
  decodeColorToScalar,
  encodeScalarToColor,
  hexToRgb,
  hsvToRgb,
  lerpAngle,
  rgbToHex,
  rgbToHsv,
} from './colorEncoding';
import type {
  NetworkState,
  NumericalActivation,
  OpticalMultRule,
  OpticalNonlinearityMode,
  SimulationMode,
} from './types';

/**
 * Optical Weight Multiplication (c_in ⊗_g w)
 *
 * - Triad Interference: Conjugation H_out = (720 - H_in - H_w) mod 360
 *   Red(0°) × Blue(240°) -> Green(120°); Blue × Green -> Red; Green × Red -> Blue.
 *   White (S=0) passes hue unchanged; Black (V=0) blocks light.
 * - Chromatic Phase Sum: Abelian Hue Group H_out = (H_in + H_w) mod 360.
 * - Dichroic Filter Multiply: Channel-wise Hadamard RGB product * gain.
 */
export function multiplyOpticalColors(
  inHex: string,
  weightHex: string,
  gain: number,
  rule: OpticalMultRule
): string {
  const inRgb = hexToRgb(inHex);
  const wRgb = hexToRgb(weightHex);

  if (rule === 'subtractive') {
    return rgbToHex([
      clamp01(inRgb[0] * wRgb[0] * gain),
      clamp01(inRgb[1] * wRgb[1] * gain),
      clamp01(inRgb[2] * wRgb[2] * gain),
    ]);
  }

  const inHsv = rgbToHsv(inRgb);
  const wHsv = rgbToHsv(wRgb);
  const vOut = clamp01(inHsv.v * wHsv.v * gain);
  if (vOut <= 0.001) return '#000000';

  const hTarget =
    rule === 'additiveHue'
      ? (inHsv.h + wHsv.h) % 360
      : (720 - inHsv.h - wHsv.h) % 360;

  const hChromatic = lerpAngle(inHsv.h, hTarget, wHsv.s);
  const hOut = lerpAngle(wHsv.h, hChromatic, Math.min(1, inHsv.s * 4));
  const sOut =
    inHsv.s * (1 - wHsv.s) +
    wHsv.s * (1 - inHsv.s) +
    inHsv.s * wHsv.s * Math.max(inHsv.s, wHsv.s);

  return rgbToHex(hsvToRgb(hOut, sOut, vOut));
}

/**
 * Additive Optical Superposition (⊕)
 * Sums photon vectors and bias, preserving chromaticity ratios when max channel > 1.
 */
export function addOpticalColors(hexList: string[], biasHex: string): string {
  let r = 0,
    g = 0,
    b = 0;
  for (const hex of hexList) {
    const rgb = hexToRgb(hex);
    r += rgb[0];
    g += rgb[1];
    b += rgb[2];
  }
  const biasRgb = hexToRgb(biasHex);
  r += biasRgb[0];
  g += biasRgb[1];
  b += biasRgb[2];

  const maxC = Math.max(r, g, b);
  if (maxC > 1) {
    r /= maxC;
    g /= maxC;
    b /= maxC;
  }
  return rgbToHex([r, g, b]);
}

function normalizedSigmoid(x: number, steepness = 5.2): number {
  const sig = (t: number) => 1 / (1 + Math.exp(-steepness * (t - 0.5)));
  const s0 = sig(0);
  const s1 = sig(1);
  return clamp01((sig(x) - s0) / (s1 - s0));
}

/**
 * Optical Nonlinearity Φ_NL(sum, crystalColor)
 */
export function applyColorNonlinearity(
  sumHex: string,
  nlHex: string,
  mode: OpticalNonlinearityMode
): string {
  const sumRgb = hexToRgb(sumHex);
  const nlRgb = hexToRgb(nlHex);

  if (mode === 'opticalRelu') {
    const out = [0, 1, 2].map((i) => {
      const threshold = (1 - nlRgb[i]) * 0.45;
      const active = Math.max(0, sumRgb[i] - threshold);
      const denom = Math.max(0.2, 1 - threshold);
      return clamp01((active / denom) * (0.25 + 0.75 * nlRgb[i]));
    }) as [number, number, number];
    return rgbToHex(out);
  }

  if (mode === 'resonantGate') {
    const sumHsv = rgbToHsv(sumRgb);
    const nlHsv = rgbToHsv(nlRgb);
    const rad = ((sumHsv.h - nlHsv.h) * Math.PI) / 180;
    const cosineSim = 0.5 + 0.5 * Math.cos(rad);
    const resonance = 1 - nlHsv.s + nlHsv.s * (0.15 + 0.85 * cosineSim);
    const gatedV = normalizedSigmoid(sumHsv.v * resonance * nlHsv.v, 5.5);
    return rgbToHex(hsvToRgb(sumHsv.h, sumHsv.s, gatedV));
  }

  return rgbToHex([
    normalizedSigmoid(sumRgb[0]) * nlRgb[0],
    normalizedSigmoid(sumRgb[1]) * nlRgb[1],
    normalizedSigmoid(sumRgb[2]) * nlRgb[2],
  ]);
}

function applyNumericalActivation(z: number, fn: NumericalActivation): number {
  switch (fn) {
    case 'relu':
      return Math.max(0, z);
    case 'sigmoid':
      return 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, z))));
    case 'tanh':
      return Math.tanh(z);
    case 'linear':
    case 'softmax':
    default:
      return z;
  }
}

/**
 * Recalculates calibration bounds from the model's numerical parameters when autoCalibrate is enabled.
 */
export function recalibrateBounds(state: NetworkState): void {
  if (!state.calibration.autoCalibrate) return;

  let wMin = Infinity;
  let wMax = -Infinity;
  let bMax = 0.5;

  for (const w of state.weights) {
    if (w.numValue < wMin) wMin = w.numValue;
    if (w.numValue > wMax) wMax = w.numValue;
  }
  for (const nid of Object.keys(state.neurons)) {
    const b = Math.abs(state.neurons[nid].numBias);
    if (b > bMax) bMax = b;
  }

  if (!Number.isFinite(wMin) || !Number.isFinite(wMax)) {
    wMin = -1;
    wMax = 1;
  }

  state.calibration.weightMin = wMin;
  state.calibration.weightMax = wMax;
  state.calibration.weightRange = Math.max(Math.abs(wMin), Math.abs(wMax), 0.25);
  state.calibration.biasRange = Math.max(bMax, 0.25);
}

/**
 * Forward propagation for BOTH Faithful Model Mode (exact numerical math -> calibrated color)
 * and Optical Simulation Mode (chromatic color algebra).
 */
export function forwardPropagate(state: NetworkState, mode: SimulationMode): NetworkState {
  // Keep hidden layer titles sequential
  let hiddenIdx = 1;
  for (const layer of state.layers) {
    if (layer.type === 'hidden') {
      layer.name = `Hidden ${hiddenIdx++}`;
    }
  }

  if (mode === 'faithful') {
    recalibrateBounds(state);
  }

  const { scaleId, weightRange, biasRange, activationRange } = state.calibration;

  // Build quick incoming adjacency map for performance on larger models
  const incomingByNeuron = new Map<string, typeof state.weights>();
  for (const w of state.weights) {
    let arr = incomingByNeuron.get(w.to);
    if (!arr) {
      arr = [];
      incomingByNeuron.set(w.to, arr);
    }
    arr.push(w);
  }

  if (mode === 'optical') {
    // Optical Mode: Pure Chromatic Algebra
    if (state.layers.length > 0) {
      for (const nid of state.layers[0].neurons) {
        const n = state.neurons[nid];
        n.inputDisplayColor = n.opticalInputColor;
        n.biasDisplayColor = n.opticalBiasColor;
        n.sumColor = n.opticalInputColor;
        n.outColor = n.opticalInputColor;
        n.numSum = decodeColorToScalar(n.sumColor, activationRange, scaleId);
        n.numOut = decodeColorToScalar(n.outColor, activationRange, scaleId);
      }
    }

    for (let li = 1; li < state.layers.length; li++) {
      for (const nid of state.layers[li].neurons) {
        const n = state.neurons[nid];
        const incoming = incomingByNeuron.get(nid) || [];
        const signals: string[] = [];

        for (const w of incoming) {
          w.displayColor = w.opticalColor;
          const src = state.neurons[w.from];
          w.outColor = multiplyOpticalColors(src.outColor, w.opticalColor, w.gain, state.multRule);
          signals.push(w.outColor);
        }

        n.biasDisplayColor = n.opticalBiasColor;
        n.sumColor = addOpticalColors(signals, n.opticalBiasColor);
        n.outColor = applyColorNonlinearity(n.sumColor, n.nonlinearityColor, state.nlMode);
        n.numSum = decodeColorToScalar(n.sumColor, activationRange, scaleId);
        n.numOut = decodeColorToScalar(n.outColor, activationRange, scaleId);
      }
    }
  } else {
    // Faithful Model Mode: Exact Numerical Forward Pass + Calibrated Color Encoding
    if (state.layers.length > 0) {
      for (const nid of state.layers[0].neurons) {
        const n = state.neurons[nid];
        n.numSum = n.numInput;
        n.numOut = n.numInput;
        n.inputDisplayColor = encodeScalarToColor(n.numInput, activationRange, scaleId);
        n.biasDisplayColor = encodeScalarToColor(n.numBias, biasRange, scaleId);
        n.sumColor = n.inputDisplayColor;
        n.outColor = n.inputDisplayColor;
      }
    }

    for (let li = 1; li < state.layers.length; li++) {
      const layer = state.layers[li];
      const preSoftmax: number[] = [];

      for (const nid of layer.neurons) {
        const n = state.neurons[nid];
        const incoming = incomingByNeuron.get(nid) || [];
        let z = n.numBias;

        for (const w of incoming) {
          w.displayColor = encodeScalarToColor(w.numValue, weightRange, scaleId);
          const src = state.neurons[w.from];
          const contrib = src.numOut * w.numValue;
          w.outColor = encodeScalarToColor(contrib, activationRange, scaleId);
          z += contrib;
        }

        n.numSum = z;
        n.biasDisplayColor = encodeScalarToColor(n.numBias, biasRange, scaleId);
        n.sumColor = encodeScalarToColor(z, activationRange, scaleId);

        if (layer.activation === 'softmax') {
          preSoftmax.push(z);
        } else {
          n.numOut = applyNumericalActivation(z, layer.activation);
          n.outColor = encodeScalarToColor(n.numOut, activationRange, scaleId);
        }
      }

      if (layer.activation === 'softmax' && preSoftmax.length > 0) {
        const maxZ = Math.max(...preSoftmax);
        const exps = preSoftmax.map((z) => Math.exp(z - maxZ));
        const sumExp = exps.reduce((acc, v) => acc + v, 0) || 1;
        layer.neurons.forEach((nid, idx) => {
          const n = state.neurons[nid];
          n.numOut = exps[idx] / sumExp;
          n.outColor = encodeScalarToColor(n.numOut, activationRange, scaleId);
        });
      }
    }
  }

  return state;
}

/**
 * Projects Faithful numerical parameters into Optical colors so switching modes
 * gives an optically meaningful starting state while preserving numerical weights.
 */
export function syncOpticalColorsFromFaithful(state: NetworkState): void {
  const { scaleId, weightRange, biasRange, activationRange } = state.calibration;
  for (const w of state.weights) {
    w.opticalColor = encodeScalarToColor(w.numValue, weightRange, scaleId);
  }
  for (const nid of Object.keys(state.neurons)) {
    const n = state.neurons[nid];
    n.opticalInputColor = encodeScalarToColor(n.numInput, activationRange, scaleId);
    n.opticalBiasColor = encodeScalarToColor(n.numBias, biasRange, scaleId);
  }
}
