import type { DivergingScaleId } from './types';

export const PRESET_SWATCHES = [
  '#ff0000',
  '#00ff00',
  '#0000ff',
  '#00ffff',
  '#ff00ff',
  '#ffff00',
  '#ffffff',
  '#000000',
];

export interface DivergingScaleSpec {
  id: DivergingScaleId;
  label: string;
  description: string;
  negPole: [number, number, number];
  negMid: [number, number, number];
  zeroMid: [number, number, number];
  posMid: [number, number, number];
  posPole: [number, number, number];
}

export const DIVERGING_SCALES: Record<DivergingScaleId, DivergingScaleSpec> = {
  'cyan-obsidian-amber': {
    id: 'cyan-obsidian-amber',
    label: 'Cyan · Obsidian · Amber',
    description: 'Dark-calibrated perceptual diverging scale (Cyan = negative, Obsidian = 0, Amber = positive)',
    negPole: [34 / 255, 211 / 255, 238 / 255], // #22d3ee
    negMid: [2 / 255, 132 / 255, 199 / 255],   // #0284c7
    zeroMid: [26 / 255, 34 / 255, 52 / 255],   // #1a2234
    posMid: [217 / 255, 119 / 255, 6 / 255],   // #d97706
    posPole: [253 / 255, 224 / 255, 71 / 255], // #fde047
  },
  'cobalt-ivory-crimson': {
    id: 'cobalt-ivory-crimson',
    label: 'Cobalt · Ivory · Crimson',
    description: 'Classic Coolwarm diverging scale (Cobalt = negative, Ivory = 0, Crimson = positive)',
    negPole: [29 / 255, 78 / 255, 216 / 255],  // #1d4ed8
    negMid: [96 / 255, 165 / 255, 250 / 255],  // #60a5fa
    zeroMid: [241 / 255, 245 / 255, 249 / 255],// #f1f5f9
    posMid: [248 / 255, 113 / 255, 113 / 255], // #f87171
    posPole: [220 / 255, 38 / 255, 38 / 255],  // #dc2626
  },
  'violet-slate-emerald': {
    id: 'violet-slate-emerald',
    label: 'Violet · Slate · Emerald',
    description: 'Orthogonal spectral diverging scale (Violet = negative, Slate = 0, Emerald = positive)',
    negPole: [192 / 255, 132 / 255, 252 / 255],// #c084fc
    negMid: [126 / 255, 34 / 255, 206 / 255],  // #7e22ce
    zeroMid: [30 / 255, 36 / 255, 51 / 255],   // #1e2433
    posMid: [5 / 255, 150 / 255, 105 / 255],   // #059669
    posPole: [52 / 255, 211 / 255, 153 / 255], // #34d399
  },
};

export function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

export function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function hexToRgb(hex: string): [number, number, number] {
  const clean = (hex || '#000000').replace('#', '');
  const full =
    clean.length === 3
      ? clean
          .split('')
          .map((c) => c + c)
          .join('')
      : clean.padEnd(6, '0').slice(0, 6);
  const n = parseInt(full, 16);
  if (Number.isNaN(n)) return [0, 0, 0];
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

export function rgbToHex(rgb: [number, number, number]): string {
  const toByte = (x: number) =>
    Math.round(clamp01(x) * 255)
      .toString(16)
      .padStart(2, '0');
  return '#' + toByte(rgb[0]) + toByte(rgb[1]) + toByte(rgb[2]);
}

export function rgbToHsv(rgb: [number, number, number]): { h: number; s: number; v: number } {
  const [r, g, b] = rgb.map(clamp01) as [number, number, number];
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  let h = 0;
  const s = max === 0 ? 0 : d / max;
  const v = max;

  if (d !== 0) {
    if (max === r) h = ((g - b) / d) % 6;
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  return { h, s, v };
}

export function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  h = ((h % 360) + 360) % 360;
  s = clamp01(s);
  v = clamp01(v);
  const c = v * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = v - c;
  let r1 = 0,
    g1 = 0,
    b1 = 0;
  if (h < 60) [r1, g1, b1] = [c, x, 0];
  else if (h < 120) [r1, g1, b1] = [x, c, 0];
  else if (h < 180) [r1, g1, b1] = [0, c, x];
  else if (h < 240) [r1, g1, b1] = [0, x, c];
  else if (h < 300) [r1, g1, b1] = [x, 0, c];
  else [r1, g1, b1] = [c, 0, x];
  return [r1 + m, g1 + m, b1 + m];
}

export function lerpAngle(a: number, b: number, t: number): number {
  const diff = ((((b - a) % 360) + 540) % 360) - 180;
  return (((a + diff * t) % 360) + 360) % 360;
}

export function describeHue(rgb: [number, number, number]): string {
  const { h, s, v } = rgbToHsv(rgb);
  if (v < 0.04) return 'Black (Off)';
  if (s < 0.12) return v > 0.85 ? 'White' : v < 0.25 ? 'Obsidian' : 'Gray';
  const names: Array<[number, string]> = [
    [15, 'Red'],
    [45, 'Orange'],
    [75, 'Yellow'],
    [105, 'Lime'],
    [145, 'Green'],
    [175, 'Teal'],
    [195, 'Cyan'],
    [225, 'Azure'],
    [255, 'Blue'],
    [285, 'Violet'],
    [325, 'Magenta'],
    [345, 'Rose'],
    [361, 'Red'],
  ];
  const found = names.find(([limit]) => h < limit);
  return `${Math.round(h)}° ${found ? found[1] : 'Red'}`;
}

export function contrastText(hex: string): string {
  const [r, g, b] = hexToRgb(hex);
  const lum = 0.299 * r + 0.587 * g + 0.114 * b;
  return lum > 0.55 ? '#0b0e17' : '#f4f7ff';
}

function lerpRgb(
  a: [number, number, number],
  b: [number, number, number],
  t: number
): [number, number, number] {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

/**
 * Maps signed normalized coordinate t in [-1, 1] to RGB along a 4-segment
 * piecewise-linear diverging manifold:
 *   [-1, -0.5] -> negPole .. negMid
 *   [-0.5, 0]  -> negMid  .. zeroMid
 *   [0, 0.5]   -> zeroMid .. posMid
 *   [0.5, 1]   -> posMid  .. posPole
 */
export function evaluateDivergingRgb(tNorm: number, scaleId: DivergingScaleId): [number, number, number] {
  const t = clamp(tNorm, -1, 1);
  const spec = DIVERGING_SCALES[scaleId];
  if (t <= -0.5) {
    const u = (t + 1) / 0.5;
    return lerpRgb(spec.negPole, spec.negMid, u);
  }
  if (t <= 0) {
    const u = (t + 0.5) / 0.5;
    return lerpRgb(spec.negMid, spec.zeroMid, u);
  }
  if (t <= 0.5) {
    const u = t / 0.5;
    return lerpRgb(spec.zeroMid, spec.posMid, u);
  }
  const u = (t - 0.5) / 0.5;
  return lerpRgb(spec.posMid, spec.posPole, u);
}

/**
 * Calibrated encoder: maps scalar v in [-rangeMax, +rangeMax] to deterministic hex color.
 */
export function encodeScalarToColor(
  value: number,
  rangeMax: number,
  scaleId: DivergingScaleId
): string {
  const safeRange = Math.max(rangeMax, 1e-6);
  const t = clamp(value / safeRange, -1, 1);
  return rgbToHex(evaluateDivergingRgb(t, scaleId));
}

function projectPointOntoSegment(
  p: [number, number, number],
  a: [number, number, number],
  b: [number, number, number]
): { u: number; distSq: number } {
  const ab0 = b[0] - a[0];
  const ab1 = b[1] - a[1];
  const ab2 = b[2] - a[2];
  const ap0 = p[0] - a[0];
  const ap1 = p[1] - a[1];
  const ap2 = p[2] - a[2];
  const denom = ab0 * ab0 + ab1 * ab1 + ab2 * ab2;
  const u = denom < 1e-12 ? 0 : clamp01((ap0 * ab0 + ap1 * ab1 + ap2 * ab2) / denom);
  const c0 = a[0] + ab0 * u - p[0];
  const c1 = a[1] + ab1 * u - p[1];
  const c2 = a[2] + ab2 * u - p[2];
  return { u, distSq: c0 * c0 + c1 * c1 + c2 * c2 };
}

/**
 * Exact inverse projection: maps any RGB color back to the nearest signed scalar
 * along the calibrated diverging manifold [-rangeMax, +rangeMax].
 * Guaranteed inverse of encodeScalarToColor up to 8-bit sRGB quantization.
 */
export function decodeColorToScalar(
  hex: string,
  rangeMax: number,
  scaleId: DivergingScaleId
): number {
  const rgb = hexToRgb(hex);
  const spec = DIVERGING_SCALES[scaleId];
  const segments: Array<{
    a: [number, number, number];
    b: [number, number, number];
    tStart: number;
    tEnd: number;
  }> = [
    { a: spec.negPole, b: spec.negMid, tStart: -1, tEnd: -0.5 },
    { a: spec.negMid, b: spec.zeroMid, tStart: -0.5, tEnd: 0 },
    { a: spec.zeroMid, b: spec.posMid, tStart: 0, tEnd: 0.5 },
    { a: spec.posMid, b: spec.posPole, tStart: 0.5, tEnd: 1 },
  ];

  let bestDist = Infinity;
  let bestT = 0;

  for (const seg of segments) {
    const { u, distSq } = projectPointOntoSegment(rgb, seg.a, seg.b);
    if (distSq < bestDist) {
      bestDist = distSq;
      bestT = seg.tStart + (seg.tEnd - seg.tStart) * u;
    }
  }

  return bestT * Math.max(rangeMax, 1e-6);
}
