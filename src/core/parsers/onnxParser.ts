import { exportNetworkStateToParsed } from '../modelBuilder';
import type { NetworkState, NumericalActivation, ParsedLayerMatrix, ParsedNetworkModel } from '../types';

/**
 * Pure-TypeScript Protobuf Wire Format Decoder & Encoder for ONNX (.onnx) files.
 * Extracts GraphProto.initializer (TensorProto) and GraphProto.node (NodeProto)
 * to reconstruct neural network layers, weights, biases, and activations.
 */

interface RawTensor {
  name: string;
  dims: number[];
  dataType: number; // 1=FLOAT, 6=INT32, 7=INT64, 10=FLOAT16, 11=DOUBLE
  values: number[];
}

interface RawNode {
  inputs: string[];
  outputs: string[];
  name: string;
  opType: string;
  transB: number;
}

class ProtoReader {
  private view: DataView;
  private pos = 0;

  constructor(private buf: Uint8Array) {
    this.view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  }

  eof(): boolean {
    return this.pos >= this.buf.length;
  }

  readVarint(): number {
    let result = 0;
    let shift = 0;
    while (this.pos < this.buf.length) {
      const byte = this.buf[this.pos++];
      result += (byte & 0x7f) * Math.pow(2, shift);
      if ((byte & 0x80) === 0) break;
      shift += 7;
    }
    return result;
  }

  readTag(): { field: number; wire: number } | null {
    if (this.eof()) return null;
    const key = this.readVarint();
    return { field: key >>> 3, wire: key & 0x07 };
  }

  readBytes(): Uint8Array {
    const len = this.readVarint();
    const slice = this.buf.subarray(this.pos, this.pos + len);
    this.pos += len;
    return slice;
  }

  readString(): string {
    return new TextDecoder().decode(this.readBytes());
  }

  readFloat32(): number {
    const val = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return val;
  }

  readFloat64(): number {
    const val = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    return val;
  }

  skipField(wire: number): void {
    switch (wire) {
      case 0:
        this.readVarint();
        break;
      case 1:
        this.pos += 8;
        break;
      case 2: {
        const len = this.readVarint();
        this.pos += len;
        break;
      }
      case 5:
        this.pos += 4;
        break;
      default:
        throw new Error(`Unsupported protobuf wire type: ${wire}`);
    }
  }
}

function decodeFloat16(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -1 : 1) * Infinity;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function decodeRawTensorBytes(bytes: Uint8Array, dataType: number): number[] {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out: number[] = [];
  if (dataType === 1) {
    // FLOAT32
    for (let i = 0; i + 4 <= bytes.length; i += 4) {
      out.push(view.getFloat32(i, true));
    }
  } else if (dataType === 11) {
    // FLOAT64
    for (let i = 0; i + 8 <= bytes.length; i += 8) {
      out.push(view.getFloat64(i, true));
    }
  } else if (dataType === 10) {
    // FLOAT16
    for (let i = 0; i + 2 <= bytes.length; i += 2) {
      out.push(decodeFloat16(view.getUint16(i, true)));
    }
  } else if (dataType === 6) {
    // INT32
    for (let i = 0; i + 4 <= bytes.length; i += 4) {
      out.push(view.getInt32(i, true));
    }
  }
  return out;
}

function parseTensorProto(bytes: Uint8Array): RawTensor {
  const r = new ProtoReader(bytes);
  const dims: number[] = [];
  const floatData: number[] = [];
  const doubleData: number[] = [];
  let rawData: Uint8Array | null = null;
  let dataType = 1;
  let name = '';

  while (!r.eof()) {
    const tag = r.readTag();
    if (!tag) break;
    if (tag.field === 1) {
      if (tag.wire === 2) {
        const sub = new ProtoReader(r.readBytes());
        while (!sub.eof()) dims.push(sub.readVarint());
      } else {
        dims.push(r.readVarint());
      }
    } else if (tag.field === 2 && tag.wire === 0) {
      dataType = r.readVarint();
    } else if (tag.field === 4) {
      if (tag.wire === 2) {
        const sub = new ProtoReader(r.readBytes());
        while (!sub.eof()) floatData.push(sub.readFloat32());
      } else {
        floatData.push(r.readFloat32());
      }
    } else if (tag.field === 8 && tag.wire === 2) {
      name = r.readString();
    } else if (tag.field === 9 && tag.wire === 2) {
      rawData = r.readBytes();
    } else if (tag.field === 12) {
      if (tag.wire === 2) {
        const sub = new ProtoReader(r.readBytes());
        while (!sub.eof()) doubleData.push(sub.readFloat64());
      } else {
        doubleData.push(r.readFloat64());
      }
    } else {
      r.skipField(tag.wire);
    }
  }

  let values: number[] = [];
  if (rawData && rawData.length > 0) {
    values = decodeRawTensorBytes(rawData, dataType);
  } else if (floatData.length > 0) {
    values = floatData;
  } else if (doubleData.length > 0) {
    values = doubleData;
  }

  return { name, dims, dataType, values };
}

function parseAttributeProto(bytes: Uint8Array): { name: string; intVal?: number } {
  const r = new ProtoReader(bytes);
  let name = '';
  let intVal: number | undefined;
  while (!r.eof()) {
    const tag = r.readTag();
    if (!tag) break;
    if (tag.field === 1 && tag.wire === 2) name = r.readString();
    else if (tag.field === 3 && tag.wire === 0) intVal = r.readVarint();
    else r.skipField(tag.wire);
  }
  return { name, intVal };
}

function parseNodeProto(bytes: Uint8Array): RawNode {
  const r = new ProtoReader(bytes);
  const inputs: string[] = [];
  const outputs: string[] = [];
  let name = '';
  let opType = '';
  let transB = 0;

  while (!r.eof()) {
    const tag = r.readTag();
    if (!tag) break;
    if (tag.field === 1 && tag.wire === 2) inputs.push(r.readString());
    else if (tag.field === 2 && tag.wire === 2) outputs.push(r.readString());
    else if (tag.field === 3 && tag.wire === 2) name = r.readString();
    else if (tag.field === 4 && tag.wire === 2) opType = r.readString();
    else if (tag.field === 5 && tag.wire === 2) {
      const attr = parseAttributeProto(r.readBytes());
      if (attr.name === 'transB' && attr.intVal !== undefined) {
        transB = attr.intVal;
      }
    } else {
      r.skipField(tag.wire);
    }
  }

  return { inputs, outputs, name, opType, transB };
}

function parseGraphProto(bytes: Uint8Array): {
  name: string;
  nodes: RawNode[];
  initializers: Map<string, RawTensor>;
} {
  const r = new ProtoReader(bytes);
  let name = '';
  const nodes: RawNode[] = [];
  const initializers = new Map<string, RawTensor>();

  while (!r.eof()) {
    const tag = r.readTag();
    if (!tag) break;
    if (tag.field === 1 && tag.wire === 2) nodes.push(parseNodeProto(r.readBytes()));
    else if (tag.field === 2 && tag.wire === 2) name = r.readString();
    else if (tag.field === 5 && tag.wire === 2) {
      const t = parseTensorProto(r.readBytes());
      if (t.name) initializers.set(t.name, t);
    } else {
      r.skipField(tag.wire);
    }
  }
  return { name, nodes, initializers };
}

function opToActivation(opType: string): NumericalActivation | null {
  const op = opType.toLowerCase();
  if (op === 'relu' || op === 'leakyrelu' || op === 'clip') return 'relu';
  if (op === 'sigmoid') return 'sigmoid';
  if (op === 'tanh') return 'tanh';
  if (op === 'softmax' || op === 'logsoftmax') return 'softmax';
  return null;
}

function reshapeMatrix(values: number[], rows: number, cols: number, transpose: boolean): number[][] {
  if (!transpose) {
    const mat: number[][] = [];
    for (let r = 0; r < rows; r++) {
      mat.push(values.slice(r * cols, (r + 1) * cols));
    }
    return mat;
  }
  // Input is [rows, cols] in memory, want [cols, rows]
  const mat: number[][] = Array.from({ length: cols }, () => new Array(rows).fill(0));
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      mat[c][r] = values[r * cols + c] ?? 0;
    }
  }
  return mat;
}

export function parseOnnxModel(bytes: Uint8Array, fileName: string): ParsedNetworkModel {
  const r = new ProtoReader(bytes);
  let graphBytes: Uint8Array | null = null;

  while (!r.eof()) {
    const tag = r.readTag();
    if (!tag) break;
    if (tag.field === 7 && tag.wire === 2) {
      graphBytes = r.readBytes();
    } else {
      r.skipField(tag.wire);
    }
  }

  if (!graphBytes) {
    throw new Error('Invalid ONNX file: missing GraphProto (field 7).');
  }

  const graph = parseGraphProto(graphBytes);
  const layers: ParsedLayerMatrix[] = [];

  for (let i = 0; i < graph.nodes.length; i++) {
    const node = graph.nodes[i];
    if (node.opType === 'Gemm' || node.opType === 'MatMul') {
      // Find weight tensor among inputs
      let weightTensor: RawTensor | undefined;
      for (const inp of node.inputs) {
        const cand = graph.initializers.get(inp);
        if (cand && cand.dims.length === 2) {
          weightTensor = cand;
          break;
        }
      }
      if (!weightTensor) continue;

      let biasTensor: RawTensor | undefined;
      if (node.opType === 'Gemm' && node.inputs[2]) {
        biasTensor = graph.initializers.get(node.inputs[2]);
      }

      // Check following node for Add (bias) and/or Activation
      let activation: NumericalActivation = 'linear';
      let cursor = i + 1;

      if (
        node.opType === 'MatMul' &&
        cursor < graph.nodes.length &&
        graph.nodes[cursor].opType === 'Add'
      ) {
        const addNode = graph.nodes[cursor];
        for (const inp of addNode.inputs) {
          const cand = graph.initializers.get(inp);
          if (cand && cand.dims.length === 1) {
            biasTensor = cand;
            break;
          }
        }
        cursor++;
      }

      if (cursor < graph.nodes.length) {
        const maybeAct = opToActivation(graph.nodes[cursor].opType);
        if (maybeAct) activation = maybeAct;
      }

      const [d0, d1] = weightTensor.dims;
      // In ONNX Gemm with transB=1, weight dims are [outSize, inSize].
      // With transB=0 or MatMul, weight dims are [inSize, outSize].
      const isTransposedStorage = node.opType === 'Gemm' ? node.transB === 0 : true;
      const outSize = isTransposedStorage ? d1 : d0;
      const inSize = isTransposedStorage ? d0 : d1;
      const weights = reshapeMatrix(weightTensor.values, d0, d1, isTransposedStorage);
      const biases = biasTensor
        ? biasTensor.values.slice(0, outSize)
        : new Array(outSize).fill(0);
      while (biases.length < outSize) biases.push(0);

      layers.push({
        name: node.name || `Layer ${layers.length + 1}`,
        activation,
        inSize,
        outSize,
        weights,
        biases,
      });
    }
  }

  // Fallback: if graph nodes weren't Gemm/MatMul, reconstruct from 2D initializers in order
  if (layers.length === 0) {
    const tensors = Array.from(graph.initializers.values());
    const mats = tensors.filter((t) => t.dims.length === 2);
    const vecs = tensors.filter((t) => t.dims.length === 1);
    for (let idx = 0; idx < mats.length; idx++) {
      const m = mats[idx];
      const [rows, cols] = m.dims;
      const biasMatch = vecs.find((v) => v.dims[0] === rows) || vecs.find((v) => v.dims[0] === cols);
      const transpose = biasMatch && biasMatch.dims[0] === cols && rows !== cols;
      const outSize = transpose ? cols : rows;
      const inSize = transpose ? rows : cols;
      layers.push({
        name: m.name || `Layer ${idx + 1}`,
        activation: idx === mats.length - 1 ? 'linear' : 'relu',
        inSize,
        outSize,
        weights: reshapeMatrix(m.values, rows, cols, Boolean(transpose)),
        biases: biasMatch ? biasMatch.values.slice(0, outSize) : new Array(outSize).fill(0),
      });
    }
  }

  if (layers.length === 0) {
    throw new Error('No 2D linear/Gemm weight matrices found in this ONNX graph.');
  }

  return {
    name: graph.name || fileName.replace(/\.onnx$/i, ''),
    format: 'onnx',
    sourceFileName: fileName,
    layers,
  };
}

// =========================================================================
// Binary ONNX Protobuf Encoder (exports valid .onnx files!)
// =========================================================================

class ProtoWriter {
  private chunks: number[] = [];

  writeVarint(n: number): void {
    let v = n >>> 0;
    while (v >= 0x80) {
      this.chunks.push((v & 0x7f) | 0x80);
      v >>>= 7;
    }
    this.chunks.push(v);
  }

  writeTag(field: number, wire: number): void {
    this.writeVarint((field << 3) | wire);
  }

  writeBytes(field: number, data: Uint8Array): void {
    this.writeTag(field, 2);
    this.writeVarint(data.length);
    for (let i = 0; i < data.length; i++) this.chunks.push(data[i]);
  }

  writeString(field: number, str: string): void {
    this.writeBytes(field, new TextEncoder().encode(str));
  }

  writeInt64(field: number, val: number): void {
    this.writeTag(field, 0);
    this.writeVarint(val);
  }

  toUint8Array(): Uint8Array {
    return new Uint8Array(this.chunks);
  }
}

function encodeTensorProto(name: string, dims: number[], flatFloats: number[]): Uint8Array {
  const w = new ProtoWriter();
  for (const d of dims) w.writeInt64(1, d);
  w.writeInt64(2, 1); // FLOAT
  w.writeString(8, name);
  const raw = new Uint8Array(flatFloats.length * 4);
  const dv = new DataView(raw.buffer);
  for (let i = 0; i < flatFloats.length; i++) dv.setFloat32(i * 4, flatFloats[i], true);
  w.writeBytes(9, raw);
  return w.toUint8Array();
}

function encodeAttributeInt(name: string, val: number): Uint8Array {
  const w = new ProtoWriter();
  w.writeString(1, name);
  w.writeInt64(3, val);
  w.writeInt64(20, 2); // INT
  return w.toUint8Array();
}

function encodeNodeProto(
  inputs: string[],
  outputs: string[],
  name: string,
  opType: string,
  attrs: Uint8Array[] = []
): Uint8Array {
  const w = new ProtoWriter();
  for (const i of inputs) w.writeString(1, i);
  for (const o of outputs) w.writeString(2, o);
  w.writeString(3, name);
  w.writeString(4, opType);
  for (const a of attrs) w.writeBytes(5, a);
  return w.toUint8Array();
}

export function encodeModelToOnnx(state: NetworkState): Uint8Array {
  const parsed = exportNetworkStateToParsed(state);
  const graphW = new ProtoWriter();
  graphW.writeString(2, parsed.name);

  let prevVar = 'input';
  for (let li = 0; li < parsed.layers.length; li++) {
    const l = parsed.layers[li];
    const wName = `layer_${li}_weight`;
    const bName = `layer_${li}_bias`;
    const gemmOut = `layer_${li}_gemm`;
    const actOut = li === parsed.layers.length - 1 ? 'output' : `layer_${li}_out`;

    const flatW: number[] = [];
    for (const row of l.weights) {
      for (const v of row) flatW.push(v);
    }

    graphW.writeBytes(5, encodeTensorProto(wName, [l.outSize, l.inSize], flatW));
    graphW.writeBytes(5, encodeTensorProto(bName, [l.outSize], l.biases));

    const hasAct = l.activation !== 'linear';
    graphW.writeBytes(
      1,
      encodeNodeProto(
        [prevVar, wName, bName],
        [hasAct ? gemmOut : actOut],
        `Gemm_${li}`,
        'Gemm',
        [encodeAttributeInt('transB', 1)]
      )
    );

    if (hasAct) {
      const opMap: Record<string, string> = {
        relu: 'Relu',
        sigmoid: 'Sigmoid',
        tanh: 'Tanh',
        softmax: 'Softmax',
      };
      graphW.writeBytes(
        1,
        encodeNodeProto([gemmOut], [actOut], `Act_${li}`, opMap[l.activation] || 'Relu')
      );
    }
    prevVar = actOut;
  }

  const modelW = new ProtoWriter();
  modelW.writeInt64(1, 8); // ir_version
  modelW.writeString(2, 'chromatic-neural-lab');
  modelW.writeBytes(7, graphW.toUint8Array());
  return modelW.toUint8Array();
}
