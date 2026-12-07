import { unzipSync, zipSync } from 'fflate';
import { exportNetworkStateToParsed } from '../modelBuilder';
import type { NetworkState, ParsedLayerMatrix, ParsedNetworkModel } from '../types';

/**
 * Pure-TypeScript PyTorch (.pt / .pth) ZIP + Python Pickle VM Parser & Encoder.
 * Supports PyTorch >=1.6 ZIP archives with OrderedDict / dict state_dicts,
 * torch._utils._rebuild_tensor_v2, FloatStorage, HalfStorage, and DoubleStorage.
 */

interface StorageRef {
  __type: 'storage';
  storageClass: string;
  key: string;
  location: string;
  numel: number;
}

interface TorchTensorObj {
  __type: 'tensor';
  storage: StorageRef;
  offset: number;
  size: number[];
  stride: number[];
}

function decodeFloat16(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -1 : 1) * Infinity;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function readStorageArray(
  files: Record<string, Uint8Array>,
  storage: StorageRef
): number[] {
  const targetSuffix = `/data/${storage.key}`;
  const entryKey = Object.keys(files).find(
    (k) => k === `data/${storage.key}` || k.endsWith(targetSuffix)
  );
  if (!entryKey) {
    throw new Error(`Missing PyTorch tensor storage binary: data/${storage.key}`);
  }
  const bytes = files[entryKey];
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out: number[] = [];

  if (storage.storageClass.includes('Double')) {
    for (let i = 0; i + 8 <= bytes.length; i += 8) {
      out.push(dv.getFloat64(i, true));
    }
  } else if (storage.storageClass.includes('Half') || storage.storageClass.includes('BFloat16')) {
    for (let i = 0; i + 2 <= bytes.length; i += 2) {
      out.push(decodeFloat16(dv.getUint16(i, true)));
    }
  } else {
    // FloatStorage (float32 little-endian)
    for (let i = 0; i + 4 <= bytes.length; i += 4) {
      out.push(dv.getFloat32(i, true));
    }
  }
  return out;
}

function runPickleVM(pkl: Uint8Array): unknown {
  const dv = new DataView(pkl.buffer, pkl.byteOffset, pkl.byteLength);
  let pos = 0;
  const stack: unknown[] = [];
  const marks: number[] = [];
  const memo = new Map<number, unknown>();
  let memoCounter = 0;

  const readLine = (): string => {
    const start = pos;
    while (pos < pkl.length && pkl[pos] !== 0x0a) pos++;
    const line = new TextDecoder().decode(pkl.subarray(start, pos));
    pos++; // skip \n
    return line;
  };

  const readUint16 = () => {
    const v = dv.getUint16(pos, true);
    pos += 2;
    return v;
  };
  const readInt32 = () => {
    const v = dv.getInt32(pos, true);
    pos += 4;
    return v;
  };
  const readUint32 = () => {
    const v = dv.getUint32(pos, true);
    pos += 4;
    return v;
  };

  const popMark = (): unknown[] => {
    const m = marks.pop();
    if (m === undefined) return [];
    return stack.splice(m);
  };

  const invokeGlobal = (fn: unknown, args: unknown[]): unknown => {
    const g = typeof fn === 'string' ? fn : '';
    if (g.includes('OrderedDict')) {
      const obj: Record<string, unknown> = {};
      if (Array.isArray(args[0])) {
        for (const pair of args[0]) {
          if (Array.isArray(pair) && pair.length >= 2) {
            obj[String(pair[0])] = pair[1];
          }
        }
      }
      return obj;
    }
    if (g.includes('_rebuild_tensor_v2') || g.includes('_rebuild_tensor')) {
      const storage = args[0] as StorageRef;
      const offset = Number(args[1]) || 0;
      const size = Array.isArray(args[2]) ? args[2].map(Number) : [];
      const stride = Array.isArray(args[3]) ? args[3].map(Number) : [];
      return {
        __type: 'tensor',
        storage,
        offset,
        size,
        stride,
      } satisfies TorchTensorObj;
    }
    return { __global: g, args };
  };

  while (pos < pkl.length) {
    const op = pkl[pos++];
    switch (op) {
      case 0x80: // PROTO
        pos++;
        break;
      case 0x95: // FRAME (8-byte length)
        pos += 8;
        break;
      case 0x2e: // STOP (.)
        return stack.pop();
      case 0x28: // MARK (()
        marks.push(stack.length);
        break;
      case 0x30: // POP (0)
        stack.pop();
        break;
      case 0x31: // POP_MARK (1)
        popMark();
        break;
      case 0x32: // DUP (2)
        stack.push(stack[stack.length - 1]);
        break;
      case 0x4e: // NONE (N)
        stack.push(null);
        break;
      case 0x88: // NEWTRUE
        stack.push(true);
        break;
      case 0x89: // NEWFALSE
        stack.push(false);
        break;
      case 0x4b: // BININT1 (K)
        stack.push(pkl[pos++]);
        break;
      case 0x4d: // BININT2 (M)
        stack.push(readUint16());
        break;
      case 0x4a: // BININT (J)
        stack.push(readInt32());
        break;
      case 0x8a: {
        // LONG1
        const n = pkl[pos++];
        let val = 0;
        for (let i = 0; i < n; i++) {
          val += pkl[pos++] * Math.pow(256, i);
        }
        stack.push(val);
        break;
      }
      case 0x47: {
        // BINFLOAT (G) - big endian 64-bit
        const f = dv.getFloat64(pos, false);
        pos += 8;
        stack.push(f);
        break;
      }
      case 0x55: {
        // SHORT_BINSTRING (U)
        const n = pkl[pos++];
        stack.push(new TextDecoder().decode(pkl.subarray(pos, pos + n)));
        pos += n;
        break;
      }
      case 0x54: {
        // BINSTRING (T)
        const n = readUint32();
        stack.push(new TextDecoder().decode(pkl.subarray(pos, pos + n)));
        pos += n;
        break;
      }
      case 0x8c: {
        // SHORT_BINUNICODE
        const n = pkl[pos++];
        stack.push(new TextDecoder().decode(pkl.subarray(pos, pos + n)));
        pos += n;
        break;
      }
      case 0x58: {
        // BINUNICODE (X)
        const n = readUint32();
        stack.push(new TextDecoder().decode(pkl.subarray(pos, pos + n)));
        pos += n;
        break;
      }
      case 0x8d: {
        // BINUNICODE8
        const lo = readUint32();
        readUint32();
        stack.push(new TextDecoder().decode(pkl.subarray(pos, pos + lo)));
        pos += lo;
        break;
      }
      case 0x43: {
        // SHORT_BINBYTES (C)
        const n = pkl[pos++];
        stack.push(pkl.subarray(pos, pos + n));
        pos += n;
        break;
      }
      case 0x42: {
        // BINBYTES (B)
        const n = readUint32();
        stack.push(pkl.subarray(pos, pos + n));
        pos += n;
        break;
      }
      case 0x7d: // EMPTY_DICT (})
        stack.push({});
        break;
      case 0x5d: // EMPTY_LIST (])
        stack.push([]);
        break;
      case 0x29: // EMPTY_TUPLE ())
        stack.push([]);
        break;
      case 0x85: // TUPLE1
        stack.push([stack.pop()]);
        break;
      case 0x86: {
        // TUPLE2
        const b = stack.pop();
        const a = stack.pop();
        stack.push([a, b]);
        break;
      }
      case 0x87: {
        // TUPLE3
        const c = stack.pop();
        const b = stack.pop();
        const a = stack.pop();
        stack.push([a, b, c]);
        break;
      }
      case 0x74: // TUPLE (t)
        stack.push(popMark());
        break;
      case 0x6c: // LIST (l)
        stack.push(popMark());
        break;
      case 0x64: {
        // DICT (d)
        const items = popMark();
        const obj: Record<string, unknown> = {};
        for (let i = 0; i + 1 < items.length; i += 2) {
          obj[String(items[i])] = items[i + 1];
        }
        stack.push(obj);
        break;
      }
      case 0x61: {
        // APPEND (a)
        const val = stack.pop();
        const list = stack[stack.length - 1];
        if (Array.isArray(list)) list.push(val);
        break;
      }
      case 0x65: {
        // APPENDS (e)
        const items = popMark();
        const list = stack[stack.length - 1];
        if (Array.isArray(list)) list.push(...items);
        break;
      }
      case 0x73: {
        // SETITEM (s)
        const val = stack.pop();
        const key = stack.pop();
        const dict = stack[stack.length - 1] as Record<string, unknown>;
        if (dict && typeof dict === 'object') dict[String(key)] = val;
        break;
      }
      case 0x75: {
        // SETITEMS (u)
        const items = popMark();
        const dict = stack[stack.length - 1] as Record<string, unknown>;
        if (dict && typeof dict === 'object') {
          for (let i = 0; i + 1 < items.length; i += 2) {
            dict[String(items[i])] = items[i + 1];
          }
        }
        break;
      }
      case 0x63: {
        // GLOBAL (c)
        const mod = readLine();
        const name = readLine();
        stack.push(`${mod}.${name}`);
        break;
      }
      case 0x93: {
        // STACK_GLOBAL
        const name = String(stack.pop());
        const mod = String(stack.pop());
        stack.push(`${mod}.${name}`);
        break;
      }
      case 0x52: {
        // REDUCE (R)
        const args = stack.pop();
        const fn = stack.pop();
        stack.push(invokeGlobal(fn, Array.isArray(args) ? args : []));
        break;
      }
      case 0x81: {
        // NEWOBJ
        const args = stack.pop();
        const cls = stack.pop();
        stack.push(invokeGlobal(cls, Array.isArray(args) ? args : []));
        break;
      }
      case 0x92: {
        // NEWOBJ_EX
        stack.pop(); // kwargs
        const args = stack.pop();
        const cls = stack.pop();
        stack.push(invokeGlobal(cls, Array.isArray(args) ? args : []));
        break;
      }
      case 0x62: {
        // BUILD (b)
        const stateObj = stack.pop();
        const target = stack[stack.length - 1];
        if (target && typeof target === 'object' && stateObj && typeof stateObj === 'object') {
          Object.assign(target as Record<string, unknown>, stateObj);
        }
        break;
      }
      case 0x51: {
        // BINPERSID (Q)
        const pid = stack.pop();
        if (Array.isArray(pid) && pid[0] === 'storage') {
          stack.push({
            __type: 'storage',
            storageClass: String(pid[1]),
            key: String(pid[2]),
            location: String(pid[3] || 'cpu'),
            numel: Number(pid[4]) || 0,
          } satisfies StorageRef);
        } else {
          stack.push(pid);
        }
        break;
      }
      case 0x94: // MEMOIZE
        memo.set(memoCounter++, stack[stack.length - 1]);
        break;
      case 0x70: {
        // PUT (p)
        const idx = parseInt(readLine(), 10);
        memo.set(idx, stack[stack.length - 1]);
        break;
      }
      case 0x71: // BINPUT (q)
        memo.set(pkl[pos++], stack[stack.length - 1]);
        break;
      case 0x72: // LONG_BINPUT (r)
        memo.set(readUint32(), stack[stack.length - 1]);
        break;
      case 0x67: {
        // GET (g)
        const idx = parseInt(readLine(), 10);
        stack.push(memo.get(idx));
        break;
      }
      case 0x68: // BINGET (h)
        stack.push(memo.get(pkl[pos++]));
        break;
      case 0x6a: // LONG_BINGET (j)
        stack.push(memo.get(readUint32()));
        break;
      default:
        throw new Error(`Unsupported PyTorch pickle opcode 0x${op.toString(16)} at offset ${pos - 1}`);
    }
  }
  return stack.pop();
}

function isTensorObj(v: unknown): v is TorchTensorObj {
  return Boolean(v && typeof v === 'object' && (v as TorchTensorObj).__type === 'tensor');
}

function findStateDict(root: unknown): Record<string, TorchTensorObj> {
  if (!root || typeof root !== 'object') return {};
  const obj = root as Record<string, unknown>;

  for (const wrapperKey of ['state_dict', 'model_state_dict', 'model', 'net', 'params']) {
    if (obj[wrapperKey] && typeof obj[wrapperKey] === 'object') {
      const inner = findStateDict(obj[wrapperKey]);
      if (Object.keys(inner).length > 0) return inner;
    }
  }

  const out: Record<string, TorchTensorObj> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (isTensorObj(v)) out[k] = v;
  }
  return out;
}

export function parsePytorchModel(bytes: Uint8Array, fileName: string): ParsedNetworkModel {
  if (bytes.length < 4 || bytes[0] !== 0x50 || bytes[1] !== 0x4b) {
    throw new Error(
      'Expected a PyTorch ZIP archive (.pt / .pth created with PyTorch >= 1.6). Legacy tar checkpoints can be re-saved with torch.save(model.state_dict(), "model.pt").'
    );
  }

  const files = unzipSync(bytes);
  const pklKey = Object.keys(files).find((k) => k.endsWith('data.pkl'));
  if (!pklKey) {
    throw new Error('Invalid PyTorch checkpoint: missing archive/data.pkl.');
  }

  const root = runPickleVM(files[pklKey]);
  const stateDict = findStateDict(root);
  const weightKeys = Object.keys(stateDict).filter((k) => k.endsWith('.weight') || k === 'weight');

  if (weightKeys.length === 0) {
    throw new Error('No *.weight tensors found in PyTorch state_dict.');
  }

  const layers: ParsedLayerMatrix[] = [];

  for (let idx = 0; idx < weightKeys.length; idx++) {
    const wk = weightKeys[idx];
    const wt = stateDict[wk];
    if (wt.size.length < 2) continue;

    const raw = readStorageArray(files, wt.storage);
    const outSize = wt.size[0];
    const inSize = wt.size.slice(1).reduce((a, b) => a * b, 1);

    const weights: number[][] = [];
    for (let r = 0; r < outSize; r++) {
      const row: number[] = [];
      for (let c = 0; c < inSize; c++) {
        row.push(raw[wt.offset + r * inSize + c] ?? 0);
      }
      weights.push(row);
    }

    const bk = wk.replace(/weight$/, 'bias');
    const bt = stateDict[bk];
    let biases: number[] = new Array(outSize).fill(0);
    if (bt) {
      const braw = readStorageArray(files, bt.storage);
      biases = Array.from({ length: outSize }, (_, i) => braw[bt.offset + i] ?? 0);
    }

    layers.push({
      name: wk.replace(/\.?weight$/, '') || `Layer ${idx + 1}`,
      activation: idx === weightKeys.length - 1 ? 'linear' : 'relu',
      inSize,
      outSize,
      weights,
      biases,
    });
  }

  if (layers.length === 0) {
    throw new Error('PyTorch state_dict contained no 2D+ weight tensors.');
  }

  return {
    name: fileName.replace(/\.(pt|pth)$/i, ''),
    format: 'pytorch',
    sourceFileName: fileName,
    layers,
  };
}

// =========================================================================
// Binary PyTorch .pt ZIP + Pickle Protocol 2 Encoder
// =========================================================================

class PickleWriter {
  private buf: number[] = [0x80, 0x02]; // PROTO 2

  writeRaw(bytes: number[]): void {
    this.buf.push(...bytes);
  }

  writeGlobal(mod: string, name: string): void {
    this.buf.push(0x63); // GLOBAL
    const enc = new TextEncoder();
    for (const b of enc.encode(`${mod}\n${name}\n`)) this.buf.push(b);
  }

  writeShortString(s: string): void {
    const b = new TextEncoder().encode(s);
    if (b.length < 256) {
      this.buf.push(0x55, b.length); // SHORT_BINSTRING
    } else {
      this.buf.push(0x54, b.length & 255, (b.length >> 8) & 255, (b.length >> 16) & 255, (b.length >> 24) & 255);
    }
    for (const byte of b) this.buf.push(byte);
  }

  writeInt(n: number): void {
    if (n >= 0 && n < 256) {
      this.buf.push(0x4b, n); // BININT1
    } else if (n >= 0 && n < 65536) {
      this.buf.push(0x4d, n & 255, (n >> 8) & 255); // BININT2
    } else {
      this.buf.push(0x4a, n & 255, (n >> 8) & 255, (n >> 16) & 255, (n >> 24) & 255);
    }
  }

  writeMark(): void {
    this.buf.push(0x28);
  }

  writeTuple(): void {
    this.buf.push(0x74);
  }

  writeReduce(): void {
    this.buf.push(0x52);
  }

  writeEmptyTuple(): void {
    this.buf.push(0x29);
  }

  writeEmptyDict(): void {
    this.buf.push(0x7d);
  }

  writeFalse(): void {
    this.buf.push(0x89);
  }

  writeBinPersId(): void {
    this.buf.push(0x51);
  }

  writeSetItems(): void {
    this.buf.push(0x75);
  }

  writeStop(): void {
    this.buf.push(0x2e);
  }

  toUint8Array(): Uint8Array {
    return new Uint8Array(this.buf);
  }
}

function encodeFloat32Bytes(arr: number[]): Uint8Array {
  const bytes = new Uint8Array(arr.length * 4);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < arr.length; i++) dv.setFloat32(i * 4, arr[i], true);
  return bytes;
}

export function encodeModelToPytorch(state: NetworkState): Uint8Array {
  const parsed = exportNetworkStateToParsed(state);
  const archive: Record<string, Uint8Array> = {
    'archive/version': new TextEncoder().encode('3\n'),
  };

  const pw2 = new PickleWriter();
  pw2.writeGlobal('collections', 'OrderedDict');
  pw2.writeEmptyTuple();
  pw2.writeReduce();
  pw2.writeMark();

  let storageIdx = 0;

  const pushTensor = (tensorName: string, dims: number[], flat: number[]) => {
    const key = String(storageIdx++);
    archive[`archive/data/${key}`] = encodeFloat32Bytes(flat);

    pw2.writeShortString(tensorName);
    pw2.writeGlobal('torch._utils', '_rebuild_tensor_v2');
    pw2.writeMark();

    // Storage BINPERSID tuple: ('storage', torch.FloatStorage, key, 'cpu', numel)
    pw2.writeMark();
    pw2.writeShortString('storage');
    pw2.writeGlobal('torch', 'FloatStorage');
    pw2.writeShortString(key);
    pw2.writeShortString('cpu');
    pw2.writeInt(flat.length);
    pw2.writeTuple();
    pw2.writeBinPersId();

    pw2.writeInt(0); // storage_offset

    // size tuple
    pw2.writeMark();
    for (const d of dims) pw2.writeInt(d);
    pw2.writeTuple();

    // stride tuple
    pw2.writeMark();
    if (dims.length === 2) {
      pw2.writeInt(dims[1]);
      pw2.writeInt(1);
    } else {
      pw2.writeInt(1);
    }
    pw2.writeTuple();

    pw2.writeFalse(); // requires_grad
    pw2.writeGlobal('collections', 'OrderedDict');
    pw2.writeEmptyTuple();
    pw2.writeReduce();

    pw2.writeTuple();
    pw2.writeReduce();
  };

  parsed.layers.forEach((l, li) => {
    const flatW: number[] = [];
    for (const row of l.weights) {
      for (const v of row) flatW.push(v);
    }
    pushTensor(`layer_${li}.weight`, [l.outSize, l.inSize], flatW);
    pushTensor(`layer_${li}.bias`, [l.outSize], l.biases);
  });

  pw2.writeSetItems();
  pw2.writeStop();

  archive['archive/data.pkl'] = pw2.toUint8Array();
  return zipSync(archive, { level: 0 });
}
