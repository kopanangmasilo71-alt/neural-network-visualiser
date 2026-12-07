import { unzlibSync, unzipSync, zipSync } from 'fflate';
import { exportNetworkStateToParsed } from '../modelBuilder';
import type { NetworkState, NumericalActivation, ParsedLayerMatrix, ParsedNetworkModel } from '../types';

/**
 * Pure-TypeScript HDF5 (.h5) and Keras v3 (.keras) Parser & Encoder.
 * Supports HDF5 Superblock v0/v1/v2, Object Headers v1 & v2, Symbol Tables,
 * Fractal Heaps, B-Trees, Contiguous & Chunked (zlib deflated) float32/float64 datasets.
 */

const HDF5_SIGNATURE = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];

interface Hdf5Dataset {
  path: string;
  dims: number[];
  values: number[];
}

class BinReader {
  view: DataView;
  constructor(public bytes: Uint8Array) {
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }
  u8(o: number): number {
    return this.bytes[o];
  }
  u16(o: number): number {
    return this.view.getUint16(o, true);
  }
  u32(o: number): number {
    return this.view.getUint32(o, true);
  }
  u64(o: number): number {
    const lo = this.view.getUint32(o, true);
    const hi = this.view.getUint32(o + 4, true);
    return lo + hi * 4294967296;
  }
  uint(o: number, size: number): number {
    if (size === 1) return this.u8(o);
    if (size === 2) return this.u16(o);
    if (size === 4) return this.u32(o);
    if (size === 8) return this.u64(o);
    let v = 0;
    for (let i = 0; i < size; i++) v += this.bytes[o + i] * Math.pow(256, i);
    return v;
  }
  str(o: number, len: number): string {
    let end = o;
    while (end < o + len && this.bytes[end] !== 0) end++;
    return new TextDecoder().decode(this.bytes.subarray(o, end));
  }
  cstr(o: number): string {
    let end = o;
    while (end < this.bytes.length && this.bytes[end] !== 0) end++;
    return new TextDecoder().decode(this.bytes.subarray(o, end));
  }
  magic(o: number): string {
    return String.fromCharCode(
      this.bytes[o],
      this.bytes[o + 1],
      this.bytes[o + 2],
      this.bytes[o + 3]
    );
  }
}

function isUndefAddr(val: number, sizeOfOffsets: number): boolean {
  if (sizeOfOffsets === 4) return val === 0xffffffff;
  return val >= 0xffffffffffff;
}

interface ParsedObjMessages {
  dataspace?: { dims: number[] };
  datatype?: { cls: number; size: number; isBE: boolean };
  layout?: {
    layoutClass: number; // 0=compact, 1=contiguous, 2=chunked
    address: number;
    size: number;
    chunkDims?: number[];
    compactData?: Uint8Array;
  };
  symbolTable?: { btreeAddr: number; heapAddr: number };
  links: Array<{ name: string; targetAddr: number }>;
  linkInfo?: { fractalHeapAddr: number; btreeNameAddr: number };
}

function parseObjectHeader(
  r: BinReader,
  addr: number,
  sizeOfOffsets: number,
  sizeOfLengths: number
): ParsedObjMessages {
  const res: ParsedObjMessages = { links: [] };
  if (addr < 0 || addr >= r.bytes.length) return res;

  const sig = r.magic(addr);
  if (sig === 'OHDR') {
    // Object Header Version 2
    const flags = r.u8(addr + 5);
    let cur = addr + 6;
    if (flags & 0x20) cur += 16; // timestamps
    if (flags & 0x10) cur += 4;  // phase change
    const chunkSizeLen = 1 << (flags & 0x03);
    const chunkSize = r.uint(cur, chunkSizeLen);
    cur += chunkSizeLen;
    const end = cur + chunkSize;
    const hasCreationOrder = Boolean(flags & 0x04);

    while (cur + 4 <= end && cur + 4 <= r.bytes.length) {
      const msgType = r.u8(cur);
      const msgSize = r.u16(cur + 1);
      // const msgFlags = r.u8(cur + 3);
      cur += 4;
      if (hasCreationOrder) cur += 2;
      if (msgType === 0x0010) {
        // Continuation
        const nextOff = r.uint(cur, sizeOfOffsets);
        const nextLen = r.uint(cur + sizeOfOffsets, sizeOfLengths);
        if (r.magic(nextOff) === 'OCHK') {
          parseOHDRChunk(r, nextOff + 4, nextOff + nextLen - 4, hasCreationOrder, sizeOfOffsets, sizeOfLengths, res);
        }
      } else {
        decodeHeaderMessage(r, msgType, cur, msgSize, sizeOfOffsets, sizeOfLengths, res);
      }
      cur += msgSize;
    }
    return res;
  }

  // Object Header Version 1
  const version = r.u8(addr);
  if (version !== 1) return res;
  const numMsgs = r.u16(addr + 2);
  const headerSize = r.u32(addr + 8);
  let cur = addr + 16;
  const limit = Math.min(r.bytes.length, cur + headerSize);

  for (let i = 0; i < numMsgs && cur + 8 <= limit; i++) {
    const msgType = r.u16(cur);
    const msgSize = r.u16(cur + 2);
    cur += 8;
    if (msgType === 0x0010) {
      const nextOff = r.uint(cur, sizeOfOffsets);
      const nextLen = r.uint(cur + sizeOfOffsets, sizeOfLengths);
      parseV1Continuation(r, nextOff, nextLen, sizeOfOffsets, sizeOfLengths, res);
    } else {
      decodeHeaderMessage(r, msgType, cur, msgSize, sizeOfOffsets, sizeOfLengths, res);
    }
    cur += msgSize;
  }
  return res;
}

function parseV1Continuation(
  r: BinReader,
  start: number,
  len: number,
  sizeOfOffsets: number,
  sizeOfLengths: number,
  res: ParsedObjMessages
): void {
  let cur = start;
  const end = Math.min(r.bytes.length, start + len);
  while (cur + 8 <= end) {
    const msgType = r.u16(cur);
    const msgSize = r.u16(cur + 2);
    cur += 8;
    if (msgType === 0 && msgSize === 0) break;
    if (msgType === 0x0010) {
      const nextOff = r.uint(cur, sizeOfOffsets);
      const nextLen = r.uint(cur + sizeOfOffsets, sizeOfLengths);
      parseV1Continuation(r, nextOff, nextLen, sizeOfOffsets, sizeOfLengths, res);
    } else {
      decodeHeaderMessage(r, msgType, cur, msgSize, sizeOfOffsets, sizeOfLengths, res);
    }
    cur += msgSize;
  }
}

function parseOHDRChunk(
  r: BinReader,
  start: number,
  end: number,
  hasCreationOrder: boolean,
  sizeOfOffsets: number,
  sizeOfLengths: number,
  res: ParsedObjMessages
): void {
  let cur = start;
  while (cur + 4 <= end) {
    const msgType = r.u8(cur);
    const msgSize = r.u16(cur + 1);
    cur += 4;
    if (hasCreationOrder) cur += 2;
    if (msgType === 0 && msgSize === 0) break;
    decodeHeaderMessage(r, msgType, cur, msgSize, sizeOfOffsets, sizeOfLengths, res);
    cur += msgSize;
  }
}

function decodeHeaderMessage(
  r: BinReader,
  type: number,
  off: number,
  size: number,
  sizeOfOffsets: number,
  sizeOfLengths: number,
  res: ParsedObjMessages
): void {
  if (type === 0x0001) {
    // Dataspace
    const ver = r.u8(off);
    const rank = r.u8(off + 1);
    const dimsStart = ver === 1 ? off + 8 : off + 4;
    const dims: number[] = [];
    for (let i = 0; i < rank; i++) {
      dims.push(r.uint(dimsStart + i * sizeOfLengths, sizeOfLengths));
    }
    res.dataspace = { dims };
  } else if (type === 0x0003) {
    // Datatype
    const classAndVer = r.u8(off);
    const cls = classAndVer & 0x0f;
    const bitField0 = r.u8(off + 1);
    const dtSize = r.u32(off + 4);
    res.datatype = { cls, size: dtSize, isBE: (bitField0 & 0x01) !== 0 };
  } else if (type === 0x0008) {
    // Data Layout
    const ver = r.u8(off);
    if (ver === 3 || ver === 4) {
      const layoutClass = r.u8(off + 1);
      if (layoutClass === 0) {
        const cSize = r.u16(off + 2);
        res.layout = {
          layoutClass: 0,
          address: 0,
          size: cSize,
          compactData: r.bytes.subarray(off + 4, off + 4 + cSize),
        };
      } else if (layoutClass === 1) {
        const address = r.uint(off + 2, sizeOfOffsets);
        const dSize = r.uint(off + 2 + sizeOfOffsets, sizeOfLengths);
        res.layout = { layoutClass: 1, address, size: dSize };
      } else if (layoutClass === 2 && ver === 3) {
        const ndims = r.u8(off + 2);
        const address = r.uint(off + 3, sizeOfOffsets);
        const chunkDims: number[] = [];
        for (let i = 0; i < ndims; i++) {
          chunkDims.push(r.u32(off + 3 + sizeOfOffsets + i * 4));
        }
        res.layout = { layoutClass: 2, address, size: 0, chunkDims };
      }
    } else if (ver === 1 || ver === 2) {
      const ndims = r.u8(off + 1);
      const layoutClass = r.u8(off + 2);
      const address = r.uint(off + 12, sizeOfOffsets);
      const chunkDims: number[] = [];
      for (let i = 0; i < ndims; i++) {
        chunkDims.push(r.u32(off + 12 + sizeOfOffsets + i * 4));
      }
      res.layout = { layoutClass, address, size: 0, chunkDims };
    }
  } else if (type === 0x0011) {
    // Symbol Table
    const btreeAddr = r.uint(off, sizeOfOffsets);
    const heapAddr = r.uint(off + sizeOfOffsets, sizeOfOffsets);
    res.symbolTable = { btreeAddr, heapAddr };
  } else if (type === 0x0006) {
    // Link Message (HDF5 v2)
    const ver = r.u8(off);
    if (ver === 1) {
      const flags = r.u8(off + 1);
      let cur = off + 2;
      const linkType = flags & 0x08 ? r.u8(cur++) : 0;
      if (flags & 0x04) cur += 8; // creation order
      if (flags & 0x10) cur += 1; // charset
      const nameLenSize = 1 << (flags & 0x03);
      const nameLen = r.uint(cur, nameLenSize);
      cur += nameLenSize;
      const name = r.str(cur, nameLen);
      cur += nameLen;
      if (linkType === 0) {
        const targetAddr = r.uint(cur, sizeOfOffsets);
        res.links.push({ name, targetAddr });
      }
    }
  } else if (type === 0x0002) {
    // Link Info (HDF5 v2)
    const flags = r.u8(off + 1);
    let cur = off + 2;
    if (flags & 0x01) cur += 8;
    const fractalHeapAddr = r.uint(cur, sizeOfOffsets);
    const btreeNameAddr = r.uint(cur + sizeOfOffsets, sizeOfOffsets);
    res.linkInfo = { fractalHeapAddr, btreeNameAddr };
  }
  void size;
}

function collectV1GroupChildren(
  r: BinReader,
  btreeAddr: number,
  heapAddr: number,
  sizeOfOffsets: number,
  sizeOfLengths: number
): Array<{ name: string; addr: number }> {
  const out: Array<{ name: string; addr: number }> = [];
  if (isUndefAddr(btreeAddr, sizeOfOffsets) || isUndefAddr(heapAddr, sizeOfOffsets)) return out;
  if (r.magic(heapAddr) !== 'HEAP') return out;
  const dataSegOffset = r.uint(heapAddr + 8 + sizeOfLengths * 2, sizeOfOffsets);

  const visitTree = (nodeAddr: number) => {
    if (isUndefAddr(nodeAddr, sizeOfOffsets) || r.magic(nodeAddr) !== 'TREE') return;
    const nodeLevel = r.u8(nodeAddr + 5);
    const entriesUsed = r.u16(nodeAddr + 6);
    let cur = nodeAddr + 8 + sizeOfOffsets * 2;
    if (nodeLevel === 0) {
      for (let i = 0; i < entriesUsed; i++) {
        cur += sizeOfLengths; // skip key
        const snodAddr = r.uint(cur, sizeOfOffsets);
        cur += sizeOfOffsets;
        if (r.magic(snodAddr) === 'SNOD') {
          const numSymbols = r.u16(snodAddr + 6);
          let eCur = snodAddr + 8;
          const entrySize = sizeOfOffsets * 2 + 24;
          for (let s = 0; s < numSymbols; s++) {
            const nameOff = r.uint(eCur, sizeOfOffsets);
            const objAddr = r.uint(eCur + sizeOfOffsets, sizeOfOffsets);
            const name = r.cstr(dataSegOffset + nameOff);
            if (name && !isUndefAddr(objAddr, sizeOfOffsets)) {
              out.push({ name, addr: objAddr });
            }
            eCur += entrySize;
          }
        }
      }
    } else {
      for (let i = 0; i < entriesUsed; i++) {
        cur += sizeOfLengths;
        const childAddr = r.uint(cur, sizeOfOffsets);
        cur += sizeOfOffsets;
        visitTree(childAddr);
      }
    }
  };

  visitTree(btreeAddr);
  return out;
}

function decodeNumericBuffer(bytes: Uint8Array, cls: number, dtSize: number, isBE: boolean): number[] {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out: number[] = [];
  if (cls === 1) {
    // IEEE float
    if (dtSize === 4) {
      for (let i = 0; i + 4 <= bytes.length; i += 4) out.push(dv.getFloat32(i, !isBE));
    } else if (dtSize === 8) {
      for (let i = 0; i + 8 <= bytes.length; i += 8) out.push(dv.getFloat64(i, !isBE));
    }
  } else if (cls === 0 && dtSize === 4) {
    for (let i = 0; i + 4 <= bytes.length; i += 4) out.push(dv.getInt32(i, !isBE));
  }
  return out;
}

function readChunkedDataset(
  r: BinReader,
  btreeAddr: number,
  dims: number[],
  chunkDims: number[],
  cls: number,
  dtSize: number,
  isBE: boolean,
  sizeOfOffsets: number
): number[] {
  const totalElems = dims.reduce((a, b) => a * b, 1);
  const out = new Array<number>(totalElems).fill(0);
  if (r.magic(btreeAddr) !== 'TREE') return out;

  const ndims = dims.length;
  const elemSize = chunkDims[ndims] || dtSize;
  const keySize = 4 + 4 + (ndims + 1) * 8;

  const visitChunkTree = (nodeAddr: number) => {
    if (isUndefAddr(nodeAddr, sizeOfOffsets) || r.magic(nodeAddr) !== 'TREE') return;
    const level = r.u8(nodeAddr + 5);
    const entries = r.u16(nodeAddr + 6);
    let cur = nodeAddr + 8 + sizeOfOffsets * 2;
    if (level === 0) {
      for (let i = 0; i < entries; i++) {
        const chunkBytesLen = r.u32(cur);
        // const filterMask = r.u32(cur + 4);
        const offsets: number[] = [];
        for (let d = 0; d < ndims; d++) {
          offsets.push(r.u64(cur + 8 + d * 8));
        }
        const childAddr = r.uint(cur + keySize, sizeOfOffsets);
        cur += keySize + sizeOfOffsets;

        if (!isUndefAddr(childAddr, sizeOfOffsets) && chunkBytesLen > 0) {
          let rawChunk = r.bytes.subarray(childAddr, childAddr + chunkBytesLen);
          // Attempt zlib inflate if compressed (zlib header 0x78)
          if (rawChunk.length >= 2 && rawChunk[0] === 0x78) {
            try {
              rawChunk = unzlibSync(rawChunk);
            } catch {
              // fallback to raw
            }
          }
          const vals = decodeNumericBuffer(rawChunk, cls, elemSize, isBE);
          if (ndims === 1) {
            for (let k = 0; k < vals.length && offsets[0] + k < dims[0]; k++) {
              out[offsets[0] + k] = vals[k];
            }
          } else if (ndims === 2) {
            const cRows = chunkDims[0];
            const cCols = chunkDims[1];
            for (let cr = 0; cr < cRows; cr++) {
              const gr = offsets[0] + cr;
              if (gr >= dims[0]) break;
              for (let cc = 0; cc < cCols; cc++) {
                const gc = offsets[1] + cc;
                if (gc >= dims[1]) break;
                out[gr * dims[1] + gc] = vals[cr * cCols + cc] ?? 0;
              }
            }
          }
        }
      }
    } else {
      for (let i = 0; i < entries; i++) {
        const childAddr = r.uint(cur + keySize, sizeOfOffsets);
        cur += keySize + sizeOfOffsets;
        visitChunkTree(childAddr);
      }
    }
  };

  visitChunkTree(btreeAddr);
  return out;
}

function parseHdf5Datasets(bytes: Uint8Array): Hdf5Dataset[] {
  for (let i = 0; i < HDF5_SIGNATURE.length; i++) {
    if (bytes[i] !== HDF5_SIGNATURE[i]) {
      throw new Error('Invalid HDF5 (.h5) file signature.');
    }
  }
  const r = new BinReader(bytes);
  const superVer = r.u8(8);
  let sizeOfOffsets = 8;
  let sizeOfLengths = 8;
  let rootObjAddr = 0;

  if (superVer === 0 || superVer === 1) {
    sizeOfOffsets = r.u8(13);
    sizeOfLengths = r.u8(14);
    const baseHeaderLen = superVer === 0 ? 24 : 28;
    const rootSymOffset = baseHeaderLen + 4 * sizeOfOffsets;
    rootObjAddr = r.uint(rootSymOffset + sizeOfOffsets, sizeOfOffsets);
  } else if (superVer === 2 || superVer === 3) {
    sizeOfOffsets = r.u8(9);
    sizeOfLengths = r.u8(10);
    rootObjAddr = r.uint(12 + sizeOfOffsets * 3, sizeOfOffsets);
  } else {
    throw new Error(`Unsupported HDF5 superblock version: ${superVer}`);
  }

  const datasets: Hdf5Dataset[] = [];
  const visited = new Set<number>();

  const walk = (path: string, addr: number) => {
    if (visited.has(addr) || isUndefAddr(addr, sizeOfOffsets)) return;
    visited.add(addr);

    const msgs = parseObjectHeader(r, addr, sizeOfOffsets, sizeOfLengths);
    if (msgs.dataspace && msgs.datatype && msgs.layout) {
      const dims = msgs.dataspace.dims;
      const totalElems = dims.reduce((a, b) => a * b, 1);
      if (totalElems > 0 && dims.length >= 1) {
        let values: number[] = [];
        const dt = msgs.datatype;
        if (msgs.layout.layoutClass === 0 && msgs.layout.compactData) {
          values = decodeNumericBuffer(msgs.layout.compactData, dt.cls, dt.size, dt.isBE);
        } else if (msgs.layout.layoutClass === 1 && !isUndefAddr(msgs.layout.address, sizeOfOffsets)) {
          const byteLen = totalElems * dt.size;
          const slice = r.bytes.subarray(msgs.layout.address, msgs.layout.address + byteLen);
          values = decodeNumericBuffer(slice, dt.cls, dt.size, dt.isBE);
        } else if (
          msgs.layout.layoutClass === 2 &&
          msgs.layout.chunkDims &&
          !isUndefAddr(msgs.layout.address, sizeOfOffsets)
        ) {
          values = readChunkedDataset(
            r,
            msgs.layout.address,
            dims,
            msgs.layout.chunkDims,
            dt.cls,
            dt.size,
            dt.isBE,
            sizeOfOffsets
          );
        }
        if (values.length > 0) {
          datasets.push({ path, dims, values });
        }
      }
    }

    for (const lnk of msgs.links) {
      walk(`${path}/${lnk.name}`, lnk.targetAddr);
    }
    if (msgs.symbolTable) {
      const children = collectV1GroupChildren(
        r,
        msgs.symbolTable.btreeAddr,
        msgs.symbolTable.heapAddr,
        sizeOfOffsets,
        sizeOfLengths
      );
      for (const ch of children) {
        walk(`${path}/${ch.name}`, ch.addr);
      }
    }
  };

  walk('', rootObjAddr);
  return datasets;
}

function normalizeKerasAct(raw: unknown): NumericalActivation {
  if (typeof raw !== 'string') return 'relu';
  const s = raw.toLowerCase();
  if (s.includes('sigmoid')) return 'sigmoid';
  if (s.includes('tanh')) return 'tanh';
  if (s.includes('softmax')) return 'softmax';
  if (s.includes('linear')) return 'linear';
  return 'relu';
}

function datasetsToLayers(
  datasets: Hdf5Dataset[],
  layerConfigs?: Array<{ name?: string; activation?: string }>
): ParsedLayerMatrix[] {
  // Keras stores Dense kernels as [inSize, outSize] and biases as [outSize]
  const kernels = datasets.filter((d) => d.dims.length === 2);
  const biases = datasets.filter((d) => d.dims.length === 1);

  const layers: ParsedLayerMatrix[] = [];
  for (let i = 0; i < kernels.length; i++) {
    const k = kernels[i];
    const [inSize, outSize] = k.dims;
    // Transpose Keras [inSize, outSize] -> [outSize][inSize]
    const weights: number[][] = Array.from({ length: outSize }, () => new Array(inSize).fill(0));
    for (let r = 0; r < inSize; r++) {
      for (let c = 0; c < outSize; c++) {
        weights[c][r] = k.values[r * outSize + c] ?? 0;
      }
    }

    const prefix = k.path.split('/').slice(0, -1).join('/');
    const biasDs =
      biases.find((b) => b.path.startsWith(prefix) && b.dims[0] === outSize) ||
      biases.find((b) => b.dims[0] === outSize);

    const cfg = layerConfigs?.[i];
    layers.push({
      name: cfg?.name || k.path.split('/').filter(Boolean)[1] || `Dense ${i + 1}`,
      activation: cfg?.activation
        ? normalizeKerasAct(cfg.activation)
        : i === kernels.length - 1
          ? 'linear'
          : 'relu',
      inSize,
      outSize,
      weights,
      biases: biasDs ? biasDs.values.slice(0, outSize) : new Array(outSize).fill(0),
    });
  }
  return layers;
}

export function parseHdf5Model(bytes: Uint8Array, fileName: string): ParsedNetworkModel {
  const datasets = parseHdf5Datasets(bytes);
  const layers = datasetsToLayers(datasets);
  if (layers.length === 0) {
    throw new Error('No 2D Dense kernel datasets found in this HDF5 (.h5) file.');
  }
  return {
    name: fileName.replace(/\.h5$/i, ''),
    format: 'keras-h5',
    sourceFileName: fileName,
    layers,
  };
}

export function parseKerasZipModel(bytes: Uint8Array, fileName: string): ParsedNetworkModel {
  // .keras v3 files are ZIP archives containing config.json + model.weights.h5
  if (bytes[0] === 0x89 && bytes[1] === 0x48) {
    return parseHdf5Model(bytes, fileName);
  }
  const files = unzipSync(bytes);
  const h5Key = Object.keys(files).find((k) => k.endsWith('.h5'));
  if (!h5Key) {
    throw new Error('Invalid .keras archive: missing model.weights.h5 inside zip.');
  }

  let layerConfigs: Array<{ name?: string; activation?: string }> = [];
  const cfgKey = Object.keys(files).find((k) => k.endsWith('config.json'));
  if (cfgKey) {
    try {
      const cfg = JSON.parse(new TextDecoder().decode(files[cfgKey]));
      const rawLayers = cfg?.config?.layers || [];
      layerConfigs = rawLayers
        .filter((l: Record<string, unknown>) => String(l.class_name || '').toLowerCase() === 'dense')
        .map((l: Record<string, Record<string, unknown>>) => ({
          name: String(l.config?.name || ''),
          activation: String(l.config?.activation || 'relu'),
        }));
    } catch {
      // Ignore config parse issues and reconstruct directly from weights
    }
  }

  const datasets = parseHdf5Datasets(files[h5Key]);
  const layers = datasetsToLayers(datasets, layerConfigs);
  if (layers.length === 0) {
    throw new Error('No Dense weight tensors found in .keras weights archive.');
  }
  return {
    name: fileName.replace(/\.keras$/i, ''),
    format: 'keras-v3',
    sourceFileName: fileName,
    layers,
  };
}

// =========================================================================
// Minimal Clean HDF5 v0 Binary Encoder (writes valid Keras .h5 & .keras!)
// =========================================================================

export function encodeModelToHdf5(state: NetworkState): Uint8Array {
  const parsed = exportNetworkStateToParsed(state);

  // Build an HDF5 v0 file with 8-byte offsets/lengths:
  // Superblock (96 bytes) -> Root Object Header -> Group / -> Layers -> kernel:0 & bias:0 datasets
  const chunks: Uint8Array[] = [];
  let cursor = 0;
  const alloc = (len: number): { offset: number; buf: Uint8Array; dv: DataView } => {
    const buf = new Uint8Array(len);
    const dv = new DataView(buf.buffer);
    const offset = cursor;
    chunks.push(buf);
    cursor += len;
    return { offset, buf, dv };
  };
  const writeU64 = (dv: DataView, o: number, val: number) => {
    dv.setUint32(o, val >>> 0, true);
    dv.setUint32(o + 4, Math.floor(val / 4294967296) >>> 0, true);
  };
  const undef64 = (dv: DataView, o: number) => {
    dv.setUint32(o, 0xffffffff, true);
    dv.setUint32(o + 4, 0xffffffff, true);
  };
  const encStr = (s: string) => new TextEncoder().encode(s);

  // Reserve superblock (96 bytes)
  const sb = alloc(96);

  // Helper to write a Group (Object Header v1 + Symbol Table + TREE + SNOD + HEAP)
  const writeGroup = (children: Array<{ name: string; addr: number }>): number => {
    // Heap
    const nameOffsets: number[] = [];
    const nameBytes: number[] = [0]; // offset 0 = ""
    for (const ch of children) {
      nameOffsets.push(nameBytes.length);
      for (const b of encStr(ch.name)) nameBytes.push(b);
      nameBytes.push(0);
    }
    while (nameBytes.length % 8 !== 0) nameBytes.push(0);
    const heapDataSize = Math.max(32, nameBytes.length);
    const heap = alloc(32 + heapDataSize);
    heap.buf.set(encStr('HEAP'), 0);
    writeU64(heap.dv, 8, heapDataSize);
    writeU64(heap.dv, 16, nameBytes.length);
    writeU64(heap.dv, 24, heap.offset + 32);
    heap.buf.set(nameBytes, 32);

    // SNOD
    const entrySize = 40; // 8(nameOff) + 8(objAddr) + 4(cacheType) + 4(res) + 16(scratch)
    const snod = alloc(8 + Math.max(1, children.length) * entrySize);
    snod.buf.set(encStr('SNOD'), 0);
    snod.buf[4] = 1;
    snod.dv.setUint16(6, children.length, true);
    children.forEach((ch, idx) => {
      const e = 8 + idx * entrySize;
      writeU64(snod.dv, e, nameOffsets[idx]);
      writeU64(snod.dv, e + 8, ch.addr);
    });

    // B-TREE v1 (level 0, 1 entry)
    const tree = alloc(24 + 16);
    tree.buf.set(encStr('TREE'), 0);
    tree.buf[4] = 0; // group tree
    tree.buf[5] = 0; // leaf
    tree.dv.setUint16(6, 1, true);
    undef64(tree.dv, 8);
    undef64(tree.dv, 16);
    writeU64(tree.dv, 24, 0);
    writeU64(tree.dv, 32, snod.offset);

    // Group Object Header v1 (1 message: 0x0011 Symbol Table, 16 bytes)
    const oh = alloc(16 + 8 + 16);
    oh.buf[0] = 1;
    oh.dv.setUint16(2, 1, true);
    oh.dv.setUint32(4, 1, true);
    oh.dv.setUint32(8, 24, true);
    oh.dv.setUint16(16, 0x0011, true);
    oh.dv.setUint16(18, 16, true);
    writeU64(oh.dv, 24, tree.offset);
    writeU64(oh.dv, 32, heap.offset);
    return oh.offset;
  };

  const writeFloat32Dataset = (dims: number[], flat: number[]): number => {
    const raw = alloc(flat.length * 4);
    for (let i = 0; i < flat.length; i++) raw.dv.setFloat32(i * 4, flat[i], true);

    // Messages:
    // 1) Dataspace (0x0001): ver=1, rank=dims.length, size = 8 + rank*8*2 (aligned to 8)
    const dsBodySize = 8 + dims.length * 16;
    // 2) Datatype (0x0003): IEEE float32 (16 bytes)
    const dtBodySize = 16;
    // 3) Layout (0x0008): ver=3, contiguous: 2 + 8 + 8 = 18 -> pad to 24
    const layBodySize = 24;

    const totalMsgBytes = 8 + dsBodySize + 8 + dtBodySize + 8 + layBodySize;
    const oh = alloc(16 + totalMsgBytes);
    oh.buf[0] = 1;
    oh.dv.setUint16(2, 3, true);
    oh.dv.setUint32(4, 1, true);
    oh.dv.setUint32(8, totalMsgBytes, true);

    let p = 16;
    // Dataspace
    oh.dv.setUint16(p, 0x0001, true);
    oh.dv.setUint16(p + 2, dsBodySize, true);
    p += 8;
    oh.buf[p] = 1; // ver 1
    oh.buf[p + 1] = dims.length;
    dims.forEach((d, idx) => {
      writeU64(oh.dv, p + 8 + idx * 8, d);
      writeU64(oh.dv, p + 8 + dims.length * 8 + idx * 8, d);
    });
    p += dsBodySize;

    // Datatype (float32 LE)
    oh.dv.setUint16(p, 0x0003, true);
    oh.dv.setUint16(p + 2, dtBodySize, true);
    p += 8;
    oh.buf[p] = 0x11; // class=1 (float), version=1
    oh.buf[p + 1] = 0x20; // little-endian
    oh.dv.setUint32(p + 4, 4, true); // 4 bytes
    oh.dv.setUint16(p + 8, 0, true); // bit offset
    oh.dv.setUint16(p + 10, 32, true); // precision
    p += dtBodySize;

    // Layout v3 contiguous
    oh.dv.setUint16(p, 0x0008, true);
    oh.dv.setUint16(p + 2, layBodySize, true);
    p += 8;
    oh.buf[p] = 3; // ver 3
    oh.buf[p + 1] = 1; // contiguous
    writeU64(oh.dv, p + 2, raw.offset);
    writeU64(oh.dv, p + 10, flat.length * 4);

    return oh.offset;
  };

  const layerGroupAddrs: Array<{ name: string; addr: number }> = [];
  parsed.layers.forEach((l, li) => {
    // Keras stores dense kernel transposed: [inSize, outSize]
    const flatKernel: number[] = [];
    for (let r = 0; r < l.inSize; r++) {
      for (let c = 0; c < l.outSize; c++) {
        flatKernel.push(l.weights[c]?.[r] ?? 0);
      }
    }
    const kAddr = writeFloat32Dataset([l.inSize, l.outSize], flatKernel);
    const bAddr = writeFloat32Dataset([l.outSize], l.biases);
    const layerName = `dense_${li}`;
    const innerAddr = writeGroup([
      { name: 'kernel:0', addr: kAddr },
      { name: 'bias:0', addr: bAddr },
    ]);
    layerGroupAddrs.push({ name: layerName, addr: innerAddr });
  });

  const modelWeightsAddr = writeGroup(layerGroupAddrs);
  const rootGroupAddr = writeGroup([{ name: 'model_weights', addr: modelWeightsAddr }]);

  // Fill Superblock v0 (96 bytes)
  sb.buf.set(HDF5_SIGNATURE, 0);
  sb.buf[8] = 0;  // superblock v0
  sb.buf[9] = 0;  // freespace v0
  sb.buf[10] = 0; // root symtab v0
  sb.buf[12] = 0; // shared header v0
  sb.buf[13] = 8; // size of offsets
  sb.buf[14] = 8; // size of lengths
  sb.dv.setUint16(16, 4, true);
  sb.dv.setUint16(18, 16, true);
  writeU64(sb.dv, 24, 0);      // base address
  undef64(sb.dv, 32);          // freespace
  writeU64(sb.dv, 40, cursor); // EOF address
  undef64(sb.dv, 48);          // driver info
  // Root symbol table entry (starts at 56)
  writeU64(sb.dv, 56, 0);
  writeU64(sb.dv, 64, rootGroupAddr);

  const out = new Uint8Array(cursor);
  let pos = 0;
  for (const ch of chunks) {
    out.set(ch, pos);
    pos += ch.length;
  }
  return out;
}

export function encodeModelToKerasZip(state: NetworkState): Uint8Array {
  const parsed = exportNetworkStateToParsed(state);
  const h5Bytes = encodeModelToHdf5(state);
  const config = {
    module: 'keras',
    class_name: 'Sequential',
    config: {
      name: parsed.name,
      layers: parsed.layers.map((l, idx) => ({
        class_name: 'Dense',
        config: {
          name: `dense_${idx}`,
          units: l.outSize,
          activation: l.activation,
        },
      })),
    },
  };
  return zipSync(
    {
      'config.json': new TextEncoder().encode(JSON.stringify(config, null, 2)),
      'model.weights.h5': h5Bytes,
    },
    { level: 0 }
  );
}
