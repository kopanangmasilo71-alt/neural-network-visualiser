import { encodeModelToHdf5, encodeModelToKerasZip, parseHdf5Model, parseKerasZipModel } from './hdf5Parser';
import { encodeModelToJson, parseJsonModel } from './jsonParser';
import { encodeModelToOnnx, parseOnnxModel } from './onnxParser';
import { encodeModelToPytorch, parsePytorchModel } from './pytorchParser';
import type { NetworkState, ParsedNetworkModel } from '../types';

export function parseModelBuffer(fileName: string, bytes: Uint8Array): ParsedNetworkModel {
  const lower = fileName.toLowerCase();

  if (lower.endsWith('.json')) {
    const text = new TextDecoder().decode(bytes);
    return parseJsonModel(text, fileName);
  }
  if (lower.endsWith('.onnx')) {
    return parseOnnxModel(bytes, fileName);
  }
  if (lower.endsWith('.pt') || lower.endsWith('.pth')) {
    return parsePytorchModel(bytes, fileName);
  }
  if (lower.endsWith('.h5')) {
    return parseHdf5Model(bytes, fileName);
  }
  if (lower.endsWith('.keras')) {
    return parseKerasZipModel(bytes, fileName);
  }

  // Auto-detect by magic bytes if extension is non-standard
  if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x48 && bytes[2] === 0x44 && bytes[3] === 0x46) {
    return parseHdf5Model(bytes, fileName);
  }
  if (bytes.length >= 2 && bytes[0] === 0x50 && bytes[1] === 0x4b) {
    // ZIP: either .pt or .keras
    try {
      return parsePytorchModel(bytes, fileName);
    } catch {
      return parseKerasZipModel(bytes, fileName);
    }
  }
  const head = new TextDecoder().decode(bytes.subarray(0, Math.min(64, bytes.length))).trimStart();
  if (head.startsWith('{') || head.startsWith('[')) {
    return parseJsonModel(new TextDecoder().decode(bytes), fileName);
  }

  // Fallback to ONNX protobuf
  return parseOnnxModel(bytes, fileName);
}

export type ExportableFormat = 'json' | 'onnx' | 'pt' | 'h5' | 'keras';

export function exportModelBuffer(
  state: NetworkState,
  format: ExportableFormat,
  mode: 'faithful' | 'optical' = 'faithful'
): { bytes: Uint8Array; fileName: string; mime: string } {
  const base = state.meta.name
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '') || 'chromatic_model';

  switch (format) {
    case 'json':
      return {
        bytes: new TextEncoder().encode(encodeModelToJson(state, mode)),
        fileName: `${base}.json`,
        mime: 'application/json',
      };
    case 'onnx':
      return {
        bytes: encodeModelToOnnx(state),
        fileName: `${base}.onnx`,
        mime: 'application/octet-stream',
      };
    case 'pt':
      return {
        bytes: encodeModelToPytorch(state),
        fileName: `${base}.pt`,
        mime: 'application/octet-stream',
      };
    case 'h5':
      return {
        bytes: encodeModelToHdf5(state),
        fileName: `${base}.h5`,
        mime: 'application/octet-stream',
      };
    case 'keras':
      return {
        bytes: encodeModelToKerasZip(state),
        fileName: `${base}.keras`,
        mime: 'application/octet-stream',
      };
  }
}
