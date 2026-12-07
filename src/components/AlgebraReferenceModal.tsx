import React, { useState } from 'react';
import { X } from 'lucide-react';
import {
  DIVERGING_SCALES,
  decodeColorToScalar,
  encodeScalarToColor,
} from '../core/colorEncoding';
import { multiplyOpticalColors } from '../core/opticalAlgebra';
import type { DivergingScaleId, OpticalMultRule } from '../core/types';

interface AlgebraReferenceModalProps {
  isOpen: boolean;
  scaleId: DivergingScaleId;
  weightRange: number;
  multRule: OpticalMultRule;
  onClose: () => void;
}

export const AlgebraReferenceModal: React.FC<AlgebraReferenceModalProps> = ({
  isOpen,
  scaleId,
  weightRange,
  multRule,
  onClose,
}) => {
  const [inHex, setInHex] = useState('#0000ff');
  const [wHex, setWHex] = useState('#ff0000');
  const [testScalar, setTestScalar] = useState(0.65);

  if (!isOpen) return null;

  const opticalOut = multiplyOpticalColors(inHex, wHex, 1.0, multRule);
  const encodedHex = encodeScalarToColor(testScalar, weightRange, scaleId);
  const decodedScalar = decodeColorToScalar(encodedHex, weightRange, scaleId);

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4">
      <div className="bg-[#0e121d] border border-[#26304a] rounded-xl w-full max-w-3xl overflow-hidden shadow-2xl flex flex-col max-h-[90vh]">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-[#26304a]">
          <h2 className="text-base font-semibold text-[#e9eefb]">
            Mathematical Color Encoding &amp; Chromatic Algebra
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-md text-[#8b98b8] hover:text-white hover:bg-[#151b2b]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto flex flex-col gap-5 text-xs text-[#cbd5e1] leading-relaxed">
          {/* Section 1: Faithful Model Mode */}
          <section className="bg-[#151b2b] border border-[#26304a] rounded-lg p-4 flex flex-col gap-3">
            <h3 className="text-sm font-semibold text-[#e9eefb]">
              01. Faithful Model Mode — Bijective Diverging Encoding
            </h3>
            <p className="text-[#94a3b8]">
              Numerical weights w ∈ [−M, +M] are normalized to t = clamp(w / M, −1, 1) where M = max(|w_min|, |w_max|) is auto-calibrated per model. The piecewise-linear diverging manifold ({DIVERGING_SCALES[scaleId].label}) maps t monotonically to RGB, ensuring zero-centered sign separation and exact inverse projection when editing a cell color.
            </p>
            <div className="bg-[#07090f] border border-[#26304a] rounded-md p-3 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <span>Test Scalar w:</span>
                <input
                  type="range"
                  min={-weightRange}
                  max={weightRange}
                  step={weightRange / 100}
                  value={testScalar}
                  onChange={(e) => setTestScalar(parseFloat(e.target.value))}
                  className="w-36 accent-[#38bdf8]"
                />
                <span className="font-mono text-[#e9eefb]">{testScalar.toFixed(3)}</span>
              </div>
              <div className="flex items-center gap-3 font-mono">
                <span>→ Color:</span>
                <span
                  className="w-5 h-5 rounded border border-white/30"
                  style={{ backgroundColor: encodedHex }}
                />
                <span>{encodedHex.toUpperCase()}</span>
                <span>→ Inverse ŵ = {decodedScalar.toFixed(3)}</span>
              </div>
            </div>
          </section>

          {/* Section 2: Optical Simulation Mode */}
          <section className="bg-[#151b2b] border border-[#26304a] rounded-lg p-4 flex flex-col gap-3">
            <h3 className="text-sm font-semibold text-[#e9eefb]">
              02. Optical Simulation Mode — Chromatic Color Algebra
            </h3>
            <div className="grid md:grid-cols-2 gap-3 text-[#94a3b8]">
              <div className="bg-[#07090f] border border-[#26304a] rounded-md p-3">
                <div className="font-semibold text-[#e9eefb] mb-1">
                  Optical Multiplication (⊗)
                </div>
                <p>
                  <strong>Triad Interference:</strong> H_out = (720° − H_in − H_w) mod 360°, V_out = V_in · V_w · g. White (S=0) is the multiplicative identity; Black (V=0) is the zero annihilator.
                </p>
                <p className="mt-1">
                  <strong>Chromatic Phase Sum:</strong> Abelian group H_out = (H_in + H_w) mod 360°.
                </p>
              </div>
              <div className="bg-[#07090f] border border-[#26304a] rounded-md p-3">
                <div className="font-semibold text-[#e9eefb] mb-1">
                  Superposition (⊕) &amp; Nonlinearity (Φ_NL)
                </div>
                <p>
                  Incoming photon vectors add linearly with bias b, normalized by max(1, max(r,g,b)) to preserve hue ratios. Optical crystals then apply Dichroic Sigmoid, Resonant Hue Gate, or Threshold ReLU.
                </p>
              </div>
            </div>

            {/* Interactive Algebra Tester */}
            <div className="bg-[#07090f] border border-[#26304a] rounded-md p-3 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-2">
                  <span>Input Beam</span>
                  <input
                    type="color"
                    value={inHex}
                    onChange={(e) => setInHex(e.target.value)}
                    className="w-8 h-7 rounded border border-[#26304a] bg-transparent"
                  />
                </label>
                <span>⊗</span>
                <label className="flex items-center gap-2">
                  <span>Weight Crystal</span>
                  <input
                    type="color"
                    value={wHex}
                    onChange={(e) => setWHex(e.target.value)}
                    className="w-8 h-7 rounded border border-[#26304a] bg-transparent"
                  />
                </label>
              </div>
              <div className="flex items-center gap-2 font-mono">
                <span>= Output Photon</span>
                <span
                  className="w-6 h-6 rounded border border-white/40"
                  style={{ backgroundColor: opticalOut }}
                />
                <span>{opticalOut.toUpperCase()}</span>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
