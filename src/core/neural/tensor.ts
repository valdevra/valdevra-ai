/**
 * Custom TypeScript-Native Tensor Engine (CPU Reference Implementation)
 * Supports FP32 storage, INT8 symmetric quantization/dequantization,
 * matrix multiplication, RMSNorm, RoPE, softmax, SiLU/SwiGLU,
 * causal multi-head attention, and cross-entropy gradients.
 */

export class Tensor {
  public readonly data: Float32Array;
  public readonly shape: readonly number[];
  public readonly size: number;

  constructor(shape: readonly number[], data?: Float32Array) {
    const size = shape.reduce((a, b) => a * b, 1);
    if (data && data.length !== size) {
      throw new Error(`Tensor shape [${shape.join(',')}] requires ${size} elements, got ${data.length}`);
    }
    this.shape = [...shape];
    this.size = size;
    this.data = data ?? new Float32Array(size);
  }

  public static zeros(shape: readonly number[]): Tensor {
    return new Tensor(shape, new Float32Array(shape.reduce((a, b) => a * b, 1)));
  }

  public static randomNormal(shape: readonly number[], scale: number, rng: () => number): Tensor {
    const size = shape.reduce((a, b) => a * b, 1);
    const out = new Float32Array(size);
    for (let i = 0; i < size; i += 2) {
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      const mag = Math.sqrt(-2.0 * Math.log(u1)) * scale;
      out[i] = mag * Math.cos(2.0 * Math.PI * u2);
      if (i + 1 < size) out[i + 1] = mag * Math.sin(2.0 * Math.PI * u2);
    }
    return new Tensor(shape, out);
  }

  public clone(): Tensor {
    return new Tensor(this.shape, new Float32Array(this.data));
  }

  public l2Norm(): number {
    let s = 0;
    for (let i = 0; i < this.data.length; i++) s += this.data[i] * this.data[i];
    return Math.sqrt(s);
  }
}

export interface QuantizedInt8Tensor {
  shape: readonly number[];
  scale: number;
  data: Int8Array;
}

/** Symmetric per-tensor INT8 quantization */
export function quantizeInt8(tensor: Tensor): QuantizedInt8Tensor {
  let maxAbs = 0;
  for (let i = 0; i < tensor.data.length; i++) {
    const a = Math.abs(tensor.data[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs === 0 ? 1 : maxAbs / 127;
  const q = new Int8Array(tensor.data.length);
  for (let i = 0; i < tensor.data.length; i++) {
    q[i] = Math.max(-127, Math.min(127, Math.round(tensor.data[i] / scale)));
  }
  return { shape: [...tensor.shape], scale, data: q };
}

export function dequantizeInt8(q: QuantizedInt8Tensor): Tensor {
  const out = new Float32Array(q.data.length);
  for (let i = 0; i < q.data.length; i++) out[i] = q.data[i] * q.scale;
  return new Tensor(q.shape, out);
}

/** 2D matrix multiplication: A [M, K] * B [K, N] -> C [M, N] */
export function matmul(a: Tensor, b: Tensor): Tensor {
  const [m, k] = a.shape;
  const [k2, n] = b.shape;
  if (a.shape.length !== 2 || b.shape.length !== 2 || k !== k2) {
    throw new Error(`Invalid matmul shapes: [${a.shape}] x [${b.shape}]`);
  }
  const out = new Float32Array(m * n);
  for (let i = 0; i < m; i++) {
    const aRow = i * k;
    const cRow = i * n;
    for (let p = 0; p < k; p++) {
      const av = a.data[aRow + p];
      const bRow = p * n;
      for (let j = 0; j < n; j++) {
        out[cRow + j] += av * b.data[bRow + j];
      }
    }
  }
  return new Tensor([m, n], out);
}

/** Vector-matrix multiply: x [D] * W [D, O] -> y [O] */
export function vecMatMul(x: Float32Array, w: Tensor): Float32Array {
  const [d, o] = w.shape;
  const out = new Float32Array(o);
  for (let i = 0; i < d; i++) {
    const xi = x[i];
    const row = i * o;
    for (let j = 0; j < o; j++) {
      out[j] += xi * w.data[row + j];
    }
  }
  return out;
}

/** Matrix-vector multiply using transposed W [O, D] -> y [O] */
export function matVecMul(w: Tensor, x: Float32Array): Float32Array {
  const [o, d] = w.shape;
  const out = new Float32Array(o);
  for (let i = 0; i < o; i++) {
    let sum = 0;
    const row = i * d;
    for (let j = 0; j < d; j++) sum += w.data[row + j] * x[j];
    out[i] = sum;
  }
  return out;
}

/** RMSNorm: y = (x / rms(x)) * weight */
export function rmsNorm(x: Float32Array, weight: Float32Array, eps = 1e-5): Float32Array {
  let sumSq = 0;
  for (let i = 0; i < x.length; i++) sumSq += x[i] * x[i];
  const invRms = 1 / Math.sqrt(sumSq / x.length + eps);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * invRms * weight[i];
  return out;
}

/** Apply Rotary Position Embedding (RoPE) in-place to a head vector */
export function applyRoPE(vec: Float32Array, pos: number, base = 10000): void {
  const dim = vec.length;
  for (let i = 0; i < dim - 1; i += 2) {
    const freq = 1 / Math.pow(base, i / dim);
    const angle = pos * freq;
    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const v0 = vec[i];
    const v1 = vec[i + 1];
    vec[i] = v0 * cos - v1 * sin;
    vec[i + 1] = v0 * sin + v1 * cos;
  }
}

export function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

export function siluVec(x: Float32Array): Float32Array {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = silu(x[i]);
  return out;
}

/** SwiGLU activation: silu(gate) * up */
export function swiGLU(gate: Float32Array, up: Float32Array): Float32Array {
  const out = new Float32Array(gate.length);
  for (let i = 0; i < gate.length; i++) out[i] = silu(gate[i]) * up[i];
  return out;
}

/** Numerically stable softmax */
export function softmax(logits: Float32Array): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  const inv = sum === 0 ? 1 / logits.length : 1 / sum;
  for (let i = 0; i < logits.length; i++) exps[i] *= inv;
  return exps;
}

export function crossEntropyLoss(probs: Float32Array, targetId: number): number {
  const p = Math.max(1e-12, probs[targetId] ?? 1e-12);
  return -Math.log(p);
}

/** Vector element-wise helpers */
export function addVec(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
  return out;
}

export function dotVec(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/**
 * Sample a token id using temperature, top-k, and top-p (nucleus) sampling.
 */
export function sampleToken(
  logits: Float32Array,
  temperature = 0.8,
  topK = 24,
  topP = 0.9,
  rng: () => number = Math.random
): number {
  if (temperature <= 0.01) {
    let best = 0;
    for (let i = 1; i < logits.length; i++) {
      if (logits[i] > logits[best]) best = i;
    }
    return best;
  }

  const scaled = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) scaled[i] = logits[i] / temperature;
  const probs = softmax(scaled);

  const indices = Array.from({ length: probs.length }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
  const k = Math.max(1, Math.min(topK, indices.length));
  const candidates: Array<{ id: number; prob: number }> = [];
  let cum = 0;
  for (let i = 0; i < k; i++) {
    const id = indices[i];
    candidates.push({ id, prob: probs[id] });
    cum += probs[id];
    if (cum >= topP && candidates.length >= 1) break;
  }

  const total = candidates.reduce((s, c) => s + c.prob, 0);
  let r = rng() * total;
  for (const c of candidates) {
    r -= c.prob;
    if (r <= 0) return c.id;
  }
  return candidates[0].id;
}
