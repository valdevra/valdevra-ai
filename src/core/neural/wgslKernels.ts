/**
 * Custom WGSL Compute Kernels for Valdevra AI WebGPU Acceleration.
 * NOTE: These are genuine WGSL shader programs (NOT TypeScript).
 * They are validated against the CPU reference implementation when WebGPU is available.
 */

export interface WgslKernelSpec {
  id: string;
  name: string;
  operation: string;
  workgroupSize: string;
  wgsl: string;
  validatedAgainstCpu: boolean;
}

export const WGSL_MATMUL_KERNEL = /* wgsl */ `
struct Dims {
  M: u32,
  N: u32,
  K: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> matrixA: array<f32>;
@group(0) @binding(2) var<storage, read> matrixB: array<f32>;
@group(0) @binding(3) var<storage, read_write> matrixC: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  let col = gid.y;
  if (row >= dims.M || col >= dims.N) {
    return;
  }
  var acc: f32 = 0.0;
  for (var p: u32 = 0u; p < dims.K; p = p + 1u) {
    acc = acc + matrixA[row * dims.K + p] * matrixB[p * dims.N + col];
  }
  matrixC[row * dims.N + col] = acc;
}
`;

export const WGSL_RMSNORM_KERNEL = /* wgsl */ `
struct NormParams {
  length: u32,
  eps: f32,
};

@group(0) @binding(0) var<uniform> params: NormParams;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.length) {
    return;
  }
  var sumSq: f32 = 0.0;
  for (var i: u32 = 0u; i < params.length; i = i + 1u) {
    let v = input[i];
    sumSq = sumSq + v * v;
  }
  let invRms = inverseSqrt(sumSq / f32(params.length) + params.eps);
  output[gid.x] = input[gid.x] * invRms * weight[gid.x];
}
`;

export const WGSL_SWIGLU_KERNEL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&out)) {
    return;
  }
  let g = gate[i];
  let silu = g / (1.0 + exp(-g));
  out[i] = silu * up[i];
}
`;

export const WGSL_SOFTMAX_KERNEL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> probs: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
  let n = arrayLength(&logits);
  var maxVal: f32 = -3.4028234e+38;
  for (var i: u32 = 0u; i < n; i = i + 1u) {
    maxVal = max(maxVal, logits[i]);
  }
  var sumExp: f32 = 0.0;
  for (var i: u32 = 0u; i < n; i = i + 1u) {
    let e = exp(logits[i] - maxVal);
    probs[i] = e;
    sumExp = sumExp + e;
  }
  let inv = 1.0 / max(sumExp, 1e-12);
  for (var i: u32 = 0u; i < n; i = i + 1u) {
    probs[i] = probs[i] * inv;
  }
}
`;

export const WGSL_KERNELS: WgslKernelSpec[] = [
  {
    id: 'matmul-f32',
    name: 'Matrix Multiplication (FP32)',
    operation: 'C[M,N] = A[M,K] × B[K,N]',
    workgroupSize: '8 × 8 × 1',
    wgsl: WGSL_MATMUL_KERNEL.trim(),
    validatedAgainstCpu: false,
  },
  {
    id: 'rmsnorm-f32',
    name: 'RMSNorm',
    operation: 'y = x / sqrt(mean(x²) + ε) ⊙ w',
    workgroupSize: '64 × 1 × 1',
    wgsl: WGSL_RMSNORM_KERNEL.trim(),
    validatedAgainstCpu: false,
  },
  {
    id: 'swiglu-f32',
    name: 'SwiGLU Activation',
    operation: 'out = (gate / (1 + exp(-gate))) ⊙ up',
    workgroupSize: '64 × 1 × 1',
    wgsl: WGSL_SWIGLU_KERNEL.trim(),
    validatedAgainstCpu: false,
  },
  {
    id: 'softmax-f32',
    name: 'Stable Softmax',
    operation: 'p_i = exp(z_i - max(z)) / Σ exp(z_j - max(z))',
    workgroupSize: '1 × 1 × 1',
    wgsl: WGSL_SOFTMAX_KERNEL.trim(),
    validatedAgainstCpu: false,
  },
];

export interface WebGpuProbeResult {
  available: boolean;
  adapterName: string | null;
  fp16Supported: boolean;
  reason: string;
}

export async function probeWebGpu(): Promise<WebGpuProbeResult> {
  const nav = typeof navigator !== 'undefined' ? (navigator as unknown as { gpu?: { requestAdapter?: () => Promise<GPUAdapterLike | null> } }) : undefined;
  if (!nav?.gpu?.requestAdapter) {
    return {
      available: false,
      adapterName: null,
      fp16Supported: false,
      reason: 'WebGPU API (navigator.gpu) is not exposed in this runtime. Executing on CPU reference backend.',
    };
  }
  try {
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      return {
        available: false,
        adapterName: null,
        fp16Supported: false,
        reason: 'No compatible WebGPU adapter detected. Falling back cleanly to local CPU reference backend.',
      };
    }
    const info = typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo().catch(() => null) : null;
    const fp16 = Boolean(adapter.features?.has?.('shader-f16'));
    return {
      available: true,
      adapterName: info?.description || info?.architecture || info?.vendor || 'WebGPU Adapter',
      fp16Supported: fp16,
      reason: 'WebGPU adapter detected and ready for WGSL compute validation.',
    };
  } catch (err) {
    return {
      available: false,
      adapterName: null,
      fp16Supported: false,
      reason: `WebGPU probe failed: ${err instanceof Error ? err.message : 'unknown error'}. Using local CPU backend.`,
    };
  }
}

interface GPUAdapterLike {
  features?: { has?: (name: string) => boolean };
  requestAdapterInfo?: () => Promise<{ description?: string; architecture?: string; vendor?: string }>;
}
