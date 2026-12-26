import { matmul, rmsNorm, softmax, swiGLU, Tensor } from './tensor';
import {
  WGSL_MATMUL_KERNEL,
  WGSL_RMSNORM_KERNEL,
  WGSL_SOFTMAX_KERNEL,
  WGSL_SWIGLU_KERNEL,
} from './wgslKernels';

export interface KernelValidationResult {
  kernelId: 'matmul-f32' | 'rmsnorm-f32' | 'swiglu-f32' | 'softmax-f32';
  executedOn: 'webgpu' | 'cpu-only';
  passed: boolean;
  maxAbsError: number | null;
  tolerance: number;
  durationMs: number;
  detail: string;
}

interface GPUDeviceLike {
  createBuffer: (desc: { size: number; usage: number; mappedAtCreation?: boolean }) => GPUBufferLike;
  createShaderModule: (desc: { code: string }) => unknown;
  createComputePipeline: (desc: { layout: 'auto'; compute: { module: unknown; entryPoint: string } }) => GPUComputePipelineLike;
  createBindGroup: (desc: { layout: unknown; entries: Array<{ binding: number; resource: { buffer: GPUBufferLike } }> }) => unknown;
  createCommandEncoder: () => GPUCommandEncoderLike;
  queue: { submit: (cmds: unknown[]) => void; writeBuffer: (buf: GPUBufferLike, offset: number, data: ArrayBufferView) => void };
  destroy?: () => void;
}
interface GPUBufferLike {
  getMappedRange: () => ArrayBuffer;
  unmap: () => void;
  mapAsync: (mode: number) => Promise<void>;
  destroy: () => void;
}
interface GPUComputePipelineLike {
  getBindGroupLayout: (index: number) => unknown;
}
interface GPUCommandEncoderLike {
  beginComputePass: () => {
    setPipeline: (p: unknown) => void;
    setBindGroup: (i: number, bg: unknown) => void;
    dispatchWorkgroups: (x: number, y?: number, z?: number) => void;
    end: () => void;
  };
  copyBufferToBuffer: (src: GPUBufferLike, srcOff: number, dst: GPUBufferLike, dstOff: number, size: number) => void;
  finish: () => unknown;
}

const GPU_USAGE_STORAGE = 0x0080;
const GPU_USAGE_COPY_SRC = 0x0004;
const GPU_USAGE_COPY_DST = 0x0008;
const GPU_USAGE_UNIFORM = 0x0040;
const GPU_USAGE_MAP_READ = 0x0001;
const GPU_MAP_READ = 0x0001;

async function requestGpuDevice(): Promise<GPUDeviceLike | null> {
  const nav = typeof navigator !== 'undefined' ? (navigator as unknown as { gpu?: { requestAdapter?: () => Promise<{ requestDevice?: () => Promise<GPUDeviceLike> } | null> } }) : undefined;
  if (!nav?.gpu?.requestAdapter) return null;
  try {
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter?.requestDevice) return null;
    return await adapter.requestDevice();
  } catch {
    return null;
  }
}

async function runSingleFloatDispatch(
  device: GPUDeviceLike,
  wgsl: string,
  buffers: Array<{ binding: number; data: ArrayBufferView; usage: number }>,
  outputBytes: number,
  workgroups: [number, number, number]
): Promise<Float32Array> {
  const shader = device.createShaderModule({ code: wgsl });
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module: shader, entryPoint: 'main' },
  });

  const created: GPUBufferLike[] = [];
  let gpuOut: GPUBufferLike | null = null;
  let readBuf: GPUBufferLike | null = null;
  const entries: Array<{ binding: number; resource: { buffer: GPUBufferLike } }> = [];

  try {
    for (const b of buffers) {
      const buf = device.createBuffer({
        size: Math.max(16, b.data.byteLength),
        usage: b.usage | GPU_USAGE_COPY_DST,
        mappedAtCreation: true,
      });
      created.push(buf);
      new Uint8Array(buf.getMappedRange()).set(
        new Uint8Array(b.data.buffer, b.data.byteOffset, b.data.byteLength)
      );
      buf.unmap();
      entries.push({ binding: b.binding, resource: { buffer: buf } });
    }

    const outBinding = buffers.length;
    gpuOut = device.createBuffer({
      size: outputBytes,
      usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC,
    });
    readBuf = device.createBuffer({
      size: outputBytes,
      usage: GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST,
    });
    entries.push({ binding: outBinding, resource: { buffer: gpuOut } });

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups[0], workgroups[1], workgroups[2]);
    pass.end();
    encoder.copyBufferToBuffer(gpuOut, 0, readBuf, 0, outputBytes);
    device.queue.submit([encoder.finish()]);

    await readBuf.mapAsync(GPU_MAP_READ);
    const result = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();
    return result;
  } finally {
    for (const c of created) c.destroy();
    gpuOut?.destroy();
    readBuf?.destroy();
  }
}

/**
 * Validates Valdevra's custom WGSL compute kernels directly against
 * the deterministic TypeScript CPU reference implementations.
 * Never fabricates GPU execution — reports `cpu-only` when WebGPU is unavailable.
 */
export async function validateWgslKernelsAgainstCpu(): Promise<KernelValidationResult[]> {
  const device = await requestGpuDevice();
  const tol = 1e-4;

  // Deterministic reference inputs
  const matA = new Tensor([4, 4], new Float32Array([1, 2, -1, 0.5, 0.25, -2, 3, 1, 2, 0, -0.5, 4, -1, 1.5, 2, -0.25]));
  const matB = new Tensor([4, 4], new Float32Array([0.5, -1, 2, 1, 3, 0.25, -1, 2, -2, 1, 0.5, -0.5, 1, -2, 1.5, 0.75]));
  const matRef = matmul(matA, matB).data;

  const normIn = new Float32Array([1.2, -0.8, 2.5, -1.7, 0.3, 0.9, -2.1, 1.4]);
  const normW = new Float32Array([1, 1.1, 0.9, 1.05, 0.95, 1.2, 0.85, 1]);
  const normRef = rmsNorm(normIn, normW, 1e-5);

  const gate = new Float32Array([-2.0, -0.5, 0.0, 0.5, 1.25, 2.5, -1.1, 0.8]);
  const up = new Float32Array([0.5, 1.5, -1.0, 2.0, 0.75, -0.5, 1.2, 1.0]);
  const swiRef = swiGLU(gate, up);

  const logits = new Float32Array([1.5, -0.2, 3.1, 0.4, -1.8, 2.2, 0.0, 1.1]);
  const smRef = softmax(logits);

  if (!device) {
    return [
      {
        kernelId: 'matmul-f32',
        executedOn: 'cpu-only',
        passed: false,
        maxAbsError: null,
        tolerance: tol,
        durationMs: 0,
        detail: `No WebGPU device available in this browser runtime. CPU reference verified (${matRef[0].toFixed(3)}).`,
      },
      {
        kernelId: 'rmsnorm-f32',
        executedOn: 'cpu-only',
        passed: false,
        maxAbsError: null,
        tolerance: tol,
        durationMs: 0,
        detail: `No WebGPU device available. CPU reference verified (${normRef[0].toFixed(3)}).`,
      },
      {
        kernelId: 'swiglu-f32',
        executedOn: 'cpu-only',
        passed: false,
        maxAbsError: null,
        tolerance: tol,
        durationMs: 0,
        detail: `No WebGPU device available. CPU reference verified (${swiRef[0].toFixed(3)}).`,
      },
      {
        kernelId: 'softmax-f32',
        executedOn: 'cpu-only',
        passed: false,
        maxAbsError: null,
        tolerance: tol,
        durationMs: 0,
        detail: `No WebGPU device available. CPU reference verified (sum=${smRef.reduce((a, b) => a + b, 0).toFixed(4)}).`,
      },
    ];
  }

  const maxDiff = (a: Float32Array, b: Float32Array): number => {
    if (a.length < b.length) return Number.POSITIVE_INFINITY;
    let m = 0;
    for (let i = 0; i < b.length; i++) {
      const d = Math.abs(a[i] - b[i]);
      if (!Number.isFinite(d)) return Number.POSITIVE_INFINITY;
      m = Math.max(m, d);
    }
    return m;
  };

  const validateOne = async (
    kernelId: KernelValidationResult['kernelId'],
    label: string,
    wgsl: string,
    buffers: Array<{ binding: number; data: ArrayBufferView; usage: number }>,
    ref: Float32Array
  ): Promise<KernelValidationResult> => {
    const t0 = performance.now();
    try {
      const gpuOut = await runSingleFloatDispatch(device, wgsl, buffers, ref.byteLength, [1, 1, 1]);
      const errVal = maxDiff(gpuOut, ref);
      const finite = Number.isFinite(errVal);
      const passed = finite && errVal <= tol;
      return {
        kernelId,
        executedOn: 'webgpu',
        passed,
        maxAbsError: finite ? Number(errVal.toExponential(2)) : null,
        tolerance: tol,
        durationMs: Number((performance.now() - t0).toFixed(2)),
        detail: passed
          ? `WGSL ${label} matches CPU FP32 reference within tolerance.`
          : finite
            ? `WGSL ${label} exceeded numerical tolerance.`
            : `WGSL ${label} returned non-finite or truncated output.`,
      };
    } catch (err) {
      return {
        kernelId,
        executedOn: 'cpu-only',
        passed: false,
        maxAbsError: null,
        tolerance: tol,
        durationMs: Number((performance.now() - t0).toFixed(2)),
        detail: `WebGPU dispatch error (${kernelId}): ${err instanceof Error ? err.message : 'unknown error'}`,
      };
    }
  };

  const results: KernelValidationResult[] = [];
  try {
    const dims = new Uint32Array([4, 4, 4, 0]);
    results.push(
      await validateOne(
        'matmul-f32',
        'MatMul',
        WGSL_MATMUL_KERNEL,
        [
          { binding: 0, data: dims, usage: GPU_USAGE_UNIFORM },
          { binding: 1, data: matA.data, usage: GPU_USAGE_STORAGE },
          { binding: 2, data: matB.data, usage: GPU_USAGE_STORAGE },
        ],
        matRef
      )
    );

    const nParams = new ArrayBuffer(8);
    const nView = new DataView(nParams);
    nView.setUint32(0, normIn.length, true);
    nView.setFloat32(4, 1e-5, true);
    results.push(
      await validateOne(
        'rmsnorm-f32',
        'RMSNorm',
        WGSL_RMSNORM_KERNEL,
        [
          { binding: 0, data: new Uint8Array(nParams), usage: GPU_USAGE_UNIFORM },
          { binding: 1, data: normIn, usage: GPU_USAGE_STORAGE },
          { binding: 2, data: normW, usage: GPU_USAGE_STORAGE },
        ],
        normRef
      )
    );

    results.push(
      await validateOne(
        'swiglu-f32',
        'SwiGLU',
        WGSL_SWIGLU_KERNEL,
        [
          { binding: 0, data: gate, usage: GPU_USAGE_STORAGE },
          { binding: 1, data: up, usage: GPU_USAGE_STORAGE },
        ],
        swiRef
      )
    );

    results.push(
      await validateOne(
        'softmax-f32',
        'Softmax',
        WGSL_SOFTMAX_KERNEL,
        [{ binding: 0, data: logits, usage: GPU_USAGE_STORAGE }],
        smRef
      )
    );
  } finally {
    device.destroy?.();
  }

  return results;
}
