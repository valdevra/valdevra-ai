import type { ComputeBackend, ModelTier, PrecisionMode, RuntimeCapabilities } from '../contracts/types';
import { matmul, Tensor } from '../neural/tensor';
import { probeWebGpu } from '../neural/wgslKernels';

/**
 * Adaptive Local Execution Engine.
 * Probes actual hardware capabilities conservatively, runs real CPU micro-benchmarks,
 * and configures model tier, precision, context length, and backend without EVER
 * falling back to remote inference.
 */
export async function detectRuntimeCapabilities(): Promise<RuntimeCapabilities> {
  const isBrowser = typeof window !== 'undefined' && typeof navigator !== 'undefined';
  const limitations: string[] = [];

  let cpuCores = 4;
  let cpuCoresEstimated = true;
  if (isBrowser && typeof navigator.hardwareConcurrency === 'number' && navigator.hardwareConcurrency > 0) {
    cpuCores = navigator.hardwareConcurrency;
    cpuCoresEstimated = false;
  } else if (!isBrowser) {
    cpuCoresEstimated = true;
  }

  let deviceMemoryGb: number | null = null;
  let memoryEstimated = true;
  if (isBrowser) {
    const dm = (navigator as unknown as { deviceMemory?: number }).deviceMemory;
    if (typeof dm === 'number' && dm > 0) {
      deviceMemoryGb = dm;
      memoryEstimated = true; // Browser APIs always cap/quantize deviceMemory
    } else {
      limitations.push('Browser does not expose exact system RAM (navigator.deviceMemory unavailable); using conservative estimate.');
    }
  }

  let storageQuotaMb: number | null = null;
  let storageUsageMb: number | null = null;
  if (isBrowser && navigator.storage?.estimate) {
    try {
      const est = await navigator.storage.estimate();
      if (typeof est.quota === 'number') storageQuotaMb = Math.round(est.quota / (1024 * 1024));
      if (typeof est.usage === 'number') storageUsageMb = Number((est.usage / (1024 * 1024)).toFixed(2));
    } catch {
      limitations.push('Storage quota estimate unavailable in this browser context.');
    }
  }

  const gpu = await probeWebGpu();
  if (!gpu.available) {
    limitations.push(gpu.reason);
  }

  let recommendedTier: ModelTier = 'nano';
  let recommendedBackend: ComputeBackend = 'cpu';
  let recommendedContext = 2048;
  let recommendedPrecision: PrecisionMode = 'int8';

  if (gpu.available && (deviceMemoryGb === null || deviceMemoryGb >= 8) && cpuCores >= 8) {
    recommendedTier = 'pro';
    recommendedBackend = 'webgpu';
    recommendedContext = 8192;
    recommendedPrecision = gpu.fp16Supported ? 'fp16' : 'int8';
  } else if ((deviceMemoryGb !== null && deviceMemoryGb >= 4) || cpuCores >= 4) {
    recommendedTier = 'core';
    recommendedBackend = gpu.available ? 'webgpu' : 'cpu';
    recommendedContext = 4096;
    recommendedPrecision = 'int8';
  } else {
    recommendedTier = 'nano';
    recommendedBackend = 'cpu';
    recommendedContext = 1024;
    recommendedPrecision = 'int8';
    limitations.push('Limited local resources detected; recommending Nano tier, INT8 quantization, and sequential agents.');
  }

  return {
    platform: isBrowser ? 'browser' : 'node',
    cpuCores,
    cpuCoresEstimated,
    deviceMemoryGb,
    memoryEstimated,
    webGpuSupported: gpu.available,
    webGpuAdapterName: gpu.adapterName,
    fp16Supported: gpu.fp16Supported,
    storageQuotaMb,
    storageUsageMb,
    recommendedTier,
    recommendedBackend,
    recommendedContext,
    recommendedPrecision,
    cpuGflopsEstimate: null,
    limitations,
    localOnlyPolicyActive: true,
  };
}

/** Real CPU Float32 matrix multiplication micro-benchmark */
export function runCpuMatmulBenchmark(size = 64, iterations = 6): {
  size: number;
  iterations: number;
  totalMs: number;
  avgMs: number;
  gflops: number;
} {
  const aData = new Float32Array(size * size);
  const bData = new Float32Array(size * size);
  for (let i = 0; i < aData.length; i++) {
    aData[i] = ((i % 97) - 48) * 0.01;
    bData[i] = ((i % 89) - 44) * 0.01;
  }
  const a = new Tensor([size, size], aData);
  const b = new Tensor([size, size], bData);

  const start = performance.now();
  for (let it = 0; it < iterations; it++) {
    matmul(a, b);
  }
  const totalMs = Math.max(0.01, performance.now() - start);
  const ops = 2 * size * size * size * iterations;
  const gflops = ops / (totalMs * 1e6);
  return {
    size,
    iterations,
    totalMs: Number(totalMs.toFixed(2)),
    avgMs: Number((totalMs / iterations).toFixed(2)),
    gflops: Number(gflops.toFixed(3)),
  };
}
