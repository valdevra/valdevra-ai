import { useRef, useState } from 'react';
import { Download, FileCode2, Moon, Play, RotateCcw, ShieldCheck, Sun, Trash2, Upload } from 'lucide-react';
import type {
  ModelTier,
  PrecisionMode,
  ProjectRecord,
  RuntimeCapabilities,
  ValdevraSettings,
} from '../core/contracts/types';
import { createId, nowIso } from '../core/contracts/utils';
import { dequantizeInt8, quantizeInt8 } from '../core/neural/tensor';
import { WGSL_KERNELS } from '../core/neural/wgslKernels';
import { validateWgslKernelsAgainstCpu, type KernelValidationResult } from '../core/neural/webgpuExecutor';
import { runCpuMatmulBenchmark } from '../core/runtime/adaptiveRuntime';
import { DEFAULT_SETTINGS, type ValdevraAI } from '../core/valdevra';

/* ---------------- NEURAL INTELLIGENCE ---------------- */
export function NeuralView({ ai }: { ai: ValdevraAI }) {
  const [tokInput, setTokInput] = useState('Valdevra AI runs locally with RoPE and SwiGLU.');
  const [selectedKernel, setSelectedKernel] = useState(WGSL_KERNELS[0].id);
  const [valResults, setValResults] = useState<KernelValidationResult[]>([]);
  const [validating, setValidating] = useState(false);
  const inspected = ai.tokenizer.inspect(tokInput);
  const kernel = WGSL_KERNELS.find((k) => k.id === selectedKernel) ?? WGSL_KERNELS[0];
  const cfg = ai.models.executableModel.config;

  const handleValidate = async () => {
    setValidating(true);
    const res = await validateWgslKernelsAgainstCpu();
    setValResults(res);
    setValidating(false);
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-4 md:p-8">
      <header className="border-b border-slate-200 pb-5 dark:border-slate-800">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Neural Intelligence</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Inspect the custom TypeScript Decoder-Only Transformer, live local tokenizer, and custom WGSL compute shaders.
        </p>
      </header>

      <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
        {[
          ['Layers', cfg.nLayers],
          ['Model Dim', cfg.dModel],
          ['Heads / KV', `${cfg.nHeads} / ${cfg.nKvHeads}`],
          ['Vocab Size', ai.tokenizer.vocabSize],
          ['Parameters', ai.models.executableModel.countParameters().toLocaleString()],
        ].map(([k, v]) => (
          <div key={String(k)} className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">{k}</div>
            <div className="mt-1 font-mono text-lg font-semibold text-slate-900 tabular-nums dark:text-white">{v}</div>
          </div>
        ))}
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <label htmlFor="tok-input" className="text-sm font-semibold text-slate-900 dark:text-white">Live Tokenizer Inspector</label>
        <input
          id="tok-input"
          type="text"
          value={tokInput}
          onChange={(e) => setTokInput(e.target.value)}
          className="mt-2 w-full rounded-md border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        />
        <div className="mt-3 flex flex-wrap gap-1.5 font-mono text-[11px]">
          {inspected.slice(0, 48).map((t, idx) => (
            <span
              key={idx}
              className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
            >
              {t.token === ' ' ? '␣' : t.token}
              <span className="ml-1 text-slate-400">{t.id}</span>
            </span>
          ))}
        </div>
        <div className="mt-2 text-[11px] text-slate-400 tabular-nums">
          Total tokens: {inspected.length} · Lossless character fallback active
        </div>
      </div>

      <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">WGSL Compute Kernels</h2>
            <p className="text-xs text-slate-500">Custom WebGPU shader code (WGSL, not TypeScript) validated against CPU reference ops.</p>
          </div>
          <div className="flex flex-wrap gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-900">
            {WGSL_KERNELS.map((k) => (
              <button
                key={k.id}
                type="button"
                onClick={() => setSelectedKernel(k.id)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                  selectedKernel === k.id
                    ? 'bg-white text-slate-900 shadow-xs dark:bg-slate-800 dark:text-white'
                    : 'text-slate-600 hover:text-slate-900 dark:text-slate-400'
                }`}
              >
                {k.name.split(' (')[0]}
              </button>
            ))}
          </div>
        </div>
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 tabular-nums">
          <span>
            Operation: <span className="font-mono">{kernel.operation}</span> · Workgroup: <span className="font-mono">{kernel.workgroupSize}</span>
          </span>
          <button
            type="button"
            onClick={handleValidate}
            disabled={validating}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-40 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap"
          >
            <Play className="h-3 w-3 fill-current" />
            <span>{validating ? 'Validating...' : 'Validate WGSL Against CPU'}</span>
          </button>
        </div>
        {valResults.length > 0 && (
          <div className="mt-3 overflow-x-auto rounded-md border border-slate-200 dark:border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
                <tr>
                  <th className="px-3 py-2 font-medium">Kernel</th>
                  <th className="px-3 py-2 font-medium">Executed On</th>
                  <th className="px-3 py-2 text-right font-medium">Max Error</th>
                  <th className="px-3 py-2 font-medium">Detail</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {valResults.map((r) => (
                  <tr key={r.kernelId}>
                    <td className="px-3 py-2 font-mono text-slate-900 dark:text-white">{r.kernelId}</td>
                    <td className="px-3 py-2 font-mono">
                      <span className={r.executedOn === 'webgpu' && r.passed ? 'text-emerald-600' : 'text-amber-600 dark:text-amber-400'}>
                        {r.executedOn === 'webgpu' ? (r.passed ? 'WebGPU PASS' : 'WebGPU FAIL') : 'CPU-only (no GPU)'}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-slate-500 tabular-nums">
                      {r.maxAbsError !== null ? r.maxAbsError.toExponential(2) : '—'}
                    </td>
                    <td className="px-3 py-2 text-slate-600 dark:text-slate-400">{r.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <pre className="mt-3 overflow-x-auto rounded-md bg-slate-950 p-4 font-mono text-xs leading-relaxed text-slate-200">
          <code>{kernel.wgsl}</code>
        </pre>
      </div>
    </div>
  );
}

/* ---------------- MODEL MANAGER ---------------- */
export function ModelManagerView({
  ai,
  activeModelId,
  onSelectModel,
  onMutated,
  onNotify,
}: {
  ai: ValdevraAI;
  activeModelId: string;
  onSelectModel: (id: string) => void;
  onMutated: () => void;
  onNotify: (msg: string) => void;
}) {
  const models = ai.models.list();
  const [name, setName] = useState('');
  const [tier, setTier] = useState<ModelTier>('core');
  const [dModel, setDModel] = useState(512);
  const [nLayers, setNLayers] = useState(8);
  const [nHeads, setNHeads] = useState(8);
  const [precision, setPrecision] = useState<PrecisionMode>('int8');
  const [quantReport, setQuantReport] = useState<{
    params: number;
    fp32Bytes: number;
    int8Bytes: number;
    reductionPct: number;
    maxAbsError: number;
    rmse: number;
    elapsedMs: number;
  } | null>(null);

  const handleRunInt8Lab = () => {
    const start = performance.now();
    const tensors = ai.models.executableModel.getAllParameters();
    let params = 0;
    let maxErr = 0;
    let sqErr = 0;
    let int8Bytes = 0;
    for (const t of tensors) {
      const q = quantizeInt8(t);
      const dq = dequantizeInt8(q);
      params += t.size;
      int8Bytes += q.data.byteLength + 4; // Int8 weights + FP32 per-tensor scale
      for (let i = 0; i < t.size; i++) {
        const diff = Math.abs(t.data[i] - dq.data[i]);
        if (diff > maxErr) maxErr = diff;
        sqErr += diff * diff;
      }
    }
    const fp32Bytes = params * 4;
    const reductionPct = fp32Bytes > 0 ? ((fp32Bytes - int8Bytes) / fp32Bytes) * 100 : 0;
    const rmse = params > 0 ? Math.sqrt(sqErr / params) : 0;
    const report = {
      params,
      fp32Bytes,
      int8Bytes,
      reductionPct,
      maxAbsError: maxErr,
      rmse,
      elapsedMs: Number((performance.now() - start).toFixed(2)),
    };
    setQuantReport(report);
    onNotify(`INT8 round-trip verified on ${params.toLocaleString()} params (RMSE ${rmse.toExponential(2)}).`);
  };

  const handleImport = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    const res = ai.models.registerImportedProfile({
      name,
      tier,
      dModel,
      nLayers,
      nHeads,
      nKvHeads: Math.max(1, Math.floor(nHeads / 2)),
      ffnHidden: Math.round(dModel * 2.5),
      vocabSize: 32000,
      maxContext: 4096,
      precision,
      license: 'Apache-2.0',
      provenance: 'User local profile registration',
    });
    if (!res.ok) {
      onNotify(res.validation.errors.join(' '));
      return;
    }
    setName('');
    onMutated();
    onNotify(`Registered compatible local profile "${res.model?.name}".`);
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-4 md:p-8">
      <header className="border-b border-slate-200 pb-5 dark:border-slate-800">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Model Manager</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Manage Nano, Core, and Pro local configurations with honest compatibility checks and INT8 memory savings.
        </p>
      </header>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {models.map((m) => {
          const isActive = m.id === activeModelId;
          const qCompare = ai.models.getQuantizationComparison(m.id);
          return (
            <div
              key={m.id}
              className={`flex flex-col justify-between rounded-lg border bg-white p-5 dark:bg-[#12161F] ${
                isActive ? 'border-blue-600 dark:border-blue-500' : 'border-slate-200 dark:border-slate-800'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs uppercase text-slate-500">{m.tier}</span>
                  <span className="text-[11px] text-slate-400">{m.bundledExecutable ? 'Bundled executable' : 'Architecture profile'}</span>
                </div>
                <h2 className="mt-1 text-base font-semibold text-slate-900 dark:text-white">{m.name}</h2>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">{m.description}</p>
                <dl className="mt-4 space-y-1 border-t border-slate-100 pt-3 font-mono text-[11px] text-slate-500 tabular-nums dark:border-slate-800 dark:text-slate-400">
                  <div className="flex justify-between"><dt>Parameters</dt><dd>{m.parameterCount.toLocaleString()}</dd></div>
                  <div className="flex justify-between"><dt>Context</dt><dd>{m.maxContext.toLocaleString()} tok</dd></div>
                  <div className="flex justify-between">
                    <dt>FP32 / INT8</dt>
                    <dd>
                      {qCompare[0].bytesMb < 1
                        ? `${(qCompare[0].bytesMb * 1024).toFixed(1)} KB / ${(qCompare[2].bytesMb * 1024).toFixed(1)} KB`
                        : `${qCompare[0].bytesMb.toFixed(1)} MB / ${qCompare[2].bytesMb.toFixed(1)} MB`}
                    </dd>
                  </div>
                  <div className="flex justify-between"><dt>Checksum</dt><dd>{m.checksum}</dd></div>
                </dl>
              </div>
              <button
                type="button"
                onClick={() => onSelectModel(m.id)}
                className={`mt-4 w-full rounded-md px-3 py-2 text-xs font-medium transition-colors ${
                  isActive
                    ? 'bg-blue-50 text-blue-700 dark:bg-blue-950/50 dark:text-blue-300'
                    : 'bg-slate-900 text-white hover:bg-slate-800 dark:bg-slate-800 dark:hover:bg-slate-700'
                }`}
              >
                {isActive ? 'Active Local Profile' : 'Activate Profile'}
              </button>
            </div>
          );
        })}
      </div>

      <form onSubmit={handleImport} className="space-y-3 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Validate &amp; Register Custom Local Profile</h2>
        <div className="grid grid-cols-2 items-end gap-3 md:grid-cols-6">
          <label className="col-span-2 block">
            <span className="mb-1 block text-[11px] font-medium text-slate-500">Model Name</span>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. Custom Nano 4L"
              className="w-full rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] font-medium text-slate-500">Tier</span>
            <select value={tier} onChange={(e) => setTier(e.target.value as ModelTier)} className="w-full rounded-md border border-slate-200 bg-slate-50 px-2 py-2 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100">
              <option value="nano">nano</option>
              <option value="core">core</option>
              <option value="pro">pro</option>
            </select>
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] font-medium text-slate-500">dModel</span>
            <input type="number" value={dModel} onChange={(e) => setDModel(Number(e.target.value))} aria-label="dModel" className="w-full rounded-md border border-slate-200 bg-slate-50 px-2 py-2 font-mono text-xs tabular-nums dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100" />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] font-medium text-slate-500">Layers</span>
            <input type="number" value={nLayers} onChange={(e) => setNLayers(Number(e.target.value))} aria-label="nLayers" className="w-full rounded-md border border-slate-200 bg-slate-50 px-2 py-2 font-mono text-xs tabular-nums dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100" />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] font-medium text-slate-500">Heads</span>
            <input type="number" value={nHeads} onChange={(e) => setNHeads(Number(e.target.value))} aria-label="nHeads" className="w-full rounded-md border border-slate-200 bg-slate-50 px-2 py-2 font-mono text-xs tabular-nums dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100" />
          </label>
        </div>
        <div className="flex items-center gap-3 pt-1">
          <select value={precision} onChange={(e) => setPrecision(e.target.value as PrecisionMode)} aria-label="Precision" className="rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100">
            <option value="fp32">FP32</option>
            <option value="fp16">FP16</option>
            <option value="int8">INT8</option>
          </select>
          <button type="submit" className="rounded-md bg-slate-900 px-4 py-1.5 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600 dark:hover:bg-blue-500">
            Validate &amp; Register
          </button>
        </div>
      </form>

      <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Live INT8 Quantization Round-Trip Lab</h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Quantizes the live bundled Nano Transformer FP32 weights to symmetric INT8, dequantizes, and measures real reconstruction error.
            </p>
          </div>
          <button
            type="button"
            onClick={handleRunInt8Lab}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap"
          >
            <Play className="h-3 w-3 fill-current" />
            <span>Run INT8 Round-Trip</span>
          </button>
        </div>
        {quantReport && (
          <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 font-mono text-xs tabular-nums md:grid-cols-5 dark:border-slate-800">
            <div>
              <div className="font-sans text-[11px] text-slate-500">FP32 Weights</div>
              <div className="mt-0.5 font-semibold text-slate-900 dark:text-white">{(quantReport.fp32Bytes / 1024).toFixed(1)} KB</div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-500">INT8 + Scales</div>
              <div className="mt-0.5 font-semibold text-slate-900 dark:text-white">{(quantReport.int8Bytes / 1024).toFixed(1)} KB</div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-500">Memory Saved</div>
              <div className="mt-0.5 font-semibold text-emerald-600 dark:text-emerald-400">{quantReport.reductionPct.toFixed(1)}%</div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-500">Max Abs Error</div>
              <div className="mt-0.5 font-semibold text-slate-900 dark:text-white">{quantReport.maxAbsError.toExponential(2)}</div>
            </div>
            <div>
              <div className="font-sans text-[11px] text-slate-500">RMSE · Time</div>
              <div className="mt-0.5 font-semibold text-slate-900 dark:text-white">{quantReport.rmse.toExponential(2)} · {quantReport.elapsedMs}ms</div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

/* ---------------- LOCAL RUNTIME ---------------- */
export function RuntimeView({
  capabilities,
  storageMode,
  onNotify,
}: {
  capabilities: RuntimeCapabilities | null;
  storageMode: string;
  onNotify: (msg: string) => void;
}) {
  const [benchSize, setBenchSize] = useState<32 | 64 | 96>(64);
  const [benchRuns, setBenchRuns] = useState<Array<ReturnType<typeof runCpuMatmulBenchmark> & { ranAt: string }>>([]);

  const runBench = () => {
    const iterations = benchSize === 96 ? 4 : benchSize === 64 ? 8 : 16;
    const res = runCpuMatmulBenchmark(benchSize, iterations);
    setBenchRuns((prev) => [{ ...res, ranAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) }, ...prev].slice(0, 5));
    onNotify(`Measured ${benchSize}×${benchSize} CPU MatMul: ${res.gflops} GFLOP/s (${res.avgMs}ms avg).`);
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-4 md:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5 md:flex-nowrap dark:border-slate-800">
        <div className="min-w-0 flex-1">
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Local Runtime</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Honest hardware detection and adaptive execution recommendations. Estimated values are labeled explicitly.
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <select
            aria-label="Benchmark matrix size"
            value={benchSize}
            onChange={(e) => setBenchSize(Number(e.target.value) as 32 | 64 | 96)}
            className="rounded-md border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <option value={32}>32×32 FP32</option>
            <option value={64}>64×64 FP32</option>
            <option value={96}>96×96 FP32</option>
          </select>
          <button
            type="button"
            onClick={runBench}
            className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600 whitespace-nowrap"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            <span>Run CPU MatMul Benchmark</span>
          </button>
        </div>
      </header>

      {capabilities && (
        <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
          <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">CPU Logical Cores</div>
            <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{capabilities.cpuCores}</div>
            <div className="text-[11px] text-slate-400">{capabilities.cpuCoresEstimated ? 'Estimated' : 'Reported by browser'}</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">WebGPU Support</div>
            <div className="mt-1 font-mono text-2xl font-semibold">{capabilities.webGpuSupported ? 'Yes' : 'No'}</div>
            <div className="text-[11px] text-slate-400">{capabilities.webGpuAdapterName ?? 'Using CPU backend'}</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">Recommended Profile</div>
            <div className="mt-1 font-mono text-2xl font-semibold uppercase">{capabilities.recommendedTier}</div>
            <div className="text-[11px] text-slate-400">{capabilities.recommendedPrecision.toUpperCase()} · {capabilities.recommendedContext} ctx</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">Local Storage</div>
            <div className="mt-1 font-mono text-lg font-semibold uppercase">{storageMode}</div>
            <div className="text-[11px] text-slate-400 tabular-nums">
              {capabilities.storageQuotaMb ? `${capabilities.storageQuotaMb.toLocaleString()} MB quota` : 'Browser managed'}
            </div>
          </div>
        </div>
      )}

      {benchRuns.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#12161F]">
          <div className="border-b border-slate-200 px-5 py-3 text-sm font-semibold text-slate-900 dark:border-slate-800 dark:text-white">
            Measured CPU Reference Runs ({benchRuns.length})
          </div>
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900/50 dark:text-slate-400">
              <tr>
                <th className="px-5 py-2 font-medium">Matrix</th>
                <th className="px-5 py-2 font-medium">Runs</th>
                <th className="px-5 py-2 font-medium">Avg (ms)</th>
                <th className="px-5 py-2 font-medium">Total (ms)</th>
                <th className="px-5 py-2 font-medium">Throughput</th>
                <th className="px-5 py-2 font-medium">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 font-mono tabular-nums dark:divide-slate-800">
              {benchRuns.map((b, i) => (
                <tr key={`${b.ranAt}-${i}`}>
                  <td className="px-5 py-2 text-slate-900 dark:text-white">{b.size}×{b.size}</td>
                  <td className="px-5 py-2 text-slate-600 dark:text-slate-300">{b.iterations}</td>
                  <td className="px-5 py-2 text-slate-600 dark:text-slate-300">{b.avgMs}</td>
                  <td className="px-5 py-2 text-slate-600 dark:text-slate-300">{b.totalMs}</td>
                  <td className="px-5 py-2 font-semibold text-emerald-600 dark:text-emerald-400">{b.gflops} GFLOP/s</td>
                  <td className="px-5 py-2 text-slate-400">{b.ranAt}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {capabilities && capabilities.limitations.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Detected Limitations</h2>
          <ul className="mt-2 space-y-1.5 text-xs text-slate-600 dark:text-slate-400">
            {capabilities.limitations.map((lim, i) => <li key={i}>· {lim}</li>)}
          </ul>
        </div>
      )}
    </div>
  );
}

/* ---------------- SOFTWARE ENGINEERING ---------------- */
export function EngineeringView({
  ai,
  projects,
  selectedProjectId,
  onSelectProject,
  onProjectsChange,
}: {
  ai: ValdevraAI;
  projects: ProjectRecord[];
  selectedProjectId: string;
  onSelectProject: (id: string) => void;
  onProjectsChange: (next: ProjectRecord[]) => void;
}) {
  const project = projects.find((p) => p.id === selectedProjectId) ?? projects[0];
  const [traceInput, setTraceInput] = useState(
    'TypeError: Cannot read properties of undefined (reading "length")\n  at normalizeVector (src/math/vectorOps.ts:9:21)\n  at main (src/App.tsx:42:5)'
  );
  const [diffBefore, setDiffBefore] = useState('export function clamp(v: number, min: number, max: number) {\n  return v < min ? min : v > max ? max : v;\n}');
  const [diffAfter, setDiffAfter] = useState('export function clamp(v: number, min: number, max: number): number {\n  if (Number.isNaN(v)) return min;\n  return Math.max(min, Math.min(max, v));\n}');
  const [newPath, setNewPath] = useState('');
  const [newCode, setNewCode] = useState('');

  const analysis = project ? ai.engineering.analyzeFiles(project.files) : null;
  const traceAnalysis = ai.engineering.analyzeErrorTrace(traceInput);
  const diffLines = ai.engineering.generateDiff(diffBefore, diffAfter);

  const handleAddFile = (e: React.FormEvent) => {
    e.preventDefault();
    if (!project || !newPath.trim() || !newCode.trim()) return;
    const nextFile = {
      id: createId('pf'),
      path: newPath.trim(),
      language: ai.engineering.detectLanguage(newPath.trim()),
      content: newCode,
      updatedAt: nowIso(),
    };
    onProjectsChange(
      projects.map((p) => (p.id === project.id ? { ...p, files: [...p.files, nextFile], updatedAt: nowIso() } : p))
    );
    setNewPath('');
    setNewCode('');
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-4 md:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5 dark:border-slate-800">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Software Engineering</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Local repository indexing, symbol extraction, static security auditing, stack trace debugging, and unified diff inspection.
          </p>
        </div>
        <select
          value={project?.id ?? ''}
          onChange={(e) => onSelectProject(e.target.value)}
          aria-label="Select project to analyze"
          className="rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-800 dark:border-slate-700 dark:bg-[#12161F] dark:text-slate-200"
        >
          {projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
      </header>

      {analysis && (
        <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
          <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">Indexed Files</div>
            <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{analysis.fileCount}</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">Total Lines</div>
            <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{analysis.totalLines}</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">Extracted Symbols</div>
            <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{analysis.symbols.length}</div>
          </div>
          <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="text-xs text-slate-500">Audit Findings</div>
            <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{analysis.issues.length}</div>
            <div className="text-[11px] text-slate-400">Status: {analysis.verificationStatus}</div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Symbols & Add file */}
        <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Project Files ({project?.files.length ?? 0})</h2>
          {project && project.files.length > 0 ? (
            <ul className="divide-y divide-slate-100 text-xs dark:divide-slate-800">
              {project.files.map((f) => (
                <li key={f.id} className="flex items-center justify-between gap-2 py-2">
                  <span className="flex min-w-0 items-center gap-2 font-mono text-slate-800 dark:text-slate-200">
                    <FileCode2 className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                    <span className="truncate">{f.path}</span>
                  </span>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={() => {
                        setDiffBefore(f.content);
                        setDiffAfter(f.content);
                      }}
                      className="rounded border border-slate-200 px-2 py-0.5 text-[11px] text-slate-600 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
                    >
                      Diff
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onProjectsChange(
                          projects.map((p) =>
                            p.id === project.id ? { ...p, files: p.files.filter((x) => x.id !== f.id), updatedAt: nowIso() } : p
                          )
                        )
                      }
                      aria-label={`Delete file ${f.path}`}
                      className="rounded p-1 text-slate-400 hover:text-red-600"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-slate-400">No files in this project yet.</p>
          )}

          <h2 className="border-t border-slate-200 pt-3 text-sm font-semibold text-slate-900 dark:border-slate-800 dark:text-white">Symbol Index</h2>
          {analysis && analysis.symbols.length > 0 ? (
            <ul className="divide-y divide-slate-100 font-mono text-xs dark:divide-slate-800">
              {analysis.symbols.map((s, i) => (
                <li key={i} className="flex justify-between py-1.5">
                  <span className="text-slate-800 dark:text-slate-200">{s.kind} <strong>{s.name}</strong></span>
                  <span className="text-slate-400">{s.file}:{s.line}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-slate-400">Add source files to index symbols.</p>
          )}

          <form onSubmit={handleAddFile} className="space-y-2 border-t border-slate-200 pt-4 dark:border-slate-800">
            <input
              type="text"
              value={newPath}
              onChange={(e) => setNewPath(e.target.value)}
              placeholder="src/example.ts"
              className="w-full rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
            />
            <textarea
              value={newCode}
              onChange={(e) => setNewCode(e.target.value)}
              rows={3}
              placeholder="Paste source code to inspect & audit..."
              className="w-full rounded-md border border-slate-200 bg-slate-50 p-2.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
            />
            <button type="submit" className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white dark:bg-blue-600">
              Add &amp; Audit File
            </button>
          </form>
        </div>

        {/* Stack trace debugger */}
        <div className="space-y-3 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Stack Trace Debugger</h2>
          <textarea
            value={traceInput}
            onChange={(e) => setTraceInput(e.target.value)}
            rows={4}
            aria-label="Error stack trace"
            className="w-full rounded-md border border-slate-200 bg-slate-50 p-2.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
          <div className="text-xs">
            <div className="font-semibold text-slate-900 dark:text-white">{traceAnalysis.errorType}: {traceAnalysis.message}</div>
            <p className="mt-1 text-slate-600 dark:text-slate-400">Hypothesis: {traceAnalysis.hypotheses[0]}</p>
            <p className="mt-1 text-slate-500">Next step: {traceAnalysis.nextSteps[0]}</p>
          </div>
        </div>
      </div>

      {/* Unified Diff */}
      <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Unified Diff Review</h2>
        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
          <textarea
            value={diffBefore}
            onChange={(e) => setDiffBefore(e.target.value)}
            rows={4}
            aria-label="Original code"
            className="rounded-md border border-slate-200 bg-slate-50 p-2.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
          <textarea
            value={diffAfter}
            onChange={(e) => setDiffAfter(e.target.value)}
            rows={4}
            aria-label="Updated code"
            className="rounded-md border border-slate-200 bg-slate-50 p-2.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
        </div>
        <pre className="mt-3 overflow-x-auto rounded-md border border-slate-200 bg-slate-950 p-3 font-mono text-xs dark:border-slate-800">
          {diffLines.map((line, i) => (
            <div
              key={i}
              className={
                line.type === 'add'
                  ? 'bg-emerald-950/60 text-emerald-300'
                  : line.type === 'remove'
                  ? 'bg-red-950/60 text-red-300'
                  : 'text-slate-300'
              }
            >
              {line.type === 'add' ? '+ ' : line.type === 'remove' ? '- ' : '  '}
              {line.content}
            </div>
          ))}
        </pre>
      </div>
    </div>
  );
}

/* ---------------- PERFORMANCE & DIAGNOSTICS ---------------- */
export function DiagnosticsView({
  ai,
  onMutated,
  onNotify,
}: {
  ai: ValdevraAI;
  onMutated: () => void;
  onNotify: (msg: string) => void;
}) {
  const reports = ai.verification.getReports();
  const [integrity, setIntegrity] = useState<Array<{ key: string; status: string; checksum?: string }>>([]);

  const runSuite = () => {
    const r = ai.verification.runBenchmarkSuite(ai.knowledge, ai.reasoning);
    onMutated();
    onNotify(`Benchmark suite finished: ${r.passedCount}/${r.totalCount} passed (${r.averageScore}%).`);
  };

  const runIntegrity = async () => {
    const res = await ai.storage.verifyIntegrity([
      'settings',
      'conversations',
      'projects',
      'knowledge',
      'memories',
      'experiences',
      'facts',
      'rules',
      'checkpoints',
    ]);
    setIntegrity(res);
    onNotify('Verified local storage FNV-1a checksums across all 9 stores.');
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-4 md:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5 dark:border-slate-800">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Performance &amp; Diagnostics</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Independent deterministic benchmarks, regression checks, and local storage integrity validation.
          </p>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={runIntegrity}
            className="rounded-md border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 whitespace-nowrap"
          >
            Verify Checksums
          </button>
          <button
            type="button"
            onClick={runSuite}
            className="rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600 whitespace-nowrap"
          >
            Run Benchmark Suite
          </button>
        </div>
      </header>

      {reports.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#12161F]">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 text-xs dark:border-slate-800">
            <span className="font-semibold text-slate-900 dark:text-white">Latest Evaluation Report</span>
            <span className="font-mono text-slate-500 tabular-nums">
              {reports[0].passedCount}/{reports[0].totalCount} passed · avg {reports[0].averageScore}%
              {reports[0].regressionDetected ? ' · REGRESSION' : ''}
            </span>
          </div>
          <table className="w-full text-left text-xs">
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {reports[0].cases.map((c) => (
                <tr key={c.id}>
                  <td className="px-4 py-2.5 font-medium text-slate-900 dark:text-white">{c.name}</td>
                  <td className="px-4 py-2.5 text-slate-500">{c.category}</td>
                  <td className="px-4 py-2.5 font-mono text-[11px] text-slate-500">{c.detail}</td>
                  <td className="px-4 py-2.5 text-right font-mono tabular-nums">
                    <span className={c.passed ? 'text-emerald-600' : 'text-red-600'}>{c.passed ? 'PASS' : 'FAIL'}</span>
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-400 tabular-nums">{c.durationMs}ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {reports.length > 1 && (
        <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#12161F]">
          <div className="border-b border-slate-200 px-4 py-3 text-xs font-semibold text-slate-900 dark:border-slate-800 dark:text-white">
            Benchmark History ({reports.length} runs)
          </div>
          <table className="w-full text-left text-xs">
            <tbody className="divide-y divide-slate-200 font-mono tabular-nums dark:divide-slate-800">
              {reports.slice(0, 8).map((r) => (
                <tr key={r.id}>
                  <td className="px-4 py-2 text-slate-500">{new Date(r.timestamp).toLocaleTimeString()}</td>
                  <td className="px-4 py-2 text-slate-900 dark:text-white">{r.passedCount}/{r.totalCount} passed</td>
                  <td className="px-4 py-2 text-right text-slate-600 dark:text-slate-300">avg {r.averageScore}%</td>
                  <td className={`px-4 py-2 text-right ${r.regressionDetected ? 'text-red-600' : 'text-emerald-600'}`}>
                    {r.regressionDetected ? 'REGRESSION' : 'STABLE'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {integrity.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
          <h2 className="mb-2 text-sm font-semibold text-slate-900 dark:text-white">Storage Integrity Audit</h2>
          <ul className="divide-y divide-slate-100 font-mono text-xs dark:divide-slate-800">
            {integrity.map((row) => (
              <li key={row.key} className="flex justify-between py-1.5">
                <span>{row.key}</span>
                <span className={row.status === 'ok' ? 'text-emerald-600' : 'text-slate-400'}>
                  {row.status} {row.checksum ? `· ${row.checksum}` : ''}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/* ---------------- SETTINGS ---------------- */
export function SettingsView({
  settings,
  onChange,
  onExportSnapshot,
  onImportSnapshotFile,
  onClearAll,
  onNotify,
}: {
  settings: ValdevraSettings;
  onChange: (next: ValdevraSettings) => void;
  onExportSnapshot: () => void;
  onImportSnapshotFile: (file: File) => void;
  onClearAll: () => void;
  onNotify?: (msg: string) => void;
}) {
  const snapImportRef = useRef<HTMLInputElement | null>(null);
  const update = <K extends keyof ValdevraSettings>(k: K, v: ValdevraSettings[K]) =>
    onChange({ ...settings, [k]: v });

  return (
    <div className="mx-auto max-w-4xl space-y-6 p-4 md:p-8">
      <header className="border-b border-slate-200 pb-5 dark:border-slate-800">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Settings</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Configure local execution preferences, generation parameters, theme, and data portability.
        </p>
      </header>

      <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <div className="flex items-start gap-3">
          <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600 dark:text-emerald-400" />
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Permanent Local-Only AI Policy</h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
              Non-negotiable architectural policy: cloud LLM inference, remote AI providers, and runtime teacher AI dependencies are permanently disabled and cannot be toggled on.
            </p>
          </div>
        </div>
      </div>

      <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white text-sm dark:divide-slate-800 dark:border-slate-800 dark:bg-[#12161F]">
        <div className="flex items-center justify-between gap-4 p-4">
          <div>
            <div className="font-medium text-slate-900 dark:text-white">Appearance</div>
            <div className="text-xs text-slate-500">Switch between crisp alabaster Light and obsidian Dark themes.</div>
          </div>
          <button
            type="button"
            onClick={() => update('theme', settings.theme === 'dark' ? 'light' : 'dark')}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            {settings.theme === 'dark' ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            <span>{settings.theme === 'dark' ? 'Light Mode' : 'Dark Mode'}</span>
          </button>
        </div>

        <div className="flex items-center justify-between gap-4 p-4">
          <div>
            <div className="font-medium text-slate-900 dark:text-white">Preferred Compute Backend</div>
            <div className="text-xs text-slate-500">Auto detects WebGPU and falls back cleanly to CPU reference backend.</div>
          </div>
          <select
            aria-label="Preferred compute backend"
            value={settings.preferredBackend}
            onChange={(e) => update('preferredBackend', e.target.value as ValdevraSettings['preferredBackend'])}
            className="rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
          >
            <option value="auto">Auto (recommended)</option>
            <option value="cpu">CPU reference only</option>
            <option value="webgpu">WebGPU (when available)</option>
          </select>
        </div>

        <div className="flex items-center justify-between gap-4 p-4">
          <div>
            <div className="font-medium text-slate-900 dark:text-white">Sampling Temperature</div>
            <div className="text-xs text-slate-500">Controls randomness during local Transformer token sampling.</div>
          </div>
          <div className="flex items-center gap-3">
            <input
              type="range"
              aria-label="Sampling temperature"
              min={0}
              max={1.5}
              step={0.1}
              value={settings.temperature}
              onChange={(e) => update('temperature', Number(e.target.value))}
              className="w-28 accent-blue-600"
            />
            <span className="w-8 font-mono text-xs tabular-nums">{settings.temperature.toFixed(1)}</span>
          </div>
        </div>

        <div className="flex items-center justify-between gap-4 p-4">
          <div>
            <div className="font-medium text-slate-900 dark:text-white">Require Code Execution Approval</div>
            <div className="text-xs text-slate-500">Never run AI-generated code automatically without explicit confirmation.</div>
          </div>
          <input
            type="checkbox"
            aria-label="Require code execution approval"
            checked={settings.requireCodeExecutionApproval}
            onChange={(e) => update('requireCodeExecutionApproval', e.target.checked)}
            className="h-4 w-4 accent-blue-600"
          />
        </div>

        <div className="flex items-center justify-between gap-4 p-4">
          <div>
            <div className="font-medium text-slate-900 dark:text-white">Sequential Agent Execution</div>
            <div className="text-xs text-slate-500">Keeps RAM and CPU spikes bounded on ordinary laptops.</div>
          </div>
          <input
            type="checkbox"
            aria-label="Sequential agent execution"
            checked={settings.sequentialAgentMode}
            onChange={(e) => update('sequentialAgentMode', e.target.checked)}
            className="h-4 w-4 accent-blue-600"
          />
        </div>
      </div>

      <div className="flex flex-wrap gap-3">
        <button
          type="button"
          onClick={onExportSnapshot}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
        >
          <Download className="h-3.5 w-3.5" />
          <span>Export Full Local Snapshot (JSON)</span>
        </button>
        <input
          ref={snapImportRef}
          type="file"
          accept=".json,application/json"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = '';
            if (f) onImportSnapshotFile(f);
          }}
        />
        <button
          type="button"
          onClick={() => snapImportRef.current?.click()}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
        >
          <Upload className="h-3.5 w-3.5" />
          <span>Import Verified Snapshot</span>
        </button>
        <button
          type="button"
          onClick={() => {
            onChange({ ...DEFAULT_SETTINGS, theme: settings.theme });
            onNotify?.('Preferences reset to defaults. Local conversations and knowledge preserved.');
          }}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-4 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Reset Preferences</span>
        </button>
        <button
          type="button"
          onClick={onClearAll}
          className="inline-flex items-center gap-1.5 rounded-md border border-red-200 bg-white px-4 py-2 text-xs font-medium text-red-600 hover:bg-red-50 dark:border-red-900/50 dark:bg-slate-900 dark:text-red-400"
        >
          <Trash2 className="h-3.5 w-3.5" />
          <span>Clear Local Data</span>
        </button>
      </div>
    </div>
  );
}
