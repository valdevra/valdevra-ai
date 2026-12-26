import type { ModelConfig, ModelTier, PrecisionMode } from '../contracts/types';
import { fnv1aHash } from '../contracts/utils';
import { ValdevraTransformer } from './transformer';
import { ValdevraTokenizer } from './tokenizer';

export function computeTransformerParamCount(cfg: {
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  ffnHidden: number;
}): number {
  const headDim = Math.floor(cfg.dModel / cfg.nHeads);
  const kvDim = cfg.nKvHeads * headDim;
  const embed = cfg.vocabSize * cfg.dModel;
  const lmHead = cfg.vocabSize * cfg.dModel;
  const finalNorm = cfg.dModel;
  const perLayer =
    cfg.dModel + // norm1
    cfg.dModel * cfg.dModel + // wq
    kvDim * cfg.dModel + // wk
    kvDim * cfg.dModel + // wv
    cfg.dModel * cfg.dModel + // wo
    cfg.dModel + // norm2
    cfg.ffnHidden * cfg.dModel + // wGate
    cfg.ffnHidden * cfg.dModel + // wUp
    cfg.dModel * cfg.ffnHidden; // wDown
  return embed + lmHead + finalNorm + perLayer * cfg.nLayers;
}

const RAW_INITIAL_MODELS: ModelConfig[] = [
  {
    id: 'valdevra-nano-local',
    name: 'Valdevra Nano (Executable)',
    tier: 'nano',
    description:
      'Bundled tiny decoder-only Transformer executed genuinely in-browser via pure TypeScript FP32 tensors with live CPU training and KV caching.',
    vocabSize: 160,
    dModel: 24,
    nLayers: 2,
    nHeads: 4,
    nKvHeads: 2,
    ffnHidden: 48,
    maxContext: 64,
    precision: 'fp32',
    estimatedRamMb: 4,
    recommendedBackend: 'cpu',
    bundledExecutable: true,
    license: 'Apache-2.0',
    provenance: 'Initialized locally inside Valdevra AI (zero external weights)',
    version: '1.0.0',
    parameterCount: 0,
    loaded: true,
  },
  {
    id: 'valdevra-core-spec',
    name: 'Valdevra Core (Architecture Profile)',
    tier: 'core',
    description:
      'Mainstream laptop profile targeting GQA + SwiGLU INT8/FP16 execution with hybrid retrieval and sequential multi-agent workflows. Import compatible local weights to execute.',
    vocabSize: 32000,
    dModel: 768,
    nLayers: 12,
    nHeads: 12,
    nKvHeads: 4,
    ffnHidden: 2048,
    maxContext: 4096,
    precision: 'int8',
    estimatedRamMb: 280,
    recommendedBackend: 'webgpu',
    bundledExecutable: false,
    license: 'Apache-2.0',
    provenance: 'Local architecture profile (requires user-imported checkpoint for neural weights)',
    version: '1.0.0',
    parameterCount: 0,
    loaded: false,
  },
  {
    id: 'valdevra-pro-spec',
    name: 'Valdevra Pro (Workstation Profile)',
    tier: 'pro',
    description:
      'High-performance local workstation profile with extended context and full multi-engine hybrid engineering workflows. Never falls back to remote inference.',
    vocabSize: 32000,
    dModel: 2048,
    nLayers: 24,
    nHeads: 16,
    nKvHeads: 4,
    ffnHidden: 5632,
    maxContext: 8192,
    precision: 'fp16',
    estimatedRamMb: 1920,
    recommendedBackend: 'webgpu',
    bundledExecutable: false,
    license: 'Apache-2.0',
    provenance: 'Local architecture profile (requires user-imported checkpoint for neural weights)',
    version: '1.0.0',
    parameterCount: 0,
    loaded: false,
  },
];

export const INITIAL_MODELS: ModelConfig[] = RAW_INITIAL_MODELS.map((m) => ({
  ...m,
  parameterCount: computeTransformerParamCount(m),
  checksum: fnv1aHash(`${m.id}:${m.version}:${m.dModel}:${m.nLayers}`),
}));

export interface ModelValidationResult {
  compatible: boolean;
  architectureOk: boolean;
  tokenizerOk: boolean;
  licenseOk: boolean;
  warnings: string[];
  errors: string[];
}

export class ModelManager {
  private models: ModelConfig[] = INITIAL_MODELS.map((m) => ({ ...m }));
  private activeModelId = 'valdevra-nano-local';
  public readonly tokenizer: ValdevraTokenizer;
  public readonly executableModel: ValdevraTransformer;

  constructor(tokenizer?: ValdevraTokenizer) {
    this.tokenizer = tokenizer ?? new ValdevraTokenizer();
    const nano = this.models[0];
    const effectiveVocab = Math.max(nano.vocabSize, this.tokenizer.vocabSize);
    nano.vocabSize = effectiveVocab;
    nano.parameterCount = computeTransformerParamCount(nano);
    this.executableModel = new ValdevraTransformer(
      {
        vocabSize: nano.vocabSize,
        dModel: nano.dModel,
        nLayers: nano.nLayers,
        nHeads: nano.nHeads,
        nKvHeads: nano.nKvHeads,
        ffnHidden: nano.ffnHidden,
        maxContext: nano.maxContext,
      },
      20261225
    );
  }

  public list(): ModelConfig[] {
    return this.models.map((m) => ({ ...m }));
  }

  public getActive(): ModelConfig {
    return this.models.find((m) => m.id === this.activeModelId) ?? this.models[0];
  }

  public load(modelId: string): { ok: boolean; note: string } {
    const target = this.models.find((m) => m.id === modelId);
    if (!target) return { ok: false, note: `Model "${modelId}" was not found in the local registry.` };
    for (const m of this.models) m.loaded = m.id === modelId || m.bundledExecutable;
    this.activeModelId = modelId;
    if (!target.bundledExecutable) {
      return {
        ok: true,
        note: `Switched hybrid profile to ${target.name}. Pretrained large weights are not bundled locally; neural forward passes continue on the local Nano executable kernel while knowledge, symbolic reasoning, and engineering tools scale to the ${target.tier.toUpperCase()} configuration. Zero remote fallback.`,
      };
    }
    return {
      ok: true,
      note: `Loaded ${target.name} (${target.parameterCount.toLocaleString()} params, FP32 CPU) completely locally.`,
    };
  }

  public unload(modelId: string): { ok: boolean; note: string } {
    const target = this.models.find((m) => m.id === modelId);
    if (!target) return { ok: false, note: `Model "${modelId}" not found.` };
    if (target.bundledExecutable) {
      return { ok: false, note: 'The bundled Nano kernel remains resident to preserve offline local execution.' };
    }
    target.loaded = false;
    if (this.activeModelId === modelId) this.activeModelId = 'valdevra-nano-local';
    return { ok: true, note: `Unloaded ${target.name}. Active model reverted to Valdevra Nano.` };
  }

  public validateImportedModel(meta: Partial<ModelConfig>): ModelValidationResult {
    const warnings: string[] = [];
    const errors: string[] = [];
    const architectureOk = Boolean(
      meta.dModel && meta.nHeads && meta.dModel % meta.nHeads === 0 && meta.nLayers && meta.nLayers > 0
    );
    if (!architectureOk) errors.push('Architecture requires dModel divisible by nHeads and nLayers > 0.');
    const tokenizerOk = Boolean(meta.vocabSize && meta.vocabSize >= 64);
    if (!tokenizerOk) errors.push('Tokenizer vocabSize must be >= 64.');
    const licenseOk = Boolean(meta.license && meta.license.trim().length > 0);
    if (!licenseOk) warnings.push('Missing license metadata; provenance review required before use.');
    if ((meta.estimatedRamMb ?? 0) > 4096) {
      warnings.push('Estimated RAM exceeds 4 GB browser guideline; INT8 quantization recommended.');
    }
    return {
      compatible: architectureOk && tokenizerOk,
      architectureOk,
      tokenizerOk,
      licenseOk,
      warnings,
      errors,
    };
  }

  public registerImportedProfile(meta: {
    name: string;
    tier: ModelTier;
    dModel: number;
    nLayers: number;
    nHeads: number;
    nKvHeads: number;
    ffnHidden: number;
    vocabSize: number;
    maxContext: number;
    precision: PrecisionMode;
    license: string;
    provenance: string;
  }): { ok: boolean; model?: ModelConfig; validation: ModelValidationResult } {
    const paramCount = computeTransformerParamCount(meta);
    const bpp = meta.precision === 'fp32' ? 4 : meta.precision === 'fp16' ? 2 : 1;
    const estMb = Math.max(1, Math.round((paramCount * bpp) / (1024 * 1024)));
    const validation = this.validateImportedModel({ ...meta, estimatedRamMb: estMb });
    if (!validation.compatible) return { ok: false, validation };

    const model: ModelConfig = {
      id: `imported_${fnv1aHash(meta.name + Date.now()).slice(0, 6)}`,
      name: meta.name.trim(),
      tier: meta.tier,
      description: 'User-registered local model profile validated against Valdevra compatibility checks.',
      vocabSize: meta.vocabSize,
      dModel: meta.dModel,
      nLayers: meta.nLayers,
      nHeads: meta.nHeads,
      nKvHeads: meta.nKvHeads,
      ffnHidden: meta.ffnHidden,
      maxContext: meta.maxContext,
      precision: meta.precision,
      estimatedRamMb: estMb,
      recommendedBackend: estMb > 256 ? 'webgpu' : 'cpu',
      bundledExecutable: false,
      license: meta.license,
      provenance: meta.provenance,
      version: '1.0.0',
      parameterCount: paramCount,
      loaded: false,
      checksum: fnv1aHash(`${meta.name}:${paramCount}:${meta.precision}`),
    };
    this.models.push(model);
    return { ok: true, model, validation };
  }

  public getQuantizationComparison(modelId: string): Array<{ precision: PrecisionMode; bytesMb: number; savingsPct: number }> {
    const m = this.models.find((x) => x.id === modelId) ?? this.models[0];
    const fp32 = (m.parameterCount * 4) / (1024 * 1024);
    const fp16 = (m.parameterCount * 2) / (1024 * 1024);
    const int8 = (m.parameterCount * 1) / (1024 * 1024);
    return [
      { precision: 'fp32', bytesMb: fp32, savingsPct: 0 },
      { precision: 'fp16', bytesMb: fp16, savingsPct: 50 },
      { precision: 'int8', bytesMb: int8, savingsPct: 75 },
    ];
  }
}
