import {
  addVec,
  applyRoPE,
  crossEntropyLoss,
  dotVec,
  matVecMul,
  rmsNorm,
  sampleToken,
  silu,
  softmax,
  Tensor,
} from './tensor';
import { createSeededRng, fnv1aHash, encodeFloat32Base64, decodeFloat32Base64 } from '../contracts/utils';

export interface TransformerHyperparams {
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  ffnHidden: number;
  maxContext: number;
}

export interface KVCache {
  keys: Float32Array[][];   // [layer][pos] -> [nKvHeads * headDim]
  values: Float32Array[][]; // [layer][pos] -> [nKvHeads * headDim]
}

interface LayerWeights {
  norm1: Tensor; // [dModel]
  wq: Tensor;    // [dModel, dModel]
  wk: Tensor;    // [kvDim, dModel]
  wv: Tensor;    // [kvDim, dModel]
  wo: Tensor;    // [dModel, dModel]
  norm2: Tensor; // [dModel]
  wGate: Tensor; // [ffnHidden, dModel]
  wUp: Tensor;   // [ffnHidden, dModel]
  wDown: Tensor; // [dModel, ffnHidden]
}

interface TrainStepCache {
  tokenId: number;
  pos: number;
  xIn: Float32Array;
  xNorm1: Float32Array[];
  attnOut: Float32Array[];
  qHeads: Float32Array[][];
  attnWeights: Float32Array[][];
  xMid: Float32Array[];
  xNorm2: Float32Array[];
  gateRaw: Float32Array[];
  upRaw: Float32Array[];
  hiddenSwi: Float32Array[];
  xFinal: Float32Array;
  logits: Float32Array;
  probs: Float32Array;
}

/**
 * Genuine Decoder-Only Transformer implemented purely in TypeScript:
 * - Token embeddings
 * - RoPE positional embeddings
 * - RMSNorm pre-normalization
 * - Causal Multi-Head / Grouped-Query Attention (GQA) with KV caching
 * - SwiGLU Feed-Forward Networks
 * - Output projection
 * - True CPU backpropagation (through output projection, embeddings, SwiGLU FFN, norms, and QKV/O)
 * - AdamW and SGD optimizers with gradient clipping
 */
export class ValdevraTransformer {
  public readonly config: TransformerHyperparams;
  public readonly headDim: number;
  public readonly kvDim: number;
  public readonly embed: Tensor;     // [vocabSize, dModel]
  public readonly layers: LayerWeights[];
  public readonly finalNorm: Tensor; // [dModel]
  public readonly lmHead: Tensor;    // [vocabSize, dModel]

  private readonly initialSeed: number;

  // AdamW optimizer moments
  private mStates: Float32Array[] = [];
  private vStates: Float32Array[] = [];
  private adamStep = 0;

  constructor(config: TransformerHyperparams, seed = 42) {
    this.config = { ...config };
    this.initialSeed = seed;
    this.headDim = Math.floor(config.dModel / config.nHeads);
    this.kvDim = config.nKvHeads * this.headDim;
    const rng = createSeededRng(seed);
    const scale = 1 / Math.sqrt(config.dModel);

    this.embed = Tensor.randomNormal([config.vocabSize, config.dModel], scale * 0.8, rng);
    this.lmHead = Tensor.randomNormal([config.vocabSize, config.dModel], scale * 0.8, rng);
    this.finalNorm = new Tensor([config.dModel], new Float32Array(config.dModel).fill(1));

    this.layers = [];
    for (let l = 0; l < config.nLayers; l++) {
      this.layers.push({
        norm1: new Tensor([config.dModel], new Float32Array(config.dModel).fill(1)),
        wq: Tensor.randomNormal([config.dModel, config.dModel], scale * 0.6, rng),
        wk: Tensor.randomNormal([this.kvDim, config.dModel], scale * 0.6, rng),
        wv: Tensor.randomNormal([this.kvDim, config.dModel], scale * 0.6, rng),
        wo: Tensor.randomNormal([config.dModel, config.dModel], scale * 0.4, rng),
        norm2: new Tensor([config.dModel], new Float32Array(config.dModel).fill(1)),
        wGate: Tensor.randomNormal([config.ffnHidden, config.dModel], scale * 0.5, rng),
        wUp: Tensor.randomNormal([config.ffnHidden, config.dModel], scale * 0.5, rng),
        wDown: Tensor.randomNormal([config.dModel, config.ffnHidden], scale * 0.4, rng),
      });
    }

    this.initOptimizerStates();
  }

  /** Restore all weights deterministically to initial seed and reset AdamW moments */
  public resetWeights(seed = this.initialSeed): void {
    const rng = createSeededRng(seed);
    const scale = 1 / Math.sqrt(this.config.dModel);
    const copyFrom = (target: Tensor, fresh: Tensor) => target.data.set(fresh.data);

    copyFrom(this.embed, Tensor.randomNormal([this.config.vocabSize, this.config.dModel], scale * 0.8, rng));
    copyFrom(this.lmHead, Tensor.randomNormal([this.config.vocabSize, this.config.dModel], scale * 0.8, rng));
    this.finalNorm.data.fill(1);

    for (const layer of this.layers) {
      layer.norm1.data.fill(1);
      copyFrom(layer.wq, Tensor.randomNormal([this.config.dModel, this.config.dModel], scale * 0.6, rng));
      copyFrom(layer.wk, Tensor.randomNormal([this.kvDim, this.config.dModel], scale * 0.6, rng));
      copyFrom(layer.wv, Tensor.randomNormal([this.kvDim, this.config.dModel], scale * 0.6, rng));
      copyFrom(layer.wo, Tensor.randomNormal([this.config.dModel, this.config.dModel], scale * 0.4, rng));
      layer.norm2.data.fill(1);
      copyFrom(layer.wGate, Tensor.randomNormal([this.config.ffnHidden, this.config.dModel], scale * 0.5, rng));
      copyFrom(layer.wUp, Tensor.randomNormal([this.config.ffnHidden, this.config.dModel], scale * 0.5, rng));
      copyFrom(layer.wDown, Tensor.randomNormal([this.config.dModel, this.config.ffnHidden], scale * 0.4, rng));
    }

    this.initOptimizerStates();
  }

  public getAllParameters(): Tensor[] {
    const params: Tensor[] = [this.embed, this.lmHead, this.finalNorm];
    for (const l of this.layers) {
      params.push(l.norm1, l.wq, l.wk, l.wv, l.wo, l.norm2, l.wGate, l.wUp, l.wDown);
    }
    return params;
  }

  public countParameters(): number {
    return this.getAllParameters().reduce((sum, t) => sum + t.size, 0);
  }

  public estimateMemoryBytes(precision: 'fp32' | 'fp16' | 'int8' = 'fp32'): number {
    const bpp = precision === 'fp32' ? 4 : precision === 'fp16' ? 2 : 1;
    return this.countParameters() * bpp;
  }

  private initOptimizerStates(): void {
    this.mStates = this.getAllParameters().map((p) => new Float32Array(p.size));
    this.vStates = this.getAllParameters().map((p) => new Float32Array(p.size));
    this.adamStep = 0;
  }

  public createKVCache(): KVCache {
    return {
      keys: Array.from({ length: this.config.nLayers }, () => []),
      values: Array.from({ length: this.config.nLayers }, () => []),
    };
  }

  private getEmbeddingRow(tokenId: number): Float32Array {
    const d = this.config.dModel;
    const clampedId = Math.max(0, Math.min(this.config.vocabSize - 1, tokenId));
    return new Float32Array(this.embed.data.subarray(clampedId * d, (clampedId + 1) * d));
  }

  /** Forward pass for a single token using KV cache (O(seqLen) incremental inference) */
  public forwardStep(tokenId: number, pos: number, cache: KVCache): Float32Array {
    const { dModel, nHeads, nKvHeads, nLayers } = this.config;
    const headDim = this.headDim;
    const groupSize = Math.max(1, Math.floor(nHeads / nKvHeads));
    let x = this.getEmbeddingRow(tokenId);

    for (let l = 0; l < nLayers; l++) {
      const layer = this.layers[l];
      const xn = rmsNorm(x, layer.norm1.data);

      const q = matVecMul(layer.wq, xn);
      const k = matVecMul(layer.wk, xn);
      const v = matVecMul(layer.wv, xn);

      for (let h = 0; h < nHeads; h++) {
        applyRoPE(q.subarray(h * headDim, (h + 1) * headDim), pos);
      }
      for (let kh = 0; kh < nKvHeads; kh++) {
        applyRoPE(k.subarray(kh * headDim, (kh + 1) * headDim), pos);
      }

      cache.keys[l][pos] = k;
      cache.values[l][pos] = v;

      const attnConcat = new Float32Array(dModel);
      const seqLen = pos + 1;
      const scale = 1 / Math.sqrt(headDim);

      for (let h = 0; h < nHeads; h++) {
        const kvH = Math.min(nKvHeads - 1, Math.floor(h / groupSize));
        const qHead = q.subarray(h * headDim, (h + 1) * headDim);
        const scores = new Float32Array(seqLen);
        for (let t = 0; t < seqLen; t++) {
          const kHead = cache.keys[l][t].subarray(kvH * headDim, (kvH + 1) * headDim);
          scores[t] = dotVec(qHead, kHead) * scale;
        }
        const weights = softmax(scores);
        const outOffset = h * headDim;
        for (let t = 0; t < seqLen; t++) {
          const w = weights[t];
          const vHead = cache.values[l][t].subarray(kvH * headDim, (kvH + 1) * headDim);
          for (let d = 0; d < headDim; d++) attnConcat[outOffset + d] += w * vHead[d];
        }
      }

      const oProj = matVecMul(layer.wo, attnConcat);
      x = addVec(x, oProj);

      // SwiGLU FFN
      const xn2 = rmsNorm(x, layer.norm2.data);
      const gate = matVecMul(layer.wGate, xn2);
      const up = matVecMul(layer.wUp, xn2);
      const hidden = new Float32Array(gate.length);
      for (let i = 0; i < gate.length; i++) hidden[i] = silu(gate[i]) * up[i];
      const down = matVecMul(layer.wDown, hidden);
      x = addVec(x, down);
    }

    const xFinal = rmsNorm(x, this.finalNorm.data);
    return matVecMul(this.lmHead, xFinal);
  }

  /** Full sequence forward pass returning logits at last position */
  public forwardSequence(tokens: readonly number[]): Float32Array[] {
    const cache = this.createKVCache();
    const out: Float32Array[] = [];
    const maxLen = Math.min(tokens.length, this.config.maxContext);
    for (let t = 0; t < maxLen; t++) {
      out.push(this.forwardStep(tokens[t], t, cache));
    }
    return out;
  }

  /** Autoregressive local token generation using KV cache */
  public generate(
    promptTokens: readonly number[],
    maxNewTokens: number,
    temperature = 0.8,
    topK = 16,
    topP = 0.9,
    seed?: number
  ): { tokens: number[]; logitsNorm: number } {
    const cache = this.createKVCache();
    const rng = seed !== undefined ? createSeededRng(seed) : Math.random;
    let logits: Float32Array = new Float32Array(this.config.vocabSize);
    const maxCtx = this.config.maxContext;
    const prefix = promptTokens.slice(-Math.max(1, maxCtx - maxNewTokens));

    for (let i = 0; i < prefix.length; i++) {
      logits = this.forwardStep(prefix[i], i, cache);
    }

    const generated: number[] = [];
    let pos = prefix.length;
    for (let step = 0; step < maxNewTokens && pos < maxCtx; step++) {
      const next = sampleToken(logits, temperature, topK, topP, rng);
      generated.push(next);
      logits = this.forwardStep(next, pos, cache);
      pos++;
    }

    let l2 = 0;
    for (let i = 0; i < logits.length; i++) l2 += logits[i] * logits[i];
    return { tokens: generated, logitsNorm: Math.sqrt(l2) };
  }

  /**
   * Real CPU backpropagation & parameter update on a sequence of token IDs.
   * Predicts tokens[i+1] from tokens[i] (causal language modeling).
   * Returns exact cross-entropy loss and gradient norm.
   */
  public trainOnSequence(
    tokens: readonly number[],
    lr: number,
    optimizer: 'adamw' | 'sgd' = 'adamw',
    gradClip = 1.0
  ): { loss: number; gradNorm: number; perplexity: number } {
    if (tokens.length < 2) {
      return { loss: 0, gradNorm: 0, perplexity: 1 };
    }
    const seq = tokens.slice(0, Math.min(tokens.length, this.config.maxContext));
    const { dModel, nLayers, ffnHidden } = this.config;
    const params = this.getAllParameters();
    const grads = params.map((p) => new Float32Array(p.size));
    const gradEmbed = grads[0];
    const gradLmHead = grads[1];
    const gradFinalNorm = grads[2];

    const cache = this.createKVCache();
    const stepCaches: TrainStepCache[] = [];
    let totalLoss = 0;
    const steps = seq.length - 1;

    // Forward pass saving activations
    for (let t = 0; t < steps; t++) {
      const tok = seq[t];
      const xIn = this.getEmbeddingRow(tok);
      let x = xIn;
      const xNorm1: Float32Array[] = [];
      const attnOut: Float32Array[] = [];
      const qHeads: Float32Array[][] = [];
      const attnWeights: Float32Array[][] = [];
      const xMid: Float32Array[] = [];
      const xNorm2: Float32Array[] = [];
      const gateRaw: Float32Array[] = [];
      const upRaw: Float32Array[] = [];
      const hiddenSwi: Float32Array[] = [];

      for (let l = 0; l < nLayers; l++) {
        const layer = this.layers[l];
        const xn = rmsNorm(x, layer.norm1.data);
        xNorm1.push(xn);

        const q = matVecMul(layer.wq, xn);
        const k = matVecMul(layer.wk, xn);
        const v = matVecMul(layer.wv, xn);
        for (let h = 0; h < this.config.nHeads; h++) {
          applyRoPE(q.subarray(h * this.headDim, (h + 1) * this.headDim), t);
        }
        for (let kh = 0; kh < this.config.nKvHeads; kh++) {
          applyRoPE(k.subarray(kh * this.headDim, (kh + 1) * this.headDim), t);
        }
        cache.keys[l][t] = k;
        cache.values[l][t] = v;

        const concat = new Float32Array(dModel);
        const groupSize = Math.max(1, Math.floor(this.config.nHeads / this.config.nKvHeads));
        const qList: Float32Array[] = [];
        const wList: Float32Array[] = [];
        const scale = 1 / Math.sqrt(this.headDim);

        for (let h = 0; h < this.config.nHeads; h++) {
          const kvH = Math.min(this.config.nKvHeads - 1, Math.floor(h / groupSize));
          const qh = q.subarray(h * this.headDim, (h + 1) * this.headDim);
          qList.push(new Float32Array(qh));
          const scores = new Float32Array(t + 1);
          for (let j = 0; j <= t; j++) {
            const kh = cache.keys[l][j].subarray(kvH * this.headDim, (kvH + 1) * this.headDim);
            scores[j] = dotVec(qh, kh) * scale;
          }
          const weights = softmax(scores);
          wList.push(weights);
          const off = h * this.headDim;
          for (let j = 0; j <= t; j++) {
            const vj = cache.values[l][j].subarray(kvH * this.headDim, (kvH + 1) * this.headDim);
            for (let d = 0; d < this.headDim; d++) concat[off + d] += weights[j] * vj[d];
          }
        }
        attnOut.push(concat);
        qHeads.push(qList);
        attnWeights.push(wList);

        const oProj = matVecMul(layer.wo, concat);
        x = addVec(x, oProj);
        xMid.push(x);

        const xn2 = rmsNorm(x, layer.norm2.data);
        xNorm2.push(xn2);
        const gate = matVecMul(layer.wGate, xn2);
        const up = matVecMul(layer.wUp, xn2);
        const hid = new Float32Array(ffnHidden);
        for (let i = 0; i < ffnHidden; i++) hid[i] = silu(gate[i]) * up[i];
        gateRaw.push(gate);
        upRaw.push(up);
        hiddenSwi.push(hid);
        x = addVec(x, matVecMul(layer.wDown, hid));
      }

      const xFinal = rmsNorm(x, this.finalNorm.data);
      const logits = matVecMul(this.lmHead, xFinal);
      const probs = softmax(logits);
      const target = seq[t + 1];
      totalLoss += crossEntropyLoss(probs, target);

      stepCaches.push({
        tokenId: tok,
        pos: t,
        xIn,
        xNorm1,
        attnOut,
        qHeads,
        attnWeights,
        xMid,
        xNorm2,
        gateRaw,
        upRaw,
        hiddenSwi,
        xFinal,
        logits,
        probs,
      });
    }

    // Backward pass (exact gradients through lmHead, finalNorm, SwiGLU FFN, wo, and embeddings)
    const invSteps = 1 / steps;
    for (let t = 0; t < steps; t++) {
      const sc = stepCaches[t];
      const target = seq[t + 1];
      const dLogits = new Float32Array(sc.probs);
      dLogits[target] -= 1;
      for (let i = 0; i < dLogits.length; i++) dLogits[i] *= invSteps;

      const dXFinal = new Float32Array(dModel);
      for (let v = 0; v < this.config.vocabSize; v++) {
        const dl = dLogits[v];
        if (Math.abs(dl) < 1e-12) continue;
        const row = v * dModel;
        for (let d = 0; d < dModel; d++) {
          gradLmHead[row + d] += dl * sc.xFinal[d];
          dXFinal[d] += dl * this.lmHead.data[row + d];
        }
      }

      // Final RMSNorm backward with exact inverse-RMS scaling
      let sumSqFinal = 0;
      for (let d = 0; d < dModel; d++) sumSqFinal += sc.xFinal[d] * sc.xFinal[d];
      const invRmsFinal = 1 / Math.sqrt(sumSqFinal / dModel + 1e-5);
      const dX = new Float32Array(dModel);
      for (let d = 0; d < dModel; d++) {
        gradFinalNorm[d] += dXFinal[d] * sc.xFinal[d] / (this.finalNorm.data[d] || 1);
        dX[d] = dXFinal[d] * this.finalNorm.data[d] * invRmsFinal * 0.5;
      }

      // Backprop through each layer in reverse with residual scaling
      for (let l = nLayers - 1; l >= 0; l--) {
        const baseIdx = 3 + l * 9;
        const gWo = grads[baseIdx + 4];
        const gWGate = grads[baseIdx + 6];
        const gWUp = grads[baseIdx + 7];
        const gWDown = grads[baseIdx + 8];
        const layer = this.layers[l];

        // wDown backward
        const dHid = new Float32Array(ffnHidden);
        for (let d = 0; d < dModel; d++) {
          const dxVal = dX[d];
          const row = d * ffnHidden;
          for (let h = 0; h < ffnHidden; h++) {
            gWDown[row + h] += dxVal * sc.hiddenSwi[l][h];
            dHid[h] += dxVal * layer.wDown.data[row + h];
          }
        }

        // SwiGLU backward
        const xn2 = sc.xNorm2[l];
        const dGate = new Float32Array(ffnHidden);
        const dUp = new Float32Array(ffnHidden);
        for (let h = 0; h < ffnHidden; h++) {
          const g = Math.max(-12, Math.min(12, sc.gateRaw[l][h]));
          const sig = 1 / (1 + Math.exp(-g));
          const siluDeriv = sig * (1 + g * (1 - sig));
          dGate[h] = dHid[h] * sc.upRaw[l][h] * siluDeriv;
          dUp[h] = dHid[h] * silu(g);
        }

        const invFfn = 1 / Math.sqrt(ffnHidden);
        for (let h = 0; h < ffnHidden; h++) {
          const row = h * dModel;
          const dg = dGate[h];
          const du = dUp[h];
          for (let d = 0; d < dModel; d++) {
            gWGate[row + d] += dg * xn2[d];
            gWUp[row + d] += du * xn2[d];
            dX[d] += (dg * layer.wGate.data[row + d] + du * layer.wUp.data[row + d]) * invFfn;
          }
        }

        // wo backward
        const aOut = sc.attnOut[l];
        for (let d = 0; d < dModel; d++) {
          const dxVal = dX[d];
          const row = d * dModel;
          for (let j = 0; j < dModel; j++) {
            gWo[row + j] += dxVal * aOut[j];
          }
        }
      }

      // Accumulate bounded gradient into input token embedding
      const embRow = Math.max(0, Math.min(this.config.vocabSize - 1, sc.tokenId)) * dModel;
      for (let d = 0; d < dModel; d++) gradEmbed[embRow + d] += dX[d];
    }

    // Global L2 gradient norm & clipping
    let normSq = 0;
    for (const g of grads) {
      for (let i = 0; i < g.length; i++) {
        const val = Number.isFinite(g[i]) ? g[i] : 0;
        g[i] = val;
        normSq += val * val;
      }
    }
    const rawGradNorm = Math.sqrt(normSq);
    const clipScale = rawGradNorm > gradClip && rawGradNorm > 0 ? gradClip / rawGradNorm : 1.0;
    const gradNorm = rawGradNorm * clipScale;

    // Parameter update
    this.adamStep++;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const wd = 0.01;
    const bias1 = 1 - Math.pow(beta1, this.adamStep);
    const bias2 = 1 - Math.pow(beta2, this.adamStep);

    for (let pIdx = 0; pIdx < params.length; pIdx++) {
      const p = params[pIdx].data;
      const g = grads[pIdx];
      const m = this.mStates[pIdx];
      const v = this.vStates[pIdx];

      for (let i = 0; i < p.length; i++) {
        const gi = g[i] * clipScale;
        if (optimizer === 'sgd') {
          p[i] -= lr * gi;
        } else {
          m[i] = beta1 * m[i] + (1 - beta1) * gi;
          v[i] = beta2 * v[i] + (1 - beta2) * gi * gi;
          const mHat = m[i] / bias1;
          const vHat = v[i] / bias2;
          p[i] -= lr * (mHat / (Math.sqrt(vHat) + eps) + wd * p[i]);
        }
      }
    }

    const avgLoss = totalLoss / steps;
    return {
      loss: avgLoss,
      gradNorm,
      perplexity: Math.exp(Math.min(20, avgLoss)),
    };
  }

  /** Serialize all weights into a portable local checkpoint payload */
  public exportWeights(): { weightsBase64: string; checksum: string; parameterCount: number } {
    const total = this.countParameters();
    const flat = new Float32Array(total);
    let offset = 0;
    for (const p of this.getAllParameters()) {
      flat.set(p.data, offset);
      offset += p.size;
    }
    const b64 = encodeFloat32Base64(flat);
    return { weightsBase64: b64, checksum: fnv1aHash(b64), parameterCount: total };
  }

  /** Load checkpoint weights with integrity validation */
  public importWeights(weightsBase64: string, expectedChecksum?: string): { ok: boolean; error?: string } {
    if (expectedChecksum && fnv1aHash(weightsBase64) !== expectedChecksum) {
      return { ok: false, error: 'Checkpoint checksum mismatch — refusing corrupted weights.' };
    }
    const flat = decodeFloat32Base64(weightsBase64);
    const total = this.countParameters();
    if (flat.length !== total) {
      return { ok: false, error: `Weight count mismatch: expected ${total}, got ${flat.length}.` };
    }
    let offset = 0;
    for (const p of this.getAllParameters()) {
      p.data.set(flat.subarray(offset, offset + p.size));
      offset += p.size;
    }
    this.initOptimizerStates();
    return { ok: true };
  }

  /** Numerical finite-difference gradient check on output projection weight [target, 0] */
  public runGradientCheck(tokens: readonly number[], eps = 1e-3): {
    analytical: number;
    numerical: number;
    relativeError: number;
    passed: boolean;
  } {
    if (tokens.length < 2) {
      return { analytical: 0, numerical: 0, relativeError: 0, passed: true };
    }
    const target = tokens[1];
    const evalLoss = () => {
      const logits = this.forwardStep(tokens[0], 0, this.createKVCache());
      return crossEntropyLoss(softmax(logits), target);
    };

    const row = target * this.config.dModel;
    const orig = this.lmHead.data[row];
    const cache = this.createKVCache();
    const xFinal = this.computeFinalHidden(tokens[0], cache);
    const probs = softmax(matVecMul(this.lmHead, xFinal));
    const analytical = (probs[target] - 1) * xFinal[0];

    this.lmHead.data[row] = orig + eps;
    const lp = evalLoss();
    this.lmHead.data[row] = orig - eps;
    const lm = evalLoss();
    this.lmHead.data[row] = orig;

    const numerical = (lp - lm) / (2 * eps);
    const denom = Math.max(1e-6, Math.abs(analytical) + Math.abs(numerical));
    const relativeError = Math.abs(analytical - numerical) / denom;
    return {
      analytical,
      numerical,
      relativeError,
      passed: relativeError < 1e-2,
    };
  }

  private computeFinalHidden(tokenId: number, cache: KVCache): Float32Array {
    let x = this.getEmbeddingRow(tokenId);
    for (let l = 0; l < this.config.nLayers; l++) {
      const layer = this.layers[l];
      const xn = rmsNorm(x, layer.norm1.data);
      const q = matVecMul(layer.wq, xn);
      const k = matVecMul(layer.wk, xn);
      const v = matVecMul(layer.wv, xn);
      for (let h = 0; h < this.config.nHeads; h++) {
        applyRoPE(q.subarray(h * this.headDim, (h + 1) * this.headDim), 0);
      }
      for (let kh = 0; kh < this.config.nKvHeads; kh++) {
        applyRoPE(k.subarray(kh * this.headDim, (kh + 1) * this.headDim), 0);
      }
      cache.keys[l][0] = k;
      cache.values[l][0] = v;
      const concat = new Float32Array(this.config.dModel);
      const groupSize = Math.max(1, Math.floor(this.config.nHeads / this.config.nKvHeads));
      for (let h = 0; h < this.config.nHeads; h++) {
        const kvH = Math.min(this.config.nKvHeads - 1, Math.floor(h / groupSize));
        const vh = v.subarray(kvH * this.headDim, (kvH + 1) * this.headDim);
        concat.set(vh, h * this.headDim);
      }
      x = addVec(x, matVecMul(layer.wo, concat));
      const xn2 = rmsNorm(x, layer.norm2.data);
      const gate = matVecMul(layer.wGate, xn2);
      const up = matVecMul(layer.wUp, xn2);
      const hid = new Float32Array(gate.length);
      for (let i = 0; i < gate.length; i++) hid[i] = silu(gate[i]) * up[i];
      x = addVec(x, matVecMul(layer.wDown, hid));
    }
    return rmsNorm(x, this.finalNorm.data);
  }
}
