import test from 'node:test';
import assert from 'node:assert/strict';
import {
  applyRoPE,
  dequantizeInt8,
  matmul,
  quantizeInt8,
  rmsNorm,
  softmax,
  swiGLU,
  Tensor,
} from './tensor';
import { ValdevraTokenizer } from './tokenizer';
import { ValdevraTransformer } from './transformer';

test('tensor matmul produces exact reference values', () => {
  const a = new Tensor([2, 3], new Float32Array([1, 2, 3, 4, 5, 6]));
  const b = new Tensor([3, 2], new Float32Array([7, 8, 9, 10, 11, 12]));
  const c = matmul(a, b);
  assert.deepEqual(c.shape, [2, 2]);
  assert.deepEqual(Array.from(c.data), [58, 64, 139, 154]);
});

test('INT8 symmetric quantization round-trip stays within error bound', () => {
  const t = new Tensor([6], new Float32Array([-2.5, -1.0, -0.1, 0, 0.77, 2.5]));
  const q = quantizeInt8(t);
  const dq = dequantizeInt8(q);
  for (let i = 0; i < t.data.length; i++) {
    assert.ok(Math.abs(t.data[i] - dq.data[i]) <= q.scale + 1e-6);
  }
});

test('RMSNorm, RoPE, SwiGLU, and softmax remain numerically stable', () => {
  const norm = rmsNorm(new Float32Array([3, 4]), new Float32Array([1, 1]));
  const expectedRms = Math.sqrt((9 + 16) / 2);
  assert.ok(Math.abs(norm[0] - 3 / expectedRms) < 1e-4);

  const vec = new Float32Array([1, 0, 0, 1]);
  applyRoPE(vec, 2);
  const lenAfter = Math.sqrt(vec[0] ** 2 + vec[1] ** 2);
  assert.ok(Math.abs(lenAfter - 1) < 1e-5, 'RoPE preserves vector norm');

  const sw = swiGLU(new Float32Array([0, 1]), new Float32Array([2, 2]));
  assert.equal(sw[0], 0);
  assert.ok(sw[1] > 1.4 && sw[1] < 1.5);

  const probs = softmax(new Float32Array([1000, 1001, 1002]));
  const sum = probs.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-5);
});

test('tokenizer round-trips arbitrary TypeScript text losslessly', () => {
  const tok = new ValdevraTokenizer('const x = 42; function add(a: number, b: number) { return a + b; }');
  const sample = 'function test(val: number): boolean { return val > 0; }\n';
  const ids = tok.encode(sample, true, true);
  assert.equal(ids[0], tok.bosId);
  assert.equal(ids[ids.length - 1], tok.eosId);
  assert.equal(tok.decode(ids), sample);
});

test('Transformer KV-cache step pass matches full sequence forward pass', () => {
  const model = new ValdevraTransformer(
    { vocabSize: 64, dModel: 16, nLayers: 2, nHeads: 4, nKvHeads: 2, ffnHidden: 32, maxContext: 32 },
    123
  );
  const tokens = [1, 5, 12, 7];
  const full = model.forwardSequence(tokens);
  const cache = model.createKVCache();
  let last: Float32Array = new Float32Array(64);
  for (let i = 0; i < tokens.length; i++) {
    last = model.forwardStep(tokens[i], i, cache);
  }
  for (let i = 0; i < last.length; i++) {
    assert.ok(Math.abs(last[i] - full[full.length - 1][i]) < 1e-5);
  }
});

test('CPU backpropagation with AdamW genuinely reduces training loss and passes gradient check', () => {
  const model = new ValdevraTransformer(
    { vocabSize: 32, dModel: 16, nLayers: 1, nHeads: 2, nKvHeads: 2, ffnHidden: 32, maxContext: 16 },
    7
  );
  const seq = [1, 4, 8, 12, 16, 4, 8];
  const initialChecksum = model.exportWeights().checksum;
  const gradCheck = model.runGradientCheck(seq);
  assert.ok(gradCheck.passed, `Gradient check failed: relErr=${gradCheck.relativeError}`);

  const before = model.trainOnSequence(seq, 0.03, 'adamw');
  let after = before;
  for (let i = 0; i < 18; i++) {
    after = model.trainOnSequence(seq, 0.03, 'adamw');
  }
  assert.ok(after.loss < before.loss, `Expected loss to decrease (${before.loss} -> ${after.loss})`);

  // Checkpoint round-trip integrity check
  const exported = model.exportWeights();
  assert.notEqual(exported.checksum, initialChecksum);
  const clone = new ValdevraTransformer(model.config, 999);
  const bad = clone.importWeights(exported.weightsBase64, '00000000');
  assert.equal(bad.ok, false);
  const good = clone.importWeights(exported.weightsBase64, exported.checksum);
  assert.equal(good.ok, true);

  // Deterministic reset restores exact initial weights and clears optimizer state
  model.resetWeights();
  assert.equal(model.exportWeights().checksum, initialChecksum);
});
