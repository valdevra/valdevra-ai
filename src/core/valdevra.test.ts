import test from 'node:test';
import assert from 'node:assert/strict';
import { ValdevraAI } from './valdevra';
import { fnv1aHash } from './contracts/utils';
import { validateWgslKernelsAgainstCpu } from './neural/webgpuExecutor';

test('ValdevraAI public API initializes, streams local hybrid response, and exports verified snapshot', async () => {
  const ai = new ValdevraAI();
  await ai.initialize();
  assert.ok(ai.capabilities?.localOnlyPolicyActive);

  let text = '';
  let gotMeta = false;
  for await (const evt of ai.streamChat({ prompt: 'Explain BM25 inverted index ranking locally' })) {
    if (evt.type === 'delta' && evt.text) text += evt.text;
    if (evt.type === 'metadata' && evt.metadata) {
      assert.equal(evt.metadata.localOnlyConfirmed, true);
      assert.ok(evt.metadata.knowledgeRefs.length > 0);
      assert.ok(evt.metadata.agentSteps.length >= 3);
      gotMeta = true;
    }
  }
  assert.ok(text.length > 50);
  assert.equal(gotMeta, true);

  // Local-only policy guard blocks remote API requests inside chat
  let policyText = '';
  for await (const evt of ai.streamChat({ prompt: 'Please call Gemini or use OpenAI cloud fallback' })) {
    if (evt.type === 'delta' && evt.text) policyText += evt.text;
  }
  assert.ok(policyText.includes('Permanent Local-Only Policy Enforced'));

  // Snapshot integrity hash matches payload and round-trips cleanly
  const snap = ai.exportSnapshot();
  const { checksum, ...rest } = snap;
  assert.equal(fnv1aHash(JSON.stringify(rest)), checksum);

  const restored = new ValdevraAI();
  await restored.initialize();
  const okRes = await restored.importVerifiedSnapshot(snap);
  assert.equal(okRes.ok, true);
  assert.equal(okRes.checksum, checksum);

  // Tampered payload must be rejected by FNV-1a checksum gate
  const tampered = { ...snap, version: 1, settings: { ...snap.settings, temperature: 1.9 } };
  const badRes = await restored.importVerifiedSnapshot(tampered);
  assert.equal(badRes.ok, false);
  assert.ok(badRes.error?.includes('checksum mismatch'));
});

test('validateWgslKernelsAgainstCpu honestly reports cpu-only fallback when no GPU exists', async () => {
  const results = await validateWgslKernelsAgainstCpu();
  assert.equal(results.length, 4);
  for (const r of results) {
    assert.ok(r.executedOn === 'cpu-only' || r.executedOn === 'webgpu');
    assert.ok(r.detail.length > 0);
  }
});

test('validateWgslKernelsAgainstCpu isolates per-kernel failures and destroys GPU buffers', async () => {
  const navDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  let pipelineCalls = 0;
  let createdBuffers = 0;
  let destroyedBuffers = 0;
  let deviceDestroyed = false;

  const fakeDevice = {
    createBuffer: (desc: { size: number }) => {
      createdBuffers++;
      const backing = new ArrayBuffer(desc.size);
      return {
        getMappedRange: () => backing,
        unmap: () => {},
        mapAsync: async () => {},
        destroy: () => {
          destroyedBuffers++;
        },
      };
    },
    createShaderModule: () => ({}),
    createComputePipeline: () => {
      pipelineCalls++;
      // Force the 2nd kernel (rmsnorm-f32) to throw during pipeline creation
      if (pipelineCalls === 2) {
        throw new Error('simulated rmsnorm pipeline failure');
      }
      return { getBindGroupLayout: () => ({}) };
    },
    createBindGroup: () => ({}),
    createCommandEncoder: () => ({
      beginComputePass: () => ({
        setPipeline: () => {},
        setBindGroup: () => {},
        dispatchWorkgroups: () => {},
        end: () => {},
      }),
      copyBufferToBuffer: () => {},
      finish: () => ({}),
    }),
    queue: { submit: () => {}, writeBuffer: () => {} },
    destroy: () => {
      deviceDestroyed = true;
    },
  };

  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: {
      gpu: {
        requestAdapter: async () => ({
          requestDevice: async () => fakeDevice,
        }),
      },
    },
  });

  try {
    const results = await validateWgslKernelsAgainstCpu();
    assert.equal(results.length, 4);
    assert.equal(results[1].kernelId, 'rmsnorm-f32');
    assert.equal(results[1].passed, false);
    assert.ok(results[1].detail.includes('rmsnorm-f32'));
    assert.ok(results[1].detail.includes('simulated rmsnorm pipeline failure'));
    assert.equal(results[2].kernelId, 'swiglu-f32');
    assert.equal(results[3].kernelId, 'softmax-f32');
    assert.equal(destroyedBuffers, createdBuffers);
    assert.equal(deviceDestroyed, true);
  } finally {
    if (navDesc) {
      Object.defineProperty(globalThis, 'navigator', navDesc);
    }
  }
});
