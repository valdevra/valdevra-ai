import test from 'node:test';
import assert from 'node:assert/strict';
import { KnowledgeEngine } from './knowledge';
import { SymbolicReasoningEngine } from './reasoning';
import { MemoryEngine } from './memory';
import { VerificationEngine } from './verification';
import { AgentEngine } from './agents';
import { LearningEngine } from './learning';
import { SoftwareEngineeringEngine } from '../engineering/softwareEngineering';

test('knowledge compiler deduplicates and ranks via BM25', () => {
  const kb = new KnowledgeEngine();
  const first = kb.compileAndAdd({
    title: 'Zig Allocator Safety Pattern',
    content: 'Explicit allocators make memory lifetime visible and testable without hidden heap allocations.',
    category: 'programming',
    source: 'Test note',
  });
  assert.equal(first.added, true);
  assert.equal(first.duplicate, false);

  const dup = kb.compileAndAdd({
    title: 'Zig Allocator Safety Pattern',
    content: 'Explicit allocators make memory lifetime visible and testable without hidden heap allocations.',
    category: 'programming',
    source: 'Test note',
  });
  assert.equal(dup.added, false);
  assert.equal(dup.duplicate, true);

  const hits = kb.search('BM25 inverted index ranking');
  assert.ok(hits.length > 0);
  assert.ok(hits[0].record.title.toLowerCase().includes('bm25'));
});

test('symbolic reasoning detects contradictions, fires rules, and detects dependency cycles', () => {
  const r = new SymbolicReasoningEngine();
  const res = r.runInference([
    { predicate: 'remote_inference_requested', confidence: 0.9 },
  ]);
  assert.ok(res.derivedFacts.some((f) => f.predicate === 'policy_violation_detected'));

  r.addFact('gpu_verified', 0.9, 'test', false);
  r.addFact('gpu_verified', 0.8, 'audit', true);
  const conRes = r.runInference();
  assert.ok(conRes.contradictions.length >= 1);

  const dag = r.resolveDependencies([['core', 'ui'], ['neural', 'core']]);
  assert.equal(dag.hasCycle, false);
  assert.ok(dag.order.indexOf('neural') < dag.order.indexOf('core'));

  const cyc = r.resolveDependencies([['a', 'b'], ['b', 'a']]);
  assert.equal(cyc.hasCycle, true);
});

test('memory preserves failed experiences as non-reusable', () => {
  const mem = new MemoryEngine();
  const failed = mem.recordExperience({
    taskDescription: 'Unverified optimization patch',
    taskCategory: 'coding',
    context: 'test',
    strategyUsed: 'manual edit',
    executionResult: 'Unit test failed with mismatch',
    verificationEvidence: 'assertion error',
    outcome: 'failure',
  });
  assert.equal(failed.outcome, 'failure');
  assert.equal(failed.reusable, false);
});

test('verification, agents, learning safety gates, and software engineering engine work end-to-end', async () => {
  const kb = new KnowledgeEngine();
  const reasoning = new SymbolicReasoningEngine();
  const mem = new MemoryEngine();
  const ver = new VerificationEngine();
  const agents = new AgentEngine(kb, reasoning, mem, ver);
  const learning = new LearningEngine(kb, mem, ver);
  const eng = new SoftwareEngineeringEngine(ver);

  const bench = ver.runBenchmarkSuite(kb, reasoning);
  assert.equal(bench.passedCount, bench.totalCount, `Expected all benchmarks to pass: ${JSON.stringify(bench.cases)}`);

  const task = await agents.execute({
    objective: 'Inspect TypeScript local architecture and verify policy',
    agents: ['planning', 'research', 'verification'],
  });
  assert.equal(task.outcome, 'success');
  assert.equal(task.steps.length, 3);

  const rejected = learning.submitKnowledgeCandidate({
    objective: 'Unsafe snippet',
    content: 'Use eval("danger") to execute user strings in browser runtime for quick scripting.',
    category: 'programming',
    source: 'untrusted',
  });
  assert.equal(rejected.status, 'rejected');

  const analysis = eng.analyzeFiles([
    {
      id: 'f1',
      path: 'src/demo.ts',
      language: 'typescript',
      content: 'import { foo } from "./foo";\nexport function greet(name: string) { return name; }\n',
      updatedAt: new Date().toISOString(),
    },
  ]);
  assert.equal(analysis.symbols.length, 1);
  assert.equal(analysis.symbols[0].name, 'greet');
  assert.equal(analysis.verificationStatus, 'reviewed');

  const diff = eng.generateDiff('const a = 1;\n', 'const a = 2;\n');
  assert.ok(diff.some((d) => d.type === 'remove') && diff.some((d) => d.type === 'add'));
});
