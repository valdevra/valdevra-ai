import type { BenchmarkCase, EvaluationReport, VerificationStatus } from '../contracts/types';
import { createId, nowIso } from '../contracts/utils';
import { KnowledgeEngine } from './knowledge';
import { SymbolicReasoningEngine } from './reasoning';
import { dequantizeInt8, matmul, quantizeInt8, rmsNorm, softmax, Tensor } from '../neural/tensor';

export interface CodeAuditResult {
  issues: Array<{ severity: 'high' | 'medium' | 'low'; line: number; message: string; rule: string }>;
  status: VerificationStatus;
  score: number; // 0..100
}

/**
 * Independent Verification & Evaluation Engine.
 * Evaluates code safety, reasoning consistency, knowledge provenance,
 * numerical correctness, and regression benchmarks without trusting model self-claims.
 */
export class VerificationEngine {
  private reports: EvaluationReport[] = [];

  public getReports(): EvaluationReport[] {
    return this.reports.map((r) => ({ ...r }));
  }

  public loadReports(reports: EvaluationReport[]): void {
    this.reports = reports.map((r) => ({ ...r }));
  }

  public auditCode(code: string, filename = 'snippet.ts'): CodeAuditResult {
    const issues: CodeAuditResult['issues'] = [];
    const lines = code.split('\n');

    const rules: Array<{ pattern: RegExp; severity: 'high' | 'medium' | 'low'; rule: string; message: string }> = [
      {
        pattern: /\beval\s*\(|new\s+Function\s*\(/,
        severity: 'high',
        rule: 'no-dynamic-eval',
        message: 'Dynamic code execution detected (`eval` / `new Function`).',
      },
      {
        pattern: /dangerouslySetInnerHTML|innerHTML\s*=/,
        severity: 'high',
        rule: 'no-raw-html-injection',
        message: 'Raw HTML injection surface detected; sanitize or use safe framework bindings.',
      },
      {
        pattern: /@google\/genai|api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com/,
        severity: 'high',
        rule: 'permanent-local-only-policy',
        message: 'Prohibited remote AI inference dependency detected. Violates Valdevra local-only policy.',
      },
      {
        pattern: /sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}/,
        severity: 'high',
        rule: 'no-hardcoded-secret',
        message: 'Possible hardcoded API key or credential detected.',
      },
      {
        pattern: /:\s*any\b|\bas\s+any\b/,
        severity: 'low',
        rule: 'prefer-strict-types',
        message: 'Avoid loose `any` typing where strict contracts can be declared.',
      },
      {
        pattern: /console\.log\(/,
        severity: 'low',
        rule: 'no-debug-log',
        message: 'Debug `console.log` call present in source.',
      },
      {
        pattern: /TODO|FIXME/,
        severity: 'medium',
        rule: 'unresolved-marker',
        message: 'Unresolved TODO/FIXME marker found.',
      },
    ];

    lines.forEach((line, idx) => {
      for (const r of rules) {
        if (r.pattern.test(line)) {
          issues.push({ severity: r.severity, line: idx + 1, message: `${filename}:${idx + 1} — ${r.message}`, rule: r.rule });
        }
      }
    });

    // Basic delimiter balance check
    let braces = 0;
    let parens = 0;
    for (const ch of code) {
      if (ch === '{') braces++;
      if (ch === '}') braces--;
      if (ch === '(') parens++;
      if (ch === ')') parens--;
    }
    if (braces !== 0) {
      issues.push({ severity: 'high', line: lines.length, message: `Unbalanced curly braces (delta ${braces}).`, rule: 'syntax-balance' });
    }
    if (parens !== 0) {
      issues.push({ severity: 'high', line: lines.length, message: `Unbalanced parentheses (delta ${parens}).`, rule: 'syntax-balance' });
    }

    const penalty = issues.reduce((s, i) => s + (i.severity === 'high' ? 25 : i.severity === 'medium' ? 10 : 3), 0);
    const score = Math.max(0, 100 - penalty);
    const hasHigh = issues.some((i) => i.severity === 'high');
    const status: VerificationStatus = hasHigh ? 'unverified' : 'reviewed';
    return { issues, status, score };
  }

  /** Run fixed local benchmark suite to measure real deterministic engine correctness */
  public runBenchmarkSuite(knowledge: KnowledgeEngine, reasoning: SymbolicReasoningEngine): EvaluationReport {
    const cases: BenchmarkCase[] = [];

    // 1. Tensor matmul correctness
    const t0 = performance.now();
    const a = new Tensor([2, 3], new Float32Array([1, 2, 3, 4, 5, 6]));
    const b = new Tensor([3, 2], new Float32Array([7, 8, 9, 10, 11, 12]));
    const c = matmul(a, b);
    const matOk =
      Math.abs(c.data[0] - 58) < 1e-4 &&
      Math.abs(c.data[1] - 64) < 1e-4 &&
      Math.abs(c.data[2] - 139) < 1e-4 &&
      Math.abs(c.data[3] - 154) < 1e-4;
    cases.push({
      id: 'bench_matmul',
      category: 'programming',
      name: 'Tensor MatMul Numerical Accuracy',
      passed: matOk,
      score: matOk ? 100 : 0,
      detail: matOk ? 'Exact reference match [58, 64; 139, 154]' : `Mismatch: [${Array.from(c.data).join(', ')}]`,
      durationMs: Number((performance.now() - t0).toFixed(2)),
    });

    // 2. INT8 quantization round-trip bound
    const t1 = performance.now();
    const sample = new Tensor([4], new Float32Array([-1.0, -0.25, 0.33, 1.0]));
    const q = quantizeInt8(sample);
    const dq = dequantizeInt8(q);
    let maxErr = 0;
    for (let i = 0; i < sample.data.length; i++) maxErr = Math.max(maxErr, Math.abs(sample.data[i] - dq.data[i]));
    const qOk = maxErr <= q.scale + 1e-6;
    cases.push({
      id: 'bench_int8',
      category: 'programming',
      name: 'INT8 Symmetric Quantization Bound',
      passed: qOk,
      score: qOk ? 100 : 0,
      detail: `maxAbsError=${maxErr.toFixed(5)} (bound <= ${q.scale.toFixed(5)})`,
      durationMs: Number((performance.now() - t1).toFixed(2)),
    });

    // 3. Softmax & RMSNorm stability
    const t2 = performance.now();
    const probs = softmax(new Float32Array([1000, 1001, 1002]));
    const pSum = probs[0] + probs[1] + probs[2];
    const normed = rmsNorm(new Float32Array([3, 4]), new Float32Array([1, 1]));
    const stabOk = Math.abs(pSum - 1) < 1e-5 && Number.isFinite(normed[0]);
    cases.push({
      id: 'bench_stability',
      category: 'language',
      name: 'Softmax & RMSNorm Overflow Stability',
      passed: stabOk,
      score: stabOk ? 100 : 0,
      detail: `softmaxSum=${pSum.toFixed(6)}, rmsNorm[0]=${normed[0].toFixed(4)}`,
      durationMs: Number((performance.now() - t2).toFixed(2)),
    });

    // 4. Knowledge BM25 retrieval relevance
    const t3 = performance.now();
    const hits = knowledge.search('BM25 inverted index ranking formula', { limit: 3 });
    const kOk = hits.length > 0 && hits[0].record.title.toLowerCase().includes('bm25');
    cases.push({
      id: 'bench_bm25',
      category: 'knowledge',
      name: 'BM25 Retrieval Top-1 Relevance',
      passed: kOk,
      score: kOk ? 100 : hits.length > 0 ? 50 : 0,
      detail: hits[0] ? `Top-1: "${hits[0].record.title}" (score ${hits[0].score})` : 'No retrieval hits',
      durationMs: Number((performance.now() - t3).toFixed(2)),
    });

    // 5. Symbolic reasoning contradiction & cycle detection
    const t4 = performance.now();
    const reasonRes = reasoning.runInference([{ predicate: 'remote_inference_requested', confidence: 0.9 }]);
    const cycleRes = reasoning.resolveDependencies([['A', 'B'], ['B', 'A']]);
    const rOk = reasonRes.derivedFacts.some((f) => f.predicate === 'policy_violation_detected') && cycleRes.hasCycle;
    cases.push({
      id: 'bench_reasoning',
      category: 'reasoning',
      name: 'Rule Guard & Dependency Cycle Detection',
      passed: rOk,
      score: rOk ? 100 : 0,
      detail: rOk ? 'Detected policy violation rule and A<->B dependency cycle' : 'Failed rule or cycle check',
      durationMs: Number((performance.now() - t4).toFixed(2)),
    });

    // 6. Security local-only code audit
    const t5 = performance.now();
    const secAudit = this.auditCode('import { GoogleGenAI } from "@google/genai";', 'bad.ts');
    const secOk = secAudit.issues.some((i) => i.rule === 'permanent-local-only-policy');
    cases.push({
      id: 'bench_security',
      category: 'security',
      name: 'Local-Only Policy Violation Scanner',
      passed: secOk,
      score: secOk ? 100 : 0,
      detail: secOk ? 'Blocked simulated remote AI import cleanly' : 'Failed to flag remote AI import',
      durationMs: Number((performance.now() - t5).toFixed(2)),
    });

    const passedCount = cases.filter((x) => x.passed).length;
    const avg = Number((cases.reduce((s, x) => s + x.score, 0) / cases.length).toFixed(1));
    const prev = this.reports[0]?.averageScore;
    const report: EvaluationReport = {
      id: createId('eval'),
      timestamp: nowIso(),
      cases,
      passedCount,
      totalCount: cases.length,
      averageScore: avg,
      regressionDetected: prev !== undefined && avg < prev,
      previousScore: prev,
    };
    this.reports.unshift(report);
    return report;
  }
}
