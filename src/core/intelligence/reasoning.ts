import type { Contradiction, LogicalFact, LogicalRule, ReasoningResult } from '../contracts/types';
import { createId, fnv1aHash } from '../contracts/utils';

export const SEED_FACTS: LogicalFact[] = [
  { id: 'fact_1', predicate: 'local_only_policy_enabled', confidence: 1.0, source: 'system_policy', derived: false },
  { id: 'fact_2', predicate: 'cpu_backend_available', confidence: 1.0, source: 'runtime_probe', derived: false },
  { id: 'fact_3', predicate: 'remote_inference_requested', confidence: 0.0, source: 'audit', derived: false, negated: true },
  { id: 'fact_4', predicate: 'code_has_tests', confidence: 0.72, source: 'user_workspace', derived: false },
  { id: 'fact_5', predicate: 'uncertainty_present', confidence: 0.55, source: 'heuristic', derived: false },
];

export const SEED_RULES: LogicalRule[] = [
  {
    id: 'rule_offline_ready',
    name: 'Offline Readiness Rule',
    version: 1,
    conditions: ['local_only_policy_enabled', 'cpu_backend_available'],
    conclusion: 'offline_inference_operational',
    priority: 10,
    description: 'If local-only policy is active and CPU backend is available, offline inference is guaranteed operational.',
    enabled: true,
  },
  {
    id: 'rule_policy_violation',
    name: 'Local-Only Policy Guard',
    version: 1,
    conditions: ['local_only_policy_enabled', 'remote_inference_requested'],
    conclusion: 'policy_violation_detected',
    priority: 20,
    description: 'Flags any attempt to invoke remote inference while the permanent local-only policy is active.',
    enabled: true,
  },
  {
    id: 'rule_adaptive_low_resource',
    name: 'Low-Resource Fallback Rule',
    version: 1,
    conditions: ['cpu_backend_available', 'low_memory_pressure'],
    conclusion: 'select_nano_int8_sequential',
    priority: 8,
    description: 'Under memory pressure on CPU, switch to Nano profile, INT8 precision, and sequential agent execution.',
    enabled: true,
  },
  {
    id: 'rule_preserve_uncertainty',
    name: 'Epistemic Caution Rule',
    version: 1,
    conditions: ['uncertainty_present'],
    conclusion: 'report_evidence_uncertainty',
    priority: 6,
    description: 'When evidence confidence is limited, explicitly report uncertainty instead of claiming proof.',
    enabled: true,
  },
  {
    id: 'rule_verification_gate',
    name: 'Code Verification Gate',
    version: 1,
    conditions: ['code_compiled', 'code_has_tests'],
    conclusion: 'eligible_for_verified_status',
    priority: 7,
    description: 'Generated code only reaches verified status after compilation and passing tests.',
    enabled: true,
  },
  {
    id: 'rule_gpu_accel',
    name: 'WebGPU Validation Rule',
    version: 1,
    conditions: ['webgpu_available', 'cpu_backend_available'],
    conclusion: 'validate_wgsl_against_cpu',
    priority: 9,
    description: 'Require numerical equivalence check against CPU reference before trusting WebGPU kernels.',
    enabled: true,
  },
];

/**
 * Deterministic Symbolic Reasoning Engine.
 * Supports:
 * - Forward-chaining rule inference
 * - Explicit contradiction detection (P and ¬P)
 * - Uncertainty tracking (confidence < 0.75)
 * - Dependency resolution via topological sort + cycle detection
 * - Deterministic goal decomposition
 */
export class SymbolicReasoningEngine {
  private facts: LogicalFact[] = [];
  private rules: LogicalRule[] = [];

  constructor(initialFacts?: LogicalFact[], initialRules?: LogicalRule[]) {
    this.facts = (initialFacts ?? SEED_FACTS).map((f) => ({ ...f }));
    this.rules = (initialRules ?? SEED_RULES).map((r) => ({ ...r }));
  }

  public getFacts(): LogicalFact[] {
    return this.facts.map((f) => ({ ...f }));
  }

  public getRules(): LogicalRule[] {
    return this.rules.map((r) => ({ ...r }));
  }

  public load(facts: LogicalFact[], rules: LogicalRule[]): void {
    this.facts = facts.map((f) => ({ ...f }));
    this.rules = rules.map((r) => ({ ...r }));
  }

  public addFact(predicate: string, confidence = 0.9, source = 'user', negated = false): LogicalFact {
    const clean = predicate.trim().toLowerCase().replace(/\s+/g, '_');
    const fact: LogicalFact = {
      id: createId('fact'),
      predicate: clean,
      confidence: Math.max(0, Math.min(1, confidence)),
      source,
      derived: false,
      negated,
    };
    this.facts.push(fact);
    return fact;
  }

  public removeFact(id: string): void {
    this.facts = this.facts.filter((f) => f.id !== id);
  }

  public addRule(input: {
    name: string;
    conditions: string[];
    conclusion: string;
    description: string;
    priority?: number;
    negatesConclusion?: boolean;
  }): LogicalRule {
    const rule: LogicalRule = {
      id: createId('rule'),
      name: input.name.trim(),
      version: 1,
      conditions: input.conditions.map((c) => c.trim().toLowerCase().replace(/\s+/g, '_')).filter(Boolean),
      conclusion: input.conclusion.trim().toLowerCase().replace(/\s+/g, '_'),
      priority: input.priority ?? 5,
      description: input.description.trim(),
      enabled: true,
      negatesConclusion: input.negatesConclusion,
    };
    this.rules.push(rule);
    return rule;
  }

  public toggleRule(id: string): void {
    const r = this.rules.find((x) => x.id === id);
    if (r) r.enabled = !r.enabled;
  }

  public removeRule(id: string): void {
    this.rules = this.rules.filter((x) => x.id !== id);
  }

  public runInference(extraFacts: Array<{ predicate: string; confidence: number; negated?: boolean }> = []): ReasoningResult {
    const working: LogicalFact[] = [
      ...this.facts.map((f) => ({ ...f })),
      ...extraFacts.map((ef) => ({
        id: createId('tmp'),
        predicate: ef.predicate.trim().toLowerCase().replace(/\s+/g, '_'),
        confidence: ef.confidence,
        source: 'query_context',
        derived: false,
        negated: ef.negated,
      })),
    ];

    const derivedFacts: LogicalFact[] = [];
    const firedRules: string[] = [];
    const steps: string[] = [];

    const activeRules = [...this.rules].filter((r) => r.enabled).sort((a, b) => b.priority - a.priority);
    let changed = true;
    let iterations = 0;

    while (changed && iterations < 12) {
      changed = false;
      iterations++;

      for (const rule of activeRules) {
        if (firedRules.includes(rule.id)) continue;
        const matched = rule.conditions.map((cond) =>
          working.find((f) => f.predicate === cond && !f.negated)
        );
        if (matched.every(Boolean)) {
          const minConf = Math.min(...(matched as LogicalFact[]).map((f) => f.confidence));
          const exists = working.some(
            (f) => f.predicate === rule.conclusion && Boolean(f.negated) === Boolean(rule.negatesConclusion)
          );
          if (!exists) {
            const newFact: LogicalFact = {
              id: createId('drv'),
              predicate: rule.conclusion,
              confidence: Number((minConf * 0.96).toFixed(3)),
              source: `rule:${rule.name}`,
              derived: true,
              derivationRule: rule.id,
              negated: rule.negatesConclusion,
            };
            working.push(newFact);
            derivedFacts.push(newFact);
            firedRules.push(rule.id);
            steps.push(
              `Fired "${rule.name}": [${rule.conditions.join(' AND ')}] => ${rule.negatesConclusion ? 'NOT ' : ''}${rule.conclusion} (conf ${newFact.confidence})`
            );
            changed = true;
          }
        }
      }
    }

    // Detect contradictions (both P and NOT P asserted with positive confidence)
    const contradictions: Contradiction[] = [];
    const posMap = new Map<string, LogicalFact>();
    const negMap = new Map<string, LogicalFact>();
    for (const f of working) {
      if (f.confidence <= 0.05) continue;
      if (f.negated) negMap.set(f.predicate, f);
      else posMap.set(f.predicate, f);
    }
    for (const [pred, pf] of posMap.entries()) {
      const nf = negMap.get(pred);
      if (nf) {
        contradictions.push({
          factA: `${pred} (${pf.source}, conf ${pf.confidence})`,
          factB: `NOT ${pred} (${nf.source}, conf ${nf.confidence})`,
          reason: `Mutually exclusive assertions detected for predicate "${pred}".`,
        });
        steps.push(`Contradiction detected on "${pred}" between ${pf.source} and ${nf.source}.`);
      }
    }

    const uncertainFacts = working.filter((f) => !f.negated && f.confidence > 0 && f.confidence < 0.75);
    const reproducibleHash = fnv1aHash(
      JSON.stringify({
        facts: working.map((f) => `${f.negated ? '!' : ''}${f.predicate}:${f.confidence}`).sort(),
        firedRules: [...firedRules].sort(),
      })
    );

    return {
      facts: working,
      derivedFacts,
      contradictions,
      firedRules,
      uncertainFacts,
      steps: steps.length > 0 ? steps : ['No new rule deductions triggered from current fact base.'],
      reproducibleHash,
    };
  }

  /** Topological dependency resolution with cycle detection */
  public resolveDependencies(edges: Array<[string, string]>): {
    order: string[];
    hasCycle: boolean;
    cycleNodes: string[];
  } {
    const nodes = new Set<string>();
    const adj = new Map<string, string[]>();
    const inDeg = new Map<string, number>();

    for (const [from, to] of edges) {
      nodes.add(from);
      nodes.add(to);
      if (!adj.has(from)) adj.set(from, []);
      adj.get(from)!.push(to);
      inDeg.set(to, (inDeg.get(to) ?? 0) + 1);
      if (!inDeg.has(from)) inDeg.set(from, 0);
    }

    const queue = Array.from(nodes).filter((n) => (inDeg.get(n) ?? 0) === 0).sort();
    const order: string[] = [];

    while (queue.length > 0) {
      const curr = queue.shift()!;
      order.push(curr);
      for (const nxt of adj.get(curr) ?? []) {
        const d = (inDeg.get(nxt) ?? 0) - 1;
        inDeg.set(nxt, d);
        if (d === 0) queue.push(nxt);
      }
      queue.sort();
    }

    const hasCycle = order.length !== nodes.size;
    const cycleNodes = hasCycle ? Array.from(nodes).filter((n) => !order.includes(n)) : [];
    return { order, hasCycle, cycleNodes };
  }

  /** Deterministic goal decomposition based on task intent */
  public decomposeGoal(goal: string): string[] {
    const lower = goal.toLowerCase();
    if (lower.includes('debug') || lower.includes('fix') || lower.includes('error') || lower.includes('bug')) {
      return [
        'Collect error evidence, stack trace, and affected modules',
        'Retrieve relevant local programming and debugging knowledge',
        'Form falsifiable root-cause hypotheses via symbolic analysis',
        'Generate minimal targeted repair diff',
        'Run static checks, tests, and independent verification gate',
      ];
    }
    if (lower.includes('train') || lower.includes('fine-tune') || lower.includes('loss') || lower.includes('model')) {
      return [
        'Validate local hardware resources and precision constraints',
        'Prepare and tokenize local training corpus',
        'Execute finite-difference gradient check on reference path',
        'Run bounded CPU/WebGPU optimization loop with checkpointing',
        'Evaluate loss curve and compare against baseline benchmark',
      ];
    }
    if (lower.includes('build') || lower.includes('implement') || lower.includes('create') || lower.includes('code') || lower.includes('architect')) {
      return [
        'Analyze functional requirements and module boundaries',
        'Retrieve architecture and TypeScript engineering patterns',
        'Generate typed contracts and decoupled core implementation',
        'Perform static security and maintainability review',
        'Produce verification plan and unit test assertions',
      ];
    }
    return [
      'Parse objective and extract domain concepts',
      'Retrieve matching verified records from local knowledge base',
      'Evaluate constraints and contradictions in symbolic engine',
      'Synthesize concise local response with explicit uncertainty notes',
      'Record outcome in experience memory for future reuse',
    ];
  }
}
