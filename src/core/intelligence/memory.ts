import type { ExperienceRecord, MemoryCategory, MemoryRecord, OutcomeStatus } from '../contracts/types';
import { createId, nowIso } from '../contracts/utils';

const SEED_MEMORIES: Array<Omit<MemoryRecord, 'id' | 'version' | 'createdAt' | 'updatedAt'>> = [
  {
    category: 'user-approved',
    title: 'Permanent Local-Only Mandate',
    content: 'Never route prompts, code, or context to any external AI provider or cloud inference API.',
    userApproved: true,
    tags: ['policy', 'privacy', 'local-only'],
  },
  {
    category: 'procedural',
    title: 'Verification Discipline',
    content: 'Distinguish generated code from reviewed, compiled, tested, and verified code. Report failures honestly.',
    userApproved: true,
    tags: ['engineering', 'verification'],
  },
  {
    category: 'project',
    title: 'Active Workspace Architecture',
    content: 'TypeScript-native hybrid platform with 8 cooperating engines, pure CPU Transformer + WGSL kernels, and Chat Pro.',
    userApproved: true,
    tags: ['architecture', 'valdevra'],
  },
];

const SEED_EXPERIENCES: Array<Omit<ExperienceRecord, 'id' | 'createdAt'>> = [
  {
    taskDescription: 'Verify INT8 quantization error on random normal FP32 weights',
    taskCategory: 'neural-numerical',
    context: 'Tensor engine CPU reference test',
    strategyUsed: 'Per-tensor symmetric scale max(|x|)/127 with rounding clamp [-127, 127]',
    executionResult: 'Reconstructed values stayed within half-step quantization error across 100% of elements.',
    verificationEvidence: 'Automated unit test maxAbsError <= scale',
    outcome: 'success',
    reusable: true,
  },
  {
    taskDescription: 'Attempt WebGPU adapter dispatch in headless CPU-only environment',
    taskCategory: 'runtime-hardware',
    context: 'No GPU device exposed to browser runtime',
    strategyUsed: 'Called navigator.gpu.requestAdapter() before initializing WGSL pipelines',
    executionResult: 'WebGPU adapter unavailable; GPU execution path could not run directly.',
    verificationEvidence: 'probeWebGpu() returned available: false',
    outcome: 'failure',
    reusable: false,
  },
];

/**
 * Local Memory and Experience Engine.
 * Strictly separates factual/approved memory from task outcomes.
 * Failed attempts ALWAYS remain recorded as failures and are never promoted to reusable success without evidence.
 */
export class MemoryEngine {
  private memories: MemoryRecord[] = [];
  private experiences: ExperienceRecord[] = [];

  constructor(initialMemories?: MemoryRecord[], initialExperiences?: ExperienceRecord[]) {
    if (initialMemories && initialMemories.length > 0) {
      this.memories = initialMemories.map((m) => ({ ...m }));
    } else {
      const ts = nowIso();
      this.memories = SEED_MEMORIES.map((m) => ({
        ...m,
        id: createId('mem'),
        version: 1,
        createdAt: ts,
        updatedAt: ts,
      }));
    }

    if (initialExperiences && initialExperiences.length > 0) {
      this.experiences = initialExperiences.map((e) => ({ ...e }));
    } else {
      const ts = nowIso();
      this.experiences = SEED_EXPERIENCES.map((e) => ({
        ...e,
        id: createId('exp'),
        createdAt: ts,
      }));
    }
  }

  public getMemories(category?: MemoryCategory | 'all'): MemoryRecord[] {
    const now = Date.now();
    const active = this.memories.filter((m) => !m.expiresAt || new Date(m.expiresAt).getTime() > now);
    if (!category || category === 'all') return active.map((m) => ({ ...m }));
    return active.filter((m) => m.category === category).map((m) => ({ ...m }));
  }

  public getExperiences(): ExperienceRecord[] {
    return this.experiences.map((e) => ({ ...e }));
  }

  public load(memories: MemoryRecord[], experiences: ExperienceRecord[]): void {
    this.memories = memories.map((m) => ({ ...m }));
    this.experiences = experiences.map((e) => ({ ...e }));
  }

  public saveMemory(input: {
    category: MemoryCategory;
    title: string;
    content: string;
    userApproved?: boolean;
    projectId?: string;
    conversationId?: string;
    tags?: string[];
    expiresAt?: string;
  }): MemoryRecord {
    const ts = nowIso();
    const rec: MemoryRecord = {
      id: createId('mem'),
      category: input.category,
      title: input.title.trim(),
      content: input.content.trim(),
      projectId: input.projectId,
      conversationId: input.conversationId,
      version: 1,
      createdAt: ts,
      updatedAt: ts,
      expiresAt: input.expiresAt,
      userApproved: input.userApproved ?? input.category === 'user-approved',
      tags: input.tags ?? [],
    };
    this.memories.unshift(rec);
    return rec;
  }

  public deleteMemory(id: string): boolean {
    const before = this.memories.length;
    this.memories = this.memories.filter((m) => m.id !== id);
    return this.memories.length !== before;
  }

  public searchMemories(query: string, limit = 5): MemoryRecord[] {
    const q = query.trim().toLowerCase();
    if (!q) return this.getMemories().slice(0, limit);
    const terms = q.split(/\s+/).filter(Boolean);
    return this.getMemories()
      .map((m) => {
        const hay = `${m.title} ${m.content} ${m.tags.join(' ')} ${m.category}`.toLowerCase();
        const hits = terms.reduce((s, t) => s + (hay.includes(t) ? 1 : 0), 0);
        return { m, hits };
      })
      .filter((x) => x.hits > 0)
      .sort((a, b) => b.hits - a.hits)
      .slice(0, limit)
      .map((x) => x.m);
  }

  /** Record a task outcome honestly. Failed outcomes can NEVER be marked reusable. */
  public recordExperience(input: {
    taskDescription: string;
    taskCategory: string;
    context: string;
    strategyUsed: string;
    executionResult: string;
    verificationEvidence: string;
    outcome: OutcomeStatus;
    projectId?: string;
  }): ExperienceRecord {
    const hasEvidence = input.verificationEvidence.trim().length > 0;
    const reusable = input.outcome === 'success' && hasEvidence;
    const exp: ExperienceRecord = {
      id: createId('exp'),
      taskDescription: input.taskDescription.trim(),
      taskCategory: input.taskCategory,
      context: input.context,
      strategyUsed: input.strategyUsed,
      executionResult: input.executionResult,
      verificationEvidence: input.verificationEvidence,
      outcome: input.outcome,
      reusable,
      createdAt: nowIso(),
      projectId: input.projectId,
    };
    this.experiences.unshift(exp);
    return exp;
  }

  public deleteExperience(id: string): boolean {
    const before = this.experiences.length;
    this.experiences = this.experiences.filter((e) => e.id !== id);
    return this.experiences.length !== before;
  }
}
