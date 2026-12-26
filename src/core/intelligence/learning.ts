import type { LearningCandidate, KnowledgeCategory } from '../contracts/types';
import { createId, nowIso } from '../contracts/utils';
import { KnowledgeEngine } from './knowledge';
import { MemoryEngine } from './memory';
import { VerificationEngine } from './verification';

/**
 * Learning & Self-Improvement Engine.
 * Maintains strict technical separation between:
 *  A. Knowledge Learning (adds verified records without touching weights)
 *  B. Experience Learning (analyzes outcomes without touching weights)
 *  C. Neural Training (handled separately in Training Studio via real CPU backprop)
 */
export class LearningEngine {
  private paused = false;
  private candidates: LearningCandidate[] = [];

  constructor(
    private knowledge: KnowledgeEngine,
    private memory: MemoryEngine,
    private verification: VerificationEngine
  ) {}

  public isPaused(): boolean {
    return this.paused;
  }

  public pause(): void {
    this.paused = true;
  }

  public resume(): void {
    this.paused = false;
  }

  public getCandidates(): LearningCandidate[] {
    return this.candidates.map((c) => ({ ...c }));
  }

  /** Propose and independently validate a knowledge candidate (Mechanism A) */
  public submitKnowledgeCandidate(input: {
    objective: string;
    content: string;
    category: KnowledgeCategory;
    source: string;
  }): LearningCandidate {
    const audit = this.verification.auditCode(input.content, 'candidate.md');
    const isLongEnough = input.content.trim().length >= 30;
    const hasNoHighIssues = !audit.issues.some((i) => i.severity === 'high');
    const accepted = !this.paused && isLongEnough && hasNoHighIssues;

    const candidate: LearningCandidate = {
      id: createId('lrn'),
      mechanism: 'knowledge',
      objective: input.objective.trim(),
      candidateContent: input.content.trim(),
      validatorNote: this.paused
        ? 'Learning is paused by user; candidate held pending review.'
        : !isLongEnough
        ? 'Rejected by quality gate: content too short (< 30 characters).'
        : !hasNoHighIssues
        ? `Rejected by independent safety gate: ${audit.issues[0].message}`
        : `Accepted after independent check (score ${audit.score}/100). Weights unchanged.`,
      status: this.paused ? 'pending' : accepted ? 'accepted' : 'rejected',
      score: audit.score,
      createdAt: nowIso(),
    };

    this.candidates.unshift(candidate);
    if (accepted) {
      this.knowledge.compileAndAdd({
        title: input.objective,
        content: input.content,
        category: input.category,
        source: input.source,
        provenance: 'Validated knowledge learning candidate',
        confidence: 0.78,
        verificationStatus: 'reviewed',
      });
    }
    return candidate;
  }

  public approveCandidate(id: string): boolean {
    const c = this.candidates.find((x) => x.id === id);
    if (!c || c.status !== 'pending') return false;
    const audit = this.verification.auditCode(c.candidateContent, 'candidate.md');
    if (audit.issues.some((i) => i.severity === 'high')) {
      c.status = 'rejected';
      c.validatorNote = `Rejected on review by safety gate: ${audit.issues[0].message}`;
      return false;
    }
    c.status = 'accepted';
    c.score = audit.score;
    c.validatorNote = `Manually approved after safety check (score ${audit.score}/100). Weights unchanged.`;
    this.knowledge.compileAndAdd({
      title: c.objective,
      content: c.candidateContent,
      category: 'validated-discoveries',
      source: 'Reviewed self-learning candidate',
      provenance: 'Manual approval after pause',
      confidence: 0.8,
      verificationStatus: 'reviewed',
    });
    return true;
  }

  public rejectCandidate(id: string): boolean {
    const c = this.candidates.find((x) => x.id === id);
    if (!c || c.status !== 'pending') return false;
    c.status = 'rejected';
    c.validatorNote = 'Rejected during user review.';
    return true;
  }

  /** Summarize experience learning metrics (Mechanism B) without altering weights */
  public getExperienceSummary(): {
    total: number;
    successes: number;
    failures: number;
    reusableCount: number;
    failureLessons: string[];
  } {
    const exps = this.memory.getExperiences();
    const successes = exps.filter((e) => e.outcome === 'success').length;
    const failures = exps.filter((e) => e.outcome === 'failure').length;
    const reusableCount = exps.filter((e) => e.reusable).length;
    const failureLessons = exps
      .filter((e) => e.outcome === 'failure')
      .slice(0, 5)
      .map((e) => `${e.taskDescription}: ${e.executionResult}`);
    return { total: exps.length, successes, failures, reusableCount, failureLessons };
  }
}
