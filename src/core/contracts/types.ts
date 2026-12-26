export type WorkspaceId =
  | 'chat-pro'
  | 'projects'
  | 'research'
  | 'knowledge'
  | 'reasoning'
  | 'agents'
  | 'learning'
  | 'memory'
  | 'neural'
  | 'models'
  | 'runtime'
  | 'engineering'
  | 'training'
  | 'diagnostics'
  | 'settings';

export type ModelTier = 'nano' | 'core' | 'pro';
export type PrecisionMode = 'fp32' | 'fp16' | 'int8';
export type ComputeBackend = 'cpu' | 'webgpu';
export type VerificationStatus = 'unverified' | 'generated' | 'reviewed' | 'compiled' | 'tested' | 'verified';
export type OutcomeStatus = 'success' | 'partial' | 'failure' | 'unknown';

export type KnowledgeCategory =
  | 'general'
  | 'mathematics'
  | 'science'
  | 'programming'
  | 'software-engineering'
  | 'web-development'
  | 'algorithms'
  | 'computer-science'
  | 'documentation'
  | 'procedures'
  | 'examples'
  | 'strategies'
  | 'validated-discoveries';

export type MemoryCategory =
  | 'working'
  | 'conversation'
  | 'user-approved'
  | 'project'
  | 'context'
  | 'experience'
  | 'procedural';

export type AgentRole =
  | 'research'
  | 'programming'
  | 'code-review'
  | 'debugging'
  | 'documentation'
  | 'testing'
  | 'planning'
  | 'knowledge'
  | 'learning'
  | 'verification';

export interface ModelConfig {
  id: string;
  name: string;
  tier: ModelTier;
  description: string;
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  ffnHidden: number;
  maxContext: number;
  precision: PrecisionMode;
  estimatedRamMb: number;
  recommendedBackend: ComputeBackend;
  bundledExecutable: boolean;
  license: string;
  provenance: string;
  version: string;
  parameterCount: number;
  loaded: boolean;
  checksum?: string;
}

export interface KnowledgeRecord {
  id: string;
  title: string;
  content: string;
  category: KnowledgeCategory;
  source: string;
  license: string;
  provenance: string;
  createdAt: string;
  updatedAt: string;
  version: number;
  confidence: number; // 0..1 — never presented as proof of truth
  qualityScore: number; // 0..1
  verificationStatus: VerificationStatus;
  concepts: string[];
  symbols: string[];
  relationships: string[];
  applicableContext: string;
  contentHash: string;
}

export interface KnowledgeSearchResult {
  record: KnowledgeRecord;
  score: number;
  matchedTerms: string[];
  viaGraph: boolean;
}

export interface LogicalFact {
  id: string;
  predicate: string;
  confidence: number;
  source: string;
  derived: boolean;
  derivationRule?: string;
  negated?: boolean;
}

export interface LogicalRule {
  id: string;
  name: string;
  version: number;
  conditions: string[];
  conclusion: string;
  negatesConclusion?: boolean;
  priority: number;
  description: string;
  enabled: boolean;
}

export interface Contradiction {
  factA: string;
  factB: string;
  reason: string;
}

export interface ReasoningResult {
  facts: LogicalFact[];
  derivedFacts: LogicalFact[];
  contradictions: Contradiction[];
  firedRules: string[];
  uncertainFacts: LogicalFact[];
  steps: string[];
  reproducibleHash: string;
}

export interface MemoryRecord {
  id: string;
  category: MemoryCategory;
  title: string;
  content: string;
  projectId?: string;
  conversationId?: string;
  version: number;
  createdAt: string;
  updatedAt: string;
  expiresAt?: string;
  userApproved: boolean;
  tags: string[];
}

export interface ExperienceRecord {
  id: string;
  taskDescription: string;
  taskCategory: string;
  context: string;
  strategyUsed: string;
  executionResult: string;
  verificationEvidence: string;
  outcome: OutcomeStatus;
  reusable: boolean;
  createdAt: string;
  projectId?: string;
}

export interface AgentStepLog {
  id: string;
  agent: AgentRole;
  action: string;
  summary: string;
  status: 'running' | 'completed' | 'failed' | 'skipped' | 'cancelled';
  durationMs: number;
  toolsUsed: string[];
  timestamp: string;
}

export interface AgentTaskRequest {
  objective: string;
  context?: string;
  agents?: AgentRole[];
  projectId?: string;
  maxSteps?: number;
  timeoutMs?: number;
  requirePermissionForCode?: boolean;
}

export interface AgentTaskResult {
  taskId: string;
  objective: string;
  plan: string[];
  steps: AgentStepLog[];
  finalReport: string;
  outcome: OutcomeStatus;
  verificationStatus: VerificationStatus;
  knowledgeUsed: string[];
  totalDurationMs: number;
  backend: ComputeBackend;
  cancelled: boolean;
}

export interface ProjectFile {
  id: string;
  path: string;
  language: string;
  content: string;
  updatedAt: string;
}

export interface ProjectRecord {
  id: string;
  name: string;
  description: string;
  createdAt: string;
  updatedAt: string;
  files: ProjectFile[];
  notes: string;
}

export interface ChatAttachment {
  id: string;
  name: string;
  mimeType: string;
  size: number;
  content: string;
}

export interface MessageMetadata {
  modelId: string;
  modelTier: ModelTier;
  backend: ComputeBackend;
  latencyMs: number;
  tokensGenerated: number;
  knowledgeRefs: Array<{ id: string; title: string; score: number; category: KnowledgeCategory }>;
  reasoningSummary: string[];
  agentSteps: AgentStepLog[];
  verificationStatus: VerificationStatus;
  verificationNotes: string[];
  localOnlyConfirmed: true;
  neuralSampleTokens?: string[];
  generatedCodeFiles?: Array<{ path: string; language: string; content: string }>;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  createdAt: string;
  attachments?: ChatAttachment[];
  metadata?: MessageMetadata;
}

export interface Conversation {
  id: string;
  title: string;
  projectId?: string;
  pinned?: boolean;
  createdAt: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export interface TrainingConfig {
  learningRate: number;
  epochs: number;
  batchSize: number;
  seqLen: number;
  optimizer: 'adamw' | 'sgd';
  gradClip: number;
  backend: ComputeBackend;
  datasetText: string;
  timeBudgetMs: number;
}

export interface TrainingPoint {
  step: number;
  epoch: number;
  loss: number;
  gradNorm: number;
  lr: number;
  elapsedMs: number;
  perplexity: number;
}

export interface TrainingCheckpoint {
  id: string;
  name: string;
  modelId: string;
  createdAt: string;
  step: number;
  finalLoss: number;
  parameterCount: number;
  checksum: string;
  weightsBase64: string;
}

export interface BenchmarkCase {
  id: string;
  category: 'language' | 'knowledge' | 'reasoning' | 'programming' | 'security';
  name: string;
  passed: boolean;
  score: number;
  detail: string;
  durationMs: number;
}

export interface EvaluationReport {
  id: string;
  timestamp: string;
  cases: BenchmarkCase[];
  passedCount: number;
  totalCount: number;
  averageScore: number;
  regressionDetected: boolean;
  previousScore?: number;
}

export interface LearningCandidate {
  id: string;
  mechanism: 'knowledge' | 'experience' | 'neural';
  objective: string;
  candidateContent: string;
  validatorNote: string;
  status: 'pending' | 'accepted' | 'rejected';
  score: number;
  createdAt: string;
}

export interface RuntimeCapabilities {
  platform: 'browser' | 'node';
  cpuCores: number;
  cpuCoresEstimated: boolean;
  deviceMemoryGb: number | null;
  memoryEstimated: boolean;
  webGpuSupported: boolean;
  webGpuAdapterName: string | null;
  fp16Supported: boolean;
  storageQuotaMb: number | null;
  storageUsageMb: number | null;
  recommendedTier: ModelTier;
  recommendedBackend: ComputeBackend;
  recommendedContext: number;
  recommendedPrecision: PrecisionMode;
  cpuGflopsEstimate: number | null;
  limitations: string[];
  localOnlyPolicyActive: true;
}

export interface ValdevraSettings {
  theme: 'light' | 'dark';
  activeModelId: string;
  preferredBackend: 'auto' | ComputeBackend;
  maxContextTokens: number;
  temperature: number;
  topK: number;
  topP: number;
  backgroundLearningEnabled: boolean;
  requireCodeExecutionApproval: boolean;
  sequentialAgentMode: boolean;
  maxCpuBudgetPercent: number;
  maxMemoryMb: number;
  streamSpeedMs: number;
}

export interface ChatEvent {
  type: 'status' | 'agent' | 'delta' | 'metadata' | 'done' | 'error';
  stage?: string;
  agentStep?: AgentStepLog;
  text?: string;
  metadata?: MessageMetadata;
  error?: string;
}

export interface AuditLogEntry {
  id: string;
  timestamp: string;
  subsystem: string;
  action: string;
  detail: string;
  severity: 'info' | 'warning' | 'error';
}

export interface ValdevraSnapshot {
  version: number;
  exportedAt: string;
  checksum: string;
  conversations: Conversation[];
  projects: ProjectRecord[];
  knowledge: KnowledgeRecord[];
  memories: MemoryRecord[];
  experiences: ExperienceRecord[];
  facts: LogicalFact[];
  rules: LogicalRule[];
  checkpoints: TrainingCheckpoint[];
  evaluations: EvaluationReport[];
  settings: ValdevraSettings;
}
