import { useState } from 'react';
import { Pause, Play, Plus, Search, Trash2 } from 'lucide-react';
import type {
  AgentRole,
  AgentTaskResult,
  KnowledgeCategory,
  MemoryCategory,
  ProjectRecord,
} from '../core/contracts/types';
import { createId, nowIso } from '../core/contracts/utils';
import { AGENT_DEFINITIONS } from '../core/intelligence/agents';
import type { ValdevraAI } from '../core/valdevra';

/* ---------------- PROJECTS ---------------- */
export function ProjectsView({
  projects,
  onProjectsChange,
  onOpenInEngineering,
  onNotify,
}: {
  projects: ProjectRecord[];
  onProjectsChange: (next: ProjectRecord[]) => void;
  onOpenInEngineering: (projectId: string) => void;
  onNotify: (msg: string) => void;
}) {
  const [name, setName] = useState('');
  const [desc, setDesc] = useState('');
  const [editingNotesId, setEditingNotesId] = useState<string | null>(null);

  const handleCreate = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    const next: ProjectRecord = {
      id: createId('proj'),
      name: name.trim(),
      description: desc.trim() || 'Local Valdevra workspace project.',
      createdAt: nowIso(),
      updatedAt: nowIso(),
      notes: '',
      files: [],
    };
    onProjectsChange([next, ...projects]);
    setName('');
    setDesc('');
    onNotify(`Created project "${next.name}".`);
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-4 md:p-8">
      <header className="border-b border-slate-200 pb-5 dark:border-slate-800">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Projects</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Group conversations, local source files, and scoped engineering context on this device.
        </p>
      </header>

      <form onSubmit={handleCreate} className="grid grid-cols-1 gap-3 rounded-lg border border-slate-200 bg-white p-4 md:grid-cols-3 dark:border-slate-800 dark:bg-[#12161F]">
        <input
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="New project name"
          aria-label="New project name"
          className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        />
        <input
          type="text"
          value={desc}
          onChange={(e) => setDesc(e.target.value)}
          placeholder="Short description"
          aria-label="Project description"
          className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        />
        <button
          type="submit"
          className="inline-flex items-center justify-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap"
        >
          <Plus className="h-3.5 w-3.5" />
          <span>Create Project</span>
        </button>
      </form>

      <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-[#12161F]">
        {projects.map((p) => (
          <div key={p.id} className="flex flex-wrap items-center justify-between gap-4 p-4">
            <div className="min-w-0 flex-1">
              <div className="text-sm font-semibold text-slate-900 dark:text-white">{p.name}</div>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">{p.description}</p>
              <div className="mt-1 text-[11px] text-slate-400 tabular-nums">
                {p.files.length} indexed file(s) · Local storage
              </div>
              {editingNotesId === p.id && (
                <div className="mt-3">
                  <textarea
                    value={p.notes}
                    onChange={(e) => {
                      const val = e.target.value;
                      onProjectsChange(
                        projects.map((x) => (x.id === p.id ? { ...x, notes: val, updatedAt: nowIso() } : x))
                      );
                    }}
                    rows={3}
                    placeholder="Scoped local architecture notes, constraints, or TODOs..."
                    aria-label={`Project notes for ${p.name}`}
                    className="w-full rounded-md border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-800 focus:border-blue-600 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                  />
                </div>
              )}
            </div>
            <div className="flex items-center gap-2 self-start">
              <button
                type="button"
                onClick={() => setEditingNotesId(editingNotesId === p.id ? null : p.id)}
                className="rounded-md border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800 whitespace-nowrap"
              >
                {editingNotesId === p.id ? 'Hide Notes' : p.notes ? 'Notes' : 'Add Notes'}
              </button>
              <button
                type="button"
                onClick={() => onOpenInEngineering(p.id)}
                className="rounded-md border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800 whitespace-nowrap"
              >
                Inspect Files
              </button>
              {projects.length > 1 && (
                <button
                  type="button"
                  onClick={() => {
                    onProjectsChange(projects.filter((x) => x.id !== p.id));
                    onNotify(`Deleted project "${p.name}".`);
                  }}
                  aria-label={`Delete project ${p.name}`}
                  className="rounded p-1.5 text-slate-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ---------------- RESEARCH ---------------- */
export function ResearchView({
  ai,
  onMutated,
  onNotify,
}: {
  ai: ValdevraAI;
  onMutated?: () => void;
  onNotify?: (msg: string) => void;
}) {
  const [query, setQuery] = useState('transformer quantization webgpu');
  const [report, setReport] = useState<AgentTaskResult | null>(null);
  const [running, setRunning] = useState(false);

  const runResearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setRunning(true);
    const res = await ai.agents.execute({
      objective: query.trim(),
      agents: ['planning', 'research', 'knowledge', 'verification'],
    });
    setReport(res);
    setRunning(false);
  };

  const handleSaveBrief = () => {
    if (!report) return;
    const res = ai.knowledge.compileAndAdd({
      title: `Research Brief: ${query.trim()}`,
      content: `${report.finalReport}\n\nPlan:\n${report.plan.map((s, i) => `${i + 1}. ${s}`).join('\n')}`,
      category: 'validated-discoveries',
      source: 'Local Research Synthesis',
      provenance: `Agents: planning, research, knowledge, verification (${report.totalDurationMs}ms)`,
      verificationStatus: 'reviewed',
    });
    onMutated?.();
    onNotify?.(
      res.duplicate
        ? 'Identical research brief already indexed in Knowledge Base.'
        : `Saved "${res.record.title}" to Knowledge Base.`
    );
  };

  const hits = ai.knowledge.search(query, { limit: 6 });

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-4 md:p-8">
      <header className="border-b border-slate-200 pb-5 dark:border-slate-800">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Research</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Structured local synthesis combining BM25 retrieval, concept graph expansion, and deterministic planning.
        </p>
      </header>

      <form onSubmit={runResearch} className="flex flex-col gap-2 sm:flex-row">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Enter local research topic..."
          aria-label="Research query"
          className="flex-1 rounded-md border border-slate-200 bg-white px-3.5 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#12161F] dark:text-slate-100"
        />
        <button
          type="submit"
          disabled={running}
          className="rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap"
        >
          {running ? 'Running...' : 'Synthesize Locally'}
        </button>
      </form>

      {report && (
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Research Brief</h2>
            <div className="flex items-center gap-3">
              <span className="font-mono text-xs text-slate-400 tabular-nums">
                {report.verificationStatus} · {report.totalDurationMs}ms · {report.backend.toUpperCase()}
              </span>
              <button
                type="button"
                onClick={handleSaveBrief}
                className="rounded-md border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap"
              >
                Save to Knowledge Base
              </button>
            </div>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-slate-700 dark:text-slate-300">{report.finalReport}</p>
          <ol className="mt-4 list-decimal space-y-1 pl-5 text-xs text-slate-600 dark:text-slate-400">
            {report.plan.map((step, i) => <li key={i}>{step}</li>)}
          </ol>
        </div>
      )}

      <div className="space-y-3">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Matching Local Sources ({hits.length})</h2>
        <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-[#12161F]">
          {hits.map((h) => (
            <div key={h.record.id} className="p-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <span className="text-sm font-medium text-slate-900 dark:text-white">{h.record.title}</span>
                <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                  BM25 {h.score.toFixed(2)} · {h.record.category} · {h.record.verificationStatus}
                </span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">{h.record.content}</p>
              <div className="mt-2 text-[11px] text-slate-400">
                Source: {h.record.source} · License: {h.record.license} · Confidence: {Math.round(h.record.confidence * 100)}% (not proof of truth)
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ---------------- KNOWLEDGE BASE ---------------- */
export function KnowledgeView({
  ai,
  refreshKey,
  onMutated,
  onNotify,
}: {
  ai: ValdevraAI;
  refreshKey: number;
  onMutated: () => void;
  onNotify: (msg: string) => void;
}) {
  void refreshKey;
  const [search, setSearch] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<KnowledgeCategory | 'all'>('all');
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [source, setSource] = useState('Local user note');
  const [category, setCategory] = useState<KnowledgeCategory>('programming');

  const results = ai.knowledge.search(search, { limit: 30, category: categoryFilter });
  const edges = ai.knowledge.getConceptGraphEdges();

  const handleAdd = (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim()) return;
    const res = ai.knowledge.compileAndAdd({ title, content, category, source });
    if (res.duplicate) {
      onNotify('Duplicate record detected via FNV-1a content hash — skipped.');
      return;
    }
    setTitle('');
    setContent('');
    onMutated();
    onNotify(`Compiled & indexed "${res.record.title}".`);
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-4 md:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5 dark:border-slate-800">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Knowledge Base</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Local knowledge compiler with deduplication, provenance, BM25 inverted index, and concept graph links ({ai.knowledge.count()} records · {edges.length} graph edges).
          </p>
        </div>
      </header>

      <form onSubmit={handleAdd} className="space-y-3 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Compile New Knowledge Record</h2>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Record title"
            aria-label="Knowledge title"
            className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
          <select
            value={category}
            onChange={(e) => setCategory(e.target.value as KnowledgeCategory)}
            aria-label="Knowledge category"
            className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          >
            {['programming', 'software-engineering', 'web-development', 'algorithms', 'computer-science', 'mathematics', 'science', 'documentation', 'procedures', 'strategies', 'general'].map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
          <input
            type="text"
            value={source}
            onChange={(e) => setSource(e.target.value)}
            placeholder="Source / provenance"
            aria-label="Knowledge source"
            className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
        </div>
        <textarea
          value={content}
          onChange={(e) => setContent(e.target.value)}
          rows={3}
          placeholder="Knowledge content to normalize, index, and link..."
          aria-label="Knowledge content"
          className="w-full rounded-md border border-slate-200 bg-slate-50 p-3 text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        />
        <button
          type="submit"
          className="rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600 dark:hover:bg-blue-500"
        >
          Compile &amp; Index Locally
        </button>
      </form>

      {/* Interactive Local Concept Graph */}
      {edges.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Concept Graph Links</h2>
            <span className="text-[11px] text-slate-400">Click any concept node to filter BM25 results</span>
          </div>
          <div className="flex flex-wrap gap-2">
            {Array.from(new Set(edges.map((e) => e.shared))).slice(0, 14).map((concept) => {
              const degree = edges.filter((e) => e.shared === concept).length;
              const isSelected = search.trim().toLowerCase() === concept.toLowerCase();
              return (
                <button
                  key={concept}
                  type="button"
                  onClick={() => setSearch(isSelected ? '' : concept)}
                  className={`rounded-md border px-2.5 py-1 font-mono text-[11px] transition-colors tabular-nums ${
                    isSelected
                      ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950/50 dark:text-blue-300'
                      : 'border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800'
                  }`}
                >
                  {concept} <span className="text-slate-400">· {degree}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      <div className="flex flex-col gap-3 sm:flex-row">
        <label className="relative flex-1">
          <span className="sr-only">Search knowledge base</span>
          <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="BM25 search across local knowledge..."
            className="w-full rounded-md border border-slate-200 bg-white py-2 pr-3 pl-9 text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#12161F] dark:text-slate-100"
          />
        </label>
        <select
          value={categoryFilter}
          onChange={(e) => setCategoryFilter(e.target.value as KnowledgeCategory | 'all')}
          aria-label="Filter by category"
          className="rounded-md border border-slate-200 bg-white px-3 py-2 text-sm text-slate-700 dark:border-slate-700 dark:bg-[#12161F] dark:text-slate-200"
        >
          <option value="all">All categories</option>
          {['documentation', 'computer-science', 'algorithms', 'web-development', 'programming', 'software-engineering', 'procedures', 'mathematics', 'strategies'].map((c) => (
            <option key={c} value={c}>{c}</option>
          ))}
        </select>
      </div>

      <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white dark:border-slate-800 dark:bg-[#12161F]">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">
            <tr>
              <th className="px-4 py-2.5 font-medium">Title &amp; Provenance</th>
              <th className="px-4 py-2.5 font-medium">Category</th>
              <th className="px-4 py-2.5 font-medium">Status</th>
              <th className="px-4 py-2.5 text-right font-medium">Score</th>
              <th className="px-4 py-2.5 text-right font-medium">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
            {results.map(({ record, score }) => (
              <tr key={record.id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                <td className="max-w-md px-4 py-3">
                  <div className="font-medium text-slate-900 dark:text-white">{record.title}</div>
                  <div className="mt-0.5 line-clamp-2 text-[11px] text-slate-500 dark:text-slate-400">{record.content}</div>
                  <div className="mt-1 font-mono text-[10px] text-slate-400">
                    {record.source} · {record.license} · hash {record.contentHash}
                  </div>
                </td>
                <td className="px-4 py-3 text-slate-600 dark:text-slate-300 whitespace-nowrap">{record.category}</td>
                <td className="px-4 py-3 text-slate-600 dark:text-slate-300 whitespace-nowrap">{record.verificationStatus}</td>
                <td className="px-4 py-3 text-right font-mono text-slate-600 tabular-nums dark:text-slate-300">
                  {search ? score.toFixed(2) : `${Math.round(record.qualityScore * 100)}%`}
                </td>
                <td className="px-4 py-3 text-right">
                  <button
                    type="button"
                    onClick={() => {
                      ai.knowledge.remove(record.id);
                      onMutated();
                      onNotify(`Removed "${record.title}".`);
                    }}
                    aria-label={`Delete knowledge ${record.title}`}
                    className="rounded p-1 text-slate-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* ---------------- REASONING ENGINE ---------------- */
export function ReasoningView({
  ai,
  refreshKey,
  onMutated,
}: {
  ai: ValdevraAI;
  refreshKey: number;
  onMutated: () => void;
}) {
  void refreshKey;
  const [newFact, setNewFact] = useState('');
  const [newFactConf, setNewFactConf] = useState(0.9);
  const [negated, setNegated] = useState(false);
  const [depInput, setDepInput] = useState('tensor -> neural\nneural -> agents\nagents -> chat_pro');
  const [ruleName, setRuleName] = useState('');
  const [ruleConds, setRuleConds] = useState('');
  const [ruleConcl, setRuleConcl] = useState('');

  const result = ai.reasoning.runInference();
  const parsedEdges: Array<[string, string]> = depInput
    .split('\n')
    .map((l) => l.split('->').map((s) => s.trim()))
    .filter((parts) => parts.length === 2 && parts[0] && parts[1])
    .map(([a, b]) => [a, b]);
  const depResult = ai.reasoning.resolveDependencies(parsedEdges);

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-4 md:p-8">
      <header className="border-b border-slate-200 pb-5 dark:border-slate-800">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Reasoning Engine</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Deterministic forward-chaining rules, contradiction detection, uncertainty tracking, and dependency cycle resolution. Reproducible hash: <span className="font-mono">{result.reproducibleHash}</span>
        </p>
      </header>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="space-y-4">
          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Add Assertion</h2>
            <div className="mt-3 flex flex-wrap gap-2">
              <input
                type="text"
                value={newFact}
                onChange={(e) => setNewFact(e.target.value)}
                placeholder="predicate_name (e.g. code_compiled)"
                aria-label="Fact predicate"
                className="min-w-0 flex-1 rounded-md border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              />
              <input
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={newFactConf}
                onChange={(e) => setNewFactConf(Number(e.target.value))}
                aria-label="Fact confidence"
                className="w-20 rounded-md border border-slate-200 bg-slate-50 px-2 py-1.5 font-mono text-xs tabular-nums dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              />
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-400">
                <input type="checkbox" checked={negated} onChange={(e) => setNegated(e.target.checked)} />
                NOT
              </label>
              <button
                type="button"
                onClick={() => {
                  if (!newFact.trim()) return;
                  ai.reasoning.addFact(newFact, newFactConf, 'user', negated);
                  setNewFact('');
                  onMutated();
                }}
                className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600"
              >
                Assert
              </button>
            </div>

            <ul className="mt-4 divide-y divide-slate-200 text-xs dark:divide-slate-800">
              {ai.reasoning.getFacts().map((f) => (
                <li key={f.id} className="flex items-center justify-between py-2">
                  <span className="font-mono text-slate-800 dark:text-slate-200">
                    {f.negated ? '¬ ' : ''}{f.predicate}
                  </span>
                  <div className="flex items-center gap-3 text-slate-400 tabular-nums">
                    <span>conf {f.confidence.toFixed(2)}</span>
                    <button
                      type="button"
                      onClick={() => {
                        ai.reasoning.removeFact(f.id);
                        onMutated();
                      }}
                      aria-label={`Remove fact ${f.predicate}`}
                      className="hover:text-red-600"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Dependency Resolver</h2>
            <textarea
              value={depInput}
              onChange={(e) => setDepInput(e.target.value)}
              rows={4}
              aria-label="Dependency edges"
              className="mt-2 w-full rounded-md border border-slate-200 bg-slate-50 p-2.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            />
            <div className="mt-2 text-xs">
              {depResult.hasCycle ? (
                <span className="font-medium text-red-600 dark:text-red-400">
                  Cycle detected involving: {depResult.cycleNodes.join(', ')}
                </span>
              ) : (
                <span className="font-mono text-emerald-700 dark:text-emerald-400">
                  Valid topological order: {depResult.order.join(' → ')}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="space-y-4">
          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Typed Rules</h2>
            <ul className="mt-3 divide-y divide-slate-200 text-xs dark:divide-slate-800">
              {ai.reasoning.getRules().map((r) => (
                <li key={r.id} className="flex items-start justify-between gap-3 py-2.5">
                  <div>
                    <div className="font-medium text-slate-900 dark:text-white">{r.name}</div>
                    <div className="mt-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      IF {r.conditions.join(' ∧ ')} ⇒ {r.conclusion}
                    </div>
                  </div>
                  <div className="flex items-center gap-2 pt-0.5">
                    <input
                      type="checkbox"
                      checked={r.enabled}
                      onChange={() => {
                        ai.reasoning.toggleRule(r.id);
                        onMutated();
                      }}
                      aria-label={`Toggle rule ${r.name}`}
                      className="accent-blue-600"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        ai.reasoning.removeRule(r.id);
                        onMutated();
                      }}
                      aria-label={`Delete rule ${r.name}`}
                      className="text-slate-400 hover:text-red-600"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                const conds = ruleConds.split(',').map((s) => s.trim()).filter(Boolean);
                if (!ruleName.trim() || conds.length === 0 || !ruleConcl.trim()) return;
                ai.reasoning.addRule({
                  name: ruleName,
                  conditions: conds,
                  conclusion: ruleConcl,
                  description: `User rule: IF ${conds.join(' ∧ ')} ⇒ ${ruleConcl}`,
                });
                setRuleName('');
                setRuleConds('');
                setRuleConcl('');
                onMutated();
              }}
              className="mt-4 space-y-2 border-t border-slate-100 pt-4 dark:border-slate-800"
            >
              <div className="text-[11px] font-medium text-slate-600 dark:text-slate-400">Add Custom Rule</div>
              <input
                type="text"
                value={ruleName}
                onChange={(e) => setRuleName(e.target.value)}
                placeholder="Rule name (e.g. Safe Release Gate)"
                aria-label="Rule name"
                className="w-full rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
              />
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <input
                  type="text"
                  value={ruleConds}
                  onChange={(e) => setRuleConds(e.target.value)}
                  placeholder="Conditions (comma-separated)"
                  aria-label="Rule conditions"
                  className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                />
                <input
                  type="text"
                  value={ruleConcl}
                  onChange={(e) => setRuleConcl(e.target.value)}
                  placeholder="Conclusion predicate"
                  aria-label="Rule conclusion"
                  className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-mono text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                />
              </div>
              <button
                type="submit"
                className="rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600"
              >
                Add Rule
              </button>
            </form>
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Inference Output</h2>
            {result.contradictions.length > 0 && (
              <div className="mt-2 rounded border border-red-200 bg-red-50 p-3 text-xs text-red-700 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300">
                <strong>{result.contradictions.length} contradiction(s) detected:</strong>{' '}
                {result.contradictions[0].reason}
              </div>
            )}
            <ul className="mt-3 space-y-1.5 font-mono text-[11px] text-slate-600 dark:text-slate-300">
              {result.steps.map((s, i) => <li key={i}>· {s}</li>)}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ---------------- AUTONOMOUS AGENTS ---------------- */
export function AgentsView({
  ai,
  onMutated,
  onNotify,
}: {
  ai: ValdevraAI;
  onMutated: () => void;
  onNotify: (msg: string) => void;
}) {
  const [objective, setObjective] = useState('Review local TypeScript module and verify policy compliance');
  const [selectedRoles, setSelectedRoles] = useState<AgentRole[]>(['planning', 'research', 'code-review', 'verification']);
  const [running, setRunning] = useState(false);
  const [liveSteps, setLiveSteps] = useState<AgentTaskResult['steps']>([]);
  const [lastResult, setLastResult] = useState<AgentTaskResult | null>(null);

  const toggleRole = (role: AgentRole) => {
    setSelectedRoles((prev) =>
      prev.includes(role) ? prev.filter((r) => r !== role) : [...prev, role]
    );
  };

  const handleRun = async () => {
    if (!objective.trim() || selectedRoles.length === 0) return;
    setRunning(true);
    setLiveSteps([]);
    const res = await ai.agents.execute(
      { objective: objective.trim(), agents: selectedRoles },
      { onStep: (step) => setLiveSteps((prev) => [...prev, step]) }
    );
    setLastResult(res);
    setRunning(false);
    onMutated();
    onNotify(`Agent workflow finished: ${res.outcome} (${res.steps.length} steps).`);
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-4 md:p-8">
      <header className="border-b border-slate-200 pb-5 dark:border-slate-800">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Autonomous Agents</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          10 specialized local agents executing sequentially with bounded steps, permission gates, and audit logging.
        </p>
      </header>

      <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-4 dark:border-slate-800 dark:bg-[#12161F]">
        <div>
          <label htmlFor="agent-obj" className="text-xs font-medium text-slate-600 dark:text-slate-400">Task Objective</label>
          <input
            id="agent-obj"
            type="text"
            value={objective}
            onChange={(e) => setObjective(e.target.value)}
            className="mt-1 w-full rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
          />
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
          {AGENT_DEFINITIONS.map((def) => {
            const active = selectedRoles.includes(def.role);
            return (
              <button
                key={def.role}
                type="button"
                onClick={() => toggleRole(def.role)}
                className={`rounded-md border p-2.5 text-left text-xs transition-colors ${
                  active
                    ? 'border-blue-600 bg-blue-50 text-blue-900 dark:border-blue-500 dark:bg-blue-950/40 dark:text-blue-200'
                    : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400'
                }`}
              >
                <div className="font-semibold">{def.name.replace(' Agent', '')}</div>
                <div className="mt-0.5 line-clamp-2 text-[11px] opacity-80">{def.description}</div>
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={handleRun}
          disabled={running || selectedRoles.length === 0}
          className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-40 dark:bg-blue-600 dark:hover:bg-blue-500"
        >
          <Play className="h-3.5 w-3.5 fill-current" />
          <span>{running ? 'Executing...' : `Run ${selectedRoles.length} Sequential Agents`}</span>
        </button>
      </div>

      {(lastResult || liveSteps.length > 0) && (
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Execution Report</h2>
            <span className="font-mono text-xs text-slate-400 tabular-nums">
              {lastResult
                ? `${lastResult.outcome} · ${lastResult.verificationStatus} · ${lastResult.totalDurationMs}ms`
                : `running · ${liveSteps.length}/${selectedRoles.length} steps`}
            </span>
          </div>
          {lastResult && <p className="mt-2 text-sm text-slate-700 dark:text-slate-300">{lastResult.finalReport}</p>}
          {lastResult && lastResult.plan.length > 0 && (
            <div className="mt-3 border-t border-slate-100 pt-3 dark:border-slate-800">
              <div className="text-[11px] font-medium text-slate-500">Decomposed Plan</div>
              <ol className="mt-1 list-decimal space-y-0.5 pl-4 text-xs text-slate-600 dark:text-slate-400">
                {lastResult.plan.map((p, i) => <li key={i}>{p}</li>)}
              </ol>
            </div>
          )}
          <ul className="mt-4 divide-y divide-slate-200 text-xs dark:divide-slate-800">
            {(lastResult?.steps ?? liveSteps).map((s) => (
              <li key={s.id} className="py-2.5">
                <div className="flex justify-between font-medium text-slate-900 dark:text-white">
                  <span>{s.action}</span>
                  <span className="font-mono text-slate-400 tabular-nums">{s.status} · {s.durationMs}ms</span>
                </div>
                <p className="mt-0.5 text-slate-500 dark:text-slate-400">{s.summary}</p>
                {s.toolsUsed.length > 0 && (
                  <div className="mt-1 font-mono text-[10px] text-slate-400">
                    tools: {s.toolsUsed.join(' · ')}
                  </div>
                )}
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <h2 className="mb-2 text-sm font-semibold text-slate-900 dark:text-white">Local Audit Log</h2>
        {ai.agents.getAuditLog().length === 0 ? (
          <p className="text-xs text-slate-400">No agent tasks executed yet.</p>
        ) : (
          <ul className="divide-y divide-slate-100 font-mono text-[11px] dark:divide-slate-800">
            {ai.agents.getAuditLog().slice(0, 12).map((l) => (
              <li key={l.id} className="flex justify-between gap-4 py-1.5 text-slate-600 dark:text-slate-400">
                <span className="truncate">{l.action}: {l.detail}</span>
                <span className="shrink-0 tabular-nums">{new Date(l.timestamp).toLocaleTimeString()}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

/* ---------------- SELF-LEARNING ---------------- */
export function SelfLearningView({
  ai,
  refreshKey,
  onMutated,
  onNotify,
}: {
  ai: ValdevraAI;
  refreshKey: number;
  onMutated: () => void;
  onNotify: (msg: string) => void;
}) {
  void refreshKey;
  const [objective, setObjective] = useState('');
  const [content, setContent] = useState('');
  const paused = ai.learning.isPaused();
  const expSummary = ai.learning.getExperienceSummary();
  const candidates = ai.learning.getCandidates();

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!objective.trim() || !content.trim()) return;
    const c = ai.learning.submitKnowledgeCandidate({
      objective,
      content,
      category: 'validated-discoveries',
      source: 'Self-learning candidate submission',
    });
    setObjective('');
    setContent('');
    onMutated();
    onNotify(`Candidate ${c.status}: ${c.validatorNote}`);
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-4 md:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5 dark:border-slate-800">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Self-Learning</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Strictly separates Knowledge Learning, Experience Learning, and Neural Weight Training.
          </p>
        </div>
        <button
          type="button"
          onClick={() => {
            if (paused) ai.learning.resume();
            else ai.learning.pause();
            onMutated();
          }}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 whitespace-nowrap"
        >
          {paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
          <span>{paused ? 'Resume Learning' : 'Pause Learning'}</span>
        </button>
      </header>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="text-xs font-semibold text-slate-900 dark:text-white">A. Knowledge Learning</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{ai.knowledge.count()}</div>
          <p className="mt-1 text-xs text-slate-500">Indexed records (weights unchanged).</p>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="text-xs font-semibold text-slate-900 dark:text-white">B. Experience Learning</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{expSummary.reusableCount}/{expSummary.total}</div>
          <p className="mt-1 text-xs text-slate-500">Verified reusable strategies ({expSummary.failures} failure(s) preserved).</p>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="text-xs font-semibold text-slate-900 dark:text-white">C. Neural Training</div>
          <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{ai.checkpoints.length}</div>
          <p className="mt-1 text-xs text-slate-500">Saved checkpoints from real CPU backprop.</p>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="space-y-3 rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Submit Candidate for Independent Validation</h2>
        <input
          type="text"
          value={objective}
          onChange={(e) => setObjective(e.target.value)}
          placeholder="Learning objective title"
          className="w-full rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        />
        <textarea
          value={content}
          onChange={(e) => setContent(e.target.value)}
          rows={3}
          placeholder="Candidate knowledge content (checked by safety/quality validator before acceptance)..."
          className="w-full rounded-md border border-slate-200 bg-slate-50 p-3 text-sm dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        />
        <button
          type="submit"
          className="rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600"
        >
          Validate &amp; Submit
        </button>
      </form>

      {candidates.length > 0 && (
        <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-[#12161F]">
          {candidates.map((c) => (
            <div key={c.id} className="p-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 font-medium text-slate-900 dark:text-white">
                <span>{c.objective}</span>
                <div className="flex items-center gap-2">
                  <span className={c.status === 'accepted' ? 'text-emerald-600' : c.status === 'rejected' ? 'text-red-600' : 'text-amber-600'}>
                    {c.status} · {c.score}/100
                  </span>
                  {c.status === 'pending' && (
                    <>
                      <button
                        type="button"
                        onClick={() => {
                          const ok = ai.learning.approveCandidate(c.id);
                          onMutated();
                          onNotify(ok ? `Approved "${c.objective}".` : `Safety gate rejected "${c.objective}".`);
                        }}
                        className="rounded border border-emerald-200 px-2 py-0.5 text-[11px] font-medium text-emerald-700 hover:bg-emerald-50 dark:border-emerald-800 dark:text-emerald-400"
                      >
                        Approve
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          ai.learning.rejectCandidate(c.id);
                          onMutated();
                          onNotify(`Rejected "${c.objective}".`);
                        }}
                        className="rounded border border-red-200 px-2 py-0.5 text-[11px] font-medium text-red-600 hover:bg-red-50 dark:border-red-800 dark:text-red-400"
                      >
                        Reject
                      </button>
                    </>
                  )}
                </div>
              </div>
              <p className="mt-1 text-slate-500">{c.validatorNote}</p>
            </div>
          ))}
        </div>
      )}

      {expSummary.failureLessons.length > 0 && (
        <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Preserved Failure Lessons (Non-Reusable)</h2>
          <ul className="mt-2 space-y-1.5 text-xs text-slate-600 dark:text-slate-400">
            {expSummary.failureLessons.map((lesson, idx) => (
              <li key={idx}>· {lesson}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

/* ---------------- MEMORY & EXPERIENCE ---------------- */
export function MemoryView({
  ai,
  refreshKey,
  onMutated,
  onNotify,
}: {
  ai: ValdevraAI;
  refreshKey: number;
  onMutated: () => void;
  onNotify: (msg: string) => void;
}) {
  void refreshKey;
  const [catFilter, setCatFilter] = useState<MemoryCategory | 'all'>('all');
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [category, setCategory] = useState<MemoryCategory>('user-approved');
  const [memSearch, setMemSearch] = useState('');
  const q = memSearch.trim().toLowerCase();
  const memories = ai.memory
    .getMemories(catFilter)
    .filter((m) => !q || m.title.toLowerCase().includes(q) || m.content.toLowerCase().includes(q));
  const experiences = ai.memory
    .getExperiences()
    .filter(
      (e) =>
        !q ||
        e.taskDescription.toLowerCase().includes(q) ||
        e.executionResult.toLowerCase().includes(q)
    );

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim()) return;
    ai.memory.saveMemory({ category, title, content, userApproved: true });
    setTitle('');
    setContent('');
    onMutated();
    onNotify('Saved local memory record.');
  };

  const handleExportJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      memories: ai.memory.getMemories('all'),
      experiences: ai.memory.getExperiences(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `valdevra-memory-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
    onNotify(`Exported ${payload.memories.length} memories and ${payload.experiences.length} experience records.`);
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-4 md:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5 dark:border-slate-800">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Memory &amp; Experience</h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Persistent user-controlled local memory. Failed experiences remain explicitly labeled as failures.
          </p>
        </div>
        <button
          type="button"
          onClick={handleExportJson}
          className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap"
        >
          <span>Export JSON</span>
        </button>
      </header>

      <form onSubmit={handleSave} className="grid grid-cols-1 gap-3 rounded-lg border border-slate-200 bg-white p-4 md:grid-cols-4 dark:border-slate-800 dark:bg-[#12161F]">
        <input
          type="text"
          value={title}
          onChange={(e) => setTitle(e.target.value)}
          placeholder="Memory title"
          className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        />
        <select
          value={category}
          onChange={(e) => setCategory(e.target.value as MemoryCategory)}
          aria-label="Memory category"
          className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        >
          {['working', 'conversation', 'user-approved', 'project', 'context', 'experience', 'procedural'].map((c) => (
            <option key={c} value={c}>{c}</option>
          ))}
        </select>
        <input
          type="text"
          value={content}
          onChange={(e) => setContent(e.target.value)}
          placeholder="Content to remember locally..."
          className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
        />
        <button type="submit" className="rounded-md bg-slate-900 px-3 py-2 text-xs font-medium text-white dark:bg-blue-600">
          Save Memory
        </button>
      </form>

      <label className="relative block max-w-md">
        <span className="sr-only">Search memories and experiences</span>
        <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
        <input
          type="text"
          value={memSearch}
          onChange={(e) => setMemSearch(e.target.value)}
          placeholder="Filter memories and experience records..."
          className="w-full rounded-md border border-slate-200 bg-white py-1.5 pr-3 pl-8 text-xs text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-[#12161F] dark:text-slate-100"
        />
      </label>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Saved Memories ({memories.length})</h2>
            <select
              value={catFilter}
              onChange={(e) => setCatFilter(e.target.value as MemoryCategory | 'all')}
              aria-label="Filter memories"
              className="rounded border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            >
              <option value="all">All</option>
              {['working', 'conversation', 'user-approved', 'project', 'context', 'experience', 'procedural'].map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </div>
          <ul className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-[#12161F]">
            {memories.map((m) => (
              <li key={m.id} className="flex items-start justify-between gap-3 p-4 text-xs">
                <div>
                  <div className="font-medium text-slate-900 dark:text-white">{m.title}</div>
                  <p className="mt-0.5 text-slate-500 dark:text-slate-400">{m.content}</p>
                  <div className="mt-1 text-[11px] text-slate-400">{m.category} · v{m.version}</div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    ai.memory.deleteMemory(m.id);
                    onMutated();
                  }}
                  aria-label={`Delete memory ${m.title}`}
                  className="text-slate-400 hover:text-red-600"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div className="space-y-3">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Experience Records ({experiences.length})</h2>
          <ul className="divide-y divide-slate-200 rounded-lg border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-[#12161F]">
            {experiences.slice(0, 12).map((e) => (
              <li key={e.id} className="flex items-start justify-between gap-3 p-4 text-xs">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-slate-900 dark:text-white">{e.taskDescription}</span>
                    <span className={`font-mono shrink-0 ${e.outcome === 'success' ? 'text-emerald-600' : e.outcome === 'failure' ? 'text-red-600' : 'text-amber-600'}`}>
                      {e.outcome}
                    </span>
                  </div>
                  <p className="mt-1 text-slate-500 dark:text-slate-400">{e.executionResult}</p>
                  <div className="mt-1 text-[11px] text-slate-400">
                    {e.reusable ? 'Reusable strategy' : 'Non-reusable'} · Evidence: {e.verificationEvidence}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    ai.memory.deleteExperience(e.id);
                    onMutated();
                    onNotify('Removed experience record.');
                  }}
                  aria-label={`Delete experience ${e.taskDescription}`}
                  className="text-slate-400 hover:text-red-600 shrink-0"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
