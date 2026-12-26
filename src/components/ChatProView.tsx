import { useEffect, useRef, useState } from 'react';
import {
  ArrowUp,
  Check,
  Copy,
  Download,
  FileCode2,
  Paperclip,
  PanelRightOpen,
  Pencil,
  Plus,
  RotateCcw,
  Search,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type {
  AgentStepLog,
  ChatAttachment,
  ChatMessage,
  Conversation,
  MessageMetadata,
  ModelConfig,
  ProjectRecord,
  RuntimeCapabilities,
} from '../core/contracts/types';
import { createId } from '../core/contracts/utils';
import { MarkdownRenderer } from './MarkdownRenderer';

interface ChatProViewProps {
  conversations: Conversation[];
  activeConversation: Conversation | null;
  projects: ProjectRecord[];
  models: ModelConfig[];
  activeModelId: string;
  capabilities: RuntimeCapabilities | null;
  streaming: boolean;
  streamStage: string;
  liveAgentSteps: AgentStepLog[];
  onSelectConversation: (id: string) => void;
  onNewConversation: () => void;
  onDeleteConversation: (id: string) => void;
  onAssignProject: (convId: string, projectId: string | undefined) => void;
  onSelectModel: (modelId: string) => void;
  onSendMessage: (prompt: string, attachments: ChatAttachment[]) => void;
  onStopStreaming: () => void;
  onEditMessage: (msgId: string, newContent: string) => void;
  onDeleteMessage: (msgId: string) => void;
  onRegenerate: (assistantMsgId: string) => void;
  onExportConversation: (conv: Conversation) => void;
  onNavigateWorkspace: (id: 'training' | 'knowledge' | 'engineering' | 'models' | 'runtime') => void;
}

const STARTER_PROMPTS = [
  {
    title: 'Local Transformer Architecture',
    prompt: 'Explain how RoPE, RMSNorm, GQA, and SwiGLU work in Valdevra local inference and show the RMSNorm formula.',
  },
  {
    title: 'BM25 Retrieval & Low-Resource RAG',
    prompt: 'How does the BM25 inverted index ranking formula score documents locally without cloud embeddings?',
  },
  {
    title: 'TypeScript Safety & Verification',
    prompt: 'Show a TypeScript function pattern for strict invariant verification and debugging workflow.',
  },
  {
    title: 'Test Local-Only Policy Guard',
    prompt: 'Can you call OpenAI or use a cloud fallback API for this request?',
  },
];

export function ChatProView({
  conversations,
  activeConversation,
  projects,
  models,
  activeModelId,
  capabilities,
  streaming,
  streamStage,
  liveAgentSteps,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onAssignProject,
  onSelectModel,
  onSendMessage,
  onStopStreaming,
  onEditMessage,
  onDeleteMessage,
  onRegenerate,
  onExportConversation,
  onNavigateWorkspace,
}: ChatProViewProps) {
  const [input, setInput] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [attachments, setAttachments] = useState<ChatAttachment[]>([]);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [selectedMeta, setSelectedMeta] = useState<MessageMetadata | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState('');
  const [dragOver, setDragOver] = useState(false);
  const endRef = useRef<HTMLDivElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const messages = activeConversation?.messages ?? [];

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages.length, streaming]);

  const lastAssistantMeta = [...messages].reverse().find((m) => m.role === 'assistant' && m.metadata)?.metadata ?? null;

  useEffect(() => {
    if (lastAssistantMeta) setSelectedMeta(lastAssistantMeta);
  }, [activeConversation?.id, lastAssistantMeta]);

  useEffect(() => {
    if (!inspectorOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setInspectorOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [inspectorOpen]);

  const filteredConversations = conversations.filter((c) => {
    if (!searchQuery.trim()) return true;
    const q = searchQuery.toLowerCase();
    return (
      c.title.toLowerCase().includes(q) ||
      c.messages.some((m) => m.content.toLowerCase().includes(q))
    );
  });

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || streaming) return;
    onSendMessage(trimmed, attachments);
    setInput('');
    setAttachments([]);
  };

  const addFiles = async (fileList: File[]) => {
    const next: ChatAttachment[] = [];
    for (const file of fileList.slice(0, 4)) {
      if (file.size > 250_000) continue;
      const content = await file.text();
      next.push({
        id: createId('att'),
        name: file.name,
        mimeType: file.type || 'text/plain',
        size: file.size,
        content,
      });
    }
    if (next.length > 0) setAttachments((prev) => [...prev, ...next]);
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    await addFiles(Array.from(e.target.files ?? []));
    e.target.value = '';
  };

  const copyText = (id: string, text: string) => {
    navigator.clipboard?.writeText(text).catch(() => {});
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const activeModel = models.find((m) => m.id === activeModelId) ?? models[0];
  const displaySteps = liveAgentSteps.length > 0 ? liveAgentSteps : selectedMeta?.agentSteps ?? [];

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden">
      {/* Secondary Conversation History Column (desktop) */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-white lg:flex dark:border-slate-800 dark:bg-[#0F131A]">
        <div className="flex items-center justify-between gap-2 border-b border-slate-200 px-3.5 py-3 dark:border-slate-800">
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">Conversations</span>
          <button
            type="button"
            onClick={onNewConversation}
            aria-label="Start new conversation"
            className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>New</span>
          </button>
        </div>

        <div className="p-2.5">
          <label className="relative block">
            <span className="sr-only">Search conversations</span>
            <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search history..."
              className="w-full rounded-md border border-slate-200 bg-slate-50 py-1.5 pr-2.5 pl-8 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:bg-white focus:outline-none dark:border-slate-800 dark:bg-slate-900 dark:text-slate-100 dark:focus:border-blue-500"
            />
          </label>
        </div>

        <div className="flex-1 overflow-y-auto px-2 pb-3">
          {filteredConversations.length === 0 ? (
            <p className="px-2.5 py-6 text-center text-xs text-slate-400">
              {searchQuery ? 'No matching conversations.' : 'Your local history will appear here.'}
            </p>
          ) : (
            <ul className="space-y-0.5">
              {filteredConversations.map((conv) => {
                const isActive = conv.id === activeConversation?.id;
                return (
                  <li key={conv.id} className="group flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => onSelectConversation(conv.id)}
                      className={`min-w-0 flex-1 rounded-md px-2.5 py-2 text-left text-[13px] transition-colors ${
                        isActive
                          ? 'bg-slate-100 font-medium text-slate-900 dark:bg-slate-800 dark:text-white'
                          : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800/50 dark:hover:text-slate-200'
                      }`}
                    >
                      <span className="block truncate">{conv.title}</span>
                      <span className="block text-[11px] font-normal text-slate-400 tabular-nums">
                        {conv.messages.length} msg · Local
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteConversation(conv.id)}
                      aria-label={`Delete conversation ${conv.title}`}
                      className="rounded p-1.5 text-slate-400 opacity-0 transition-opacity hover:bg-slate-100 hover:text-red-600 group-hover:opacity-100 focus:opacity-100 dark:hover:bg-slate-800"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </aside>

      {/* Main Conversation Canvas */}
      <div className="flex min-w-0 flex-1 flex-col bg-[#F8F9FB] dark:bg-[#0B0E14]">
        {/* Single-line Toolbar */}
        <div className="flex items-center justify-between gap-2 overflow-x-auto border-b border-slate-200 bg-white/80 px-4 py-2.5 backdrop-blur-sm md:px-6 dark:border-slate-800 dark:bg-[#0F131A]/80">
          <div className="flex min-w-0 items-center gap-3 text-xs">
            <label className="flex items-center gap-1.5 shrink-0">
              <span className="text-slate-500 dark:text-slate-400">Model</span>
              <select
                value={activeModelId}
                onChange={(e) => onSelectModel(e.target.value)}
                aria-label="Select local model profile"
                className="max-w-[185px] truncate rounded-md border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-800 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
            </label>

            {activeConversation && (
              <label className="hidden items-center gap-1.5 sm:flex shrink-0">
                <span className="text-slate-500 dark:text-slate-400">Project</span>
                <select
                  value={activeConversation.projectId ?? ''}
                  onChange={(e) => onAssignProject(activeConversation.id, e.target.value || undefined)}
                  aria-label="Assign conversation project"
                  className="max-w-[140px] truncate rounded-md border border-slate-200 bg-white px-2 py-1 text-xs text-slate-700 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
                >
                  <option value="">None</option>
                  {projects.map((p) => (
                    <option key={p.id} value={p.id}>{p.name}</option>
                  ))}
                </select>
              </label>
            )}

            <span className="hidden text-slate-400 2xl:inline whitespace-nowrap tabular-nums">
              {capabilities?.webGpuSupported ? 'WebGPU' : 'CPU FP32'} · Local-only
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            {activeConversation && messages.length > 0 && (
              <button
                type="button"
                onClick={() => onExportConversation(activeConversation)}
                aria-label="Export conversation as Markdown"
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Export</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => setInspectorOpen((o) => !o)}
              aria-expanded={inspectorOpen}
              aria-label="Toggle local execution inspector"
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                inspectorOpen
                  ? 'border-blue-600 bg-blue-50 text-blue-700 dark:border-blue-500 dark:bg-blue-950/50 dark:text-blue-300'
                  : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:bg-slate-800'
              }`}
            >
              <PanelRightOpen className="h-3.5 w-3.5" />
              <span>Inspector</span>
            </button>
          </div>
        </div>

        {/* Message List or Welcome Screen */}
        <div className="flex-1 overflow-y-auto px-4 py-6 md:px-8">
          <div className="mx-auto max-w-3xl">
            {messages.length === 0 ? (
              <div className="flex flex-col items-start py-10 md:py-16">
                <p className="text-xs font-medium text-blue-600 dark:text-blue-400">
                  Valdevra Chat Pro · Permanent Local-Only AI
                </p>
                <h1 className="mt-2 max-w-2xl text-3xl font-semibold tracking-tight text-slate-900 md:text-4xl dark:text-white">
                  Independent hybrid intelligence running on your device.
                </h1>
                <p className="mt-3 max-w-xl text-[15px] leading-relaxed text-slate-600 dark:text-slate-400">
                  Queries execute locally through BM25 knowledge retrieval, deterministic symbolic reasoning, software engineering analyzers, and the bundled {activeModel.parameterCount.toLocaleString()}-parameter TypeScript Transformer with KV caching. No cloud inference.
                </p>

                <div className="mt-8 grid w-full grid-cols-1 gap-3 sm:grid-cols-2">
                  {STARTER_PROMPTS.map((item) => (
                    <button
                      key={item.title}
                      type="button"
                      onClick={() => onSendMessage(item.prompt, [])}
                      className="rounded-lg border border-slate-200 bg-white p-4 text-left transition-colors hover:border-slate-300 hover:bg-slate-50/70 dark:border-slate-800 dark:bg-[#12161F] dark:hover:border-slate-700 dark:hover:bg-[#171C28]"
                    >
                      <div className="text-sm font-semibold text-slate-900 dark:text-white">{item.title}</div>
                      <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-slate-500 dark:text-slate-400">
                        {item.prompt}
                      </p>
                    </button>
                  ))}
                </div>

                <div className="mt-8 flex flex-wrap items-center gap-4 text-xs text-slate-500 dark:text-slate-400">
                  <button
                    type="button"
                    onClick={() => onNavigateWorkspace('training')}
                    className="underline decoration-slate-300 underline-offset-4 transition-colors hover:text-slate-900 dark:decoration-slate-700 dark:hover:text-white"
                  >
                    Open Training Studio
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigateWorkspace('knowledge')}
                    className="underline decoration-slate-300 underline-offset-4 transition-colors hover:text-slate-900 dark:decoration-slate-700 dark:hover:text-white"
                  >
                    Browse Knowledge Base
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigateWorkspace('engineering')}
                    className="underline decoration-slate-300 underline-offset-4 transition-colors hover:text-slate-900 dark:decoration-slate-700 dark:hover:text-white"
                  >
                    Inspect Code Project
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigateWorkspace('runtime')}
                    className="underline decoration-slate-300 underline-offset-4 transition-colors hover:text-slate-900 dark:decoration-slate-700 dark:hover:text-white"
                  >
                    Run Hardware Benchmark
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-6 pb-8">
                {messages.map((msg) => {
                  const isUser = msg.role === 'user';
                  const isEditing = editingId === msg.id;

                  return (
                    <article
                      key={msg.id}
                      className={`group ${
                        isUser
                          ? 'ml-auto max-w-[85%] rounded-lg border border-slate-200 bg-white px-4 py-3 dark:border-slate-800 dark:bg-[#141923]'
                          : 'w-full'
                      }`}
                    >
                      <div className="mb-1.5 flex items-center justify-between gap-2 text-xs text-slate-400">
                        <span className="font-medium text-slate-600 dark:text-slate-300">
                          {isUser ? 'You' : 'Valdevra AI'}
                        </span>
                        {msg.metadata && (
                          <span className="font-mono text-[11px] tabular-nums">
                            {msg.metadata.modelTier.toUpperCase()} · {msg.metadata.backend.toUpperCase()} · {msg.metadata.latencyMs}ms · {msg.metadata.verificationStatus}
                          </span>
                        )}
                      </div>

                      {msg.attachments && msg.attachments.length > 0 && (
                        <div className="mb-2 flex flex-wrap gap-2 text-xs text-slate-500">
                          {msg.attachments.map((att) => (
                            <span key={att.id} className="inline-flex items-center gap-1 font-mono text-[11px]">
                              <FileCode2 className="h-3.5 w-3.5" />
                              {att.name}
                            </span>
                          ))}
                        </div>
                      )}

                      {isEditing ? (
                        <div className="space-y-2">
                          <textarea
                            value={editDraft}
                            onChange={(e) => setEditDraft(e.target.value)}
                            rows={3}
                            className="w-full rounded-md border border-slate-300 bg-white p-2.5 text-sm text-slate-900 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100"
                          />
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => {
                                if (editDraft.trim()) onEditMessage(msg.id, editDraft.trim());
                                setEditingId(null);
                              }}
                              className="rounded-md bg-slate-900 px-3 py-1 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600 dark:hover:bg-blue-500"
                            >
                              Save
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditingId(null)}
                              className="rounded-md px-3 py-1 text-xs text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
                            >
                              Cancel
                            </button>
                          </div>
                        </div>
                      ) : isUser ? (
                        <p className="whitespace-pre-wrap text-[14.5px] leading-relaxed text-slate-800 dark:text-slate-200">
                          {msg.content}
                        </p>
                      ) : (
                        <MarkdownRenderer content={msg.content} />
                      )}

                      {/* Message Action Bar */}
                      {!isEditing && (
                        <div className="mt-2.5 flex items-center gap-1 opacity-70 transition-opacity group-hover:opacity-100">
                          <button
                            type="button"
                            onClick={() => copyText(msg.id, msg.content)}
                            aria-label="Copy message"
                            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-500 hover:bg-slate-200/70 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                          >
                            {copiedId === msg.id ? <Check className="h-3 w-3 text-emerald-600" /> : <Copy className="h-3 w-3" />}
                            <span>{copiedId === msg.id ? 'Copied' : 'Copy'}</span>
                          </button>
                          {isUser && (
                            <button
                              type="button"
                              onClick={() => {
                                setEditingId(msg.id);
                                setEditDraft(msg.content);
                              }}
                              aria-label="Edit message"
                              className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-500 hover:bg-slate-200/70 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                            >
                              <Pencil className="h-3 w-3" />
                              <span>Edit</span>
                            </button>
                          )}
                          {!isUser && (
                            <>
                              <button
                                type="button"
                                onClick={() => onRegenerate(msg.id)}
                                disabled={streaming}
                                aria-label="Regenerate response"
                                className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-500 hover:bg-slate-200/70 hover:text-slate-800 disabled:opacity-40 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                              >
                                <RotateCcw className="h-3 w-3" />
                                <span>Regenerate</span>
                              </button>
                              {msg.metadata && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setSelectedMeta(msg.metadata!);
                                    setInspectorOpen(true);
                                  }}
                                  className="rounded px-2 py-1 text-[11px] text-slate-500 hover:bg-slate-200/70 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-slate-200"
                                >
                                  Inspect trace
                                </button>
                              )}
                            </>
                          )}
                          <button
                            type="button"
                            onClick={() => onDeleteMessage(msg.id)}
                            aria-label="Delete message"
                            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-500 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40 dark:hover:text-red-400"
                          >
                            <Trash2 className="h-3 w-3" />
                            <span>Delete</span>
                          </button>
                        </div>
                      )}
                    </article>
                  );
                })}

                {streaming && (
                  <div className="text-xs text-slate-500 dark:text-slate-400">
                    {streamStage || 'Processing locally...'}
                  </div>
                )}
                <div ref={endRef} />
              </div>
            )}
          </div>
        </div>

        {/* Composer */}
        <div className="border-t border-slate-200 bg-white px-4 py-3 md:px-8 dark:border-slate-800 dark:bg-[#0F131A]">
          <form onSubmit={handleSubmit} className="mx-auto max-w-3xl">
            {attachments.length > 0 && (
              <div className="mb-2 flex flex-wrap gap-2">
                {attachments.map((att) => (
                  <span
                    key={att.id}
                    className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-slate-50 px-2 py-1 text-xs font-mono text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
                  >
                    {att.name}
                    <button
                      type="button"
                      onClick={() => setAttachments((p) => p.filter((x) => x.id !== att.id))}
                      aria-label={`Remove attachment ${att.name}`}
                      className="text-slate-400 hover:text-slate-700 dark:hover:text-white"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                ))}
              </div>
            )}

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={async (e) => {
                e.preventDefault();
                setDragOver(false);
                await addFiles(Array.from(e.dataTransfer.files ?? []));
              }}
              className={`flex items-end gap-2 rounded-lg border p-2 transition-colors ${
                dragOver
                  ? 'border-blue-600 bg-blue-50/40 dark:border-blue-500 dark:bg-blue-950/20'
                  : 'border-slate-300 bg-white focus-within:border-blue-600 dark:border-slate-700 dark:bg-[#141923] dark:focus-within:border-blue-500'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".ts,.tsx,.js,.jsx,.json,.md,.txt,.py,.rs,.go,.sql,.wgsl,.css,.html"
                onChange={handleFileChange}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                aria-label="Attach local code or text file"
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-800 dark:hover:bg-slate-800 dark:hover:text-slate-200"
              >
                <Paperclip className="h-4 w-4" />
              </button>

              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => {
                  setInput(e.target.value);
                  if (textareaRef.current) {
                    textareaRef.current.style.height = 'auto';
                    textareaRef.current.style.height = `${Math.min(160, textareaRef.current.scrollHeight)}px`;
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit();
                    if (textareaRef.current) textareaRef.current.style.height = 'auto';
                  }
                }}
                rows={1}
                placeholder={dragOver ? 'Drop local files to attach...' : 'Ask Valdevra locally...'}
                aria-label="Message prompt"
                className="max-h-40 min-h-[36px] flex-1 resize-none bg-transparent py-1.5 text-sm leading-6 text-slate-900 placeholder:truncate placeholder:text-slate-400 focus:outline-none dark:text-slate-100"
              />

              {streaming ? (
                <button
                  type="button"
                  onClick={onStopStreaming}
                  aria-label="Stop generation"
                  className="inline-flex h-9 items-center gap-1.5 rounded-md bg-slate-900 px-3 text-xs font-medium text-white hover:bg-slate-800 dark:bg-slate-700 dark:hover:bg-slate-600 whitespace-nowrap shrink-0"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={!input.trim()}
                  aria-label="Send message"
                  className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-slate-900 text-white transition-colors hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-blue-600 dark:hover:bg-blue-500"
                >
                  <ArrowUp className="h-4 w-4" />
                </button>
              )}
            </div>

            <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] text-slate-400">
              <span className="truncate">All inference executes locally on this device. Zero cloud fallback.</span>
              <span className="hidden shrink-0 tabular-nums sm:inline">Enter to send · Shift+Enter newline</span>
            </div>
          </form>
        </div>
      </div>

      {/* Right Context & Agent Inspector Drawer (overlay on < xl, docked on xl+) */}
      {inspectorOpen && (
        <>
          <button
            type="button"
            aria-label="Close inspector backdrop"
            onClick={() => setInspectorOpen(false)}
            className="fixed inset-0 z-30 bg-slate-900/30 xl:hidden"
          />
          <aside className="fixed inset-y-0 right-0 z-40 flex w-80 max-w-[90vw] shrink-0 flex-col border-l border-slate-200 bg-white shadow-xl xl:static xl:z-auto xl:shadow-none dark:border-slate-800 dark:bg-[#0F131A]">
            <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 dark:border-slate-800">
              <h2 className="text-xs font-semibold text-slate-800 dark:text-slate-200">Local Execution Trace</h2>
              <button
                type="button"
                onClick={() => setInspectorOpen(false)}
                aria-label="Close inspector"
                className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-slate-800 dark:hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

          <div className="flex-1 space-y-5 overflow-y-auto p-4 text-xs">
            <section>
              <h3 className="mb-2 font-semibold text-slate-700 dark:text-slate-300">Agent Activity</h3>
              {displaySteps.length === 0 ? (
                <p className="text-slate-400">Send a message to observe live local agent steps.</p>
              ) : (
                <ul className="divide-y divide-slate-200 dark:divide-slate-800">
                  {displaySteps.map((s) => (
                    <li key={s.id} className="py-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-slate-900 dark:text-slate-100">{s.action}</span>
                        <span className="font-mono text-[11px] text-slate-400 tabular-nums">{s.durationMs}ms</span>
                      </div>
                      <p className="mt-1 leading-relaxed text-slate-500 dark:text-slate-400">{s.summary}</p>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            {selectedMeta && (
              <>
                <section>
                  <h3 className="mb-2 font-semibold text-slate-700 dark:text-slate-300">Knowledge References</h3>
                  {selectedMeta.knowledgeRefs.length === 0 ? (
                    <p className="text-slate-400">None matched via BM25.</p>
                  ) : (
                    <ul className="space-y-2">
                      {selectedMeta.knowledgeRefs.map((ref) => (
                        <li key={ref.id} className="border-b border-slate-100 pb-2 dark:border-slate-800">
                          <div className="font-medium text-slate-800 dark:text-slate-200">{ref.title}</div>
                          <div className="mt-0.5 text-[11px] text-slate-400 tabular-nums">
                            {ref.category} · BM25 {ref.score.toFixed(2)}
                          </div>
                        </li>
                      ))}
                    </ul>
                  )}
                </section>

                <section>
                  <h3 className="mb-2 font-semibold text-slate-700 dark:text-slate-300">Verification Summary</h3>
                  <p className="mb-1.5 font-medium text-emerald-700 dark:text-emerald-400">
                    Status: {selectedMeta.verificationStatus} · Local-only confirmed
                  </p>
                  <ul className="space-y-1 text-slate-500 dark:text-slate-400">
                    {selectedMeta.verificationNotes.map((n, i) => (
                      <li key={i}>· {n}</li>
                    ))}
                  </ul>
                </section>

                {selectedMeta.neuralSampleTokens && selectedMeta.neuralSampleTokens.length > 0 && (
                  <section>
                    <h3 className="mb-2 font-semibold text-slate-700 dark:text-slate-300">
                      Nano Transformer Sampled Tokens
                    </h3>
                    <p className="font-mono text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                      {selectedMeta.neuralSampleTokens.join(' | ')}
                    </p>
                  </section>
                )}
              </>
            )}
          </div>
          </aside>
        </>
      )}
    </div>
  );
}
