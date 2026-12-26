import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BookOpen,
  Bot,
  Box,
  Brain,
  Code2,
  Cpu,
  Database,
  FolderKanban,
  GitBranch,
  GraduationCap,
  Menu,
  MessageSquare,
  Moon,
  Plus,
  Search,
  Settings,
  Sparkles,
  Sun,
  X,
} from 'lucide-react';
import type {
  AgentStepLog,
  ChatAttachment,
  ChatMessage,
  Conversation,
  ProjectRecord,
  TrainingCheckpoint,
  ValdevraSettings,
  WorkspaceId,
} from './core/contracts/types';
import { createId, nowIso } from './core/contracts/utils';
import { DEFAULT_SETTINGS, getValdevraInstance } from './core/valdevra';
import { ChatProView } from './components/ChatProView';
import { CommandPalette, type PaletteCommand } from './components/CommandPalette';
import { TrainingStudioView } from './components/TrainingStudioView';
import {
  AgentsView,
  KnowledgeView,
  MemoryView,
  ProjectsView,
  ReasoningView,
  ResearchView,
  SelfLearningView,
} from './components/IntelligenceWorkspaces';
import {
  DiagnosticsView,
  EngineeringView,
  ModelManagerView,
  NeuralView,
  RuntimeView,
  SettingsView,
} from './components/SystemsWorkspaces';

interface NavItem {
  id: WorkspaceId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_GROUPS: Array<{ title: string; items: NavItem[] }> = [
  {
    title: 'Primary',
    items: [
      { id: 'chat-pro', label: 'Chat Pro', icon: MessageSquare },
      { id: 'projects', label: 'Projects', icon: FolderKanban },
      { id: 'research', label: 'Research', icon: Search },
    ],
  },
  {
    title: 'Intelligence',
    items: [
      { id: 'knowledge', label: 'Knowledge Base', icon: BookOpen },
      { id: 'reasoning', label: 'Reasoning Engine', icon: GitBranch },
      { id: 'agents', label: 'Autonomous Agents', icon: Bot },
      { id: 'learning', label: 'Self-Learning', icon: Sparkles },
      { id: 'memory', label: 'Memory', icon: Database },
    ],
  },
  {
    title: 'Engineering & Compute',
    items: [
      { id: 'neural', label: 'Neural Intelligence', icon: Brain },
      { id: 'models', label: 'Model Manager', icon: Box },
      { id: 'runtime', label: 'Local Runtime', icon: Cpu },
      { id: 'engineering', label: 'Software Engineering', icon: Code2 },
      { id: 'training', label: 'Training Studio', icon: GraduationCap },
      { id: 'diagnostics', label: 'Diagnostics', icon: Activity },
      { id: 'settings', label: 'Settings', icon: Settings },
    ],
  },
];

const WORKSPACE_LABELS: Record<WorkspaceId, string> = {
  'chat-pro': 'Chat Pro',
  projects: 'Projects',
  research: 'Research',
  knowledge: 'Knowledge Base',
  reasoning: 'Reasoning Engine',
  agents: 'Autonomous Agents',
  learning: 'Self-Learning',
  memory: 'Memory',
  neural: 'Neural Intelligence',
  models: 'Model Manager',
  runtime: 'Local Runtime',
  engineering: 'Software Engineering',
  training: 'Training Studio',
  diagnostics: 'Performance & Diagnostics',
  settings: 'Settings',
};

export default function App() {
  const ai = useMemo(() => getValdevraInstance(), []);
  const [ready, setReady] = useState(false);
  const [activeWorkspace, setActiveWorkspace] = useState<WorkspaceId>('chat-pro');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [settings, setSettings] = useState<ValdevraSettings>(DEFAULT_SETTINGS);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [projects, setProjects] = useState<ProjectRecord[]>(ai.projects);
  const [selectedProjectId, setSelectedProjectId] = useState<string>(ai.projects[0]?.id ?? '');
  const [checkpoints, setCheckpoints] = useState<TrainingCheckpoint[]>([]);
  const [refreshKey, setRefreshKey] = useState(0);
  const [toast, setToast] = useState<string | null>(null);

  // Streaming state
  const [streaming, setStreaming] = useState(false);
  const [streamStage, setStreamStage] = useState('');
  const [liveAgentSteps, setLiveAgentSteps] = useState<AgentStepLog[]>([]);
  const abortRef = useRef<AbortController | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3400);
  };

  useEffect(() => {
    let mounted = true;
    ai.initialize().then(() => {
      if (!mounted) return;
      setSettings({ ...ai.settings });
      setConversations([...ai.conversations]);
      setActiveConvId(ai.conversations[0]?.id ?? null);
      setProjects([...ai.projects]);
      setSelectedProjectId(ai.projects[0]?.id ?? '');
      setCheckpoints([...ai.checkpoints]);
      setReady(true);
    });
    return () => {
      mounted = false;
    };
  }, [ai]);

  useEffect(() => {
    const root = document.documentElement;
    if (settings.theme === 'dark') root.classList.add('dark');
    else root.classList.remove('dark');
  }, [settings.theme]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((open) => !open);
      } else if (e.key === 'Escape') {
        setMobileNavOpen(false);
        setPaletteOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const persist = () => {
    ai.settings = { ...settings };
    ai.conversations = conversations;
    ai.projects = projects;
    ai.checkpoints = checkpoints;
    void ai.persistAll();
  };

  const bumpAndPersist = () => {
    setRefreshKey((k) => k + 1);
    void ai.persistAll();
  };

  const handleSettingsChange = (next: ValdevraSettings) => {
    setSettings(next);
    ai.settings = { ...next };
    void ai.persistAll();
  };

  const handleProjectsChange = (next: ProjectRecord[]) => {
    setProjects(next);
    ai.projects = next;
    void ai.persistAll();
  };

  const handleCheckpointsChange = (next: TrainingCheckpoint[]) => {
    setCheckpoints(next);
    ai.checkpoints = next;
    void ai.persistAll();
  };

  const handleSelectModel = (modelId: string) => {
    const res = ai.models.load(modelId);
    const next = { ...settings, activeModelId: modelId };
    handleSettingsChange(next);
    showToast(res.note);
  };

  const activeConversation = conversations.find((c) => c.id === activeConvId) ?? null;

  const createNewConversation = (): Conversation => {
    const conv: Conversation = {
      id: createId('conv'),
      title: 'New conversation',
      createdAt: nowIso(),
      updatedAt: nowIso(),
      messages: [],
    };
    const next = [conv, ...conversations];
    setConversations(next);
    setActiveConvId(conv.id);
    ai.conversations = next;
    void ai.persistAll();
    setActiveWorkspace('chat-pro');
    return conv;
  };

  const handleDeleteConversation = (id: string) => {
    const next = conversations.filter((c) => c.id !== id);
    setConversations(next);
    ai.conversations = next;
    if (activeConvId === id) setActiveConvId(next[0]?.id ?? null);
    void ai.persistAll();
  };

  const handleAssignProject = (convId: string, projectId: string | undefined) => {
    const next = conversations.map((c) => (c.id === convId ? { ...c, projectId, updatedAt: nowIso() } : c));
    setConversations(next);
    ai.conversations = next;
    void ai.persistAll();
  };

  const streamAssistantTurn = async (convId: string, baseMessages: ChatMessage[], prompt: string, attachments: ChatAttachment[], projectId?: string) => {
    const assistantMsgId = createId('msg');
    const placeholder: ChatMessage = {
      id: assistantMsgId,
      role: 'assistant',
      content: '',
      createdAt: nowIso(),
    };

    const updateConvMessages = (msgs: ChatMessage[]) => {
      setConversations((prev) => {
        const updated = prev.map((c) =>
          c.id === convId
            ? {
                ...c,
                messages: msgs,
                updatedAt: nowIso(),
              }
            : c
        );
        ai.conversations = updated;
        return updated;
      });
    };

    const workingMessages = [...baseMessages, placeholder];
    updateConvMessages(workingMessages);

    setStreaming(true);
    setStreamStage('Initializing local engines...');
    setLiveAgentSteps([]);
    const ctrl = new AbortController();
    abortRef.current = ctrl;

    let accText = '';
    for await (const evt of ai.streamChat({ prompt, attachments, projectId, conversationId: convId, signal: ctrl.signal })) {
      if (evt.type === 'status' && evt.stage) {
        setStreamStage(evt.stage);
      } else if (evt.type === 'agent' && evt.agentStep) {
        setLiveAgentSteps((prev) => [...prev, evt.agentStep!]);
      } else if (evt.type === 'delta' && evt.text) {
        accText += evt.text;
        workingMessages[workingMessages.length - 1] = {
          ...workingMessages[workingMessages.length - 1],
          content: accText,
        };
        updateConvMessages([...workingMessages]);
      } else if (evt.type === 'metadata' && evt.metadata) {
        workingMessages[workingMessages.length - 1] = {
          ...workingMessages[workingMessages.length - 1],
          metadata: evt.metadata,
        };
        updateConvMessages([...workingMessages]);
      } else if (evt.type === 'error') {
        showToast(evt.error ?? 'Local execution error.');
      }
    }

    setStreaming(false);
    setStreamStage('');
    abortRef.current = null;
    void ai.persistAll();
    setRefreshKey((k) => k + 1);
  };

  const handleSendMessage = async (prompt: string, attachments: ChatAttachment[]) => {
    let targetConv = activeConversation;
    let convs = conversations;

    if (!targetConv) {
      targetConv = {
        id: createId('conv'),
        title: prompt.slice(0, 42) + (prompt.length > 42 ? '…' : ''),
        createdAt: nowIso(),
        updatedAt: nowIso(),
        messages: [],
      };
      convs = [targetConv, ...conversations];
      setConversations(convs);
      setActiveConvId(targetConv.id);
    } else if (targetConv.messages.length === 0) {
      const titled = prompt.slice(0, 42) + (prompt.length > 42 ? '…' : '');
      convs = conversations.map((c) => (c.id === targetConv!.id ? { ...c, title: titled } : c));
      setConversations(convs);
      targetConv = { ...targetConv, title: titled };
    }

    const userMsg: ChatMessage = {
      id: createId('msg'),
      role: 'user',
      content: prompt,
      createdAt: nowIso(),
      attachments: attachments.length > 0 ? attachments : undefined,
    };

    const nextMsgs = [...targetConv.messages, userMsg];
    const updatedConvs = convs.map((c) =>
      c.id === targetConv!.id ? { ...c, messages: nextMsgs, updatedAt: nowIso() } : c
    );
    setConversations(updatedConvs);
    ai.conversations = updatedConvs;

    await streamAssistantTurn(targetConv.id, nextMsgs, prompt, attachments, targetConv.projectId);
  };

  const handleStopStreaming = () => {
    abortRef.current?.abort();
    setStreaming(false);
    setStreamStage('');
  };

  const handleEditMessage = (msgId: string, newContent: string) => {
    if (!activeConversation) return;
    const next = conversations.map((c) =>
      c.id === activeConversation.id
        ? {
            ...c,
            messages: c.messages.map((m) => (m.id === msgId ? { ...m, content: newContent } : m)),
            updatedAt: nowIso(),
          }
        : c
    );
    setConversations(next);
    ai.conversations = next;
    void ai.persistAll();
  };

  const handleDeleteMessage = (msgId: string) => {
    if (!activeConversation) return;
    const next = conversations.map((c) =>
      c.id === activeConversation.id
        ? { ...c, messages: c.messages.filter((m) => m.id !== msgId), updatedAt: nowIso() }
        : c
    );
    setConversations(next);
    ai.conversations = next;
    void ai.persistAll();
  };

  const handleRegenerate = async (assistantMsgId: string) => {
    if (!activeConversation || streaming) return;
    const idx = activeConversation.messages.findIndex((m) => m.id === assistantMsgId);
    if (idx <= 0) return;
    const prevUser = [...activeConversation.messages.slice(0, idx)].reverse().find((m) => m.role === 'user');
    if (!prevUser) return;
    const trimmed = activeConversation.messages.slice(0, idx);
    await streamAssistantTurn(
      activeConversation.id,
      trimmed,
      prevUser.content,
      prevUser.attachments ?? [],
      activeConversation.projectId
    );
  };

  const handleExportConversation = (conv: Conversation) => {
    const md = `# ${conv.title}\n\n` + conv.messages.map((m) => `## ${m.role === 'user' ? 'User' : 'Valdevra AI'}\n\n${m.content}`).join('\n\n---\n\n');
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${conv.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40) || 'conversation'}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Exported conversation as Markdown.');
  };

  const handleExportSnapshot = () => {
    persist();
    const snap = ai.exportSnapshot();
    const blob = new Blob([JSON.stringify(snap, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `valdevra-local-snapshot-${snap.checksum}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Exported verified snapshot (${snap.checksum}).`);
  };

  const handleImportSnapshotFile = async (file: File) => {
    try {
      const parsed: unknown = JSON.parse(await file.text());
      const res = await ai.importVerifiedSnapshot(parsed);
      if (!res.ok) {
        showToast(res.error ?? 'Snapshot import failed.');
        return;
      }
      setSettings({ ...ai.settings });
      setConversations([...ai.conversations]);
      setProjects([...ai.projects]);
      setCheckpoints([...ai.checkpoints]);
      setActiveConvId(ai.conversations[0]?.id ?? null);
      if (ai.projects[0]) setSelectedProjectId(ai.projects[0].id);
      setRefreshKey((k) => k + 1);
      showToast(`Imported & verified local snapshot (${res.checksum}).`);
    } catch {
      showToast('Could not parse snapshot JSON file.');
    }
  };

  const handleClearAll = async () => {
    await ai.storage.clearAll();
    setConversations([]);
    setActiveConvId(null);
    setCheckpoints([]);
    ai.conversations = [];
    ai.checkpoints = [];
    showToast('Cleared all locally persisted Valdevra data.');
  };

  if (!ready) {
    return (
      <div className="flex h-screen items-center justify-center bg-[#F8F9FB] text-sm text-slate-500 dark:bg-[#0B0E14] dark:text-slate-400">
        Initializing local Valdevra AI engines...
      </div>
    );
  }

  const sidebarContent = (
    <div className="flex h-full flex-col">
      <div className="flex h-14 items-center justify-between border-b border-slate-200 px-4 dark:border-slate-800">
        <span className="font-display text-base font-bold tracking-tight text-slate-900 whitespace-nowrap dark:text-white">
          VALDEVRA AI
        </span>
        <button
          type="button"
          onClick={() => setMobileNavOpen(false)}
          aria-label="Close navigation menu"
          className="rounded p-1 text-slate-500 hover:bg-slate-100 md:hidden dark:hover:bg-slate-800"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4" aria-label="Primary workspaces">
        {NAV_GROUPS.map((group) => (
          <div key={group.title}>
            <div className="mb-1.5 px-2.5 text-[11px] font-medium text-slate-400 dark:text-slate-500">
              {group.title}
            </div>
            <ul className="space-y-0.5">
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = activeWorkspace === item.id;
                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      onClick={() => {
                        setActiveWorkspace(item.id);
                        setMobileNavOpen(false);
                      }}
                      className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-[13px] transition-colors whitespace-nowrap ${
                        active
                          ? 'bg-slate-100 font-semibold text-slate-900 dark:bg-slate-800/90 dark:text-white'
                          : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-slate-800/40 dark:hover:text-slate-200'
                      }`}
                    >
                      <Icon className="h-4 w-4 shrink-0 opacity-80" />
                      <span className="truncate">{item.label}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      <div className="border-t border-slate-200 px-4 py-3 text-[11px] text-slate-500 dark:border-slate-800 dark:text-slate-400">
        Permanent local-only execution
      </div>
    </div>
  );

  return (
    <div className="flex h-screen w-full overflow-hidden bg-[#F8F9FB] text-slate-900 dark:bg-[#0B0E14] dark:text-[#E6EBF2]">
      {/* Desktop Sidebar */}
      <aside className="hidden w-60 shrink-0 border-r border-slate-200 bg-white md:block dark:border-slate-800 dark:bg-[#0F131A]">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div className="fixed inset-0 bg-slate-950/50" onClick={() => setMobileNavOpen(false)} />
          <aside className="relative z-10 w-64 bg-white dark:bg-[#0F131A]">{sidebarContent}</aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        {/* Clean Top Bar */}
        <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-slate-200 bg-white px-4 md:px-6 dark:border-slate-800 dark:bg-[#0F131A]">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 md:hidden dark:text-slate-300 dark:hover:bg-slate-800"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="flex min-w-0 items-center gap-2 text-sm">
              <span className="truncate font-semibold text-slate-900 dark:text-white">
                {WORKSPACE_LABELS[activeWorkspace]}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              aria-label="Open quick jump palette"
              className="hidden h-9 items-center gap-2 rounded-md border border-slate-200 bg-slate-50 px-3 text-xs text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-800 sm:inline-flex dark:border-slate-700 dark:bg-slate-900 dark:text-slate-400 dark:hover:bg-slate-800 dark:hover:text-slate-200 whitespace-nowrap"
            >
              <Search className="h-3.5 w-3.5" />
              <span>Quick jump</span>
              <kbd className="font-mono text-[10px] text-slate-400">⌘K</kbd>
            </button>
            <button
              type="button"
              onClick={() => handleSettingsChange({ ...settings, theme: settings.theme === 'dark' ? 'light' : 'dark' })}
              aria-label={settings.theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              className="inline-flex h-9 w-9 items-center justify-center rounded-md border border-slate-200 bg-white text-slate-700 transition-colors hover:bg-slate-50 hover:text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100 dark:hover:bg-slate-700"
            >
              {settings.theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
            <button
              type="button"
              onClick={createNewConversation}
              className="inline-flex h-9 items-center gap-1.5 rounded-md bg-slate-900 px-3.5 text-xs font-medium text-white transition-colors hover:bg-slate-800 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap shrink-0"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>New Chat</span>
            </button>
          </div>
        </header>

        {/* Active Workspace Viewport */}
        <main className="min-h-0 flex-1 overflow-y-auto">
          {activeWorkspace === 'chat-pro' ? (
            <ChatProView
              conversations={conversations}
              activeConversation={activeConversation}
              projects={projects}
              models={ai.models.list()}
              activeModelId={settings.activeModelId}
              capabilities={ai.capabilities}
              streaming={streaming}
              streamStage={streamStage}
              liveAgentSteps={liveAgentSteps}
              onSelectConversation={setActiveConvId}
              onNewConversation={createNewConversation}
              onDeleteConversation={handleDeleteConversation}
              onAssignProject={handleAssignProject}
              onSelectModel={handleSelectModel}
              onSendMessage={handleSendMessage}
              onStopStreaming={handleStopStreaming}
              onEditMessage={handleEditMessage}
              onDeleteMessage={handleDeleteMessage}
              onRegenerate={handleRegenerate}
              onExportConversation={handleExportConversation}
              onNavigateWorkspace={(w) => setActiveWorkspace(w)}
            />
          ) : activeWorkspace === 'projects' ? (
            <ProjectsView
              projects={projects}
              onProjectsChange={handleProjectsChange}
              onOpenInEngineering={(pid) => {
                setSelectedProjectId(pid);
                setActiveWorkspace('engineering');
              }}
              onNotify={showToast}
            />
          ) : activeWorkspace === 'research' ? (
            <ResearchView ai={ai} onMutated={bumpAndPersist} onNotify={showToast} />
          ) : activeWorkspace === 'knowledge' ? (
            <KnowledgeView ai={ai} refreshKey={refreshKey} onMutated={bumpAndPersist} onNotify={showToast} />
          ) : activeWorkspace === 'reasoning' ? (
            <ReasoningView ai={ai} refreshKey={refreshKey} onMutated={bumpAndPersist} />
          ) : activeWorkspace === 'agents' ? (
            <AgentsView ai={ai} onMutated={bumpAndPersist} onNotify={showToast} />
          ) : activeWorkspace === 'learning' ? (
            <SelfLearningView ai={ai} refreshKey={refreshKey} onMutated={bumpAndPersist} onNotify={showToast} />
          ) : activeWorkspace === 'memory' ? (
            <MemoryView ai={ai} refreshKey={refreshKey} onMutated={bumpAndPersist} onNotify={showToast} />
          ) : activeWorkspace === 'neural' ? (
            <NeuralView ai={ai} />
          ) : activeWorkspace === 'models' ? (
            <ModelManagerView
              ai={ai}
              activeModelId={settings.activeModelId}
              onSelectModel={handleSelectModel}
              onMutated={bumpAndPersist}
              onNotify={showToast}
            />
          ) : activeWorkspace === 'runtime' ? (
            <RuntimeView
              capabilities={ai.capabilities}
              storageMode={ai.storage.getStorageMode()}
              onNotify={showToast}
            />
          ) : activeWorkspace === 'engineering' ? (
            <EngineeringView
              ai={ai}
              projects={projects}
              selectedProjectId={selectedProjectId}
              onSelectProject={setSelectedProjectId}
              onProjectsChange={handleProjectsChange}
            />
          ) : activeWorkspace === 'training' ? (
            <TrainingStudioView
              ai={ai}
              checkpoints={checkpoints}
              onCheckpointsChanged={handleCheckpointsChange}
              onNotify={showToast}
            />
          ) : activeWorkspace === 'diagnostics' ? (
            <DiagnosticsView ai={ai} onMutated={bumpAndPersist} onNotify={showToast} />
          ) : (
            <SettingsView
              settings={settings}
              onChange={handleSettingsChange}
              onExportSnapshot={handleExportSnapshot}
              onImportSnapshotFile={handleImportSnapshotFile}
              onClearAll={handleClearAll}
              onNotify={showToast}
            />
          )}
        </main>
      </div>

      {/* Quick Jump Command Palette */}
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        commands={[
          {
            id: 'act-new-chat',
            label: 'New Chat',
            group: 'Action',
            keywords: 'conversation start',
            onSelect: createNewConversation,
          },
          {
            id: 'act-theme',
            label: settings.theme === 'dark' ? 'Switch to Light Theme' : 'Switch to Dark Theme',
            group: 'Action',
            keywords: 'appearance dark light mode',
            onSelect: () => handleSettingsChange({ ...settings, theme: settings.theme === 'dark' ? 'light' : 'dark' }),
          },
          {
            id: 'act-export',
            label: 'Export Full Local Snapshot (JSON)',
            group: 'Action',
            keywords: 'backup save download',
            onSelect: handleExportSnapshot,
          },
          {
            id: 'act-bench',
            label: 'Run Local Benchmark Suite',
            group: 'Action',
            keywords: 'diagnostics evaluation test',
            onSelect: () => {
              const r = ai.verification.runBenchmarkSuite(ai.knowledge, ai.reasoning);
              bumpAndPersist();
              setActiveWorkspace('diagnostics');
              showToast(`Benchmark suite: ${r.passedCount}/${r.totalCount} passed (${r.averageScore}%).`);
            },
          },
          ...NAV_GROUPS.flatMap((g) =>
            g.items.map(
              (item): PaletteCommand => ({
                id: `nav-${item.id}`,
                label: item.label,
                group: g.title,
                keywords: item.id,
                onSelect: () => setActiveWorkspace(item.id),
              })
            )
          ),
        ]}
      />

      {/* Transient Toast */}
      {toast && (
        <div
          role="status"
          className="fixed right-5 bottom-5 z-50 max-w-sm rounded-lg border border-slate-200 bg-slate-900 px-4 py-2.5 text-xs font-medium text-white shadow-lg dark:border-slate-700 dark:bg-slate-100 dark:text-slate-900"
        >
          {toast}
        </div>
      )}
    </div>
  );
}
