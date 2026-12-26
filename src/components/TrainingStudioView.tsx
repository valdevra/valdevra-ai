import { useRef, useState } from 'react';
import { Download, Play, RotateCcw, Save, Square, Trash2, Upload } from 'lucide-react';
import type { TrainingCheckpoint, TrainingPoint } from '../core/contracts/types';
import { createId, nowIso } from '../core/contracts/utils';
import { DEFAULT_TRAINING_CORPUS, type ValdevraAI } from '../core/valdevra';

interface TrainingStudioViewProps {
  ai: ValdevraAI;
  checkpoints: TrainingCheckpoint[];
  onCheckpointsChanged: (next: TrainingCheckpoint[]) => void;
  onNotify: (msg: string) => void;
}

export function TrainingStudioView({
  ai,
  checkpoints,
  onCheckpointsChanged,
  onNotify,
}: TrainingStudioViewProps) {
  const [datasetText, setDatasetText] = useState(DEFAULT_TRAINING_CORPUS);
  const [learningRate, setLearningRate] = useState(0.004);
  const [epochs, setEpochs] = useState(10);
  const [seqLen, setSeqLen] = useState(24);
  const [optimizer, setOptimizer] = useState<'adamw' | 'sgd'>('adamw');
  const [gradClip, setGradClip] = useState(1.0);
  const [cosineDecay, setCosineDecay] = useState(true);
  const [training, setTraining] = useState(false);
  const [history, setHistory] = useState<TrainingPoint[]>([]);
  const [gradCheckResult, setGradCheckResult] = useState<{
    analytical: number;
    numerical: number;
    relativeError: number;
    passed: boolean;
  } | null>(null);
  const [checkpointName, setCheckpointName] = useState('');
  const [continueRun, setContinueRun] = useState(true);
  const [weightDelta, setWeightDelta] = useState<number | null>(null);
  const stopRef = useRef(false);
  const importRef = useRef<HTMLInputElement | null>(null);

  const model = ai.models.executableModel;
  const paramCount = model.countParameters();

  const totalWeightNorm = () => {
    let sq = 0;
    for (const p of model.getAllParameters()) {
      for (let i = 0; i < p.data.length; i++) sq += p.data[i] * p.data[i];
    }
    return Math.sqrt(sq);
  };

  const handleStart = async () => {
    const clean = datasetText.trim();
    if (clean.length < 16) {
      onNotify('Provide at least 16 characters of local training text.');
      return;
    }

    const tokenIds = ai.tokenizer.encode(clean).filter((id) => id < model.config.vocabSize);
    if (tokenIds.length < 4) {
      onNotify('Tokenized corpus is too short for causal sequence prediction.');
      return;
    }

    stopRef.current = false;
    setTraining(true);
    const baseHistory = continueRun ? [...history] : [];
    const startNorm = totalWeightNorm();
    if (!continueRun) setHistory([]);
    const startMs = performance.now();
    const collected: TrainingPoint[] = [...baseHistory];
    const stride = Math.max(4, Math.floor(seqLen / 2));

    let step = baseHistory[baseHistory.length - 1]?.step ?? 0;
    const baseEpoch = baseHistory[baseHistory.length - 1]?.epoch ?? 0;
    for (let ep = 1; ep <= epochs; ep++) {
      if (stopRef.current) break;

      let epLossSum = 0;
      let epGradSum = 0;
      let epCount = 0;

      const progress = epochs > 1 ? (ep - 1) / (epochs - 1) : 1;
      const minLr = learningRate * 0.1;
      const effectiveLr = cosineDecay
        ? minLr + 0.5 * (learningRate - minLr) * (1 + Math.cos(Math.PI * progress))
        : learningRate;

      for (let pos = 0; pos < tokenIds.length - 2; pos += stride) {
        if (stopRef.current) break;
        const slice = tokenIds.slice(pos, Math.min(tokenIds.length, pos + seqLen));
        if (slice.length < 3) continue;

        step++;
        const res = model.trainOnSequence(slice, effectiveLr, optimizer, gradClip);
        epLossSum += res.loss;
        epGradSum += res.gradNorm;
        epCount++;
      }

      if (epCount > 0) {
        const avgLoss = epLossSum / epCount;
        const avgGrad = epGradSum / epCount;
        const point: TrainingPoint = {
          step,
          epoch: baseEpoch + ep,
          loss: Number(avgLoss.toFixed(4)),
          gradNorm: Number(avgGrad.toFixed(4)),
          lr: Number(effectiveLr.toFixed(5)),
          elapsedMs: Math.round(performance.now() - startMs),
          perplexity: Number(Math.exp(Math.min(20, avgLoss)).toFixed(2)),
        };
        collected.push(point);
        setHistory([...collected]);
      }

      // Yield to UI event loop so Stop button stays responsive
      await new Promise((r) => setTimeout(r, 12));
    }

    setTraining(false);
    setWeightDelta(Number((totalWeightNorm() - startNorm).toFixed(5)));
    if (collected.length > 0) {
      const first = collected[0].loss;
      const last = collected[collected.length - 1].loss;
      ai.memory.recordExperience({
        taskDescription: `CPU Neural Training (${optimizer.toUpperCase()}, ${collected.length} steps)`,
        taskCategory: 'neural-training',
        context: `${paramCount} params, lr=${learningRate}, seqLen=${seqLen}`,
        strategyUsed: 'Real TypeScript backpropagation with gradient clipping',
        executionResult: `Loss moved from ${first.toFixed(3)} to ${last.toFixed(3)}`,
        verificationEvidence: `Final perplexity=${collected[collected.length - 1].perplexity}`,
        outcome: last < first ? 'success' : 'partial',
      });
      await ai.persistAll();
      onNotify(
        stopRef.current
          ? `Training paused at step ${collected.length}. Loss: ${first.toFixed(3)} → ${last.toFixed(3)}.`
          : `Completed ${collected.length} real CPU training steps. Loss: ${first.toFixed(3)} → ${last.toFixed(3)}.`
      );
    }
  };

  const handleStop = () => {
    stopRef.current = true;
  };

  const handleGradCheck = () => {
    const ids = ai.tokenizer.encode(datasetText.slice(0, 64)).filter((id) => id < model.config.vocabSize);
    const res = model.runGradientCheck(ids.length >= 2 ? ids : [1, 5]);
    setGradCheckResult(res);
    onNotify(res.passed ? 'Finite-difference gradient check passed.' : 'Gradient check exceeded tolerance.');
  };

  const handleSaveCheckpoint = () => {
    const exported = model.exportWeights();
    const lastLoss = history[history.length - 1]?.loss ?? 0;
    const latestStep = history[history.length - 1]?.step ?? 0;
    const cp: TrainingCheckpoint = {
      id: createId('ckpt'),
      name: checkpointName.trim() || `nano-${optimizer}-step${latestStep}`,
      modelId: 'valdevra-nano-local',
      createdAt: nowIso(),
      step: latestStep,
      finalLoss: lastLoss,
      parameterCount: exported.parameterCount,
      checksum: exported.checksum,
      weightsBase64: exported.weightsBase64,
    };
    const next = [cp, ...checkpoints];
    onCheckpointsChanged(next);
    setCheckpointName('');
    onNotify(`Saved verified checkpoint "${cp.name}" (${cp.checksum}).`);
  };

  const handleRestoreCheckpoint = (cp: TrainingCheckpoint) => {
    const res = model.importWeights(cp.weightsBase64, cp.checksum);
    if (res.ok) onNotify(`Restored checkpoint "${cp.name}" (checksum verified).`);
    else onNotify(res.error ?? 'Failed to restore checkpoint.');
  };

  const handleDeleteCheckpoint = (id: string) => {
    onCheckpointsChanged(checkpoints.filter((c) => c.id !== id));
    onNotify('Deleted local checkpoint.');
  };

  const handleDownloadCheckpoint = (cp: TrainingCheckpoint) => {
    const blob = new Blob([JSON.stringify(cp, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${cp.name.toLowerCase().replace(/[^a-z0-9_-]+/g, '-')}.valdevra.json`;
    a.click();
    URL.revokeObjectURL(url);
    onNotify(`Downloaded "${cp.name}.valdevra.json".`);
  };

  const handleImportCheckpointFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text()) as TrainingCheckpoint;
      if (!parsed.weightsBase64 || !parsed.checksum) {
        onNotify('Invalid checkpoint file: missing weights or checksum.');
        return;
      }
      const res = model.importWeights(parsed.weightsBase64, parsed.checksum);
      if (!res.ok) {
        onNotify(res.error ?? 'Checkpoint validation failed.');
        return;
      }
      const imported: TrainingCheckpoint = {
        ...parsed,
        id: createId('ckpt'),
        name: parsed.name || file.name.replace(/\.valdevra\.json$|\.json$/i, ''),
      };
      onCheckpointsChanged([imported, ...checkpoints]);
      onNotify(`Imported & verified checkpoint "${imported.name}" (${imported.checksum}).`);
    } catch {
      onNotify('Could not parse checkpoint JSON file.');
    }
  };

  // Compute SVG chart geometry
  const maxLoss = history.length > 0 ? Math.max(...history.map((p) => p.loss), 0.1) : 6;
  const minLoss = history.length > 0 ? Math.min(...history.map((p) => p.loss), 0) : 0;
  const chartW = 640;
  const chartH = 210;
  const padL = 44;
  const padB = 26;
  const padT = 14;
  const padR = 14;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const polylinePoints = history
    .map((pt, idx) => {
      const x = history.length === 1 ? padL + plotW / 2 : padL + (idx / (history.length - 1)) * plotW;
      const y = padT + (1 - (pt.loss - minLoss) / Math.max(0.01, maxLoss - minLoss)) * plotH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const latest = history[history.length - 1];
  const initialLoss = history[0]?.loss;
  const bestLoss = history.length > 0 ? Math.min(...history.map((p) => p.loss)) : null;

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-4 md:p-8">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5 dark:border-slate-800">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 dark:text-white">Training Studio</h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-600 dark:text-slate-400">
            Genuine TypeScript CPU backpropagation and optimizer loop updating the real bundled Nano Transformer weights ({paramCount.toLocaleString()} FP32 parameters). Never runs silently.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleGradCheck}
            disabled={training}
            className="rounded-md border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800 whitespace-nowrap shrink-0"
          >
            Run Gradient Check
          </button>
          {training ? (
            <button
              type="button"
              onClick={handleStop}
              className="inline-flex items-center gap-1.5 rounded-md bg-red-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-red-700 whitespace-nowrap shrink-0"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              <span>Stop Training</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={handleStart}
              className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap shrink-0"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              <span>Start CPU Training</span>
            </button>
          )}
        </div>
      </header>

      {/* Metrics Strip */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="text-xs text-slate-500 dark:text-slate-400">Steps Completed</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums dark:text-white">
            {latest?.step ?? 0}
          </div>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="text-xs text-slate-500 dark:text-slate-400">Current Loss</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums dark:text-white">
            {latest ? latest.loss.toFixed(4) : '—'}
          </div>
          {initialLoss !== undefined && latest && (
            <div className="mt-0.5 text-[11px] text-slate-500 tabular-nums">
              Δ {(latest.loss - initialLoss).toFixed(4)}
              {bestLoss !== null ? ` · best ${bestLoss.toFixed(4)}` : ''}
            </div>
          )}
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="text-xs text-slate-500 dark:text-slate-400">Perplexity</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums dark:text-white">
            {latest ? latest.perplexity.toFixed(2) : '—'}
          </div>
        </div>
        <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-[#12161F]">
          <div className="text-xs text-slate-500 dark:text-slate-400">Gradient Norm</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums dark:text-white">
            {latest ? latest.gradNorm.toFixed(3) : '—'}
          </div>
          {weightDelta !== null && (
            <div className="mt-0.5 text-[11px] text-slate-500 tabular-nums">
              Weight L2 Δ {weightDelta >= 0 ? `+${weightDelta.toFixed(3)}` : weightDelta.toFixed(3)}
            </div>
          )}
        </div>
      </div>

      {/* Main Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="space-y-4 lg:col-span-2">
          {/* Loss Curve */}
          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Cross-Entropy Loss Curve</h2>
              <span className="font-mono text-xs text-slate-400 tabular-nums">
                {latest ? `Epoch ${latest.epoch}/${epochs} · ${latest.elapsedMs}ms` : 'Ready'}
              </span>
            </div>

            {history.length === 0 ? (
              <div className="flex h-[210px] items-center justify-center rounded-md border border-dashed border-slate-200 px-4 text-center text-sm text-slate-400 dark:border-slate-800">
                Click Start CPU Training to run live backpropagation steps.
              </div>
            ) : (
              <svg viewBox={`0 0 ${chartW} ${chartH}`} className="h-[210px] w-full overflow-visible" role="img" aria-label="Training cross-entropy loss curve">
                {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                  const y = padT + frac * plotH;
                  const val = maxLoss - frac * (maxLoss - minLoss);
                  return (
                    <g key={frac}>
                      <line
                        x1={padL}
                        y1={y}
                        x2={chartW - padR}
                        y2={y}
                        stroke="currentColor"
                        className="text-slate-200 dark:text-slate-800"
                        strokeWidth={1}
                      />
                      <text
                        x={padL - 8}
                        y={y + 4}
                        textAnchor="end"
                        className="fill-slate-400 font-mono text-[10px]"
                      >
                        {val.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                <polyline
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth={2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  points={polylinePoints}
                />
              </svg>
            )}
          </div>

          {/* Dataset Editor */}
          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
            <label htmlFor="training-corpus" className="block text-sm font-semibold text-slate-900 dark:text-white">
              Local Training Corpus
            </label>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Processed strictly in memory by the local tokenizer. User conversations are never silently added.
            </p>
            <textarea
              id="training-corpus"
              value={datasetText}
              onChange={(e) => setDatasetText(e.target.value)}
              rows={5}
              disabled={training}
              className="mt-3 w-full rounded-md border border-slate-200 bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-800 focus:border-blue-600 focus:bg-white focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
            />
          </div>
        </div>

        {/* Right Hyperparameters & Checkpoints */}
        <div className="space-y-4">
          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
            <h2 className="mb-3 text-sm font-semibold text-slate-900 dark:text-white">Hyperparameters</h2>
            <div className="space-y-3 text-xs">
              <label className="block">
                <span className="text-slate-600 dark:text-slate-400">Optimizer</span>
                <select
                  value={optimizer}
                  onChange={(e) => setOptimizer(e.target.value as 'adamw' | 'sgd')}
                  disabled={training}
                  className="mt-1 w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-slate-800 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                >
                  <option value="adamw">AdamW (Adaptive moments)</option>
                  <option value="sgd">SGD (Minimal memory)</option>
                </select>
              </label>

              <label className="block">
                <span className="flex justify-between text-slate-600 dark:text-slate-400">
                  <span>Learning rate</span>
                  <span className="font-mono tabular-nums">{learningRate}</span>
                </span>
                <input
                  type="range"
                  min={0.001}
                  max={0.05}
                  step={0.001}
                  value={learningRate}
                  disabled={training}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-600"
                />
              </label>

              <label className="block">
                <span className="flex justify-between text-slate-600 dark:text-slate-400">
                  <span>Epochs</span>
                  <span className="font-mono tabular-nums">{epochs}</span>
                </span>
                <input
                  type="range"
                  min={2}
                  max={30}
                  step={1}
                  value={epochs}
                  disabled={training}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-600"
                />
              </label>

              <label className="block">
                <span className="flex justify-between text-slate-600 dark:text-slate-400">
                  <span>Sequence length</span>
                  <span className="font-mono tabular-nums">{seqLen} tokens</span>
                </span>
                <input
                  type="range"
                  min={8}
                  max={48}
                  step={4}
                  value={seqLen}
                  disabled={training}
                  onChange={(e) => setSeqLen(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-600"
                />
              </label>

              <label className="block">
                <span className="flex justify-between text-slate-600 dark:text-slate-400">
                  <span>Gradient clip</span>
                  <span className="font-mono tabular-nums">{gradClip.toFixed(1)}</span>
                </span>
                <input
                  type="range"
                  min={0.5}
                  max={5.0}
                  step={0.5}
                  value={gradClip}
                  disabled={training}
                  onChange={(e) => setGradClip(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-600"
                />
              </label>
              <label className="flex items-center gap-2 pt-1 text-slate-600 dark:text-slate-400">
                <input
                  type="checkbox"
                  checked={cosineDecay}
                  disabled={training}
                  onChange={(e) => setCosineDecay(e.target.checked)}
                  className="h-3.5 w-3.5 accent-blue-600"
                />
                <span>Cosine LR decay (100% → 10%)</span>
                {latest && <span className="ml-auto font-mono text-[10px] text-slate-400 tabular-nums">lr {latest.lr}</span>}
              </label>
            </div>
          </div>

          {gradCheckResult && (
            <div className="rounded-lg border border-slate-200 bg-white p-4 text-xs dark:border-slate-800 dark:bg-[#12161F]">
              <div className="flex items-center justify-between font-semibold">
                <span className="text-slate-900 dark:text-white">Finite-Difference Check</span>
                <span className={gradCheckResult.passed ? 'text-emerald-600 dark:text-emerald-400' : 'text-red-600'}>
                  {gradCheckResult.passed ? 'Passed' : 'Failed'}
                </span>
              </div>
              <dl className="mt-2 space-y-1 font-mono text-[11px] text-slate-500 tabular-nums dark:text-slate-400">
                <div className="flex justify-between"><dt>Analytical</dt><dd>{gradCheckResult.analytical.toFixed(6)}</dd></div>
                <div className="flex justify-between"><dt>Numerical</dt><dd>{gradCheckResult.numerical.toFixed(6)}</dd></div>
                <div className="flex justify-between"><dt>Rel error</dt><dd>{gradCheckResult.relativeError.toExponential(2)}</dd></div>
              </dl>
            </div>
          )}

          {/* Checkpoints */}
          <div className="rounded-lg border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-[#12161F]">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Local Checkpoints</h2>
            <div className="mt-3 flex gap-2">
              <input
                type="text"
                value={checkpointName}
                onChange={(e) => setCheckpointName(e.target.value)}
                placeholder="Checkpoint name..."
                aria-label="Checkpoint name"
                className="min-w-0 flex-1 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-800 focus:border-blue-600 focus:outline-none dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
              />
              <button
                type="button"
                onClick={handleSaveCheckpoint}
                disabled={training}
                aria-label="Save local checkpoint"
                className="inline-flex items-center gap-1 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-40 dark:bg-blue-600 dark:hover:bg-blue-500 whitespace-nowrap shrink-0"
              >
                <Save className="h-3.5 w-3.5" />
                <span>Save</span>
              </button>
            </div>

            {checkpoints.length === 0 ? (
              <p className="mt-3 text-xs text-slate-400">No checkpoints saved yet.</p>
            ) : (
              <ul className="mt-3 divide-y divide-slate-200 dark:divide-slate-800">
                {checkpoints.map((cp) => (
                  <li key={cp.id} className="py-2.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-medium text-slate-800 dark:text-slate-200">{cp.name}</span>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => handleDownloadCheckpoint(cp)}
                          aria-label={`Download checkpoint ${cp.name}`}
                          className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:hover:bg-slate-800 dark:hover:text-white"
                        >
                          <Download className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleRestoreCheckpoint(cp)}
                          aria-label={`Restore checkpoint ${cp.name}`}
                          className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-blue-600 dark:hover:bg-slate-800"
                        >
                          <Upload className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteCheckpoint(cp.id)}
                          aria-label={`Delete checkpoint ${cp.name}`}
                          className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-red-600 dark:hover:bg-slate-800"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-slate-400 tabular-nums">
                      step {cp.step} · loss {cp.finalLoss.toFixed(3)} · {cp.checksum}
                    </div>
                  </li>
                ))}
              </ul>
            )}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-400">
                <input
                  type="checkbox"
                  checked={continueRun}
                  onChange={(e) => setContinueRun(e.target.checked)}
                  className="accent-blue-600"
                />
                <span>Continue previous run</span>
              </label>
              <input
                ref={importRef}
                type="file"
                accept=".json"
                onChange={handleImportCheckpointFile}
                className="hidden"
              />
              <button
                type="button"
                onClick={() => importRef.current?.click()}
                className="text-blue-600 hover:underline dark:text-blue-400"
              >
                Import .json
              </button>
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-4">
              <button
                type="button"
                onClick={() => {
                  setHistory([]);
                  setWeightDelta(null);
                }}
                className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
              >
                <RotateCcw className="h-3 w-3" />
                <span>Clear plot history</span>
              </button>
              <button
                type="button"
                disabled={training}
                onClick={() => {
                  model.resetWeights();
                  setHistory([]);
                  setWeightDelta(null);
                  setGradCheckResult(null);
                  onNotify('Restored Nano Transformer weights and AdamW state to initial seed (42).');
                }}
                className="inline-flex items-center gap-1 text-xs text-slate-500 hover:text-slate-800 disabled:opacity-50 dark:hover:text-slate-200"
              >
                <RotateCcw className="h-3 w-3" />
                <span>Reset weights (seed 42)</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
