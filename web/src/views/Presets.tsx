import { useEffect, useState, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ChevronDown, ChevronRight, RotateCcw, Save } from 'lucide-react'
import { api } from '../api'
import {
  Button,
  Card,
  InfoNote,
  NumberInput,
  Overline,
  Segmented,
  Select,
  TextInput,
  Toggle,
} from '../components/ui'
import { formatBytes, formatCompact, formatNumber, t } from '../i18n'
import { navigate, searchParam, usePath } from '../router'
import { run, useAppData, useCan } from '../state'
import type {
  KvQuant,
  LoadPreset,
  MlxDistributedBackend,
  MlxDistributedConfig,
  MlxParallelStrategy,
  MoeDirectIo,
  MoeOffloadMode,
  SplitMode,
  VramEstimate,
} from '../types'
import { FitBadge } from './Models'
import { isModelTunable, TuneButton, TunePanel, useTuneStatus } from './Tune'

const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
const MIN_CONTEXT = 512
const DEFAULT_TARGET = '__default__'
/** Built-in ONNX engine defaults (Enif's `ONNX_DEFAULT_THREADS` / `ONNX_DEFAULT_PARALLEL`). */
const ONNX_DEFAULT_THREADS = 4
const ONNX_DEFAULT_PARALLEL = 2
const ONNX_MAX_PARALLEL = 16
const MAX_CONTEXT = 1_048_576
const DEFAULT_CONTEXT_WARNING = 65_536

function formatContextChip(tokens: number): string {
  if (tokens === 1_048_576) return '1M'
  if (tokens % 1024 === 0) return `${tokens / 1024}K`
  return `${Math.round(tokens / 1000)}K`
}

function ctxToLog(value: number): number {
  const clamped = Math.min(MAX_CONTEXT, Math.max(MIN_CONTEXT, value))
  return Math.log2(clamped)
}

function logToCtx(logVal: number): number {
  const raw = Math.pow(2, logVal)
  if (raw >= MAX_CONTEXT - 8192) return MAX_CONTEXT
  const step = raw < 8192 ? 512 : raw < 32768 ? 1024 : raw < 131072 ? 4096 : raw < 524288 ? 8192 : 16384
  return Math.min(MAX_CONTEXT, Math.max(MIN_CONTEXT, Math.round(raw / step) * step))
}
/** Smallest reusable chunk when cache reuse is switched on (llama.cpp's own presets use 256). */
const DEFAULT_CACHE_REUSE = 256
/** llama.cpp's default RAM for saved prompt caches, as the starting value when set by hand. */
const DEFAULT_PROMPT_CACHE_MIB = 8192
/** Starting value when the MTP draft length is set by hand. */
const DEFAULT_DRAFT_MAX = 3
const DEFAULT_MLX_CACHE_LIMIT_MIB = 4096
const DEFAULT_MLX_KV_GROUP_SIZE = 64
const DEFAULT_MLX_PROMPT_CACHE_SIZE = 10
const DEFAULT_MLX_PROMPT_CACHE_BYTES_MIB = 2048
const MLX_BACKENDS: MlxDistributedBackend[] = ['auto', 'ring', 'jaccl', 'jaccl_ring', 'mpi']

function parseCommaList(raw: string): string[] {
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
}

function defaultMlxDistributed(): MlxDistributedConfig {
  return {
    enabled: false,
    backend: 'auto',
    strategy: 'pipeline',
    hosts: [],
    hostfile: null,
  }
}

/** Warnings for a context length: beyond the model's trained length, or above the preset's own limit. */
export function contextWarnings(preset: LoadPreset, trained: number | null): string[] {
  const out: string[] = []
  if (trained && preset.context_length > trained && preset.rope_scaling === 'none') {
    out.push(t('preset.beyondTrained', { trained: formatNumber(trained, 0) }))
  }
  if (preset.context_warning_above != null && preset.context_length > preset.context_warning_above) {
    out.push(t('preset.aboveWarning', { limit: formatNumber(preset.context_warning_above, 0) }))
  }
  return out
}

/** Default sampling a preset can set (requests may still override them). */
const SAMPLING_FIELDS = [
  { key: 'temperature', label: 'preset.temperature' },
  { key: 'top_p', label: 'preset.topP' },
  { key: 'top_k', label: 'preset.topK' },
  { key: 'min_p', label: 'preset.minP' },
  { key: 'presence_penalty', label: 'preset.presencePenalty' },
  { key: 'repeat_penalty', label: 'preset.repeatPenalty' },
] as const

export function PresetsView() {
  return (
    <div className="mx-auto flex max-w-[93.75rem] flex-col gap-[0.875rem]">
      <div>
        <h1 className="text-2xl font-semibold">{t('nav.presets')}</h1>
        <p className="text-xs text-text-3">{t('preset.pageSubtitle')}</p>
      </div>
      <PresetStudio />
    </div>
  )
}

function Row({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex min-h-[2.125rem] flex-wrap items-center gap-x-4 gap-y-1.5 py-1">
      <div className="w-full shrink-0 sm:w-44">
        <div className="text-[0.8125rem] text-text">{label}</div>
        {hint && <div className="text-[0.6875rem] text-text-3">{hint}</div>}
      </div>
      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">{children}</div>
    </div>
  )
}

function PresetStudio() {
  const { snapshot, config } = useAppData()
  const canOperate = useCan('operator')
  const isAdmin = useCan('admin')
  const path = usePath()
  const queryTarget = searchParam('preset')
  const [target, setTarget] = useState<string>(() => queryTarget ?? DEFAULT_TARGET)
  useEffect(() => {
    if (queryTarget) setTarget(queryTarget)
  }, [path, queryTarget])

  const saved = target === DEFAULT_TARGET ? config.config.default_preset : (config.config.model_presets[target] ?? config.config.default_preset)
  const [preset, setPreset] = useState<LoadPreset>(saved)
  const savedJson = JSON.stringify(saved)
  useEffect(() => setPreset(JSON.parse(savedJson) as LoadPreset), [savedJson, target])
  const [rpcDraft, setRpcDraft] = useState(() => (saved.rpc_servers ?? []).join(', '))
  const [mlxHostsDraft, setMlxHostsDraft] = useState(() => (saved.mlx_distributed?.hosts ?? []).join(', '))
  useEffect(() => {
    setRpcDraft((saved.rpc_servers ?? []).join(', '))
    setMlxHostsDraft((saved.mlx_distributed?.hosts ?? []).join(', '))
  }, [savedJson, target])
  const [mlxOpen, setMlxOpen] = useState(false)
  const dirty = JSON.stringify(preset) !== savedJson
  const hasOwn = target !== DEFAULT_TARGET && target in config.config.model_presets
  const set = <K extends keyof LoadPreset>(key: K, value: LoadPreset[K]) => setPreset((p) => ({ ...p, [key]: value }))
  const setMlxDist = (patch: Partial<MlxDistributedConfig>) =>
    setPreset((p) => ({
      ...p,
      mlx_distributed: { ...(p.mlx_distributed ?? defaultMlxDistributed()), ...patch },
    }))
  const model = snapshot.models.find((m) => m.id === target)
  const engine = model?.engine ?? 'llama_cpp'
  const showMlxExpanded = engine === 'mlx' || mlxOpen
  const hasDistributed =
    (engine !== 'mlx' && (preset.rpc_servers ?? []).some((s) => s.trim().length > 0)) ||
    Boolean(preset.mlx_distributed?.enabled)
  const localVramMib = Math.round(
    snapshot.hardware.gpus.reduce((sum, g) => sum + g.vram_total_bytes, 0) / (1024 * 1024),
  )
  const maxLayers = model?.metadata?.block_count ?? 128
  const physical = snapshot.hardware.cpu_physical_cores
  const gpuCount = snapshot.hardware.gpus.filter((g) => !g.is_integrated).length

  const tune = useTuneStatus()
  const tuneRunning = tune.data?.phase === 'running'
  const tuneForTarget = tune.data != null && tune.data.model_id === target ? tune.data : null

  const estimate = useQuery({
    queryKey: ['estimate', target, preset],
    enabled: model != null,
    queryFn: () => api.post<VramEstimate>('/api/presets/estimate', { model_id: target, preset }),
    placeholderData: (prev) => prev,
  })

  const save = () =>
    run(() => api.post('/api/presets', { model_id: target === DEFAULT_TARGET ? null : target, preset }), t('preset.saved'))
  const reset = () =>
    target === DEFAULT_TARGET
      ? setPreset(saved)
      : run(() => api.post('/api/presets', { model_id: target, preset: null }), t('preset.resetDone'))

  const subtitle =
    engine === 'onnx'
      ? t('preset.subtitle.onnx')
      : engine === 'mlx'
        ? t('preset.subtitle.mlx')
        : engine === 'whisper_cpp'
          ? t('preset.subtitle.whisper_cpp')
          : engine === 'stable_diffusion_cpp'
            ? t('preset.subtitle.stable_diffusion_cpp')
            : t('preset.subtitle')

  return (
    <Card
      title={t('preset.title')}
      subtitle={subtitle}
      actions={
        <>
          <span className="text-xs whitespace-nowrap text-text-3">{t('preset.appliesTo')}</span>
          <Select
            className="w-full max-w-72"
            ariaLabel={t('preset.appliesTo')}
            value={target}
            onChange={setTarget}
            options={[
              { value: DEFAULT_TARGET, label: t('preset.defaultTarget') },
              ...snapshot.models.map((m) => ({ value: m.id, label: m.display_name })),
            ]}
          />
          {canOperate && (
            <>
              {model && isModelTunable(model, preset, snapshot.hardware) && (
                <TuneButton modelId={model.id} modelName={model.display_name} running={tuneRunning} />
              )}
              <Button size="sm" variant="ghost" icon={<RotateCcw className="size-3.5" />} onClick={reset} disabled={target === DEFAULT_TARGET ? !dirty : !hasOwn}>
                {t('preset.reset')}
              </Button>
              <Button size="sm" variant="primary" icon={<Save className="size-3.5" />} onClick={save} disabled={!dirty}>
                {t('preset.save')}
              </Button>
            </>
          )}
        </>
      }
    >
      {tuneRunning && tune.data && tune.data.model_id !== target && (
        <div className="mb-3">
          <InfoNote tone="amber">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>{t('preset.tuneOtherRunning', { model: tune.data.model_id })}</span>
              <Button size="sm" variant="ghost" onClick={() => navigate(`/models?tab=tune&model=${encodeURIComponent(tune.data!.model_id)}`)}>
                {t('preset.openTune')}
              </Button>
            </div>
          </InfoNote>
        </div>
      )}
      {target !== DEFAULT_TARGET && !hasOwn && <p className="mb-3 text-xs text-text-3">{t('preset.inherits')}</p>}
      <fieldset disabled={!canOperate} className="grid grid-cols-1 gap-x-10 xl:grid-cols-2">
        {model && <div className="col-span-full"><Row label={t('preset.ready')} hint={t('preset.readyHint')}>
          <Toggle checked={!!(preset.keep_loaded && preset.load_on_startup)} onChange={v=>setPreset(p=>({...p,keep_loaded:v,load_on_startup:v}))} label={t('preset.readyToggle')}/>
        </Row></div>}
        {((engine !== 'onnx' && engine !== 'mlx' || model?.onnx?.family === 'kokoro' || model?.onnx?.family === 'parakeet_tdt') && snapshot.hardware.gpus.some(g => g.details?.cuda_uuid)) && <div className="col-span-full">
          <Row label={t('preset.device')}><Select ariaLabel={t('preset.device')} value={preset.cuda_device ?? ''} onChange={v => set('cuda_device',v || null)}
            options={[{value:'',label:t('preset.autoDevice')},...snapshot.hardware.gpus.flatMap(g => g.details?.cuda_uuid ? [{value:g.details.cuda_uuid,label:g.index+' · '+g.name}]:[])]} /></Row>
        </div>}
        {engine === 'mlx' ? (
          <div className="col-span-full">
            <Row label={t('preset.residency')} hint={t('preset.residencyHint')}>
              <Toggle checked={preset.keep_loaded ?? false} onChange={(v) => set('keep_loaded', v)} label={t('preset.keepLoaded')} />
              <Toggle checked={preset.load_on_startup ?? false} onChange={(v) => set('load_on_startup', v)} label={t('preset.loadOnStartup')} />
            </Row>
          </div>
        ) : engine === 'onnx' ? (
          <>
            <div>
              <Row label={t('preset.residency')} hint={t('preset.residencyHint')}>
                <Toggle checked={preset.keep_loaded ?? false} onChange={(v) => set('keep_loaded', v)} label={t('preset.keepLoaded')} />
                <Toggle checked={preset.load_on_startup ?? false} onChange={(v) => set('load_on_startup', v)} label={t('preset.loadOnStartup')} />
              </Row>
              {(model?.onnx?.family === 'kokoro' || model?.onnx?.family === 'parakeet_tdt') && (
                <Row label={t('preset.gpuOffload')}>
                  <Toggle checked={preset.gpu_layers !== 0} onChange={(on) => set('gpu_layers', on ? null : 0)} label={t('preset.whisperGpu')} />
                </Row>
              )}
            </div>
            <div>
              <Row label={t('preset.threads')} hint={t('preset.onnxThreadsHint')}>
                <Toggle checked={preset.threads == null} onChange={(auto) => set('threads', auto ? null : ONNX_DEFAULT_THREADS)} label={t('preset.onnxThreadsAuto', { count: ONNX_DEFAULT_THREADS })} />
                {preset.threads != null && (
                  <NumberInput className="w-20" ariaLabel={t('preset.threads')} value={preset.threads} min={1} max={snapshot.hardware.cpu_logical_cores} onChange={(v) => set('threads', v)} />
                )}
              </Row>
              <Row label={t('preset.onnxParallel')} hint={t('preset.onnxParallelHint')}>
                <Toggle checked={preset.parallel_slots == null} onChange={(auto) => set('parallel_slots', auto ? null : ONNX_DEFAULT_PARALLEL)} label={t('preset.onnxParallelAuto', { count: ONNX_DEFAULT_PARALLEL })} />
                {preset.parallel_slots != null && (
                  <NumberInput className="w-20" ariaLabel={t('preset.onnxParallel')} value={preset.parallel_slots} min={1} max={ONNX_MAX_PARALLEL} onChange={(v) => set('parallel_slots', v)} />
                )}
              </Row>
            </div>
          </>
        ) : engine === 'whisper_cpp' ? (
          <>
            <div>
              <Row label={t('preset.residency')} hint={t('preset.residencyHint')}>
                <Toggle checked={preset.keep_loaded ?? false} onChange={(v) => set('keep_loaded', v)} label={t('preset.keepLoaded')} />
                <Toggle checked={preset.load_on_startup ?? false} onChange={(v) => set('load_on_startup', v)} label={t('preset.loadOnStartup')} />
              </Row>
              <Row label={t('preset.gpuOffload')}>
                <Toggle checked={preset.gpu_layers !== 0} onChange={(on) => set('gpu_layers', on ? null : 0)} label={t('preset.whisperGpu')} />
              </Row>
              <Row label={t('preset.flashAttention')}>
                <Toggle checked={preset.flash_attention} onChange={(v) => set('flash_attention', v)} label={t('preset.flashAttentionHint')} />
              </Row>
            </div>
            <div>
              <Row label={t('preset.whisperLanguage')} hint={t('preset.whisperLanguageHint')}>
                <TextInput
                  className="w-32 font-mono"
                  placeholder="auto"
                  value={preset.whisper_language ?? ''}
                  onChange={(e) => set('whisper_language', e.target.value.trim() ? e.target.value.trim() : null)}
                />
              </Row>
              <Row label={t('preset.threads')}>
                <Toggle checked={preset.threads == null} onChange={(auto) => set('threads', auto ? null : physical)} label={t('preset.threadsAuto', { count: physical })} />
                {preset.threads != null && (
                  <NumberInput className="w-20" ariaLabel={t('preset.threads')} value={preset.threads} min={1} max={snapshot.hardware.cpu_logical_cores} onChange={(v) => set('threads', v)} />
                )}
              </Row>
              <Row label={t('preset.extraArgs')}>
                <TextInput
                  className="font-mono"
                  aria-label={t('preset.extraArgs')}
                  placeholder="--vad"
                  value={preset.extra_args.join(' ')}
                  onChange={(e) => set('extra_args', e.target.value.split(/\s+/).filter(Boolean))}
                />
              </Row>
            </div>
          </>
        ) : engine === 'stable_diffusion_cpp' ? (
          <>
            <div>
              <Row label={t('preset.residency')} hint={t('preset.residencyHint')}>
                <Toggle checked={preset.keep_loaded ?? false} onChange={(v) => set('keep_loaded', v)} label={t('preset.keepLoaded')} />
                <Toggle checked={preset.load_on_startup ?? false} onChange={(v) => set('load_on_startup', v)} label={t('preset.loadOnStartup')} />
              </Row>
              <Row label={t('preset.sdOffload')} hint={t('preset.sdOffloadHint')}>
                <Toggle checked={preset.sd_offload_to_cpu ?? false} onChange={(v) => set('sd_offload_to_cpu', v)} label={t('preset.sdOffload')} />
              </Row>
              <Row label={t('preset.sdVaeTiling')} hint={t('preset.sdVaeTilingHint')}>
                <Toggle checked={preset.sd_vae_tiling ?? false} onChange={(v) => set('sd_vae_tiling', v)} label={t('preset.sdVaeTiling')} />
              </Row>
              <Row label={t('preset.flashAttention')}>
                <Toggle checked={preset.flash_attention} onChange={(v) => set('flash_attention', v)} label={t('preset.flashAttentionHint')} />
              </Row>
            </div>
            <div>
              <Row label={t('preset.sdSteps')}>
                <TextInput
                  className="w-24 font-mono"
                  inputMode="numeric"
                  placeholder="auto"
                  value={preset.sd_steps == null ? '' : String(preset.sd_steps)}
                  onChange={(e) => {
                    const v = e.target.value.trim()
                    const n = Number.parseInt(v, 10)
                    set('sd_steps', v === '' || Number.isNaN(n) || n <= 0 ? null : n)
                  }}
                />
              </Row>
              <Row label={t('preset.sdCfgScale')}>
                <TextInput
                  className="w-24 font-mono"
                  inputMode="decimal"
                  placeholder="auto"
                  value={preset.sd_cfg_scale == null ? '' : String(preset.sd_cfg_scale)}
                  onChange={(e) => {
                    const v = e.target.value.trim()
                    const n = Number(v)
                    set('sd_cfg_scale', v === '' || Number.isNaN(n) || n <= 0 ? null : n)
                  }}
                />
              </Row>
              <Row label={t('preset.threads')}>
                <Toggle checked={preset.threads == null} onChange={(auto) => set('threads', auto ? null : physical)} label={t('preset.threadsAuto', { count: physical })} />
                {preset.threads != null && (
                  <NumberInput className="w-20" ariaLabel={t('preset.threads')} value={preset.threads} min={1} max={snapshot.hardware.cpu_logical_cores} onChange={(v) => set('threads', v)} />
                )}
              </Row>
              <Row label={t('preset.extraArgs')}>
                <TextInput
                  className="font-mono"
                  aria-label={t('preset.extraArgs')}
                  placeholder="--sampling-method euler"
                  value={preset.extra_args.join(' ')}
                  onChange={(e) => set('extra_args', e.target.value.split(/\s+/).filter(Boolean))}
                />
              </Row>
              {model?.sd_components && (
                <Row label={t('preset.sdComponents')}>
                  <div className="flex flex-wrap gap-1.5 text-xs font-mono text-text-2">
                    {model.sd_components.vae_path && <span>VAE</span>}
                    {model.sd_components.clip_l_path && <span>CLIP-L</span>}
                    {model.sd_components.clip_g_path && <span>CLIP-G</span>}
                    {model.sd_components.t5xxl_path && <span>T5-XXL</span>}
                    {model.sd_components.llm_path && <span>LLM</span>}
                    <span className="text-text-3">({formatBytes(model.sd_components.total_bytes, 1)})</span>
                  </div>
                </Row>
              )}
            </div>
          </>
        ) : (
        <>
        <div className="col-span-full border-b border-line-soft pb-2 mb-2">
          <Row label={t('preset.context')}>
            <div className="flex w-full flex-col gap-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <Segmented
                  ariaLabel={t('preset.context')}
                  value={CONTEXT_PRESETS.includes(preset.context_length) ? preset.context_length : 0}
                  onChange={(v) => v && set('context_length', v)}
                  options={CONTEXT_PRESETS.map((c) => ({ value: c, label: formatContextChip(c) }))}
                />
                {model?.metadata?.context_length != null &&
                  model.metadata.context_length >= MIN_CONTEXT &&
                  model.metadata.context_length <= MAX_CONTEXT &&
                  !CONTEXT_PRESETS.includes(model.metadata.context_length) && (
                    <Button
                      size="sm"
                      variant={preset.context_length === model.metadata.context_length ? 'primary' : 'secondary'}
                      onClick={() => set('context_length', model.metadata!.context_length!)}
                    >
                      {t('preset.contextNative', { size: formatCompact(model.metadata.context_length) })}
                    </Button>
                  )}
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <input
                  type="range"
                  aria-label={t('preset.contextSlider')}
                  min={Math.log2(MIN_CONTEXT)}
                  max={Math.log2(MAX_CONTEXT)}
                  step={0.01}
                  value={ctxToLog(preset.context_length)}
                  onChange={(e) => set('context_length', logToCtx(Number(e.target.value)))}
                  className="min-w-[12rem] flex-1 accent-[var(--accent)]"
                />
                <NumberInput className="w-32" ariaLabel={t('preset.context')} value={preset.context_length} min={MIN_CONTEXT} max={MAX_CONTEXT} onChange={(v) => set('context_length', v)} />
              </div>
              {contextWarnings(preset, model?.metadata?.context_length ?? null).map((w) => (
                <span key={w} className="text-xs text-amber">{w}</span>
              ))}
            </div>
          </Row>
        </div>
        <div>
          <Row label={t('preset.residency')} hint={t('preset.residencyHint')}>
            <Toggle checked={preset.keep_loaded ?? false} onChange={(v) => set('keep_loaded', v)} label={t('preset.keepLoaded')} />
            <Toggle checked={preset.load_on_startup ?? false} onChange={(v) => set('load_on_startup', v)} label={t('preset.loadOnStartup')} />
          </Row>
          <Row label={t('preset.gpuOffload')} hint={t('preset.gpuOffloadHint')}>
            <Toggle checked={preset.gpu_layers == null} onChange={(all) => set('gpu_layers', all ? null : Math.min(maxLayers, 32))} label={t('preset.allLayers')} />
            {preset.gpu_layers != null && (
              <NumberInput className="w-24" ariaLabel={t('preset.gpuOffload')} value={preset.gpu_layers} min={0} max={maxLayers} onChange={(v) => set('gpu_layers', v)} />
            )}
          </Row>
          <Row label={t('preset.contextWarning')} hint={t('preset.contextWarningHint')}>
            <Toggle
              checked={preset.context_warning_above != null}
              onChange={(on) => set('context_warning_above', on ? Math.min(preset.context_length, DEFAULT_CONTEXT_WARNING) : null)}
              label={t('preset.contextWarningOn')}
            />
            {preset.context_warning_above != null && (
              <NumberInput
                className="w-28"
                ariaLabel={t('preset.contextWarning')}
                value={preset.context_warning_above}
                min={512}
                max={MAX_CONTEXT}
                onChange={(v) => set('context_warning_above', v)}
              />
            )}
          </Row>
          <Row label={t('preset.flashAttention')}>
            <Toggle checked={preset.flash_attention} onChange={(v) => set('flash_attention', v)} label={t('preset.flashAttentionHint')} />
          </Row>
          <Row label={t('preset.batch')}>
            <NumberInput className="w-24" ariaLabel={t('preset.batch')} value={preset.batch_size} min={32} max={16384} onChange={(v) => set('batch_size', v)} />
            <NumberInput className="w-24" ariaLabel={t('preset.ubatch')} value={preset.ubatch_size} min={32} max={16384} onChange={(v) => set('ubatch_size', v)} />
          </Row>
          <Row label={t('preset.memory')}>
            <Toggle checked={preset.mmap} onChange={(v) => set('mmap', v)} label="mmap" />
            <Toggle checked={preset.mlock} onChange={(v) => set('mlock', v)} label="mlock" />
            <Toggle checked={preset.embeddings} onChange={(v) => set('embeddings', v)} label={t('preset.embeddings')} />
            <Toggle checked={preset.reranking ?? false} onChange={(v) => set('reranking', v)} label={t('preset.reranking')} />
          </Row>
          <Row label={t('preset.moeOffload')} hint={t('preset.moeOffloadHint')}>
            <Segmented<MoeOffloadMode>
              ariaLabel={t('preset.moeOffload')}
              value={preset.moe_offload}
              onChange={(v) => set('moe_offload', v)}
              options={[
                { value: 'auto', label: t('preset.auto') },
                { value: 'off', label: t('preset.off') },
                { value: 'all_cpu', label: t('preset.allCpu') },
                { value: 'first_n_layers', label: t('preset.firstN') },
              ]}
            />
            {preset.moe_offload === 'first_n_layers' && (
              <NumberInput className="w-20" ariaLabel={t('preset.firstN')} value={preset.moe_cpu_layers ?? 1} min={1} max={maxLayers} onChange={(v) => set('moe_cpu_layers', v)} />
            )}
          </Row>
          <Row label={t('preset.moeCache')} hint={t('preset.moeCpuShareHint')}>
            <Toggle checked={preset.moe_cache_mib == null} onChange={(auto) => set('moe_cache_mib', auto ? null : 0)} label={t('preset.auto')} />
            {preset.moe_cache_mib != null && (
              <NumberInput className="w-28" ariaLabel={t('preset.moeCache')} value={preset.moe_cache_mib} min={0} max={1_048_576} onChange={(v) => set('moe_cache_mib', v)} />
            )}
            <Toggle
              checked={preset.moe_cache_cpu_share == null}
              onChange={(auto) => set('moe_cache_cpu_share', auto ? null : 0.95)}
              label={`${t('preset.moeCpuShare')}: ${t('preset.auto')}`}
            />
            {preset.moe_cache_cpu_share != null && (
              <label className="flex items-center gap-1 text-xs text-text-3">
                <NumberInput
                  className="w-20"
                  ariaLabel={t('preset.moeCpuShare')}
                  value={Math.round(preset.moe_cache_cpu_share * 100)}
                  min={0}
                  max={100}
                  onChange={(v) => set('moe_cache_cpu_share', Math.min(1, Math.max(0, v / 100)))}
                />
                %
              </label>
            )}
          </Row>
          <Row
            label={t('preset.moePin')}
            hint={snapshot.runtime?.capabilities?.moe_pin ? t('preset.moePinHint') : t('preset.moePinUnsupported')}
          >
            <Toggle
              checked={(preset.moe_pin_mib ?? 0) > 0}
              onChange={(on) => set('moe_pin_mib', on ? 4096 : null)}
              label={t('preset.moePin')}
            />
            {(preset.moe_pin_mib ?? 0) > 0 && (
              <>
                <NumberInput
                  className="w-28"
                  ariaLabel={t('preset.moePin')}
                  value={preset.moe_pin_mib ?? 4096}
                  min={256}
                  max={1_048_576}
                  onChange={(v) => set('moe_pin_mib', v)}
                />
                <Toggle
                  checked={preset.moe_pin_warmup == null}
                  onChange={(auto) => set('moe_pin_warmup', auto ? null : 256)}
                  label={t('preset.moePinWarmupAuto')}
                />
                {preset.moe_pin_warmup != null && (
                  <NumberInput
                    className="w-24"
                    ariaLabel={t('preset.moePinWarmup')}
                    value={preset.moe_pin_warmup}
                    min={16}
                    max={65536}
                    onChange={(v) => set('moe_pin_warmup', v)}
                  />
                )}
              </>
            )}
            <Toggle
              checked={(preset.moe_expert_stats ?? false) || (preset.moe_pin_mib ?? 0) > 0}
              onChange={(on) => set('moe_expert_stats', on)}
              label={t('preset.moeExpertStats')}
            />
          </Row>
          <Row label={t('preset.directIo')}>
            <Segmented<MoeDirectIo>
              ariaLabel={t('preset.directIo')}
              value={preset.moe_direct_io}
              onChange={(v) => set('moe_direct_io', v)}
              options={[
                { value: 'auto', label: t('preset.auto') },
                { value: 'force_on', label: t('preset.forceOn') },
                { value: 'force_off', label: t('preset.forceOff') },
              ]}
            />
          </Row>
        </div>
        <div>
          <Row label={t('preset.kvCache')} hint={t('preset.kvCacheHint')}>
            {(['kv_cache_k', 'kv_cache_v'] as const).map((key) => (
              <Segmented<KvQuant>
                key={key}
                ariaLabel={key}
                value={preset[key]}
                onChange={(v) => set(key, v)}
                options={[
                  { value: 'f16', label: 'f16' },
                  { value: 'q8_0', label: 'q8_0' },
                  { value: 'q4_0', label: 'q4_0' },
                ]}
              />
            ))}
          </Row>
          <Row label={t('preset.threads')}>
            <Toggle checked={preset.threads == null} onChange={(auto) => set('threads', auto ? null : physical)} label={t('preset.threadsAuto', { count: physical })} />
            {preset.threads != null && (
              <NumberInput className="w-20" ariaLabel={t('preset.threads')} value={preset.threads} min={1} max={snapshot.hardware.cpu_logical_cores} onChange={(v) => set('threads', v)} />
            )}
          </Row>
          <Row label={t('preset.split')} hint={gpuCount > 1 ? t('preset.splitHint', { count: gpuCount }) : t('preset.splitSingle')}>
            <Segmented<SplitMode>
              ariaLabel={t('preset.split')}
              value={preset.split_mode}
              onChange={(v) => set('split_mode', v)}
              options={[
                { value: 'layer', label: t('preset.splitLayer') },
                { value: 'row', label: t('preset.splitRow') },
                { value: 'none', label: t('preset.splitNone') },
              ]}
            />
            <TextInput
              className="w-36 font-mono"
              aria-label={t('preset.tensorSplit')}
              placeholder={gpuCount > 1 ? Array(gpuCount).fill('1').join(',') : '1'}
              value={preset.tensor_split ?? ''}
              onChange={(e) => set('tensor_split', e.target.value.trim() ? e.target.value : null)}
            />
          </Row>
          <Row label={t('preset.parallel')} hint={t('preset.parallelHint')}>
            <Toggle checked={preset.parallel_slots == null} onChange={(auto) => set('parallel_slots', auto ? null : 1)} label={t('preset.auto')} />
            {preset.parallel_slots != null && (
              <NumberInput className="w-20" ariaLabel={t('preset.parallel')} value={preset.parallel_slots} min={1} max={64} onChange={(v) => set('parallel_slots', v)} />
            )}
            <Toggle checked={preset.kv_unified ?? false} onChange={(v) => set('kv_unified', v)} label={t('preset.kvUnified')} />
          </Row>
          <Row label={t('preset.speculative')} hint={t('preset.speculativeHint')}>
            <Toggle
              checked={(preset.speculative ?? 'off') === 'mtp'}
              onChange={(on) => set('speculative', on ? 'mtp' : 'off')}
              label={t('preset.mtp')}
            />
            {preset.speculative === 'mtp' && (
              <>
                <Toggle
                  checked={preset.spec_draft_max == null}
                  onChange={(auto) => set('spec_draft_max', auto ? null : DEFAULT_DRAFT_MAX)}
                  label={t('preset.draftAuto')}
                />
                {preset.spec_draft_max != null && (
                  <NumberInput className="w-16" ariaLabel={t('preset.draftMax')} value={preset.spec_draft_max} min={1} max={16} onChange={(v) => set('spec_draft_max', v)} />
                )}
              </>
            )}
          </Row>
          <Row label={t('preset.promptCache')} hint={t('preset.promptCacheHint')}>
            <Toggle
              checked={preset.cache_reuse != null}
              onChange={(on) => set('cache_reuse', on ? DEFAULT_CACHE_REUSE : null)}
              label={t('preset.cacheReuse')}
            />
            {preset.cache_reuse != null && (
              <NumberInput className="w-20" ariaLabel={t('preset.cacheReuse')} value={preset.cache_reuse} min={1} max={8192} onChange={(v) => set('cache_reuse', v)} />
            )}
            <Toggle
              checked={preset.prompt_cache_ram_mib == null}
              onChange={(auto) => set('prompt_cache_ram_mib', auto ? null : DEFAULT_PROMPT_CACHE_MIB)}
              label={t('preset.cacheRamAuto')}
            />
            {preset.prompt_cache_ram_mib != null && (
              <>
                <NumberInput className="w-24" ariaLabel={t('preset.cacheRam')} value={preset.prompt_cache_ram_mib} min={0} max={1_048_576} onChange={(v) => set('prompt_cache_ram_mib', v)} />
                <span className="text-xs text-text-3">MiB</span>
              </>
            )}
          </Row>
          <Row label={t('preset.sampling')} hint={t('preset.samplingHint')}>
            {SAMPLING_FIELDS.map((f) => (
              <label key={f.key} className="flex items-center gap-1.5 text-xs text-text-3">
                {t(f.label)}
                <TextInput
                  className="w-16 font-mono"
                  inputMode="decimal"
                  placeholder="–"
                  value={preset[f.key] == null ? '' : String(preset[f.key])}
                  onChange={(e) => {
                    const v = e.target.value.trim()
                    const n = Number(v)
                    set(f.key, v === '' || Number.isNaN(n) ? null : n)
                  }}
                />
              </label>
            ))}
          </Row>
          <Row label={t('preset.extraArgs')}>
            <TextInput
              className="font-mono"
              aria-label={t('preset.extraArgs')}
              placeholder="--seed 42"
              value={preset.extra_args.join(' ')}
              onChange={(e) => set('extra_args', e.target.value.split(/\s+/).filter(Boolean))}
            />
          </Row>
        </div>
        </>
        )}
      </fieldset>
      <div className="mt-5 border-t border-line-soft pt-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <Overline>{t('preset.multiPodTitle')}</Overline>
          {engine !== 'mlx' && (
            <button
              type="button"
              onClick={() => setMlxOpen((v) => !v)}
              className="flex items-center gap-1 text-xs font-medium text-text-3 hover:text-text"
            >
              {mlxOpen ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
              {t('preset.mlxToggle')}
            </button>
          )}
        </div>
        {!isAdmin && (
          <div className="mt-2">
            <InfoNote tone="accent">{t('preset.multiPodAdminHint')}</InfoNote>
          </div>
        )}
        <fieldset disabled={!canOperate} className="mt-2 grid grid-cols-1 gap-x-10 xl:grid-cols-2">
          {engine !== 'mlx' && (
            <div className="col-span-full">
              <Row label={t('preset.rpcServers')} hint={t('preset.rpcServersHint')}>
                <TextInput
                  className="font-mono"
                  aria-label={t('preset.rpcServers')}
                  disabled={!isAdmin}
                  placeholder={t('preset.rpcServersPlaceholder')}
                  value={rpcDraft}
                  onChange={(e) => {
                    const raw = e.target.value
                    setRpcDraft(raw)
                    set('rpc_servers', parseCommaList(raw))
                  }}
                />
              </Row>
            </div>
          )}
          {showMlxExpanded && (
            <>
              <div>
                <Row label={t('preset.mlxKvBits')}>
                  <Segmented<string>
                    ariaLabel={t('preset.mlxKvBits')}
                    value={preset.mlx_kv_bits == null ? 'auto' : String(preset.mlx_kv_bits)}
                    onChange={(v) => set('mlx_kv_bits', v === 'auto' ? null : Number(v))}
                    options={[
                      { value: 'auto', label: t('preset.mlxKvBitsAuto') },
                      { value: '2', label: '2' },
                      { value: '3', label: '3' },
                      { value: '4', label: '4' },
                      { value: '6', label: '6' },
                      { value: '8', label: '8' },
                    ]}
                  />
                  {preset.mlx_kv_bits != null && (
                    <div className="basis-full pt-1">
                      <InfoNote tone="amber">{t('preset.mlxKvBitsBatchWarning')}</InfoNote>
                    </div>
                  )}
                </Row>
                {preset.mlx_kv_bits != null && (
                  <Row label={t('preset.mlxKvGroupSize')} hint={t('preset.mlxKvGroupSizeHint')}>
                    <Toggle
                      checked={preset.mlx_kv_group_size == null}
                      onChange={(auto) => set('mlx_kv_group_size', auto ? null : DEFAULT_MLX_KV_GROUP_SIZE)}
                      label={t('preset.auto')}
                    />
                    {preset.mlx_kv_group_size != null && (
                      <NumberInput
                        className="w-24"
                        ariaLabel={t('preset.mlxKvGroupSize')}
                        value={preset.mlx_kv_group_size}
                        min={1}
                        max={4096}
                        onChange={(v) => set('mlx_kv_group_size', v)}
                      />
                    )}
                  </Row>
                )}
                <Row label={t('preset.mlxCacheLimit')} hint={t('preset.mlxCacheLimitHint')}>
                  <Toggle
                    checked={preset.mlx_cache_limit_mib == null}
                    onChange={(auto) => set('mlx_cache_limit_mib', auto ? null : DEFAULT_MLX_CACHE_LIMIT_MIB)}
                    label={t('preset.auto')}
                  />
                  {preset.mlx_cache_limit_mib != null && (
                    <NumberInput
                      className="w-28"
                      ariaLabel={t('preset.mlxCacheLimit')}
                      value={preset.mlx_cache_limit_mib}
                      min={0}
                      max={1_048_576}
                      onChange={(v) => set('mlx_cache_limit_mib', v)}
                    />
                  )}
                </Row>
                <Row label={t('preset.mlxPromptCacheSize')} hint={t('preset.mlxPromptCacheSizeHint')}>
                  <Toggle
                    checked={preset.mlx_prompt_cache_size == null}
                    onChange={(auto) => set('mlx_prompt_cache_size', auto ? null : DEFAULT_MLX_PROMPT_CACHE_SIZE)}
                    label={t('preset.auto')}
                  />
                  {preset.mlx_prompt_cache_size != null && (
                    <NumberInput
                      className="w-24"
                      ariaLabel={t('preset.mlxPromptCacheSize')}
                      value={preset.mlx_prompt_cache_size}
                      min={0}
                      max={10000}
                      onChange={(v) => set('mlx_prompt_cache_size', v)}
                    />
                  )}
                </Row>
                <Row label={t('preset.mlxPromptCacheBytes')} hint={t('preset.mlxPromptCacheBytesHint')}>
                  <Toggle
                    checked={preset.mlx_prompt_cache_bytes_mib == null}
                    onChange={(auto) => set('mlx_prompt_cache_bytes_mib', auto ? null : DEFAULT_MLX_PROMPT_CACHE_BYTES_MIB)}
                    label={t('preset.auto')}
                  />
                  {preset.mlx_prompt_cache_bytes_mib != null && (
                    <NumberInput
                      className="w-28"
                      ariaLabel={t('preset.mlxPromptCacheBytes')}
                      value={preset.mlx_prompt_cache_bytes_mib}
                      min={0}
                      max={1_048_576}
                      onChange={(v) => set('mlx_prompt_cache_bytes_mib', v)}
                    />
                  )}
                </Row>
              </div>
              <div>
                <Row label={t('preset.mlxAdapterPath')} hint={t('preset.mlxAdapterPathHint')}>
                  <TextInput
                    className="font-mono"
                    aria-label={t('preset.mlxAdapterPath')}
                    placeholder={t('preset.mlxAdapterPathPlaceholder')}
                    value={preset.mlx_adapter_path ?? ''}
                    onChange={(e) => set('mlx_adapter_path', e.target.value.trim() ? e.target.value : null)}
                  />
                </Row>
                <Row label={t('preset.mlxDraftModel')} hint={t('preset.mlxDraftModelHint')}>
                  <TextInput
                    className="font-mono"
                    aria-label={t('preset.mlxDraftModel')}
                    placeholder={t('preset.mlxDraftModelPlaceholder')}
                    value={preset.mlx_draft_model ?? ''}
                    onChange={(e) => set('mlx_draft_model', e.target.value.trim() ? e.target.value : null)}
                  />
                </Row>
                <Row label={t('preset.mlxTrustRemoteCode')} hint={t('preset.mlxTrustRemoteCodeHint')}>
                  <Toggle
                    checked={Boolean(preset.mlx_trust_remote_code)}
                    onChange={(v) => set('mlx_trust_remote_code', v)}
                    label={t('preset.mlxTrustRemoteCode')}
                  />
                </Row>
                <Row label={t('preset.mlxDistributed')} hint={t('preset.mlxDistributedDesc')}>
                  <Toggle
                    checked={Boolean(preset.mlx_distributed?.enabled)}
                    disabled={!isAdmin}
                    onChange={(enabled) =>
                      enabled
                        ? setMlxDist({ enabled: true })
                        : set('mlx_distributed', preset.mlx_distributed ? { ...preset.mlx_distributed, enabled: false } : null)
                    }
                    label={t('preset.mlxDistributed')}
                  />
                </Row>
                {preset.mlx_distributed?.enabled && (
                  <>
                    <Row label={t('preset.mlxBackend')}>
                      <Select<MlxDistributedBackend>
                        ariaLabel={t('preset.mlxBackend')}
                        className="w-40 font-mono"
                        disabled={!isAdmin}
                        value={preset.mlx_distributed.backend}
                        onChange={(backend) => setMlxDist({ backend })}
                        options={MLX_BACKENDS.map((b) => ({ value: b, label: t(`preset.mlxBackend.${b}`) }))}
                      />
                    </Row>
                    <Row label={t('preset.mlxStrategy')}>
                      <Segmented<MlxParallelStrategy>
                        ariaLabel={t('preset.mlxStrategy')}
                        disabled={!isAdmin}
                        value={preset.mlx_distributed.strategy}
                        onChange={(strategy) => setMlxDist({ strategy })}
                        options={[
                          { value: 'pipeline', label: t('preset.mlxStrategy.pipeline') },
                          { value: 'tensor', label: t('preset.mlxStrategy.tensor') },
                        ]}
                      />
                    </Row>
                    <Row label={t('preset.mlxHosts')} hint={t('preset.mlxHostsHint')}>
                      <TextInput
                        className="font-mono"
                        aria-label={t('preset.mlxHosts')}
                        disabled={!isAdmin}
                        placeholder={t('preset.mlxHostsPlaceholder')}
                        value={mlxHostsDraft}
                        onChange={(e) => {
                          const raw = e.target.value
                          setMlxHostsDraft(raw)
                          setMlxDist({ hosts: parseCommaList(raw) })
                        }}
                      />
                    </Row>
                    <Row label={t('preset.mlxHostfile')}>
                      <TextInput
                        className="font-mono"
                        aria-label={t('preset.mlxHostfile')}
                        disabled={!isAdmin}
                        placeholder={t('preset.mlxHostfilePlaceholder')}
                        value={preset.mlx_distributed.hostfile ?? ''}
                        onChange={(e) => setMlxDist({ hostfile: e.target.value.trim() || null })}
                      />
                    </Row>
                  </>
                )}
              </div>
            </>
          )}
          {hasDistributed && (
            <div className="col-span-full">
              <Row label={t('preset.distributedVram')} hint={t('preset.distributedVramHint')}>
                <Toggle
                  checked={preset.distributed_vram_mib == null}
                  onChange={(auto) =>
                    set('distributed_vram_mib', auto ? null : Math.max(16384, localVramMib * 2))
                  }
                  label={t('preset.distributedVramAuto')}
                />
                {preset.distributed_vram_mib != null && (
                  <NumberInput
                    className="w-32"
                    ariaLabel={t('preset.distributedVram')}
                    value={preset.distributed_vram_mib}
                    min={0}
                    max={16_777_216}
                    onChange={(v) => set('distributed_vram_mib', v)}
                  />
                )}
              </Row>
            </div>
          )}
        </fieldset>
      </div>
      {tuneForTarget && <TunePanel status={tuneForTarget} canOperate={canOperate} />}
      {model && (engine === 'llama_cpp' || engine === 'mlx') && estimate.data && <BudgetBar estimate={estimate.data} />}
    </Card>
  )
}

function BudgetBar({ estimate }: { estimate: VramEstimate }) {
  const cap = Math.max(estimate.available_vram_bytes, estimate.total_required_bytes, 1)
  const parts = [
    { label: t('preset.budgetWeights'), bytes: estimate.weights_bytes, color: 'var(--slot-1)' },
    { label: t('preset.budgetKv'), bytes: estimate.kv_cache_bytes, color: 'var(--slot-4)' },
    { label: t('preset.budgetCompute'), bytes: estimate.compute_overhead_bytes, color: 'var(--slot-3)' },
  ]
  const plan = estimate.moe_plan
  const distNodes = estimate.distributed_nodes ?? 1
  const localBytes = estimate.local_vram_required_bytes
  return (
    <div className="mt-5 border-t border-line-soft pt-4">
      <div className="flex flex-wrap items-center gap-3">
        <Overline>{t('preset.budget')}</Overline>
        <div className="flex-1" />
        {distNodes > 1 && localBytes != null && (
          <span className="tabular text-xs text-text-3">
            {t('preset.budgetDistributed', { nodes: distNodes, local: formatBytes(localBytes, 2) })}
          </span>
        )}
        <span className="tabular text-xs text-text-2">
          {t('preset.budgetTotal', { need: formatBytes(estimate.total_required_bytes, 2), vram: formatBytes(estimate.available_vram_bytes, 2) })}
        </span>
        <FitBadge fit={estimate.fit} />
      </div>
      <div className="relative mt-2 flex h-3 gap-[0.125rem] overflow-hidden rounded bg-raised">
        {parts.map((p) => (
          <div key={p.label} className="slot-swatch h-full" style={{ width: `${(p.bytes / cap) * 100}%`, background: p.color }} title={`${p.label}: ${formatBytes(p.bytes, 2)}`} />
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs">
        {parts.map((p) => (
          <span key={p.label} className="flex items-center gap-1.5">
            <span className="slot-swatch size-2 rounded-sm" style={{ background: p.color }} />
            <span className="text-text-3">{p.label}</span>
            <span className="tabular text-text">{formatBytes(p.bytes, 2)}</span>
          </span>
        ))}
        {plan?.is_moe && plan.action !== 'none' && (
          <span className="text-amber">
            {typeof plan.action === 'object'
              ? t('preset.planFirstN', { layers: plan.action.first_n_layers, host: formatBytes(plan.host_expert_bytes, 2) })
              : t('preset.planAllCpu', { host: formatBytes(plan.host_expert_bytes, 2) })}
          </span>
        )}
      </div>
    </div>
  )
}
