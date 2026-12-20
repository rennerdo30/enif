import { useEffect, useMemo, useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  ArrowUpDown,
  Clock,
  Download as DownloadIcon,
  Eject,
  FolderInput,
  Gauge,
  Heart,
  Lock,
  Pause,
  Play,
  RefreshCw,
  Scissors,
  Search,
  SlidersHorizontal,
  Sparkles,
  Copy,
  Trash2,
  X,
} from 'lucide-react'
import { api, type DiscoverFormat } from '../api'
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorNote,
  Field,
  Meter,
  Modal,
  Select,
  Segmented,
  TextInput,
  Toggle,
  cx,
} from '../components/ui'
import { formatBytes, formatCompact, formatDate, formatNumber, formatParams, t } from '../i18n'
import { navigate, searchParam, usePath } from '../router'
import { errorMessage, run, toast, useAppData, useCan } from '../state'
import type { Download, FitLevel, HfOption, HfRepo, HfRepoFile, LocalModel, VramEstimate } from '../types'
import { ConvertPanel, isConvertActive } from './ConvertPanel'
import { AutoTuneView, isModelTunable, useTuneStatus } from './Tune'

type Tab = 'library' | 'discover' | 'convert' | 'tune' | 'downloads'

function parseModelsTab(raw: string | null, canOperate: boolean): Tab {
  if (raw === 'discover' && canOperate) return 'discover'
  if (raw === 'convert' && canOperate) return 'convert'
  if (raw === 'tune' && canOperate) return 'tune'
  if (raw === 'downloads') return 'downloads'
  return 'library'
}

export function ModelsView() {
  const { snapshot } = useAppData()
  const canOperate = useCan('operator')
  const path = usePath()
  const queryTab = searchParam('tab')
  const queryModel = searchParam('model')
  const [tab, setTab] = useState<Tab>(() => parseModelsTab(queryTab, canOperate))
  const [convertModelId, setConvertModelId] = useState<string | null>(null)
  const [convertHfRepo, setConvertHfRepo] = useState<string | null>(null)
  const [tuneModelId, setTuneModelId] = useState<string | null>(() => queryModel)
  const tune = useTuneStatus()

  useEffect(() => {
    if (queryTab) setTab(parseModelsTab(queryTab, canOperate))
    if (queryModel) setTuneModelId(queryModel)
  }, [path, queryTab, queryModel, canOperate])

  const active = snapshot.downloads.filter((d) => d.status === 'downloading' || d.status === 'queued' || d.status === 'verifying').length
  const converting = isConvertActive(snapshot.convert)
  const tuning = tune.data?.phase === 'running'
  const openQuantize = (modelId: string) => {
    setConvertModelId(modelId)
    setConvertHfRepo(null)
    setTab('convert')
  }
  const openConvertRepo = (repoId: string) => {
    setConvertHfRepo(repoId)
    setConvertModelId(null)
    setTab('convert')
  }
  const openTune = (modelId: string) => {
    setTuneModelId(modelId)
    setTab('tune')
  }
  return (
    <div className="mx-auto flex max-w-[93.75rem] flex-col gap-[0.875rem]">
      <div className="flex flex-wrap items-center gap-4">
        <h1 className="text-2xl font-semibold">{t('nav.models')}</h1>
        <Segmented
          ariaLabel={t('nav.models')}
          value={tab}
          onChange={setTab}
          options={[
            { value: 'library', label: t('models.tabLibrary', { count: snapshot.models.length }) },
            ...(canOperate ? [{ value: 'discover' as const, label: t('models.tabDiscover') }] : []),
            ...(canOperate
              ? [{ value: 'convert' as const, label: converting ? t('models.tabConvertActive') : t('models.tabConvert') }]
              : []),
            ...(canOperate
              ? [{ value: 'tune' as const, label: tuning ? t('models.tabTuneActive') : t('models.tabTune') }]
              : []),
            { value: 'downloads', label: active ? t('models.tabDownloadsActive', { count: active }) : t('models.tabDownloads') },
          ]}
        />
      </div>
      {tab === 'library' && <Library onQuantize={openQuantize} onTune={openTune} />}
      {tab === 'discover' && canOperate && <Discover onStarted={() => setTab('downloads')} onConvertRepo={openConvertRepo} />}
      {tab === 'convert' && canOperate && (
        <ConvertPanel
          initialModelId={convertModelId}
          initialHfRepo={convertHfRepo}
          onDoneViewLibrary={() => setTab('library')}
        />
      )}
      {tab === 'tune' && canOperate && (
        <AutoTuneView
          initialModelId={tuneModelId}
          onOpenPreset={(modelId) => navigate(`/presets?preset=${encodeURIComponent(modelId)}`)}
        />
      )}
      {tab === 'downloads' && <Downloads downloads={snapshot.downloads} />}
    </div>
  )
}

const FIT_TONE: Record<FitLevel, 'green' | 'amber' | 'violet' | 'red' | 'neutral'> = {
  full_gpu: 'green',
  partial_offload: 'amber',
  nvme_streaming: 'violet',
  too_large: 'red',
  unknown: 'neutral',
}

/** Format label Enif gives ONNX speech models (Hugging Face options and local models). */
const ONNX_QUANT = 'ONNX'
/** Architecture shown for ONNX speech models (the only supported family is tiny-voca). */
const ONNX_ARCHITECTURE = 'tiny-voca'

export function FitBadge({ fit }: { fit: FitLevel }) {
  return <Badge tone={FIT_TONE[fit]}>{t(`fit.${fit}`)}</Badge>
}

/** Fit of a model that runs on the CPU (built-in ONNX engine): no VRAM, no GPU model slot. */
function CpuFitBadge() {
  return <Badge tone="green" title={t('models.cpuHint')}>{t('fit.cpu')}</Badge>
}

function onnxPrefersGpu(model: LocalModel): boolean {
  const fam = model.onnx?.family
  return fam === 'kokoro' || fam === 'parakeet_tdt'
}

function onnxArchitecture(model: LocalModel): string {
  switch (model.onnx?.family) {
    case 'kokoro':
      return 'kokoro'
    case 'parakeet_tdt':
      return 'parakeet-tdt'
    default:
      return ONNX_ARCHITECTURE
  }
}

function ModelFit({ model }: { model: LocalModel }) {
  const { config } = useAppData()
  const preset = config.config.model_presets[model.id] ?? config.config.default_preset
  if (model.engine === 'onnx' && (!onnxPrefersGpu(model) || preset.gpu_layers === 0)) return <CpuFitBadge />
  return <GpuModelFit model={model} />
}

function GpuModelFit({ model }: { model: LocalModel }) {
  const { config } = useAppData()
  const preset = config.config.model_presets[model.id] ?? config.config.default_preset
  const { data } = useQuery({
    queryKey: ['estimate', model.id, preset],
    queryFn: () => api.post<VramEstimate>('/api/presets/estimate', { model_id: model.id, preset }),
    staleTime: 60_000,
  })
  if (!data) return <span className="text-xs text-text-4">…</span>
  return <FitBadge fit={data.fit} />
}

function Library({ onQuantize, onTune }: { onQuantize: (modelId: string) => void; onTune: (modelId: string) => void }) {
  const { snapshot, config } = useAppData()
  const canOperate = useCan('operator')
  const isAdmin = useCan('admin')
  const [filter, setFilter] = useState('')
  const [importing, setImporting] = useState(false)
  const [variantOf, setVariantOf] = useState<LocalModel | null>(null)
  const loaded = new Map(snapshot.slots.map((s) => [s.model_id, s]))
  const models = useMemo(() => {
    const f = filter.trim().toLowerCase()
    return f ? snapshot.models.filter((m) => m.id.toLowerCase().includes(f) || m.display_name.toLowerCase().includes(f)) : snapshot.models
  }, [snapshot.models, filter])

  return (
    <Card
      title={t('models.library')}
      subtitle={t('models.libraryCount', { count: snapshot.models.length })}
      bodyClassName="p-0"
      actions={
        <>
          <div className="relative w-56">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-text-3" aria-hidden />
            <TextInput aria-label={t('models.filter')} placeholder={t('models.filter')} value={filter} onChange={(e) => setFilter(e.target.value)} className="pl-8" />
          </div>
          {isAdmin && (
            <Button size="sm" variant="ghost" icon={<FolderInput className="size-3.5" />} onClick={() => setImporting((v) => !v)}>
              {t('models.import')}
            </Button>
          )}
          {canOperate && (
            <Button size="sm" variant="ghost" icon={<RefreshCw className="size-3.5" />} onClick={() => run(() => api.post('/api/models/rescan'), t('models.rescanned'))}>
              {t('models.rescan')}
            </Button>
          )}
        </>
      }
    >
      {importing && <ImportForm onDone={() => setImporting(false)} />}
      {models.length === 0 ? (
        <EmptyState icon={<DownloadIcon className="size-6" />} title={snapshot.models.length ? t('models.noMatch') : t('models.emptyLibrary')}>
          {!snapshot.models.length && t('models.emptyLibraryHint')}
        </EmptyState>
      ) : (
        <div className="overflow-x-auto">
          <table className="model-library w-full text-left text-[0.8125rem]">
            <thead className="text-[0.6562rem] tracking-wider text-text-3 uppercase">
              <tr className="border-b border-line-soft">
                <th className="px-[1.125rem] py-2 font-semibold">{t('models.colModel')}</th>
                <th className="px-2 py-2 font-semibold">{t('models.colArch')}</th>
                <th className="px-2 py-2 text-right font-semibold">{t('models.colParams')}</th>
                <th className="px-2 py-2 font-semibold">{t('models.colQuant')}</th>
                <th className="px-2 py-2 text-right font-semibold">{t('models.colSize')}</th>
                <th className="px-2 py-2 font-semibold">{t('models.colFit')}</th>
                <th className="py-2 pr-[1.125rem] pl-2 text-right font-semibold">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const slot = loaded.get(m.id)
                const meta = m.metadata
                const moe = meta?.expert_count && meta.expert_count > 1
                return (
                  <tr key={m.id} className="border-b border-line-soft last:border-0 hover:bg-hover">
                    <td className="max-w-[26.25rem] px-[1.125rem] py-2.5">
                      <div className="flex items-center gap-2">
                        <span className="truncate font-medium" title={m.id}>
                          {m.display_name}
                        </span>
                        {slot && <Badge tone="green">{t('models.inMemory')}</Badge>}
                        {moe && <Badge tone="violet">{t('models.moe', { experts: meta?.expert_count ?? 0, active: meta?.expert_used_count ?? 0 })}</Badge>}
                        {!meta?.generates_audio && (meta?.supports_vision || m.mmproj_path != null) && <Badge tone="accent">{t('models.vision')}</Badge>}
                        {(m.engine === 'whisper_cpp' || m.onnx?.task === 'transcription') && <Badge tone="accent">{t('models.stt')}</Badge>}
                        {(meta?.generates_audio || (m.engine === 'onnx' && m.onnx?.task !== 'transcription')) && <Badge tone="accent">{t('models.tts')}</Badge>}
                        {m.engine === 'onnx' && !onnxPrefersGpu(m) && <Badge title={t('models.cpuHint')}>{t('models.cpu')}</Badge>}
                        {m.engine === 'mlx' && <Badge tone="violet">{t('models.mlx')}</Badge>}
                        {m.engine === 'stable_diffusion_cpp' && <Badge tone="violet">{t('models.image')}</Badge>}
                        {meta?.is_embedding_model && <Badge>{t('models.embedding')}</Badge>}
                        {(meta?.is_rerank_model || m.id.toLowerCase().includes('rerank')) && <Badge>{t('models.rerank')}</Badge>}
                        {config.config.model_presets[m.id]?.keep_loaded && <Badge tone="green">{t('models.pinned')}</Badge>}
                        {m.variant_of && (
                          <Badge title={m.variant_of}>{t('models.variantOf', { model: m.variant_of.split('/').pop() ?? m.variant_of })}</Badge>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-x-2 truncate font-mono text-xs text-text-3">
                        <span className="truncate">{m.id}</span>
                        {m.engine === 'mlx' && (meta?.block_count || meta?.context_length) && (
                          <span className="font-sans text-text-3">
                            {meta.block_count && meta.context_length
                              ? t('models.mlxMeta', { layers: meta.block_count, ctx: formatCompact(meta.context_length) })
                              : meta.block_count
                                ? t('models.mlxLayers', { layers: meta.block_count })
                                : t('models.mlxContext', { ctx: formatCompact(meta.context_length ?? 0) })}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-2 py-2.5 text-text-2">{meta?.architecture ?? (m.onnx ? onnxArchitecture(m) : '–')}</td>
                    <td className="tabular px-2 py-2.5 text-right text-text-2">{meta?.parameter_count ? formatParams(meta.parameter_count) : '–'}</td>
                    <td className="px-2 py-2.5 font-mono text-xs text-text-2">{m.quant ?? '–'}</td>
                    <td className="tabular px-2 py-2.5 text-right text-text-2">{formatBytes(m.total_bytes, 1)}</td>
                    <td className="px-2 py-2.5">
                      <ModelFit model={m} />
                    </td>
                    <td className="py-2.5 pr-[1.125rem] pl-2">
                      <div className="flex justify-end gap-1.5">
                        <Button
                          size="sm"
                          variant="ghost"
                          title={t('models.preset')}
                          icon={<SlidersHorizontal className="size-3.5" />}
                          onClick={() => navigate(`/presets?preset=${encodeURIComponent(m.id)}`)}
                        >
                          <span className="sr-only">{t('models.preset')}</span>
                        </Button>
                        {canOperate &&
                          isModelTunable(m, config.config.model_presets[m.id] ?? config.config.default_preset, snapshot.hardware) && (
                            <Button
                              size="sm"
                              variant="ghost"
                              title={t('models.tune')}
                              icon={<Gauge className="size-3.5" />}
                              onClick={() => onTune(m.id)}
                            >
                              <span className="sr-only">{t('models.tune')}</span>
                            </Button>
                          )}
                        {canOperate && (m.engine ?? 'llama_cpp') === 'llama_cpp' && !m.variant_of && (
                          <Button
                            size="sm"
                            variant="ghost"
                            title={t('models.quantize')}
                            icon={<Scissors className="size-3.5" />}
                            onClick={() => onQuantize(m.id)}
                          >
                            <span className="sr-only">{t('models.quantize')}</span>
                          </Button>
                        )}
                        {isAdmin && !m.variant_of && (
                          <Button size="sm" variant="ghost" title={t('models.addVariant')} icon={<Copy className="size-3.5" />} onClick={() => setVariantOf(m)}>
                            <span className="sr-only">{t('models.addVariant')}</span>
                          </Button>
                        )}
                        {isAdmin && m.variant_of && (
                          <Button
                            size="sm"
                            variant="ghost"
                            title={t('models.removeVariant')}
                            icon={<Trash2 className="size-3.5" />}
                            onClick={() =>
                              window.confirm(t('models.confirmRemoveVariant', { name: m.display_name })) &&
                              run(() => api.del(`/api/variants/${m.id.split('/').map(encodeURIComponent).join('/')}`), t('models.variantRemoved', { name: m.display_name }))
                            }
                          >
                            <span className="sr-only">{t('models.removeVariant')}</span>
                          </Button>
                        )}
                        {canOperate &&
                          (slot ? (
                            <Button size="sm" icon={<Eject className="size-3.5" />} onClick={() => run(() => api.post('/api/models/unload', { model_id: m.id }))}>
                              {t('server.unload')}
                            </Button>
                          ) : (
                            <Button
                              size="sm"
                              variant="primary"
                              icon={<Play className="size-3.5" />}
                              onClick={() => run(() => api.post('/api/models/load', { model_id: m.id }), t('models.loadStarted', { model: m.display_name }))}
                            >
                              {t('server.load')}
                            </Button>
                          ))}
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      {variantOf && <VariantModal base={variantOf} onClose={() => setVariantOf(null)} />}
    </Card>
  )
}

function ImportForm({ onDone }: { onDone: () => void }) {
  const [path, setPath] = useState('')
  const [copy, setCopy] = useState(false)
  const [busy, setBusy] = useState(false)
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true)
    const ok = await run(() => api.post('/api/models/import', { path: path.trim(), copy }), t('models.imported'))
    setBusy(false)
    if (ok) onDone()
  }
  return (
    <form onSubmit={submit} className="flex flex-wrap items-end gap-3 border-b border-line-soft bg-raised/40 px-[1.125rem] py-3">
      <label className="flex min-w-[17.5rem] flex-1 flex-col gap-1.5">
        <span className="text-xs font-medium text-text-2">{t('models.importPath')}</span>
        <TextInput className="font-mono" placeholder="/srv/models/model-Q4_K_M.gguf" value={path} onChange={(e) => setPath(e.target.value)} />
      </label>
      <Toggle checked={copy} onChange={setCopy} label={t('models.importCopy')} />
      <Button type="submit" variant="primary" busy={busy} disabled={!path.trim()}>
        {t('models.import')}
      </Button>
    </form>
  )
}

/** KV cache and compute buffers at default settings, on top of the weights. */
const QUICK_FIT_OVERHEAD = 1.15
/** Names of mixture-of-experts models (active-parameter suffix like A3B, or known families). */
const MOE_NAME = /-a\d+(\.\d+)?b\b|moe|mixtral|gpt-oss|qwen3-?next|deepseek-(v[34]|r1)/i
/** Speculative-decoding draft files (`mtp-*.gguf` and similar), fallback when `is_draft` is absent. */
const MTP_FILE = /(^|[/_-])(mtp|dflash\d*)([_-]|\.gguf$)/i
/** Hub tags identifying repos for incompatible runtimes that should not appear in server recommendations. */
const EXCLUDED_RECOMMENDATION_TAGS = new Set(['comfyui', 'comfyui-gguf', 'audio.cpp'])
const DERIVATIVE_TAG_OR_NAME = /\b(uncensored|abliterated|abliteration|heretic)\b/i

function isMoeRepo(repo: HfRepo | null | undefined): boolean {
  if (!repo) return false
  if (MOE_NAME.test(repo.id)) return true
  return repo.tags.some((tag) => {
    const lower = tag.toLowerCase()
    return lower === 'moe' || lower === 'mixture-of-experts' || lower.endsWith('_moe') || lower.endsWith('-moe')
  })
}

function isMlxQuant(quant: string | null | undefined): boolean {
  return quant === 'MLX' || (quant?.startsWith('MLX-') ?? false)
}

function mlxQuickFit(bytes: number, vram: number, contextLength = 8192): FitLevel {
  if (vram <= 0) return 'unknown'
  const mib = 1024 * 1024
  const ctx = Math.max(512, contextLength)
  const kv = Math.max(bytes * 0.12 * (ctx / 8192), 64 * mib)
  const compute = Math.max(bytes * 0.15, 512 * mib)
  return bytes + kv + compute <= vram * 0.95 ? 'full_gpu' : 'too_large'
}

function quickFit(name: string, bytes: number, vram: number, ram: number, isMoe = false): FitLevel {
  const need = bytes * QUICK_FIT_OVERHEAD
  if (vram > 0 && need <= vram) return 'full_gpu'
  if (need <= vram + ram) return 'partial_offload'
  // Only MoE models can stream experts from disk; a dense model this large does not run.
  return isMoe || MOE_NAME.test(name) ? 'nvme_streaming' : 'too_large'
}

type HfSort = 'trending' | 'downloads' | 'likes' | 'last_modified' | 'created_at' | 'size'
type HfDirection = 'desc' | 'asc'

type RepoFit = { file: HfRepoFile; fit: FitLevel; cpu: boolean }
type Recommendation = {
  repo: HfRepo
  best: RepoFit
  score: number
  isNew: boolean
  isHot: boolean
}

const FIT_RANK: Record<FitLevel, number> = {
  full_gpu: 0,
  partial_offload: 1,
  nvme_streaming: 2,
  too_large: 3,
  unknown: 4,
}

const FIT_SCORE: Record<FitLevel, number> = {
  full_gpu: 100,
  partial_offload: 65,
  nvme_streaming: 35,
  too_large: 0,
  unknown: 0,
}

function primaryRepoFiles(repo: HfRepo): HfRepoFile[] {
  return repo.files.filter((file) => !file.is_auxiliary)
}

/** The smallest main model artifact is the useful repository-level size for comparison. */
function repoSize(repo: HfRepo): number | null {
  const sizes = primaryRepoFiles(repo).map((file) => file.total_bytes)
  return sizes.length ? Math.min(...sizes) : null
}

/**
 * Ranks quantization quality within the same loadable fit tier.
 * - On `full_gpu`, prefer practical high quality (`Q8_0` → `Q4_K_M`) over tiny 1–2 bit quants
 *   and over 16-bit bloat that wastes KV cache room.
 * - On `partial_offload` / `nvme_streaming`, prefer the `Q4` sweet spot so more layers stay on GPU.
 */
function quantPreference(quant: string | null, fit: FitLevel): number {
  const q = (quant ?? '').toUpperCase()
  const fullGpu = fit === 'full_gpu'
  if (q.startsWith('MLX-')) {
    const bitsMatch = q.match(/^MLX-(\d+)BIT/)
    const bits = bitsMatch ? Number(bitsMatch[1]) : 0
    if (bits >= 8) return fullGpu ? 90 : 50
    if (bits === 6) return fullGpu ? 85 : 60
    if (bits === 5) return fullGpu ? 80 : 80
    if (bits === 4) return fullGpu ? 75 : 90
    if (bits === 3) return fullGpu ? 55 : 70
    if (bits === 2) return fullGpu ? 35 : 40
    return fullGpu ? 45 : 50
  }
  if (q === 'MLX') return fullGpu ? 40 : 45
  if (/^Q8/.test(q)) return fullGpu ? 90 : 50
  if (/^Q6/.test(q)) return fullGpu ? 85 : 60
  if (/^I?Q5/.test(q)) return fullGpu ? 80 : 80
  if (/^I?Q4/.test(q)) return fullGpu ? 75 : 90
  if (/^I?Q3/.test(q)) return fullGpu ? 55 : 70
  if (/^(BF16|F16|FP16|F32|FP32)$/.test(q)) return fullGpu ? 50 : 10
  if (/^I?Q2/.test(q)) return fullGpu ? 35 : 40
  if (/^I?Q1/.test(q)) return fullGpu ? 15 : 20
  return fullGpu ? 40 : 45
}

function isBetterRepoFit(candidate: RepoFit, current: RepoFit): boolean {
  if (FIT_RANK[candidate.fit] !== FIT_RANK[current.fit]) {
    return FIT_RANK[candidate.fit] < FIT_RANK[current.fit]
  }
  const candPref = quantPreference(candidate.file.quant, candidate.fit)
  const currPref = quantPreference(current.file.quant, current.fit)
  if (candPref !== currPref) return candPref > currPref
  // Within the same quant tier: on full GPU prefer the fuller variant (e.g. Q4_K_XL over Q4_K_S);
  // when offloading/streaming prefer the smaller file so more layers stay in VRAM.
  return candidate.fit === 'full_gpu'
    ? candidate.file.total_bytes > current.file.total_bytes
    : candidate.file.total_bytes < current.file.total_bytes
}

/** Best loadable quantization in a repository, using the same estimate as the file panel. */
function bestRepoFit(repo: HfRepo, vram: number, ram: number, contextLength = 8192): RepoFit | null {
  const moe = isMoeRepo(repo)
  let best: RepoFit | null = null
  for (const file of primaryRepoFiles(repo)) {
    const cpu = file.quant === ONNX_QUANT
    const fit: FitLevel = cpu
      ? 'full_gpu'
      : isMlxQuant(file.quant)
        ? mlxQuickFit(file.total_bytes, vram, contextLength)
        : quickFit(`${repo.id}/${file.display_name}`, file.total_bytes, vram, ram, moe)
    const candidate = { file, fit, cpu }
    if (!best || isBetterRepoFit(candidate, best)) {
      best = candidate
    }
  }
  return best
}

/** Canonical base-model key used to avoid recommending multiple re-quants of the same model. */
function baseModelKey(repo: HfRepo): string {
  const baseTag =
    repo.tags.find((tag) => tag.startsWith('base_model:quantized:')) ??
    repo.tags.find((tag) => tag.startsWith('base_model:finetune:')) ??
    repo.tags.find((tag) => tag.startsWith('base_model:'))
  const raw = baseTag ? baseTag.slice(baseTag.lastIndexOf(':') + 1) : repo.id
  const name = raw.includes('/') ? raw.slice(raw.lastIndexOf('/') + 1) : raw
  return name
    .toLowerCase()
    .replace(/-(gguf|mlx|[23468]bit|ud|imatrix|uncensored|abliterated|heretic|gsq|rco|instruct|it|chat|bf16|fp16|f16)(?=-|$)/g, '')
    .replace(/[^a-z0-9.]+/g, '-')
    .replace(/^-|-$/g, '')
}

function isDerivativeVariant(repo: HfRepo): boolean {
  return DERIVATIVE_TAG_OR_NAME.test(repo.id) || repo.tags.some((tag) => DERIVATIVE_TAG_OR_NAME.test(tag))
}

function isEligibleRecommendation(repo: HfRepo, best: RepoFit | null): best is RepoFit {
  if (!best || repo.files_error || best.fit === 'too_large') return false
  if (repo.downloads < 100 && repo.likes < 10) return false
  if (repo.tags.some((tag) => EXCLUDED_RECOMMENDATION_TAGS.has(tag.toLowerCase()))) return false
  return true
}

function repoAgeDays(iso: string | null, now: number): number | null {
  if (!iso) return null
  const timestamp = Date.parse(iso)
  return Number.isFinite(timestamp) ? Math.max(0, (now - timestamp) / 86_400_000) : null
}

function recommendationScore(repo: HfRepo, best: RepoFit, hasToken: boolean, now: number): number {
  const createdAge = repoAgeDays(repo.created_at, now)
  const recency = createdAge == null ? 0 : createdAge <= 14 ? 12 : createdAge <= 30 ? 8 : createdAge <= 90 ? 4 : 0
  const trending = Math.log10(Math.max(0, repo.trending_score ?? 0) + 1) * 18
  const popularity = Math.log10(repo.downloads + 1) * 3 + Math.log10(repo.likes + 1) * 4
  const derivativePenalty = isDerivativeVariant(repo) ? 15 : 0
  const accessPenalty = repo.gated && !hasToken ? 15 : 0
  return FIT_SCORE[best.fit] + trending + popularity + recency - derivativePenalty - accessPenalty
}

function Discover({ onStarted, onConvertRepo }: { onStarted: () => void; onConvertRepo: (repoId: string) => void }) {
  const { snapshot, config } = useAppData()
  const [format, setFormat] = useState<DiscoverFormat>('gguf')
  const [query, setQuery] = useState('')
  const [submitted, setSubmitted] = useState('')
  const [repo, setRepo] = useState<string | null>(null)
  const [sort, setSort] = useState<HfSort>('trending')
  const [direction, setDirection] = useState<HfDirection>('desc')
  const isSafetensors = format === 'safetensors'
  const isMlx = format === 'mlx'
  const search = useQuery({
    queryKey: ['hf-search', format, submitted, sort, direction],
    queryFn: () =>
      api.get<{ results: HfRepo[] }>(
        `/api/hf/search?q=${encodeURIComponent(submitted)}&format=${format}&sort=${sort}&direction=${direction}`,
      ),
    staleTime: 60_000,
  })
  const trending = useQuery({
    queryKey: ['hf-search', format, '', 'trending', 'desc'],
    queryFn: () => api.get<{ results: HfRepo[] }>(`/api/hf/search?q=&format=${format}&sort=trending&direction=desc`),
    staleTime: 60_000,
  })
  const popular = useQuery({
    queryKey: ['hf-search', format, '', 'downloads', 'desc'],
    queryFn: () => api.get<{ results: HfRepo[] }>(`/api/hf/search?q=&format=${format}&sort=downloads&direction=desc`),
    staleTime: 60_000,
  })
  const files = useQuery({
    queryKey: ['hf-files', repo],
    enabled: repo != null && !isSafetensors,
    queryFn: () => api.get<{ files: HfOption[] }>(`/api/hf/files?repo=${encodeURIComponent(repo ?? '')}`),
  })
  const hw = snapshot.hardware
  const vram = hw.gpus.filter((g) => !g.is_integrated).reduce((a, g) => a + g.vram_total_bytes, 0)
  const ram = hw.ram_total_bytes
  const defaultCtx = config.config.default_preset.context_length ?? 8192
  const hasToken = config.secrets.hf_token
  const selectedRepo = useMemo(() => {
    if (!repo) return null
    for (const list of [search.data?.results, trending.data?.results, popular.data?.results]) {
      const found = list?.find((r) => r.id === repo)
      if (found) return found
    }
    return null
  }, [repo, search.data, trending.data, popular.data])
  const recommendations = useMemo(() => {
    const now = Date.now()
    const trendingRepos = trending.data?.results ?? []
    const popularRepos = popular.data?.results ?? []
    const byId = new Map<string, HfRepo>()
    for (const r of [...popularRepos, ...trendingRepos]) {
      const existing = byId.get(r.id)
      // Prefer the entry with usable file metadata if one pool hit a transient tree error.
      if (!existing || (existing.files_error && !r.files_error)) {
        byId.set(r.id, r)
      }
    }
    const ranked: Recommendation[] = []
    for (const r of byId.values()) {
      const best = bestRepoFit(r, vram, ram, defaultCtx)
      if (!isEligibleRecommendation(r, best)) continue
      const createdAge = repoAgeDays(r.created_at, now)
      ranked.push({
        repo: r,
        best,
        score: recommendationScore(r, best, hasToken, now),
        isNew: createdAge != null && createdAge <= 21,
        isHot: (r.trending_score ?? 0) >= 50,
      })
    }
    ranked.sort((a, b) => b.score - a.score || a.repo.id.localeCompare(b.repo.id))
    // Keep at most one repository per base model so multiple quantizations of the same model
    // do not crowd out other families.
    const picked: Recommendation[] = []
    const seenBases = new Set<string>()
    for (const item of ranked) {
      const base = baseModelKey(item.repo)
      if (base && seenBases.has(base)) continue
      if (base) seenBases.add(base)
      picked.push(item)
      if (picked.length >= 6) break
    }
    return picked
  }, [trending.data, popular.data, vram, ram, defaultCtx, hasToken])

  const safetensorsRecs = useMemo(() => {
    if (!isSafetensors) return []
    const now = Date.now()
    const byId = new Map<string, HfRepo>()
    for (const r of [...(popular.data?.results ?? []), ...(trending.data?.results ?? [])]) {
      if (r.downloads < 100 && r.likes < 10) continue
      if ((r.safetensors_count ?? 0) === 0 || (r.safetensors_total_bytes ?? 0) === 0) continue
      if (r.tags.some((tag) => EXCLUDED_RECOMMENDATION_TAGS.has(tag.toLowerCase()))) continue
      const existing = byId.get(r.id)
      if (!existing || (existing.safetensors_total_bytes == null && r.safetensors_total_bytes != null)) {
        byId.set(r.id, r)
      }
    }
    const ranked = [...byId.values()].map((r) => {
      const createdAge = repoAgeDays(r.created_at, now)
      const recency = createdAge == null ? 0 : createdAge <= 14 ? 12 : createdAge <= 30 ? 8 : createdAge <= 90 ? 4 : 0
      const trendingScore = Math.log10(Math.max(0, r.trending_score ?? 0) + 1) * 18
      const popularity = Math.log10(r.downloads + 1) * 3 + Math.log10(r.likes + 1) * 4
      const accessPenalty = r.gated && !hasToken ? 15 : 0
      return {
        repo: r,
        score: trendingScore + popularity + recency - accessPenalty,
        isNew: createdAge != null && createdAge <= 21,
        isHot: (r.trending_score ?? 0) >= 50,
      }
    })
    ranked.sort((a, b) => b.score - a.score || a.repo.id.localeCompare(b.repo.id))
    return ranked.slice(0, 6)
  }, [isSafetensors, trending.data, popular.data, hasToken])

  const download = (option: HfOption) =>
    run(() => api.post('/api/downloads', { option }), t('models.downloadStarted', { name: option.display_name })).then((ok) => ok && onStarted())

  const clearSearch = () => {
    setQuery('')
    setSubmitted('')
    setRepo(null)
  }

  const changeFormat = (next: DiscoverFormat) => {
    if (next === format) return
    setFormat(next)
    setRepo(null)
  }

  const downloadableFiles = files.data?.files.filter(
    (f) => !f.is_auxiliary || f.is_mmproj || f.is_draft || MTP_FILE.test(f.display_name),
  )

  return (
    <div className="flex flex-col gap-[0.875rem]">
      {!isSafetensors && recommendations.length > 0 && (
        <Card
          title={t('discover.recommendations')}
          subtitle={isMlx ? t('discover.recommendationsSubMlx') : t('discover.recommendationsSub')}
          bodyClassName="p-0"
        >
          <div className="grid gap-3 p-[1.125rem] md:grid-cols-3">
            {recommendations.map(({ repo: r, best, isNew, isHot }) => (
              <button
                key={r.id}
                onClick={() => setRepo(r.id)}
                className={cx(
                  'flex min-w-0 flex-col gap-3 rounded-lg border border-line-soft p-3 text-left hover:bg-hover',
                  repo === r.id && 'border-accent/50 bg-raised',
                )}
              >
                <div className="flex items-start gap-2">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <Sparkles className="size-3.5 shrink-0 text-accent" aria-hidden />
                      <span className="truncate font-medium" title={r.id}>{r.id}</span>
                    </div>
                    <div className="mt-1 truncate font-mono text-xs text-text-3" title={best.file.display_name}>
                      {best.file.display_name}
                    </div>
                  </div>
                  {best.cpu ? <CpuFitBadge /> : <FitBadge fit={best.fit} />}
                </div>
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-text-3">
                  <span className="tabular">{formatBytes(best.file.total_bytes, 1)}</span>
                  <span className="tabular flex items-center gap-1">
                    <DownloadIcon className="size-3" aria-hidden /> {formatCompact(r.downloads)}
                  </span>
                  <span className="tabular flex items-center gap-1">
                    <Heart className="size-3" aria-hidden /> {formatCompact(r.likes)}
                  </span>
                  <span className="flex items-center gap-1">
                    <Clock className="size-3" aria-hidden />
                    {r.last_modified ? formatDate(r.last_modified) : t('discover.dateUnknown')}
                  </span>
                </div>
                {(isNew || isHot || r.gated) && (
                  <div className="flex flex-wrap gap-1 self-start">
                    {isHot && <Badge tone="violet">{t('discover.hot')}</Badge>}
                    {isNew && <Badge tone="accent">{t('discover.new')}</Badge>}
                    {r.gated && (
                      <Badge tone="amber">
                        <Lock className="size-3" aria-hidden /> {t('discover.gated')}
                      </Badge>
                    )}
                  </div>
                )}
              </button>
            ))}
          </div>
        </Card>
      )}
      {isSafetensors && safetensorsRecs.length > 0 && (
        <Card
          title={t('discover.recommendations')}
          subtitle={t('discover.subtitleSafetensors')}
          bodyClassName="p-0"
        >
          <div className="grid gap-3 p-[1.125rem] md:grid-cols-3">
            {safetensorsRecs.map(({ repo: r, isNew, isHot }) => (
              <button
                key={r.id}
                onClick={() => setRepo(r.id)}
                className={cx(
                  'flex min-w-0 flex-col gap-3 rounded-lg border border-line-soft p-3 text-left hover:bg-hover',
                  repo === r.id && 'border-accent/50 bg-raised',
                )}
              >
                <div className="flex items-start gap-2">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <Sparkles className="size-3.5 shrink-0 text-accent" aria-hidden />
                      <span className="truncate font-medium" title={r.id}>{r.id}</span>
                    </div>
                    <div className="mt-1 truncate font-mono text-xs text-text-3">
                      {r.safetensors_count != null
                        ? t('discover.safetensorsShards', { count: r.safetensors_count })
                        : t('discover.formatSafetensors')}
                    </div>
                  </div>
                  <Badge tone="accent">{t('discover.formatSafetensors')}</Badge>
                </div>
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-text-3 whitespace-nowrap">
                  <span className="tabular">
                    {r.safetensors_total_bytes != null
                      ? formatBytes(r.safetensors_total_bytes, 1)
                      : t('discover.safetensorsNoSize')}
                  </span>
                  <span className="tabular flex items-center gap-1">
                    <DownloadIcon className="size-3" aria-hidden /> {formatCompact(r.downloads)}
                  </span>
                  <span className="tabular flex items-center gap-1">
                    <Heart className="size-3" aria-hidden /> {formatCompact(r.likes)}
                  </span>
                  <span className="flex items-center gap-1">
                    <Clock className="size-3" aria-hidden />
                    {r.last_modified ? formatDate(r.last_modified) : t('discover.dateUnknown')}
                  </span>
                </div>
                {(isNew || isHot || r.gated) && (
                  <div className="flex flex-wrap gap-1 self-start">
                    {isHot && <Badge tone="violet">{t('discover.hot')}</Badge>}
                    {isNew && <Badge tone="accent">{t('discover.new')}</Badge>}
                    {r.gated && (
                      <Badge tone="amber">
                        <Lock className="size-3" aria-hidden /> {t('discover.gated')}
                      </Badge>
                    )}
                  </div>
                )}
              </button>
            ))}
          </div>
        </Card>
      )}
      <div className="grid grid-cols-1 gap-[0.875rem] xl:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <Card
          title={t('discover.title')}
          subtitle={isSafetensors ? t('discover.subtitleSafetensors') : isMlx ? t('discover.subtitleMlx') : t('discover.subtitle')}
          bodyClassName="p-0"
        >
          <form
            className="flex flex-wrap gap-2 border-b border-line-soft px-[1.125rem] py-3"
            onSubmit={(e) => {
              e.preventDefault()
              setSubmitted(query.trim())
              setRepo(null)
            }}
          >
            <div className="relative min-w-[12rem] flex-1">
              <TextInput
                aria-label={t('discover.search')}
                placeholder={t('discover.placeholder')}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className={query || submitted ? 'pr-7' : undefined}
              />
              {(query || submitted) && (
                <button
                  type="button"
                  aria-label={t('discover.clear')}
                  title={t('discover.clear')}
                  onClick={clearSearch}
                  className="absolute top-1/2 right-1.5 -translate-y-1/2 rounded p-0.5 text-text-3 hover:text-text"
                >
                  <X className="size-3.5" aria-hidden />
                </button>
              )}
            </div>
            <Button
              type="submit"
              variant="primary"
              icon={<Search className="size-3.5" />}
              disabled={!query.trim() && !submitted}
              busy={search.isFetching}
            >
              {t('discover.search')}
            </Button>
          </form>
          <div className="flex flex-wrap items-center gap-2 border-b border-line-soft px-[1.125rem] py-2">
            <Segmented<DiscoverFormat>
              ariaLabel={t('discover.format')}
              value={format}
              onChange={changeFormat}
              options={[
                { value: 'gguf', label: t('discover.formatGguf') },
                { value: 'safetensors', label: t('discover.formatSafetensors') },
                { value: 'mlx', label: t('discover.formatMlx') },
              ]}
            />
            <Select
              ariaLabel={t('discover.sort')}
              value={sort}
              onChange={(value) => {
                setSort(value)
                setDirection(value === 'size' ? 'asc' : 'desc')
                setRepo(null)
              }}
              className="w-40"
              options={[
                { value: 'trending', label: t('discover.sortTrending') },
                { value: 'downloads', label: t('discover.sortDownloads') },
                { value: 'likes', label: t('discover.sortLikes') },
                { value: 'last_modified', label: t('discover.sortModified') },
                { value: 'created_at', label: t('discover.sortCreated') },
                { value: 'size', label: t('discover.sortSize') },
              ]}
            />
            <Button
              size="sm"
              variant="ghost"
              icon={<ArrowUpDown className="size-3.5" />}
              title={t('discover.direction')}
              onClick={() => setDirection((value) => (value === 'desc' ? 'asc' : 'desc'))}
            >
              {direction === 'desc' ? t('discover.descending') : t('discover.ascending')}
            </Button>
            <span className="ml-auto text-xs text-text-3">
              {t('discover.resultCount', { count: search.data?.results.length ?? 0 })}
            </span>
          </div>
          {search.isError && (
            <div className="p-[1.125rem]">
              <ErrorNote>{errorMessage(search.error)}</ErrorNote>
            </div>
          )}
          {search.isFetching && !search.data && <EmptyState title={t('common.loading')} />}
          {search.data && search.data.results.length === 0 && (
            <EmptyState
              title={
                isSafetensors
                  ? t('discover.noResultsSafetensors')
                  : isMlx
                    ? t('discover.noResultsMlx')
                    : t('discover.noResults')
              }
            />
          )}
          <ul className="max-h-[35rem] overflow-y-auto">
            {search.data?.results.map((r) => {
              const best = isSafetensors ? null : bestRepoFit(r, vram, ram, defaultCtx)
              const size = isSafetensors
                ? (r.safetensors_total_bytes ?? null)
                : isMlx
                  ? (repoSize(r) ?? r.safetensors_total_bytes ?? null)
                  : repoSize(r)
              return (
                <li key={r.id}>
                  <button
                    onClick={() => setRepo(r.id)}
                    className={cx(
                      'flex w-full flex-col gap-2 border-b border-line-soft px-[1.125rem] py-3 text-left hover:bg-hover',
                      repo === r.id && 'bg-raised',
                    )}
                  >
                    <div className="flex w-full items-start gap-2">
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="truncate font-medium" title={r.id}>{r.id}</span>
                          {r.gated && (
                            <Badge tone="amber">
                              <Lock className="size-3" aria-hidden /> {t('discover.gated')}
                            </Badge>
                          )}
                        </div>
                        {isSafetensors ? (
                          <div className="mt-0.5 truncate font-mono text-xs text-text-3">
                            {r.safetensors_count != null
                              ? t('discover.safetensorsShards', { count: r.safetensors_count })
                              : r.files_error
                                ? t('discover.filesUnavailable')
                                : t('discover.formatSafetensors')}
                          </div>
                        ) : isMlx ? (
                          <div className="mt-0.5 truncate font-mono text-xs text-text-3" title={best?.file.display_name}>
                            {best
                              ? best.file.display_name
                              : r.safetensors_count != null
                                ? t('discover.safetensorsShards', { count: r.safetensors_count })
                                : r.files_error
                                  ? t('discover.filesUnavailable')
                                  : t('discover.formatMlx')}
                          </div>
                        ) : (
                          <div className="mt-0.5 truncate font-mono text-xs text-text-3" title={best?.file.display_name}>
                            {best ? best.file.display_name : r.files_error ? t('discover.filesUnavailable') : t('discover.noFiles')}
                          </div>
                        )}
                      </div>
                      {isSafetensors ? (
                        <Badge tone="accent">{t('discover.formatSafetensors')}</Badge>
                      ) : best ? (
                        best.cpu ? <CpuFitBadge /> : <FitBadge fit={best.fit} />
                      ) : isMlx && r.safetensors_total_bytes != null && r.safetensors_total_bytes > 0 ? (
                        <FitBadge fit={mlxQuickFit(r.safetensors_total_bytes, vram, defaultCtx)} />
                      ) : (
                        <FitBadge fit="unknown" />
                      )}
                    </div>
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-text-3">
                      <span className="tabular">
                        {isSafetensors
                          ? size == null
                            ? t('discover.safetensorsNoSize')
                            : formatBytes(size, 1)
                          : isMlx
                            ? size == null
                              ? t('discover.sizeUnknown')
                              : formatBytes(size, 1)
                            : size == null
                              ? t('discover.sizeUnknown')
                              : t('discover.fromSize', { size: formatBytes(size, 1) })}
                      </span>
                      <span className="flex items-center gap-1">
                        <Clock className="size-3" aria-hidden />
                        {r.last_modified ? t('discover.modified', { date: formatDate(r.last_modified) }) : t('discover.dateUnknown')}
                      </span>
                      <span className="tabular flex items-center gap-1">
                        <DownloadIcon className="size-3" aria-hidden /> {formatCompact(r.downloads)}
                      </span>
                      <span className="tabular flex items-center gap-1">
                        <Heart className="size-3" aria-hidden /> {formatCompact(r.likes)}
                      </span>
                    </div>
                  </button>
                </li>
              )
            })}
          </ul>
        </Card>
        <Card
          title={repo ?? t('discover.files')}
          subtitle={
            repo
              ? isSafetensors
                ? t('discover.filesSubSafetensors')
                : isMlx
                  ? t('discover.filesSubMlx')
                  : t('discover.filesSub')
              : undefined
          }
          bodyClassName="p-0"
        >
          {!repo && <EmptyState title={t('discover.pickRepo')} />}
          {repo && isSafetensors && selectedRepo && (
            <div className="flex flex-col gap-4 p-[1.125rem]">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm font-semibold text-text">{selectedRepo.id}</span>
                <Badge tone="accent">{t('discover.formatSafetensors')}</Badge>
                {selectedRepo.gated && (
                  <Badge tone="amber">
                    <Lock className="size-3" aria-hidden /> {t('discover.gated')}
                  </Badge>
                )}
              </div>
              <p className="text-xs text-text-2">{t('discover.safetensorsSummary')}</p>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                <div className="rounded-md border border-line-soft bg-raised/30 p-3">
                  <div className="text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">
                    {t('discover.safetensorsSize')}
                  </div>
                  <div className="tabular mt-1 text-base font-semibold text-text">
                    {selectedRepo.safetensors_total_bytes != null
                      ? formatBytes(selectedRepo.safetensors_total_bytes, 1)
                      : t('discover.sizeUnknown')}
                  </div>
                </div>
                <div className="rounded-md border border-line-soft bg-raised/30 p-3">
                  <div className="text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">
                    {t('discover.safetensorsFiles')}
                  </div>
                  <div className="tabular mt-1 text-base font-semibold text-text">
                    {selectedRepo.safetensors_count != null
                      ? t('discover.safetensorsShards', { count: selectedRepo.safetensors_count })
                      : '–'}
                  </div>
                </div>
                <div className="rounded-md border border-line-soft bg-raised/30 p-3">
                  <div className="text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">
                    {t('discover.safetensorsUpdated')}
                  </div>
                  <div className="mt-1 text-sm font-medium text-text">
                    {selectedRepo.last_modified ? formatDate(selectedRepo.last_modified) : t('discover.dateUnknown')}
                  </div>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-4 text-xs text-text-3">
                <span className="tabular flex items-center gap-1">
                  <DownloadIcon className="size-3.5" aria-hidden />
                  {formatCompact(selectedRepo.downloads)} {t('discover.safetensorsDownloads')}
                </span>
                <span className="tabular flex items-center gap-1">
                  <Heart className="size-3.5" aria-hidden />
                  {formatCompact(selectedRepo.likes)} {t('discover.safetensorsLikes')}
                </span>
              </div>
              <div className="border-t border-line-soft pt-4">
                <Button variant="primary" onClick={() => onConvertRepo(selectedRepo.id)}>
                  {t('discover.convertAction')}
                </Button>
              </div>
            </div>
          )}
          {repo && !isSafetensors && files.isFetching && <EmptyState title={t('common.loading')} />}
          {repo && !isSafetensors && files.isError && (
            <div className="p-[1.125rem]">
              <ErrorNote>{errorMessage(files.error)}</ErrorNote>
            </div>
          )}
          {repo && !isSafetensors && downloadableFiles && !files.isFetching && downloadableFiles.length === 0 && (
            <EmptyState title={t('discover.noFiles')} />
          )}
          {repo && !isSafetensors && downloadableFiles && downloadableFiles.length > 0 && !files.isFetching && (
            <ul>
              {downloadableFiles.map((f) => (
                <li key={f.display_name} className="flex items-center gap-3 border-b border-line-soft px-[1.125rem] py-2.5 last:border-0">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-medium">{f.display_name}</span>
                      {isMlxQuant(f.quant) && <Badge tone="violet">{t('discover.formatMlx')}</Badge>}
                      {f.is_mmproj && <Badge tone="accent">{t('discover.projector')}</Badge>}
                      {(f.is_draft || (!f.is_mmproj && f.is_auxiliary)) && <Badge tone="accent">{t('discover.draft')}</Badge>}
                      {f.parts.length > 1 && <Badge>{t('discover.parts', { count: f.parts.length })}</Badge>}
                    </div>
                    <div className="font-mono text-xs text-text-3">{f.quant ?? '–'}</div>
                  </div>
                  <span className="tabular text-xs text-text-2">{formatBytes(f.total_bytes, 1)}</span>
                  {f.quant === ONNX_QUANT ? (
                    <CpuFitBadge />
                  ) : isMlxQuant(f.quant) ? (
                    <FitBadge fit={mlxQuickFit(f.total_bytes, vram, defaultCtx)} />
                  ) : (
                    !f.is_auxiliary && (
                      <FitBadge fit={quickFit(`${repo ?? ''}/${f.display_name}`, f.total_bytes, vram, ram, isMoeRepo(selectedRepo))} />
                    )
                  )}
                  <Button size="sm" icon={<DownloadIcon className="size-3.5" />} onClick={() => download(f)}>
                    {t('discover.download')}
                  </Button>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  )
}

function downloadStatus(d: Download): { label: string; tone: 'accent' | 'green' | 'amber' | 'red' | 'neutral' } {
  if (typeof d.status === 'object') return { label: t('downloads.failed'), tone: 'red' }
  const map = {
    queued: { label: t('downloads.queued'), tone: 'neutral' as const },
    downloading: { label: t('downloads.downloading'), tone: 'accent' as const },
    paused: { label: t('downloads.paused'), tone: 'amber' as const },
    verifying: { label: t('downloads.verifying'), tone: 'accent' as const },
    completed: { label: t('downloads.completed'), tone: 'green' as const },
    cancelled: { label: t('downloads.cancelled'), tone: 'neutral' as const },
  }
  return map[d.status]
}

function Downloads({ downloads }: { downloads: Download[] }) {
  const canOperate = useCan('operator')
  const finished = downloads.some((d) => d.status === 'completed' || d.status === 'cancelled' || typeof d.status === 'object')
  const act = (id: string, action: 'pause' | 'resume' | 'cancel') => run(() => api.post(`/api/downloads/${id}/${action}`))
  return (
    <Card
      title={t('models.tabDownloads')}
      bodyClassName="p-0"
      actions={
        canOperate && finished ? (
          <Button size="sm" variant="ghost" onClick={() => run(() => api.del('/api/downloads'))}>
            {t('downloads.clearFinished')}
          </Button>
        ) : null
      }
    >
      {downloads.length === 0 ? (
        <EmptyState icon={<DownloadIcon className="size-6" />} title={t('downloads.empty')}>
          {t('downloads.emptyHint')}
        </EmptyState>
      ) : (
        <ul>
          {downloads.map((d) => {
            const st = downloadStatus(d)
            const running = d.status === 'downloading' || d.status === 'queued'
            return (
              <li key={d.id} className="flex items-center gap-4 border-b border-line-soft px-[1.125rem] py-3 last:border-0">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate font-medium">{d.display_name}</span>
                    <Badge tone={st.tone}>{st.label}</Badge>
                  </div>
                  <div className="truncate text-xs text-text-3">{d.repo_id}</div>
                  <Meter className="mt-2" value={d.downloaded_bytes} max={d.total_bytes} tone={st.tone === 'red' ? 'red' : st.tone === 'green' ? 'green' : 'accent'} label={d.display_name} />
                  {typeof d.status === 'object' && <div className="mt-1 text-xs text-red">{d.status.failed}</div>}
                </div>
                <div className="w-44 shrink-0 text-right text-xs">
                  <div className="tabular text-text">
                    {formatBytes(d.downloaded_bytes, 1)} / {formatBytes(d.total_bytes, 1)}
                  </div>
                  <div className="tabular text-text-3">
                    {d.status === 'downloading' ? t('downloads.speed', { speed: formatBytes(d.speed_bytes_per_sec, 1) }) : `${formatNumber((d.total_bytes ? d.downloaded_bytes / d.total_bytes : 0) * 100, 0)} %`}
                  </div>
                </div>
                {canOperate && (
                  <div className="flex shrink-0 gap-1">
                    {running && (
                      <Button size="sm" variant="ghost" title={t('downloads.pause')} icon={<Pause className="size-3.5" />} onClick={() => act(d.id, 'pause')}>
                        <span className="sr-only">{t('downloads.pause')}</span>
                      </Button>
                    )}
                    {d.status === 'paused' && (
                      <Button size="sm" variant="ghost" title={t('downloads.resume')} icon={<Play className="size-3.5" />} onClick={() => act(d.id, 'resume')}>
                        <span className="sr-only">{t('downloads.resume')}</span>
                      </Button>
                    )}
                    {(running || d.status === 'paused') && (
                      <Button size="sm" variant="ghost" title={t('downloads.cancel')} icon={<X className="size-3.5" />} onClick={() => act(d.id, 'cancel')}>
                        <span className="sr-only">{t('downloads.cancel')}</span>
                      </Button>
                    )}
                  </div>
                )}
              </li>
            )
          })}
        </ul>
      )}
    </Card>
  )
}

/** Creates a variant: the same model file under a new name with its own load settings. */
function VariantModal({ base, onClose }: { base: LocalModel; onClose: () => void }) {
  const [id, setId] = useState(`${base.id}-variant`)
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const submit = async (e?: FormEvent) => {
    e?.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await api.post('/api/variants', { id: id.trim(), model: base.id, display_name: name.trim() || null })
      toast(t('models.variantAdded', { name: name.trim() || id.trim() }))
      onClose()
      navigate(`/presets?preset=${encodeURIComponent(id.trim())}`)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal
      title={t('models.addVariantOf', { model: base.display_name })}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>{t('common.cancel')}</Button>
          <Button variant="primary" busy={busy} disabled={!id.trim()} onClick={() => submit()}>{t('models.createVariant')}</Button>
        </>
      }
    >
      <form onSubmit={submit} className="flex flex-col gap-4">
        {error && <ErrorNote>{error}</ErrorNote>}
        <p className="text-xs text-text-3">{t('models.variantHint')}</p>
        <Field label={t('models.variantId')} hint={t('models.variantIdHint')}>
          <TextInput autoFocus className="font-mono" value={id} onChange={(e) => setId(e.target.value)} />
        </Field>
        <Field label={t('models.variantName')}>
          <TextInput value={name} placeholder={id} onChange={(e) => setName(e.target.value)} />
        </Field>
        <button type="submit" hidden />
      </form>
    </Modal>
  )
}
