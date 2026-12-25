import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Gauge, SlidersHorizontal, Square } from 'lucide-react'
import { api } from '../api'
import { Badge, Button, Card, EmptyState, ErrorNote, InfoNote, Meter, Modal, Overline, Select } from '../components/ui'
import { formatCompact, formatDuration, formatNumber, t } from '../i18n'
import { navigate } from '../router'
import { queryClient, run, toast, useAppData, useCan } from '../state'
import type { Hardware, LoadPreset, LocalModel, TuneStatus, TuneTrial } from '../types'

const TUNE_KEY = ['tune']
const POLL_MS = 1500
/** Speed changes smaller than this are shown as unchanged. */
const SAME_SPEED = 0.02

export function useTuneStatus() {
  return useQuery({
    queryKey: TUNE_KEY,
    queryFn: () => api.get<TuneStatus | null>('/api/tune'),
    refetchInterval: (q) => (q.state.data?.phase === 'running' ? POLL_MS : false),
  })
}

const refresh = () => queryClient.invalidateQueries({ queryKey: TUNE_KEY })

/** Mirrors server-side eligibility checks in `crates/enif-server/src/tuner.rs`. */
export function isModelTunable(model: LocalModel, preset: LoadPreset | undefined, hardware: Hardware): boolean {
  const engine = model.engine ?? 'llama_cpp'
  if (engine === 'mlx') {
    const vision = model.metadata?.supports_vision || model.mmproj_path != null
    return hardware.os === 'macos' && hardware.arch === 'aarch64' && !vision
  }
  if (engine !== 'llama_cpp') return false
  if (model.metadata?.is_embedding_model || preset?.embeddings) return false
  if (model.metadata?.is_rerank_model || preset?.reranking || model.id.toLowerCase().includes('rerank')) return false
  if (model.metadata?.generates_audio) return false
  return true
}

/** Button that explains and starts an auto-tune run for one model. */
export function TuneButton({ modelId, modelName, running }: { modelId: string; modelName: string; running: boolean }) {
  const [open, setOpen] = useState(false)
  const start = () =>
    run(async () => {
      await api.post('/api/tune', { model_id: modelId })
      setOpen(false)
      await refresh()
    })
  return (
    <>
      <Button size="sm" variant="ghost" icon={<Gauge className="size-3.5" />} disabled={running} onClick={() => setOpen(true)}>
        {t('tune.button')}
      </Button>
      {open && (
        <Modal
          title={t('tune.title', { model: modelName })}
          onClose={() => setOpen(false)}
          footer={
            <>
              <Button variant="ghost" onClick={() => setOpen(false)}>
                {t('common.cancel')}
              </Button>
              <Button variant="primary" icon={<Gauge className="size-3.5" />} onClick={start}>
                {t('tune.start')}
              </Button>
            </>
          }
        >
          <div className="flex flex-col gap-2 text-[0.8125rem] text-text-2">
            <p>{t('tune.explain')}</p>
            <p>{t('tune.explainIdle')}</p>
            <p>{t('tune.explainApply')}</p>
          </div>
        </Modal>
      )}
    </>
  )
}

function experts(trial: TuneTrial): string {
  const a = trial.moe_action
  if (a == null) return '–'
  if (a === 'none') return t('tune.expertsGpu')
  if (a === 'all_cpu') return t('tune.expertsAll')
  return t('tune.expertsLayers', { layers: a.first_n_layers })
}

function mlxKvLabel(trial: TuneTrial): string {
  const bits = trial.preset.mlx_kv_bits
  return bits == null ? t('tune.mlxKvAuto') : t('tune.mlxKvBits', { bits })
}

function settingTags(trial: TuneTrial): string[] {
  const tags: string[] = []
  if (!trial.preset.flash_attention) tags.push(t('tune.faOff'))
  if (trial.preset.kv_cache_k !== 'f16' || trial.preset.kv_cache_v !== 'f16') {
    const q =
      trial.preset.kv_cache_k === trial.preset.kv_cache_v
        ? trial.preset.kv_cache_k
        : `${trial.preset.kv_cache_k}/${trial.preset.kv_cache_v}`
    tags.push(t('tune.kvQuant', { quant: q }))
  }
  if (trial.preset.moe_direct_io === 'force_on') tags.push(t('tune.directIoOn'))
  if (trial.preset.moe_direct_io === 'force_off') tags.push(t('tune.directIoOff'))
  if (trial.preset.speculative === 'mtp') tags.push(t('tune.mtpOn'))
  return tags
}

function Speed({ value, reference }: { value: number | null; reference: number | null }) {
  if (value == null) return <span className="text-text-3">–</span>
  const change = reference ? value / reference - 1 : 0
  return (
    <span className="tabular">
      <span className="text-text">{formatNumber(value, value >= 100 ? 0 : 1)}</span>
      {reference != null && Math.abs(change) >= SAME_SPEED && (
        <span className={`ml-1.5 text-[0.6875rem] ${change > 0 ? 'text-green' : 'text-text-3'}`}>
          {change > 0 ? '+' : ''}
          {formatNumber(change * 100, 0)}%
        </span>
      )}
    </span>
  )
}

/** Progress and results of the auto-tune run for `modelId`. */
export function TunePanel({ status, canOperate }: { status: TuneStatus; canOperate: boolean }) {
  const running = status.phase === 'running'
  const isMlx = status.engine === 'mlx'
  const moe = !isMlx && status.trials.some((tr) => tr.moe_action != null)
  const hasSettingsTags = !isMlx && status.trials.some((tr) => settingTags(tr).length > 0)
  const doneCount = status.trials.filter((tr) => !tr.running).length
  const reference = status.trials.find((tr) => tr.baseline && tr.prefill_tps != null) ?? status.trials.find((tr) => tr.prefill_tps != null)
  const elapsed = (status.finished_at ? Date.parse(status.finished_at) : Date.now()) - Date.parse(status.started_at)
  const apply = (index: number) =>
    run(async () => {
      await api.post('/api/tune/apply', { index })
      await queryClient.invalidateQueries({ queryKey: ['config'] })
      toast(t('tune.applied'))
    })
  const summary = running
    ? t('tune.progress', { done: doneCount, total: status.planned })
    : status.phase === 'done'
      ? t('tune.done', { time: formatDuration(elapsed) })
      : status.phase === 'stopped'
        ? status.stop_reason === 'other_requests'
          ? t('tune.stoppedRequests')
          : t('tune.stopped')
        : t('tune.failed')
  const badges = (i: number) =>
    [
      status.best_balanced === i && { label: t('tune.bestBalanced'), tone: 'green' as const },
      status.best_replies === i && status.best_balanced !== i && { label: t('tune.bestReplies'), tone: 'accent' as const },
      status.best_long_prompts === i && status.best_balanced !== i && { label: t('tune.bestPrompts'), tone: 'accent' as const },
    ].filter((b): b is { label: string; tone: 'green' | 'accent' } => Boolean(b))

  return (
    <div className="mt-5 border-t border-line-soft pt-4">
      <div className="flex flex-wrap items-center gap-3">
        <Overline>{t('tune.heading')}</Overline>
        <span className="text-xs text-text-2">{summary}</span>
        <div className="flex-1" />
        {running && canOperate && (
          <Button size="sm" variant="ghost" icon={<Square className="size-3.5" />} onClick={() => run(async () => { await api.del('/api/tune'); await refresh() })}>
            {t('tune.stop')}
          </Button>
        )}
      </div>
      {running && status.planned > 0 && (
        <div className="mt-2">
          <Meter value={doneCount} max={status.planned} label={t('tune.heading')} />
        </div>
      )}
      {status.phase === 'failed' && status.error && (
        <div className="mt-2">
          <ErrorNote>{status.error}</ErrorNote>
        </div>
      )}
      {status.restore_error && (
        <div className="mt-2">
          <ErrorNote>{status.restore_error}</ErrorNote>
        </div>
      )}
      {status.trials.length > 0 && (
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-left text-xs whitespace-nowrap">
            <thead className="text-[0.6562rem] tracking-wider text-text-3 uppercase">
              <tr className="border-b border-line-soft">
                <th className="py-2 pr-2 font-semibold">{isMlx ? t('tune.colMlxKv') : t('tune.colMicroBatch')}</th>
                {hasSettingsTags && <th className="px-2 py-2 font-semibold">{t('tune.colSettings')}</th>}
                {moe && <th className="px-2 py-2 font-semibold">{t('tune.colExperts')}</th>}
                {moe && <th className="px-2 py-2 font-semibold">{t('tune.colCache')}</th>}
                <th className="px-2 py-2 text-right font-semibold">{t('tune.colPrompts')}</th>
                <th className="px-2 py-2 text-right font-semibold">{t('tune.colReplies')}</th>
                <th className="w-full px-2 py-2" />
              </tr>
            </thead>
            <tbody>
              {status.trials.map((tr, i) => {
                const tags = !isMlx ? settingTags(tr) : []
                return (
                  <tr key={i} className="border-b border-line-soft last:border-0">
                    <td className="tabular py-2 pr-2 text-text">{isMlx ? mlxKvLabel(tr) : formatNumber(tr.preset.ubatch_size, 0)}</td>
                    {hasSettingsTags && (
                      <td className="px-2 py-2">
                        {tags.length > 0 ? (
                          <div className="flex flex-wrap gap-1">
                            {tags.map((lbl) => (
                              <Badge key={lbl}>{lbl}</Badge>
                            ))}
                          </div>
                        ) : (
                          <span className="text-text-3">–</span>
                        )}
                      </td>
                    )}
                    {moe && <td className="px-2 py-2 text-text-2">{experts(tr)}</td>}
                    {moe && (
                      <td className="tabular px-2 py-2 text-text-2">
                        {tr.moe_pin_mib != null && tr.moe_pin_mib > 0
                          ? tr.moe_cache_mib != null && tr.moe_cache_mib > 0
                            ? `${t('tune.cacheMib', { mib: formatNumber(tr.moe_cache_mib, 0) })} + ${t('tune.pinMib', { mib: formatNumber(tr.moe_pin_mib, 0) })}`
                            : t('tune.pinMib', { mib: formatNumber(tr.moe_pin_mib, 0) })
                          : tr.moe_cache_mib == null
                            ? '–'
                            : tr.moe_cache_mib === 0
                              ? t('tune.cacheOff')
                              : t('tune.cacheMib', { mib: formatNumber(tr.moe_cache_mib, 0) })}
                      </td>
                    )}
                    <td className="px-2 py-2 text-right">
                      <Speed value={tr.prefill_tps} reference={tr === reference ? null : (reference?.prefill_tps ?? null)} />
                    </td>
                    <td className="px-2 py-2 text-right">
                      <Speed value={tr.decode_tps} reference={tr === reference ? null : (reference?.decode_tps ?? null)} />
                    </td>
                    <td className="px-2 py-2">
                      <div className="flex items-center justify-end gap-2">
                        {tr.running && <span className="text-text-3">{t('tune.measuring')}</span>}
                        {tr.error && (
                          <span className="max-w-[24rem] truncate text-red" title={tr.error}>
                            {tr.error}
                          </span>
                        )}
                        {tr.baseline && <Badge>{t('tune.saved')}</Badge>}
                        {badges(i).map((b) => (
                          <Badge key={b.label} tone={b.tone}>
                            {b.label}
                          </Badge>
                        ))}
                        {!running && canOperate && !tr.baseline && tr.prefill_tps != null && (
                          <Button size="sm" variant={status.best_balanced === i ? 'primary' : 'ghost'} onClick={() => apply(i)}>
                            {t('tune.apply')}
                          </Button>
                        )}
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          {reference?.prompt_tokens != null && (
            <p className="mt-2 text-[0.6875rem] text-text-3">
              {t(isMlx ? 'tune.methodMlx' : 'tune.method', { tokens: formatNumber(reference.prompt_tokens, 0) })}
            </p>
          )}
        </div>
      )}
    </div>
  )
}

/** Dedicated Auto-tune studio tab inside Models. */
export function AutoTuneView({
  initialModelId,
  onOpenPreset,
}: {
  initialModelId: string | null
  onOpenPreset: (modelId: string) => void
}) {
  const { snapshot, config } = useAppData()
  const canOperate = useCan('operator')
  const tune = useTuneStatus()
  const loadedIds = useMemo(() => new Set(snapshot.slots.map((s) => s.model_id)), [snapshot.slots])

  const tunableModels = useMemo(
    () =>
      snapshot.models.filter((m) =>
        isModelTunable(m, config.config.model_presets[m.id] ?? config.config.default_preset, snapshot.hardware),
      ),
    [snapshot.models, config.config.model_presets, config.config.default_preset, snapshot.hardware],
  )

  const [selectedId, setSelectedId] = useState<string>('')
  useEffect(() => {
    if (initialModelId && tunableModels.some((m) => m.id === initialModelId)) {
      setSelectedId(initialModelId)
      return
    }
    if (selectedId && tunableModels.some((m) => m.id === selectedId)) return
    const activeId = tune.data?.model_id
    if (activeId && tunableModels.some((m) => m.id === activeId)) {
      setSelectedId(activeId)
      return
    }
    const loaded = tunableModels.find((m) => loadedIds.has(m.id))
    setSelectedId(loaded?.id ?? tunableModels[0]?.id ?? '')
  }, [initialModelId, tunableModels, selectedId, tune.data?.model_id, loadedIds])

  const selectedModel = tunableModels.find((m) => m.id === selectedId) ?? null
  const anyRunning = tune.data?.phase === 'running'
  const runningForSelected = anyRunning && tune.data?.model_id === selectedModel?.id
  const statusForSelected = tune.data && selectedModel && tune.data.model_id === selectedModel.id ? tune.data : null
  const otherRunningModel = anyRunning && tune.data && tune.data.model_id !== selectedModel?.id ? tune.data.model_id : null

  const start = () => {
    if (!selectedModel) return
    void run(async () => {
      await api.post('/api/tune', { model_id: selectedModel.id })
      await refresh()
    })
  }

  const stop = () =>
    run(async () => {
      await api.del('/api/tune')
      await refresh()
    })

  if (tunableModels.length === 0) {
    return (
      <Card title={t('tune.pageTitle')} subtitle={t('tune.pageSubtitle')}>
        <EmptyState icon={<Gauge className="size-6" />} title={t('tune.emptyTitle')}>
          <div className="flex flex-col items-center gap-3">
            <span>{t('tune.emptyHint')}</span>
            <Button size="sm" variant="primary" onClick={() => navigate('/models?tab=discover')}>
              {t('tune.openDiscover')}
            </Button>
          </div>
        </EmptyState>
      </Card>
    )
  }

  const meta = selectedModel?.metadata
  const isMlx = selectedModel?.engine === 'mlx'
  const isMoe = Boolean(meta?.expert_count && meta.expert_count > 1)

  return (
    <Card
      title={t('tune.pageTitle')}
      subtitle={t('tune.pageSubtitle')}
      actions={
        selectedModel && (
          <>
            <span className="text-xs whitespace-nowrap text-text-3">{t('tune.selectModel')}</span>
            <Select
              className="w-full max-w-72"
              ariaLabel={t('tune.selectModel')}
              value={selectedModel.id}
              onChange={setSelectedId}
              options={tunableModels.map((m) => ({ value: m.id, label: m.display_name }))}
            />
            <Button
              size="sm"
              variant="ghost"
              icon={<SlidersHorizontal className="size-3.5" />}
              onClick={() => onOpenPreset(selectedModel.id)}
            >
              {t('tune.editPreset')}
            </Button>
            {canOperate &&
              (runningForSelected ? (
                <Button size="sm" variant="secondary" icon={<Square className="size-3.5" />} onClick={stop}>
                  {t('tune.stop')}
                </Button>
              ) : (
                <Button size="sm" variant="primary" icon={<Gauge className="size-3.5" />} disabled={anyRunning} onClick={start}>
                  {t('tune.start')}
                </Button>
              ))}
          </>
        )
      }
    >
      {otherRunningModel && (
        <div className="mb-4">
          <InfoNote tone="amber">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>{t('tune.otherRunning', { model: otherRunningModel })}</span>
              <Button size="sm" variant="ghost" onClick={() => setSelectedId(otherRunningModel)}>
                {t('tune.switchToActive', { model: otherRunningModel })}
              </Button>
            </div>
          </InfoNote>
        </div>
      )}

      {selectedModel && (
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-xs text-text-2">{selectedModel.id}</span>
            {loadedIds.has(selectedModel.id) && <Badge tone="green">{t('models.inMemory')}</Badge>}
            {selectedModel.quant && <Badge tone="accent">{selectedModel.quant}</Badge>}
            {isMlx && <Badge tone="violet">{t('models.mlx')}</Badge>}
            {isMoe && <Badge tone="violet">{t('models.moe', { experts: meta?.expert_count ?? 0, active: meta?.expert_used_count ?? 0 })}</Badge>}
            {meta?.context_length && <Badge>{`${formatCompact(meta.context_length)} ctx`}</Badge>}
          </div>
          <div className="flex flex-col gap-1.5 text-[0.8125rem] text-text-2">
            <p>{isMlx ? t('tune.explainMlx') : t('tune.explain')}</p>
            <p className="text-xs text-text-3">
              {t('tune.explainIdle')} {t('tune.explainApply')}
            </p>
          </div>
        </div>
      )}

      {statusForSelected && <TunePanel status={statusForSelected} canOperate={canOperate} />}
    </Card>
  )
}
