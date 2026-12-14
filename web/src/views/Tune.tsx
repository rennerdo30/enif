import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Gauge, Square } from 'lucide-react'
import { api } from '../api'
import { Badge, Button, ErrorNote, Modal, Overline } from '../components/ui'
import { formatDuration, formatNumber, t } from '../i18n'
import { queryClient, run, toast } from '../state'
import type { TuneStatus, TuneTrial } from '../types'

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
  const moe = status.trials.some((tr) => tr.moe_action != null)
  const reference = status.trials.find((tr) => tr.baseline && tr.prefill_tps != null) ?? status.trials.find((tr) => tr.prefill_tps != null)
  const elapsed = (status.finished_at ? Date.parse(status.finished_at) : Date.now()) - Date.parse(status.started_at)
  const apply = (index: number) =>
    run(async () => {
      await api.post('/api/tune/apply', { index })
      toast(t('tune.applied'))
    })
  const summary = running
    ? t('tune.progress', { done: status.trials.filter((tr) => !tr.running).length, total: status.planned })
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
      {status.phase === 'failed' && status.error && (
        <div className="mt-2">
          <ErrorNote>{status.error}</ErrorNote>
        </div>
      )}
      {status.trials.length > 0 && (
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-left text-xs whitespace-nowrap">
            <thead className="text-[0.6562rem] tracking-wider text-text-3 uppercase">
              <tr className="border-b border-line-soft">
                <th className="py-2 pr-2 font-semibold">{t('tune.colMicroBatch')}</th>
                {moe && <th className="px-2 py-2 font-semibold">{t('tune.colExperts')}</th>}
                {moe && <th className="px-2 py-2 font-semibold">{t('tune.colCache')}</th>}
                <th className="px-2 py-2 text-right font-semibold">{t('tune.colPrompts')}</th>
                <th className="px-2 py-2 text-right font-semibold">{t('tune.colReplies')}</th>
                <th className="w-full px-2 py-2" />
              </tr>
            </thead>
            <tbody>
              {status.trials.map((tr, i) => (
                <tr key={i} className="border-b border-line-soft last:border-0">
                  <td className="tabular py-2 pr-2 text-text">{formatNumber(tr.preset.ubatch_size, 0)}</td>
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
              ))}
            </tbody>
          </table>
          {reference?.prompt_tokens != null && (
            <p className="mt-2 text-[0.6875rem] text-text-3">
              {t('tune.method', { tokens: formatNumber(reference.prompt_tokens, 0) })}
            </p>
          )}
        </div>
      )}
    </div>
  )
}
