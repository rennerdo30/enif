import { useMemo, useState } from 'react'
import { CircleStop, Eject, Hourglass, Play, RotateCw, Search, Trash2 } from 'lucide-react'
import { api } from '../api'
import { SLOT_COLORS, ThroughputChart, VramBar, slotColor } from '../components/charts'
import {
  Badge,
  Button,
  Card,
  CopyButton,
  EmptyState,
  Select,
  Segmented,
  Stat,
  StatusDot,
  TextInput,
  cx,
} from '../components/ui'
import { formatBytes, formatDuration, formatNumber, formatTime, t } from '../i18n'
import { run, useAppData, useCan } from '../state'
import type { ModelPhase, RequestLog, Slot } from '../types'

const MAX_TABLE_ROWS = 60
const RECENT_FOR_STATS = 20

function median(values: number[]): number | null {
  if (values.length === 0) return null
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

export function ServerView() {
  const { snapshot } = useAppData()
  const ready = snapshot.slots.filter((s) => s.status === 'ready').length
  const recent = snapshot.logs.slice(0, RECENT_FOR_STATS)
  const tps = recent.map((l) => l.tokens_per_sec).filter((v): v is number => v != null)
  const avgTps = tps.length ? tps.reduce((a, b) => a + b, 0) / tps.length : null
  const ttft = median(recent.map((l) => l.ttft_ms).filter((v): v is number => v != null))
  const served = snapshot.slots.reduce((a, s) => a + s.requests_served, 0)
  const gw = snapshot.gateway

  return (
    <div className="mx-auto flex max-w-[1500px] flex-col gap-[14px]">
      <div className="flex flex-wrap items-end gap-x-8 gap-y-4">
        <div className="min-w-0 flex-1">
          <div className="text-[10.5px] font-semibold tracking-wider text-text-3 uppercase">{t('server.overline')}</div>
          <div className="mt-1 flex flex-wrap items-center gap-3">
            <StatusDot tone={gw.running ? 'green' : 'red'} />
            <h1 className="text-2xl font-semibold">{gw.running ? t('server.serving') : t('server.stopped')}</h1>
            {gw.endpoint && (
              <>
                <code className="rounded-md border border-line bg-input px-2.5 py-1 font-mono text-[13px]">{gw.endpoint}</code>
                <CopyButton value={gw.endpoint} />
              </>
            )}
          </div>
          {gw.error && <p className="mt-1 text-xs text-red">{gw.error}</p>}
        </div>
        <div className="grid grid-cols-2 gap-x-8 gap-y-3 sm:grid-cols-4">
          <Stat label={t('server.statLoaded')} value={`${ready} / ${snapshot.scheduler.max_loaded_models}`} />
          <Stat label={t('server.statThroughput')} value={avgTps != null ? formatNumber(avgTps, 1) : '–'} unit={t('units.tps')} />
          <Stat label={t('server.statTtft')} value={ttft != null ? formatNumber(ttft, 0) : '–'} unit={t('units.ms')} />
          <Stat label={t('server.statRequests')} value={formatNumber(served, 0)} unit={t('server.served')} />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-[14px] xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
        <SlotsCard />
        <QueueCard />
      </div>

      <div className="grid grid-cols-1 gap-[14px] xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
        <Card title={t('server.throughput')} subtitle={t('server.throughputSub')}>
          <ThroughputChart logs={snapshot.logs} />
        </Card>
        <ConnectCard />
      </div>

      <RequestsCard logs={snapshot.logs} />
    </div>
  )
}

function slotPhase(slot: Slot, phases: Map<string, { phase: ModelPhase; in_flight: number }>) {
  if (typeof slot.status === 'object') return { label: t('slot.error'), tone: 'red' as const }
  const sched = phases.get(slot.model_id)
  if (sched?.phase === 'draining') return { label: t('slot.draining'), tone: 'amber' as const }
  switch (slot.status) {
    case 'loading':
      return { label: t('slot.loading'), tone: 'accent' as const }
    case 'unloading':
      return { label: t('slot.unloading'), tone: 'neutral' as const }
    default:
      return { label: sched && sched.in_flight > 0 ? t('slot.busy', { count: sched.in_flight }) : t('slot.ready'), tone: 'green' as const }
  }
}

function SlotsCard() {
  const { snapshot, config } = useAppData()
  const canOperate = useCan('operator')
  const [quick, setQuick] = useState<string>('')
  const hw = snapshot.hardware
  const gpus = hw.gpus.filter((g) => !g.is_integrated)
  const total = (gpus.length ? gpus : hw.gpus).reduce((a, g) => a + g.vram_total_bytes, 0)
  const used = snapshot.slots.reduce((a, s) => a + s.estimated_vram_bytes, 0)
  const phases = new Map(snapshot.scheduler.models.map((m) => [m.model_id, m]))
  const loadedIds = new Set(snapshot.slots.map((s) => s.model_id))
  const candidates = snapshot.models.filter((m) => !loadedIds.has(m.id))
  const selected = quick && candidates.some((m) => m.id === quick) ? quick : (candidates[0]?.id ?? '')

  const unload = (id: string) => run(() => api.post('/api/models/unload', { model_id: id }))
  const unloadAll = () => run(() => api.post('/api/models/unload', { all: true }))
  const load = () =>
    selected && run(() => api.post('/api/models/load', { model_id: selected }), t('models.loadStarted', { model: selected }))

  return (
    <Card
      title={t('server.inMemory')}
      subtitle={t('server.slotsOf', { used: snapshot.slots.length, max: config.config.server.max_loaded_models })}
      actions={
        canOperate && snapshot.slots.length > 0 ? (
          <Button size="sm" variant="ghost" icon={<Eject className="size-3.5" />} onClick={unloadAll}>
            {t('server.unloadAll')}
          </Button>
        ) : null
      }
    >
      {total > 0 && (
        <div className="mb-4">
          <VramBar
            total={total}
            budget={snapshot.scheduler.vram_budget_bytes}
            segments={snapshot.slots.map((s, i) => ({
              key: s.slot_id,
              label: s.display_name,
              bytes: s.estimated_vram_bytes,
              color: slotColor(i),
            }))}
          />
          <div className="mt-2 flex justify-between text-xs text-text-3">
            <span>
              {t('server.gpuMemory')} <span className="tabular text-text-2">{formatBytes(used, 1)}</span> {t('common.of')}{' '}
              <span className="tabular text-text-2">{formatBytes(total, 1)}</span>
            </span>
            <span className="tabular">{t('server.free', { size: formatBytes(Math.max(0, total - used), 1) })}</span>
          </div>
        </div>
      )}

      {snapshot.slots.length === 0 ? (
        <EmptyState icon={<CircleStop className="size-6" />} title={t('server.noSlots')}>
          {config.config.server.jit_load ? t('server.noSlotsJit') : t('server.noSlotsManual')}
        </EmptyState>
      ) : (
        <ul className="flex flex-col divide-y divide-line-soft">
          {snapshot.slots.map((slot, i) => {
            const phase = slotPhase(slot, phases)
            return (
              <li key={slot.slot_id} className="flex items-center gap-3 py-2.5">
                <span className="slot-swatch h-8 w-1 shrink-0 rounded-full" style={{ background: SLOT_COLORS[i % SLOT_COLORS.length] }} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate font-semibold" title={slot.model_id}>
                      {slot.display_name}
                    </span>
                    <Badge tone={phase.tone}>{phase.label}</Badge>
                  </div>
                  <div className="mt-0.5 flex flex-wrap gap-x-3 text-xs text-text-3">
                    <span>{t('slot.ctx', { ctx: formatNumber(slot.preset.context_length, 0) })}</span>
                    <span>
                      {slot.preset.gpu_layers == null
                        ? t('slot.gpuAll')
                        : t('slot.gpuLayers', { layers: slot.preset.gpu_layers })}
                    </span>
                    {slot.moe_plan?.is_moe && slot.moe_plan.action !== 'none' && <span>{t('slot.moeOffload')}</span>}
                    <span>{t('slot.served', { count: slot.requests_served })}</span>
                  </div>
                  {typeof slot.status === 'object' && <div className="mt-1 text-xs text-red">{slot.status.error}</div>}
                </div>
                <div className="hidden shrink-0 text-right text-xs sm:block">
                  <div className="tabular font-medium text-text">{formatBytes(slot.estimated_vram_bytes, 2)}</div>
                  <div className="font-mono text-text-3">
                    {slot.backend.toUpperCase()} · :{slot.port}
                  </div>
                </div>
                {canOperate && (
                  <Button size="sm" variant="ghost" title={t('server.unload')} icon={<Eject className="size-3.5" />} onClick={() => unload(slot.model_id)}>
                    <span className="sr-only">{t('server.unload')}</span>
                  </Button>
                )}
              </li>
            )
          })}
        </ul>
      )}

      {canOperate && candidates.length > 0 && (
        <div className="mt-4 flex gap-2 border-t border-line-soft pt-4">
          <Select
            ariaLabel={t('server.quickLoad')}
            value={selected}
            onChange={setQuick}
            options={candidates.map((m) => ({ value: m.id, label: m.display_name }))}
          />
          <Button variant="primary" icon={<Play className="size-3.5" />} onClick={load} disabled={!selected}>
            {t('server.load')}
          </Button>
        </div>
      )}
    </Card>
  )
}

function QueueCard() {
  const { snapshot, config } = useAppData()
  const queue = snapshot.scheduler.queue
  const draining = snapshot.scheduler.models.filter((m) => m.phase === 'draining' || m.phase === 'loading')
  const grouped = useMemo(() => {
    const map = new Map<string, { count: number; oldest: number }>()
    for (const q of queue) {
      const e = map.get(q.model_id) ?? { count: 0, oldest: 0 }
      e.count += 1
      e.oldest = Math.max(e.oldest, q.waiting_ms)
      map.set(q.model_id, e)
    }
    return [...map.entries()]
  }, [queue])
  const srv = config.config.server

  return (
    <Card
      title={t('queue.title')}
      subtitle={queue.length ? t('queue.waiting', { count: queue.length }) : undefined}
      actions={<Badge tone={srv.vram_aware_scheduling ? 'accent' : 'neutral'}>{srv.vram_aware_scheduling ? t('queue.vramAware') : t('queue.slotOnly')}</Badge>}
    >
      {grouped.length === 0 && draining.length === 0 ? (
        <EmptyState icon={<Hourglass className="size-6" />} title={t('queue.empty')}>
          {t('queue.emptyHint', { timeout: formatDuration(srv.queue_timeout_secs * 1000) })}
        </EmptyState>
      ) : (
        <div className="flex flex-col gap-3">
          {draining.map((m) => (
            <div key={m.model_id} className="flex items-center gap-2 text-xs">
              <RotateCw className={cx('size-3.5 shrink-0', m.phase === 'loading' ? 'animate-spin text-accent' : 'text-amber')} aria-hidden />
              <span className="min-w-0 flex-1 truncate text-text">{m.model_id}</span>
              <Badge tone={m.phase === 'loading' ? 'accent' : 'amber'}>
                {m.phase === 'loading' ? t('slot.loading') : t('queue.drainingCount', { count: m.in_flight })}
              </Badge>
            </div>
          ))}
          {grouped.length > 0 && (
            <ul className="flex flex-col divide-y divide-line-soft">
              {grouped.map(([model, info]) => (
                <li key={model} className="flex items-center gap-3 py-2">
                  <Hourglass className="size-3.5 shrink-0 text-amber" aria-hidden />
                  <span className="min-w-0 flex-1 truncate font-medium" title={model}>
                    {model}
                  </span>
                  <span className="tabular text-xs text-text-2">{t('queue.requests', { count: info.count })}</span>
                  <span className="tabular w-20 text-right text-xs text-text-3">{formatDuration(info.oldest)}</span>
                </li>
              ))}
            </ul>
          )}
          <p className="text-xs text-text-3">{t('queue.explain')}</p>
        </div>
      )}
    </Card>
  )
}

type SnippetLang = 'curl' | 'python' | 'openwebui'

function ConnectCard() {
  const { snapshot, config } = useAppData()
  const [lang, setLang] = useState<SnippetLang>('curl')
  const base = (snapshot.gateway.endpoint ?? `${window.location.origin}/v1`).replace('127.0.0.1', window.location.hostname)
  const model = snapshot.slots[0]?.model_id ?? snapshot.models[0]?.id ?? 'MODEL_ID'
  const keyed = config.inference_auth_required
  const auth = keyed ? ' \\\n  -H "Authorization: Bearer $ENIF_API_KEY"' : ''
  const snippets: Record<SnippetLang, string> = {
    curl: `curl ${base}/chat/completions \\\n  -H "Content-Type: application/json"${auth} \\\n  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello"}]}'`,
    python: `from openai import OpenAI\n\nclient = OpenAI(base_url="${base}", api_key=${keyed ? '"<your Enif API key>"' : '"not-needed"'})\nreply = client.chat.completions.create(\n    model="${model}",\n    messages=[{"role": "user", "content": "Hello"}],\n)\nprint(reply.choices[0].message.content)`,
    openwebui: t('connect.openWebUi', { base, key: keyed ? t('connect.keyRequired') : t('connect.keyAny') }),
  }
  return (
    <Card
      title={t('connect.title')}
      actions={
        <Segmented
          ariaLabel={t('connect.title')}
          value={lang}
          onChange={setLang}
          options={[
            { value: 'curl', label: 'curl' },
            { value: 'python', label: 'Python' },
            { value: 'openwebui', label: 'Open WebUI' },
          ]}
        />
      }
    >
      <div className="relative">
        <pre className="max-h-48 overflow-auto rounded-md border border-line-soft bg-input p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap text-text-2">
          {snippets[lang]}
        </pre>
        <div className="absolute top-2 right-2">
          <CopyButton value={snippets[lang]} />
        </div>
      </div>
      <p className="mt-2 text-xs text-text-3">{keyed ? t('connect.keyHint') : t('connect.openHint')}</p>
    </Card>
  )
}

function RequestsCard({ logs }: { logs: RequestLog[] }) {
  const canOperate = useCan('operator')
  const [filter, setFilter] = useState('')
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const rows = useMemo(() => {
    const f = filter.trim().toLowerCase()
    return (f ? logs.filter((l) => l.model.toLowerCase().includes(f) || l.path.includes(f)) : logs).slice(0, MAX_TABLE_ROWS)
  }, [logs, filter])
  const selected = rows.find((r) => r.id === selectedId) ?? rows[0]

  return (
    <Card
      title={t('requests.title')}
      subtitle={t('requests.logged', { count: logs.length })}
      bodyClassName="p-0"
      actions={
        <>
          <div className="relative w-56">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-text-3" aria-hidden />
            <TextInput aria-label={t('requests.filter')} placeholder={t('requests.filter')} value={filter} onChange={(e) => setFilter(e.target.value)} className="pl-8" />
          </div>
          {canOperate && logs.length > 0 && (
            <Button size="sm" variant="ghost" icon={<Trash2 className="size-3.5" />} onClick={() => run(() => api.del('/api/logs'))}>
              {t('requests.clear')}
            </Button>
          )}
        </>
      }
    >
      {rows.length === 0 ? (
        <EmptyState title={t('requests.empty')}>{t('requests.emptyHint')}</EmptyState>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_340px]">
          <div className="max-h-[420px] overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-surface text-[10.5px] tracking-wider text-text-3 uppercase">
                <tr>
                  <th className="px-[18px] py-2 font-semibold">{t('requests.time')}</th>
                  <th className="px-2 py-2 font-semibold">{t('requests.status')}</th>
                  <th className="px-2 py-2 font-semibold">{t('requests.endpoint')}</th>
                  <th className="px-2 py-2 font-semibold">{t('requests.model')}</th>
                  <th className="px-2 py-2 text-right font-semibold">{t('requests.queue')}</th>
                  <th className="px-2 py-2 text-right font-semibold">{t('requests.ttft')}</th>
                  <th className="px-2 py-2 text-right font-semibold">{t('requests.speed')}</th>
                  <th className="py-2 pr-[18px] pl-2 text-right font-semibold">{t('requests.tokens')}</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr
                    key={r.id}
                    onClick={() => setSelectedId(r.id)}
                    className={cx('cursor-pointer border-t border-line-soft hover:bg-hover', selected?.id === r.id && 'bg-raised')}
                  >
                    <td className="tabular px-[18px] py-2 font-mono text-text-2">{formatTime(r.timestamp)}</td>
                    <td className="px-2 py-2">
                      <span className="inline-flex items-center gap-1.5">
                        <StatusDot tone={r.status < 400 ? 'green' : r.status === 429 || r.status === 503 ? 'amber' : 'red'} />
                        <span className="tabular font-mono">{r.status}</span>
                      </span>
                    </td>
                    <td className="px-2 py-2 font-mono text-text">{r.path}</td>
                    <td className="max-w-[220px] truncate px-2 py-2 text-text-2" title={r.model}>
                      {r.model}
                    </td>
                    <td className="tabular px-2 py-2 text-right text-text-3">{r.queue_ms ? formatDuration(r.queue_ms) : '–'}</td>
                    <td className="tabular px-2 py-2 text-right text-text-2">{r.ttft_ms != null ? `${formatNumber(r.ttft_ms, 0)} ${t('units.ms')}` : '–'}</td>
                    <td className="tabular px-2 py-2 text-right text-text">{r.tokens_per_sec != null ? formatNumber(r.tokens_per_sec, 1) : '–'}</td>
                    <td className="tabular py-2 pr-[18px] pl-2 text-right text-text-2">
                      {r.prompt_tokens != null || r.completion_tokens != null
                        ? `${formatNumber(r.prompt_tokens ?? 0, 0)} → ${formatNumber(r.completion_tokens ?? 0, 0)}`
                        : '–'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {selected && <RequestDetail log={selected} />}
        </div>
      )}
    </Card>
  )
}

function RequestDetail({ log }: { log: RequestLog }) {
  return (
    <div className="border-t border-line-soft p-[18px] lg:border-t-0 lg:border-l">
      <div className="flex items-center gap-2">
        <Badge tone="accent">{log.method}</Badge>
        <span className="min-w-0 flex-1 truncate font-mono text-xs">{log.path}</span>
        {log.streaming && <Badge tone="violet">SSE</Badge>}
        <Badge tone={log.status < 400 ? 'green' : 'red'}>{log.status}</Badge>
      </div>
      <dl className="mt-3 grid grid-cols-2 gap-2 text-xs">
        <div>
          <dt className="text-text-3">{t('requests.duration')}</dt>
          <dd className="tabular text-text">{formatDuration(log.duration_ms)}</dd>
        </div>
        <div>
          <dt className="text-text-3">{t('requests.queue')}</dt>
          <dd className="tabular text-text">{log.queue_ms ? formatDuration(log.queue_ms) : '–'}</dd>
        </div>
      </dl>
      {log.error && <div className="mt-3 rounded bg-red-soft px-2 py-1.5 text-xs text-red">{log.error}</div>}
      <div className="mt-3 text-[10.5px] font-semibold tracking-wider text-text-3 uppercase">{t('requests.prompt')}</div>
      <p className="mt-1 max-h-24 overflow-auto text-xs break-words text-text-2">{log.request_preview || '–'}</p>
      <div className="mt-3 text-[10.5px] font-semibold tracking-wider text-text-3 uppercase">{t('requests.response')}</div>
      <p className="mt-1 max-h-32 overflow-auto text-xs break-words text-text-2">{log.response_preview || '–'}</p>
    </div>
  )
}
