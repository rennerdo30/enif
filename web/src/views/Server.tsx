import { useMemo, useState } from 'react'
import { Eject, Hourglass, Loader2, Play, Search, Trash2, Zap } from 'lucide-react'
import { api } from '../api'
import { ThroughputChart, slotColor } from '../components/charts'
import {
  Badge,
  Button,
  Card,
  CopyButton,
  EmptyState,
  Select,
  Segmented,
  StatusDot,
  TextInput,
  cx,
} from '../components/ui'
import { formatBytes, formatDuration, formatNumber, formatTime, t } from '../i18n'
import { run, useAppData, useCan } from '../state'
import type { ModelPhase, RequestLog, Slot } from '../types'

const MAX_TABLE_ROWS = 60
const RECENT_FOR_STATS = 20
const GIB = 2 ** 30

function median(values: number[]): number | null {
  if (values.length === 0) return null
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

export function ServerView() {
  const { snapshot } = useAppData()
  return (
    <div className="mx-auto flex max-w-[1560px] flex-col gap-5">
      <Observatory />
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <LoadedModels />
        <QueueLane />
      </div>
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <Card title={t('server.throughput')} subtitle={t('server.throughputSub')}>
          <ThroughputChart logs={snapshot.logs} />
        </Card>
        <ConnectCard />
      </div>
      <RequestsCard logs={snapshot.logs} />
    </div>
  )
}

/** Hero: live readouts and the GPU memory map, the one thing to read in a second. */
function Observatory() {
  const { snapshot, config } = useAppData()
  const ready = snapshot.slots.filter((s) => s.status === 'ready').length
  const recent = snapshot.logs.slice(0, RECENT_FOR_STATS)
  const tps = recent.map((l) => l.tokens_per_sec).filter((v): v is number => v != null)
  const avgTps = tps.length ? tps.reduce((a, b) => a + b, 0) / tps.length : null
  const ttft = median(recent.map((l) => l.ttft_ms).filter((v): v is number => v != null))
  const gw = snapshot.gateway
  const queued = snapshot.scheduler.queue.length
  const max = config.config.server.max_loaded_models

  return (
    <section className="hero-panel overflow-hidden rounded-2xl border border-line-soft">
      <div className="flex flex-wrap items-start gap-x-10 gap-y-6 px-7 pt-6">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2.5">
            <StatusDot tone={gw.running ? 'green' : 'red'} />
            <span className="text-[13px] text-text-2">{gw.running ? t('server.heroServing') : t('server.heroStopped')}</span>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <span className="readout text-[30px] text-text" style={{ fontStretch: '82%' }}>
              {gw.endpoint ?? t('server.noEndpoint')}
            </span>
            {gw.endpoint && <CopyButton value={gw.endpoint} />}
          </div>
          {gw.error && <p className="mt-2 text-[12.5px] text-red">{gw.error}</p>}
        </div>
        <div className="grid grid-cols-2 gap-x-10 gap-y-5 sm:grid-cols-4">
          <Readout label={t('server.statThroughput')} value={avgTps != null ? formatNumber(avgTps, 1) : '–'} unit={t('units.tps')} />
          <Readout label={t('server.statTtft')} value={ttft != null ? formatNumber(ttft, 0) : '–'} unit={t('units.ms')} />
          <Readout label={t('server.statLoaded')} value={`${ready}`} unit={t('server.ofMax', { max })} />
          <Readout label={t('server.statQueue')} value={`${queued}`} unit={t('server.waitingUnit')} tone={queued > 0 ? 'amber' : undefined} />
        </div>
      </div>
      <MemoryMap />
    </section>
  )
}

function Readout({ label, value, unit, tone }: { label: string; value: string; unit: string; tone?: 'amber' }) {
  return (
    <div className="min-w-[96px]">
      <div className="text-[12.5px] text-text-3">{label}</div>
      <div className="mt-1.5 flex items-baseline gap-1.5">
        <span className={cx('readout text-[40px]', tone === 'amber' ? 'text-amber' : 'text-text')}>{value}</span>
        <span className="text-[13px] text-text-3">{unit}</span>
      </div>
    </div>
  )
}

/** Planned VRAM per loaded model (scheduler estimates) above measured usage per GPU. */
function MemoryMap() {
  const { snapshot } = useAppData()
  const [hover, setHover] = useState<string | null>(null)
  const hw = snapshot.hardware
  const discrete = hw.gpus.filter((g) => !g.is_integrated)
  const gpus = discrete.length ? discrete : hw.gpus
  const total = gpus.reduce((a, g) => a + g.vram_total_bytes, 0)
  const planned = snapshot.slots.reduce((a, s) => a + s.estimated_vram_bytes, 0)
  const budget = snapshot.scheduler.vram_budget_bytes
  const pct = (b: number) => (total > 0 ? Math.max(0, Math.min(100, (b / total) * 100)) : 0)

  if (total === 0) {
    return (
      <div className="mt-6 border-t border-line-soft px-7 py-5 text-[13px] text-text-3">{t('server.noGpu')}</div>
    )
  }

  return (
    <div className="mt-6 border-t border-line-soft px-7 pt-5 pb-6">
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="text-[15px] font-semibold">{t('server.memoryMap')}</h2>
        <span className="text-[12.5px] text-text-3">
          {t('server.memoryPlanned', { used: formatBytes(planned, 1), total: formatBytes(total, 1) })}
        </span>
        <span className="ml-auto readout text-[22px] text-text">
          {formatNumber(Math.max(0, total - planned) / GIB, 1)}
          <span className="ml-1 text-[13px] font-normal text-text-3" style={{ fontStretch: '100%' }}>
            {t('server.gibFree')}
          </span>
        </span>
      </div>

      <div className="relative mt-4">
        <div className="flex h-11 w-full gap-[3px] overflow-hidden rounded-lg bg-raised/70" role="img" aria-label={t('server.vramBarLabel')}>
          {snapshot.slots.map((s, i) => (
            <div
              key={s.slot_id}
              onMouseEnter={() => setHover(s.slot_id)}
              onMouseLeave={() => setHover(null)}
              className={cx(
                'slot-swatch relative flex h-full min-w-[6px] items-center overflow-hidden px-3 transition-[width,filter] duration-700',
                hover && hover !== s.slot_id && 'brightness-75',
              )}
              style={{ width: `${pct(s.estimated_vram_bytes)}%`, background: slotColor(i) }}
              title={`${s.display_name}: ${formatBytes(s.estimated_vram_bytes, 1)}`}
            >
              {pct(s.estimated_vram_bytes) > 9 && (
                <span className="truncate text-[12.5px] font-semibold text-white/95">{s.display_name}</span>
              )}
              {s.status === 'loading' && <span className="absolute inset-0 animate-pulse bg-white/15" />}
            </div>
          ))}
        </div>
        {budget != null && budget < total && (
          <div
            className="pointer-events-none absolute -top-1.5 -bottom-1.5 w-0.5 rounded bg-accent-fill"
            style={{ left: `${pct(budget)}%` }}
            title={t('server.budget')}
          />
        )}
      </div>

      {snapshot.slots.length > 0 ? (
        <ul className="mt-3 flex flex-wrap items-center gap-x-6 gap-y-1.5">
          {snapshot.slots.map((s, i) => (
            <li key={s.slot_id} className="flex items-center gap-2 text-[12.5px]" onMouseEnter={() => setHover(s.slot_id)} onMouseLeave={() => setHover(null)}>
              <span className="slot-swatch size-2.5 rounded-sm" style={{ background: slotColor(i) }} />
              <span className="text-text">{s.display_name}</span>
              <span className="tabular text-text-3">{formatBytes(s.estimated_vram_bytes, 1)}</span>
            </li>
          ))}
          {budget != null && budget < total && (
            <li className="ml-auto flex items-center gap-2 text-[12.5px]">
              <span className="h-3 w-0.5 rounded bg-accent-fill" />
              <span className="text-text-3">{t('server.budgetLegend', { size: formatBytes(budget, 1) })}</span>
            </li>
          )}
        </ul>
      ) : (
        <p className="mt-3 text-[12.5px] text-text-3">{t('server.mapEmpty')}</p>
      )}

      <div className="mt-5 grid gap-x-8 gap-y-3" style={{ gridTemplateColumns: `repeat(${Math.min(gpus.length, 4)}, minmax(0, 1fr))` }}>
        {gpus.map((g) => {
          const ratio = g.vram_total_bytes ? g.vram_used_bytes / g.vram_total_bytes : 0
          return (
            <div key={g.index} className="min-w-0">
              <div className="flex items-baseline justify-between gap-2 text-[12.5px]">
                <span className="truncate text-text-2" title={g.name}>
                  {t('server.gpuShort', { index: g.index, name: g.name })}
                </span>
                <span className="tabular shrink-0 text-text-3">
                  {formatNumber(g.vram_used_bytes / GIB, 1)} / {formatNumber(g.vram_total_bytes / GIB, 0)} GiB
                </span>
              </div>
              <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-raised">
                <div
                  className={cx('h-full rounded-full transition-[width] duration-700', ratio > 0.92 ? 'bg-red' : ratio > 0.8 ? 'bg-amber' : 'bg-sky')}
                  style={{ width: `${Math.min(100, ratio * 100)}%` }}
                />
              </div>
            </div>
          )
        })}
      </div>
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
      return {
        label: sched && sched.in_flight > 0 ? t('slot.busy', { count: sched.in_flight }) : t('slot.ready'),
        tone: 'green' as const,
      }
  }
}

function LoadedModels() {
  const { snapshot, config } = useAppData()
  const canOperate = useCan('operator')
  const [quick, setQuick] = useState<string>('')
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
      {snapshot.slots.length === 0 ? (
        <EmptyState icon={<Zap className="size-6" />} title={t('server.noSlots')}>
          {config.config.server.jit_load ? t('server.noSlotsJit') : t('server.noSlotsManual')}
        </EmptyState>
      ) : (
        <ul className="-mx-2 flex flex-col">
          {snapshot.slots.map((slot, i) => {
            const phase = slotPhase(slot, phases)
            return (
              <li key={slot.slot_id} className="flex items-center gap-4 rounded-lg px-2 py-3 hover:bg-hover/40">
                <span className="slot-swatch h-10 w-1.5 shrink-0 rounded-full" style={{ background: slotColor(i) }} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="truncate text-[14px] font-semibold" title={slot.model_id}>
                      {slot.display_name}
                    </span>
                    <Badge tone={phase.tone}>{phase.label}</Badge>
                  </div>
                  <div className="mt-1 flex flex-wrap gap-x-4 text-[12.5px] text-text-3">
                    <span>{t('slot.ctx', { ctx: formatNumber(slot.preset.context_length, 0) })}</span>
                    <span>{slot.preset.gpu_layers == null ? t('slot.gpuAll') : t('slot.gpuLayers', { layers: slot.preset.gpu_layers })}</span>
                    {slot.moe_plan?.is_moe && slot.moe_plan.action !== 'none' && <span>{t('slot.moeOffload')}</span>}
                    <span>{t('slot.served', { count: slot.requests_served })}</span>
                    <span>{t('slot.backendPort', { backend: slot.backend.toUpperCase(), port: String(slot.port) })}</span>
                  </div>
                  {typeof slot.status === 'object' && <div className="mt-1 text-[12.5px] text-red">{slot.status.error}</div>}
                </div>
                <div className="hidden shrink-0 text-right sm:block">
                  <div className="readout text-[22px] text-text">{formatNumber(slot.estimated_vram_bytes / GIB, 1)}</div>
                  <div className="text-[12px] text-text-3">{t('server.gibVram')}</div>
                </div>
                {canOperate && (
                  <Button size="sm" variant="ghost" title={t('server.unload')} icon={<Eject className="size-4" />} onClick={() => unload(slot.model_id)}>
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

/** Requests flow left to right: waiting for a model, model loading, running on a model. */
function QueueLane() {
  const { snapshot, config } = useAppData()
  const queue = snapshot.scheduler.queue
  const srv = config.config.server
  const waiting = useMemo(() => {
    const map = new Map<string, { count: number; oldest: number }>()
    for (const q of queue) {
      const e = map.get(q.model_id) ?? { count: 0, oldest: 0 }
      e.count += 1
      e.oldest = Math.max(e.oldest, q.waiting_ms)
      map.set(q.model_id, e)
    }
    return [...map.entries()]
  }, [queue])
  const loading = snapshot.scheduler.models.filter((m) => m.phase === 'loading')
  const running = snapshot.scheduler.models.filter((m) => m.in_flight > 0 || m.phase === 'draining')
  const name = (id: string) => snapshot.models.find((m) => m.id === id)?.display_name ?? id

  return (
    <Card
      title={t('queue.title')}
      subtitle={srv.vram_aware_scheduling ? t('queue.vramAware') : t('queue.slotOnly')}
    >
      <div className="grid grid-cols-3 gap-3">
        <Stage title={t('queue.stageWaiting')} count={queue.length} tone="amber" icon={<Hourglass className="size-4" />}>
          {waiting.map(([model, info]) => (
            <StageItem key={model} name={name(model)} detail={t('queue.waitingDetail', { count: info.count, time: formatDuration(info.oldest) })} />
          ))}
        </Stage>
        <Stage title={t('queue.stageLoading')} count={loading.length} tone="sky" icon={<Loader2 className={cx('size-4', loading.length > 0 && 'animate-spin')} />}>
          {loading.map((m) => (
            <StageItem key={m.model_id} name={name(m.model_id)} detail={formatBytes(m.vram_bytes, 1)} />
          ))}
        </Stage>
        <Stage title={t('queue.stageRunning')} count={running.reduce((a, m) => a + m.in_flight, 0)} tone="green" icon={<Zap className="size-4" />}>
          {running.map((m) => (
            <StageItem
              key={m.model_id}
              name={name(m.model_id)}
              detail={m.phase === 'draining' ? t('queue.drainingCount', { count: m.in_flight }) : t('queue.requests', { count: m.in_flight })}
              warn={m.phase === 'draining'}
            />
          ))}
        </Stage>
      </div>
      <p className="mt-4 text-[12.5px] leading-relaxed text-text-3">
        {queue.length === 0 && loading.length === 0
          ? t('queue.emptyHint', { timeout: formatDuration(srv.queue_timeout_secs * 1000) })
          : t('queue.explain')}
      </p>
    </Card>
  )
}

function Stage({
  title,
  count,
  tone,
  icon,
  children,
}: {
  title: string
  count: number
  tone: 'amber' | 'sky' | 'green'
  icon: React.ReactNode
  children: React.ReactNode
}) {
  const color = { amber: 'text-amber', sky: 'text-sky', green: 'text-green' }[tone]
  return (
    <div className="flex min-h-[124px] min-w-0 flex-col rounded-xl bg-raised/50 p-3.5">
      <div className="flex items-center gap-2 text-[12.5px] text-text-2">
        <span className={count > 0 ? color : 'text-text-4'}>{icon}</span>
        {title}
      </div>
      <div className={cx('readout mt-2 text-[34px]', count > 0 ? color : 'text-text-4')}>{count}</div>
      <ul className="mt-2 flex flex-col gap-1.5">{children}</ul>
    </div>
  )
}

function StageItem({ name, detail, warn }: { name: string; detail: string; warn?: boolean }) {
  return (
    <li className="min-w-0">
      <div className="truncate text-[12.5px] font-medium text-text" title={name}>
        {name}
      </div>
      <div className={cx('truncate text-[12px]', warn ? 'text-amber' : 'text-text-3')}>{detail}</div>
    </li>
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
              <thead className="sticky top-0 bg-surface text-[12px] font-medium text-text-3">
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
      <div className="mt-3 text-[12px] font-medium text-text-3">{t('requests.prompt')}</div>
      <p className="mt-1 max-h-24 overflow-auto text-xs break-words text-text-2">{log.request_preview || '–'}</p>
      <div className="mt-3 text-[12px] font-medium text-text-3">{t('requests.response')}</div>
      <p className="mt-1 max-h-32 overflow-auto text-xs break-words text-text-2">{log.response_preview || '–'}</p>
    </div>
  )
}
