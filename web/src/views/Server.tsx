import { useQuery } from '@tanstack/react-query'
import { useMemo, useState } from 'react'
import { CircleStop, Eject, Hourglass, Play, Search, Trash2 } from 'lucide-react'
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
import type { MessageKey } from '../i18n'
import { contextWarnings } from './Presets'
import { run, useAppData, useCan } from '../state'
import type { LaunchNote, ModelPhase, RequestLog, Slot } from '../types'

const LAUNCH_NOTES: Record<LaunchNote, { label: MessageKey; hint: MessageKey }> = {
  mtp_off_experts_in_ram: { label: 'slot.note.mtpOff', hint: 'slot.note.mtpOffHint' },
  mtp_limited_experts_in_ram: { label: 'slot.note.mtpLimited', hint: 'slot.note.mtpLimitedHint' },
  more_cache_checkpoints: { label: 'slot.note.checkpoints', hint: 'slot.note.checkpointsHint' },
  moe_pin_unsupported: { label: 'slot.note.moePinUnsupported', hint: 'slot.note.moePinUnsupportedHint' },
  moe_pin_warmup: { label: 'slot.note.moePinWarmup', hint: 'slot.note.moePinWarmupHint' },
}

const MAX_TABLE_ROWS = 60
const RECENT_FOR_STATS = 20

/** GPU memory a model takes: measured by the driver when available, otherwise Enif's plan. */
function slotBytes(slot: Slot): number {
  return slot.measured_vram_bytes ?? slot.estimated_vram_bytes
}

/**
 * Splits GPU memory into Enif's models, other applications and free space. "Other" is only
 * known when every model's usage is measured; planned figures can exceed what is really used.
 */
function gpuMemory(slots: Slot[], hwUsed: number, total: number) {
  const models = slots.reduce((a, s) => a + slotBytes(s), 0)
  const allMeasured = slots.every((s) => s.measured_vram_bytes != null)
  const other = allMeasured && hwUsed > 0 ? Math.max(0, hwUsed - models) : 0
  const used = Math.max(hwUsed, models + other)
  return { other, used, free: Math.max(0, total - used) }
}

function median(values: number[]): number | null {
  if (values.length === 0) return null
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

function isCpuOnlySlot(s: Slot): boolean {
  return s.engine === 'onnx' && s.backend === 'cpu'
}

export function ServerView() {
  const [showHistory,setShowHistory] = useState(false)
  const history=useQuery({queryKey:['schedulerHistory'],queryFn:()=>api.get<[number,string,string][]>('/api/scheduler/history'),enabled:showHistory,refetchInterval:showHistory?5000:false})
  const { snapshot } = useAppData()
  // CPU-only ONNX slots take no GPU model slot, so they are not counted against the limit.
  const ready = snapshot.slots.filter((s) => s.status === 'ready' && !isCpuOnlySlot(s)).length
  const recent = snapshot.logs.slice(0, RECENT_FOR_STATS)
  const tps = recent.map((l) => l.tokens_per_sec).filter((v): v is number => v != null)
  const avgTps = tps.length ? tps.reduce((a, b) => a + b, 0) / tps.length : null
  const ttft = median(recent.map((l) => l.ttft_ms).filter((v): v is number => v != null))
  const served = snapshot.slots.reduce((a, s) => a + s.requests_served, 0)
  const queued = snapshot.scheduler.queue.length
  const gw = snapshot.gateway

  return (
    <div className="mx-auto flex max-w-[93.75rem] flex-col gap-[0.875rem]">
      <div className="flex flex-wrap items-end gap-x-8 gap-y-4">
        <div className="min-w-0 flex-[1_1_26rem]">
          <div className="text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">{t('server.overline')}</div>
          <div className="mt-1 flex flex-wrap items-center gap-3">
            <StatusDot tone={gw.running ? 'green' : 'red'} />
            <h1 className="text-2xl font-semibold">{gw.running ? t('server.serving') : t('server.stopped')}</h1>
            {gw.endpoint && (
              <>
                <code className="min-w-0 [overflow-wrap:anywhere] rounded-md border border-line bg-input px-2.5 py-1 font-mono text-[0.8125rem]">{gw.endpoint}</code>
                <CopyButton value={gw.endpoint} />
              </>
            )}
          </div>
          {gw.error && <p className="mt-1 text-xs text-red">{gw.error}</p>}
        </div>
        <div className="grid w-full grid-cols-2 gap-x-5 gap-y-3 sm:grid-cols-4 lg:w-auto lg:gap-x-8">
          <Stat label={t('server.statLoaded')} value={`${ready} / ${snapshot.scheduler.max_loaded_models}`} />
          <Stat label={t('server.statThroughput')} value={avgTps != null ? formatNumber(avgTps, 1) : '–'} unit={avgTps != null ? t('units.tps') : undefined} />
          <Stat label={t('server.statTtft')} value={ttft != null ? formatNumber(ttft, 0) : '–'} unit={ttft != null ? t('units.ms') : undefined} />
          {queued > 0 ? (
            <Stat label={t('server.statQueue')} value={<span className="text-amber">{formatNumber(queued, 0)}</span>} unit={t('server.waitingUnit')} />
          ) : (
            <Stat label={t('server.statRequests')} value={formatNumber(served, 0)} unit={t('server.served')} />
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-[0.875rem] xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
        <SlotsCard />
        <ConnectCard />
      </div>

      <Card title={t('server.throughput')} subtitle={t('server.throughputSub')}>
        <ThroughputChart logs={snapshot.logs} />
      </Card>

      <details className="rounded-xl border border-line p-4 text-sm" onToggle={e=>setShowHistory(e.currentTarget.open)}>
        <summary className="cursor-pointer font-semibold">{t('server.schedulerHistory')}</summary>
        {history.error && <p role="alert">{history.error.message}</p>}
        <ol className="mt-2 max-h-72 overflow-auto">
          {history.data?.map(([time,id,detail],i)=><li className="flex flex-wrap gap-x-3 border-t border-line py-2 [overflow-wrap:anywhere]" key={i}>
            <time className="text-text-3">{formatTime(new Date(time*1000).toISOString())}</time><strong>{id}</strong><span>{detail}</span>
          </li>)}
          {history.data?.length===0 && <li>{t('server.noEvents')}</li>}
        </ol>
      </details>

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
  const shown = gpus.length ? gpus : hw.gpus
  const total = shown.reduce((a, g) => a + g.vram_total_bytes, 0)
  // CPU-only ONNX slots hold no GPU memory and take no GPU model slot.
  const gpuSlots = snapshot.slots.map((s, i) => ({ s, i })).filter(({ s }) => !isCpuOnlySlot(s))
  const memory = gpuMemory(gpuSlots.map(({ s }) => s), shown.reduce((a, g) => a + g.vram_used_bytes, 0), total)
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
      subtitle={t('server.slotsOf', { used: gpuSlots.length, max: snapshot.scheduler.max_loaded_models })}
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
            segments={[
              ...gpuSlots.map(({ s, i }) => ({
                key: s.slot_id,
                label: s.display_name,
                bytes: slotBytes(s),
                color: slotColor(i),
              })),
              ...(memory.other > 0
                ? [{ key: '__other', label: t('server.otherApps'), bytes: memory.other, color: 'var(--text-4)' }]
                : []),
            ]}
          />
          <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-text-3">
            {gpuSlots.map(({ s, i }) => (
              <span key={s.slot_id} className="inline-flex max-w-full flex-wrap items-center gap-1.5">
                <span className="slot-swatch size-2 rounded-sm" style={{ background: slotColor(i) }} />
                <span className="[overflow-wrap:anywhere] text-text-2">{s.display_name}</span>
                <span className="tabular">{formatBytes(slotBytes(s), 1)}</span>
              </span>
            ))}
            {memory.other > 0 && (
              <span className="inline-flex items-center gap-1.5" title={t('server.otherAppsHint')}>
                <span className="size-2 rounded-sm bg-text-4" />
                <span className="text-text-2">{t('server.otherApps')}</span>
                <span className="tabular">{formatBytes(memory.other, 1)}</span>
              </span>
            )}
            <span className="tabular ml-auto">
              {t('server.memorySummary', { used: formatBytes(memory.used, 1), total: formatBytes(total, 1), free: formatBytes(memory.free, 1) })}
            </span>
          </div>
          {shown.length > 0 && (
            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              {shown.map((g) => {
                const id = g.details?.cuda_uuid
                const allocations = snapshot.slots.flatMap((slot, i) => {
                  const placement = phases.get(slot.model_id)?.placement
                  if (!id || !placement) return []
                  const actual = placement.measured[id]
                  const planned = placement.device === id && Object.keys(placement.measured).length === 0
                  if (!actual && !planned) return []
                  return [{ key: slot.slot_id, label: slot.display_name, color: slotColor(i),
                    bytes: actual ?? phases.get(slot.model_id)!.vram_bytes, measured: !!actual }]
                })
                const other = Math.max(0, g.vram_used_bytes - allocations.reduce((n, a) => n + a.bytes, 0))
                return (
                  <div key={g.index} className="min-w-0 space-y-2 text-xs">
                    <div className="flex flex-wrap justify-between gap-1">
                      <strong>{t('server.gpuN', { n: g.index })} · {g.name}</strong>
                      <span className="tabular text-text-3">{formatBytes(g.vram_used_bytes, 1)} / {formatBytes(g.vram_total_bytes, 0)}</span>
                    </div>
                    <VramBar total={g.vram_total_bytes} segments={[...allocations,
                      { key: 'other', label: t('server.unmapped'), bytes: other, color: 'var(--text-4)' }]} />
                    {allocations.map((a) => (
                      <div key={a.key} className="flex flex-wrap items-center gap-x-2 gap-y-1 text-text-2">
                        <span className="slot-swatch size-2 shrink-0 rounded-sm" style={{ background: a.color }} />
                        <span className="min-w-0 [overflow-wrap:anywhere]">{a.label}</span>
                        <span className="text-text-3">{t(a.measured ? 'server.observed' : 'server.plan')} · {formatBytes(a.bytes, 1)}</span>
                      </div>
                    ))}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      <QueueNotice />
      {snapshot.slots.length === 0 ? (
        <EmptyState icon={<CircleStop className="size-6" />} title={t('server.noSlots')}>
          {config.config.server.jit_load ? t('server.noSlotsJit') : t('server.noSlotsManual')}
        </EmptyState>
      ) : (
        <ul className="flex flex-col divide-y divide-line-soft">
          {snapshot.slots.map((slot, i) => {
            const phase = slotPhase(slot, phases)
            const placement = phases.get(slot.model_id)?.placement
            const profile = placement?.profile
            return (
              <li key={slot.slot_id} className="flex items-center gap-3 py-2.5">
                <span className="slot-swatch h-8 w-1 shrink-0 rounded-full" style={{ background: SLOT_COLORS[i % SLOT_COLORS.length] }} />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="min-w-0 font-semibold [overflow-wrap:anywhere]" title={slot.model_id}>
                      {slot.display_name}
                    </span>
                    <Badge tone={phase.tone}>{phase.label}</Badge>
                    {(slot.engine === 'whisper_cpp' || snapshot.models.find((m) => m.id === slot.model_id)?.onnx?.task === 'transcription') && <Badge tone="accent">{t('models.stt')}</Badge>}
                    {((slot.engine === 'onnx' && snapshot.models.find((m) => m.id === slot.model_id)?.onnx?.task !== 'transcription') || snapshot.models.find((m) => m.id === slot.model_id)?.metadata?.generates_audio) && <Badge tone="accent">{t('models.tts')}</Badge>}
                    {isCpuOnlySlot(slot) && <Badge title={t('models.cpuHint')}>{t('models.cpu')}</Badge>}
                    {slot.engine === 'stable_diffusion_cpp' && <Badge tone="violet">{t('models.image')}</Badge>}
                    {(snapshot.scheduler.models.find((m) => m.model_id === slot.model_id)?.pinned ?? slot.preset.keep_loaded) && (
                      <Badge tone="green">{t('models.pinned')}</Badge>
                    )}
                  </div>
                  <div className="mt-0.5 flex flex-wrap gap-x-3 text-xs text-text-3">
                    {(!slot.engine || slot.engine === 'llama_cpp') && (
                      <>
                        <span>{t('slot.ctx', { ctx: formatNumber(slot.preset.context_length, 0) })}</span>
                        <span>
                          {slot.preset.gpu_layers == null
                            ? t('slot.gpuAll')
                            : t('slot.gpuLayers', { layers: slot.preset.gpu_layers })}
                        </span>
                      </>
                    )}
                    {slot.preset.cuda_device && <span>{t('stats.gpuLabel',{index:snapshot.hardware.gpus.find(g => g.details?.cuda_uuid === slot.preset.cuda_device)?.index ?? '–'})}</span>}
                    {slot.moe_plan?.is_moe && slot.moe_plan.action !== 'none' && <span>{t('slot.moeOffload')}</span>}
                    {slot.launch_notes?.filter((note) => note in LAUNCH_NOTES).map((note) => (
                      <span key={note} title={t(LAUNCH_NOTES[note].hint)} className="cursor-help underline decoration-dotted underline-offset-2">
                        {t(LAUNCH_NOTES[note].label)}
                      </span>
                    ))}
                    {placement?.reason && <span className="text-text-2">{placement.reason}</span>}
                    {placement && !placement.device && !Object.keys(placement.measured).length && slot.backend !== 'cpu' && <span>{t('server.unmapped')}</span>}
                    {!!profile?.load_ms && <span>{t('server.loadCost', {duration: formatDuration(profile.load_ms)})}</span>}
                    {!!profile?.tokens_per_sec && <span>{formatNumber(profile.tokens_per_sec, 1)} {t('server.learnedSpeed')}</span>}
                    {!!profile?.latency_ms && !profile.tokens_per_sec && <span>{t('server.latency', {duration: formatDuration(profile.latency_ms)})}</span>}
                    {!!placement?.recoveries && <span>{t('server.restarts', {count: placement.recoveries})}</span>}
                    {placement?.health && <span>{t('server.probe', {status: placement.health})}</span>}
                    <span>{t('slot.served', { count: slot.requests_served })}</span>
                  </div>
                  {slot.vram_breakdown && !isCpuOnlySlot(slot) && (
                    <div className="tabular mt-0.5 text-xs text-text-3">
                      {t('slot.plan', {
                        weights: formatBytes(slot.vram_breakdown.weights_bytes, 1),
                        kv: formatBytes(slot.vram_breakdown.kv_cache_bytes, 1),
                        compute: formatBytes(slot.vram_breakdown.compute_bytes, 1),
                        kvType: slot.preset.kv_cache_k === slot.preset.kv_cache_v
                          ? slot.preset.kv_cache_k
                          : `${slot.preset.kv_cache_k}/${slot.preset.kv_cache_v}`,
                      })}
                    </div>
                  )}
                  {contextWarnings(slot.preset, snapshot.models.find((m) => m.id === slot.model_id)?.metadata?.context_length ?? null).map((w) => (
                    <div key={w} className="mt-0.5 text-xs text-amber">
                      {w}
                    </div>
                  ))}
                  {typeof slot.status === 'object' && <div className="mt-1 text-xs text-red">{slot.status.error}</div>}
                </div>
                <div className="hidden shrink-0 text-right text-xs sm:block">
                  {isCpuOnlySlot(slot) ? (
                    <div className="font-medium text-text" title={t('models.cpuHint')}>{t('slot.noVram')}</div>
                  ) : (
                    <div
                      className="tabular font-medium text-text"
                      title={slot.measured_vram_bytes != null ? t('slot.measuredHint') : t('slot.plannedHint')}
                    >
                      {formatBytes(slotBytes(slot), 1)}{' '}
                      <span className="font-normal text-text-3">
                        {slot.measured_vram_bytes != null
                          ? t('slot.ofPlanned', { planned: formatBytes(slot.estimated_vram_bytes, 1) })
                          : t('slot.planned')}
                      </span>
                    </div>
                  )}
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

/** One line per model with waiting requests; nothing at all when the queue is empty. */
function QueueNotice() {
  const { snapshot } = useAppData()
  const queue = snapshot.scheduler.queue
  const waiting = useMemo(() => {
    const map = new Map<
      string,
      { count: number; oldest: number; minPos: number; maxPos: number; etaMs: number | null }
    >()
    for (let i = 0; i < queue.length; i += 1) {
      const q = queue[i]
      const pos = q.position != null && q.position > 0 ? q.position : i + 1
      const e = map.get(q.model_id) ?? {
        count: 0,
        oldest: 0,
        minPos: pos,
        maxPos: pos,
        etaMs: null,
      }
      e.count += 1
      e.oldest = Math.max(e.oldest, q.waiting_ms)
      if (pos < e.minPos) {
        e.minPos = pos
        if (q.estimated_wait_ms != null) e.etaMs = q.estimated_wait_ms
      } else if (e.etaMs == null && q.estimated_wait_ms != null) {
        e.etaMs = q.estimated_wait_ms
      }
      e.maxPos = Math.max(e.maxPos, pos)
      map.set(q.model_id, e)
    }
    return [...map.entries()].sort((a, b) => a[1].minPos - b[1].minPos)
  }, [queue])
  if (waiting.length === 0) return null
  const name = (id: string) => snapshot.models.find((m) => m.id === id)?.display_name ?? id
  return (
    <ul className="mb-4 flex flex-col gap-1.5">
      {waiting.map(([model, info]) => (
        <li key={model} className="flex items-center gap-2 rounded-md bg-amber-soft px-3 py-2 text-xs text-amber">
          <Hourglass className="size-3.5 shrink-0" aria-hidden />
          <span className="tabular shrink-0 font-mono font-semibold">
            {info.minPos === info.maxPos
              ? t('queue.position', { pos: info.minPos })
              : t('queue.positionRange', { start: info.minPos, end: info.maxPos })}
          </span>
          <span className="min-w-0 flex-1 truncate">{t('queue.notice', { count: info.count, model: name(model) })}</span>
          {info.etaMs != null && (
            <span className="tabular shrink-0 opacity-85">
              {t('queue.eta', { eta: formatDuration(info.etaMs) })}
            </span>
          )}
          <span className="tabular shrink-0">{formatDuration(info.oldest)}</span>
        </li>
      ))}
    </ul>
  )
}

type SnippetLang = 'curl' | 'python' | 'openwebui'

function ConnectCard() {
  const { snapshot, config } = useAppData()
  const [lang, setLang] = useState<SnippetLang>('curl')
  const base = (snapshot.gateway.endpoint ?? `${window.location.origin}/v1`).replace('127.0.0.1', window.location.hostname)
  const chat = snapshot.models.filter(m => {
    const preset = snapshot.slots.find(s => s.model_id === m.id)?.preset ?? config.config.model_presets[m.id] ?? config.config.default_preset
    return (!m.engine || m.engine === 'llama_cpp') && !m.metadata?.generates_audio && !m.metadata?.is_embedding_model && !m.metadata?.is_rerank_model && !preset.embeddings && !preset.reranking && !/rerank/i.test(m.id)
  })
  const model = snapshot.slots.find(s => chat.some(m => m.id === s.model_id))?.model_id ?? chat[0]?.id ?? 'CHAT_MODEL_ID'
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
    return (f ? logs.filter((l) => l.model.toLowerCase().includes(f) || l.path.includes(f) || (l.node ?? '').toLowerCase().includes(f)) : logs).slice(0, MAX_TABLE_ROWS)
  }, [logs, filter])
  const selected = rows.find((r) => r.id === selectedId) ?? rows[0]
  const hasNodes = useMemo(() => logs.some((l) => l.node), [logs])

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
        <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_21.25rem]">
          <div className="max-h-[26.25rem] overflow-auto">
            <table className="w-full text-left text-xs whitespace-nowrap">
              <thead className="sticky top-0 bg-surface text-[0.6562rem] tracking-wider text-text-3 uppercase">
                <tr>
                  <th className="px-[1.125rem] py-2 font-semibold">{t('requests.time')}</th>
                  <th className="px-2 py-2 font-semibold">{t('requests.status')}</th>
                  <th className="px-2 py-2 font-semibold">{t('requests.endpoint')}</th>
                  <th className="px-2 py-2 font-semibold">{t('requests.model')}</th>
                  {hasNodes && <th className="px-2 py-2 font-semibold">{t('requests.node')}</th>}
                  <th className="px-2 py-2 text-right font-semibold">{t('requests.queue')}</th>
                  <th className="px-2 py-2 text-right font-semibold">{t('requests.ttft')}</th>
                  <th className="px-2 py-2 text-right font-semibold">{t('requests.speed')}</th>
                  <th className="py-2 pr-[1.125rem] pl-2 text-right font-semibold">{t('requests.tokens')}</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr
                    key={r.id}
                    onClick={() => setSelectedId(r.id)}
                    className={cx('cursor-pointer border-t border-line-soft hover:bg-hover', selected?.id === r.id && 'bg-raised')}
                  >
                    <td className="tabular px-[1.125rem] py-2 font-mono text-text-2">{formatTime(r.timestamp)}</td>
                    <td className="px-2 py-2">
                      <span className="inline-flex items-center gap-1.5">
                        <StatusDot tone={!r.error && r.status < 400 ? 'green' : r.status === 429 || r.status === 503 ? 'amber' : 'red'} />
                        <span className="tabular font-mono">{r.status}</span>
                      </span>
                    </td>
                    <td className="px-2 py-2 font-mono text-text">{r.path}</td>
                    <td className="max-w-[13.75rem] truncate px-2 py-2 text-text-2" title={r.model}>
                      {r.model}
                    </td>
                    {hasNodes && <td className="px-2 py-2 text-text-2">{r.node ?? t('requests.thisServer')}</td>}
                    <td className="tabular px-2 py-2 text-right text-text-3">{r.queue_ms ? formatDuration(r.queue_ms) : '–'}</td>
                    <td className="tabular px-2 py-2 text-right text-text-2">{r.ttft_ms != null ? `${formatNumber(r.ttft_ms, 0)} ${t('units.ms')}` : '–'}</td>
                    <td className="tabular px-2 py-2 text-right text-text">{r.tokens_per_sec != null ? formatNumber(r.tokens_per_sec, 1) : '–'}</td>
                    <td className="tabular py-2 pr-[1.125rem] pl-2 text-right text-text-2">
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
    <div className="border-t border-line-soft p-[1.125rem] lg:border-t-0 lg:border-l">
      <div className="flex items-center gap-2">
        <Badge tone="accent">{log.method}</Badge>
        <span className="min-w-0 flex-1 truncate font-mono text-xs">{log.path}</span>
        {log.streaming && <Badge tone="violet">SSE</Badge>}
        <Badge tone={!log.error && log.status < 400 ? 'green' : 'red'}>{log.status}</Badge>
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
      {!!log.previous_targets?.length && <p className="mt-3 text-xs [overflow-wrap:anywhere]">{t('stats.targets')} · {[...log.previous_targets,log.model].join(' → ')}</p>}
      {log.error && <div className="mt-3 rounded bg-red-soft px-2 py-1.5 text-xs text-red">{log.error}</div>}
      <div className="mt-3 text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">{t('requests.prompt')}</div>
      <p className="mt-1 max-h-24 overflow-auto text-xs break-words text-text-2">{log.request_preview || '–'}</p>
      <div className="mt-3 text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">{t('requests.response')}</div>
      <p className="mt-1 max-h-32 overflow-auto text-xs break-words text-text-2">{log.response_preview || '–'}</p>
    </div>
  )
}
