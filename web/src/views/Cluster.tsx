import { useState, type FormEvent } from 'react'
import { Network, Pause, Play, Plus, Trash2 } from 'lucide-react'
import { api } from '../api'
import { Badge, Button, Card, EmptyState, ErrorNote, Field, InfoNote, Meter, Modal, Select, StatusDot, TextInput, Toggle } from '../components/ui'
import { formatBytes, formatNumber, t } from '../i18n'
import { errorMessage, run, toast, useAppData, useCan } from '../state'
import type { ClusterNode, ConverterToolsStatus, Hardware, NodeHealth, SchedulerSnapshot } from '../types'

const MAX_MODEL_BADGES = 3
const VRAM_WARN_SHARE = 0.9
const HEALTH_TONE: Record<NodeHealth, 'green' | 'red' | 'amber' | 'neutral'> = {
  online: 'green',
  offline: 'red',
  unauthorized: 'red',
  disabled: 'neutral',
  pending: 'amber',
}

/** One row of the node table: this server or a worker. */
interface Row {
  key: string
  name: string
  url: string | null
  health: NodeHealth
  error: string | null
  latencyMs: number | null
  hardware: Hardware | null
  scheduler: SchedulerSnapshot
  modelCount: number
  node: ClusterNode | null
  converterTools: ConverterToolsStatus | null | undefined
}

function capabilityChips(tools: ConverterToolsStatus | null | undefined): string[] {
  if (!tools) return []
  const out: string[] = []
  if (tools.mlx_converter?.installed) out.push(t('cluster.capMlx'))
  if (tools.gguf_converter?.installed) out.push(t('cluster.capGguf'))
  if (tools.llama_quantize) out.push(t('cluster.capQuantize'))
  return out
}

export function ClusterView() {
  const { snapshot } = useAppData()
  const isAdmin = useCan('admin')
  const cluster = snapshot.cluster
  const [adding, setAdding] = useState(false)

  const setSettings = (
    patch: Partial<{ enabled: boolean; serve_locally: boolean; accept_replicas: boolean; allow_worker_registration: boolean }>,
  ) =>
    run(() =>
      api.put('/api/cluster', {
        enabled: cluster.enabled,
        serve_locally: cluster.serve_locally,
        accept_replicas: cluster.accept_replicas,
        allow_worker_registration: Boolean(cluster.allow_worker_registration),
        ...patch,
      }),
    )

  const rows: Row[] = [
    {
      key: '__local',
      name: t('cluster.thisServer'),
      url: snapshot.gateway.endpoint,
      health: 'online',
      error: null,
      latencyMs: null,
      hardware: snapshot.hardware,
      scheduler: snapshot.scheduler,
      modelCount: snapshot.models.length,
      node: null,
      converterTools: snapshot.converter_tools,
    },
    ...cluster.nodes.map((n) => ({
      key: n.name,
      name: n.name,
      url: n.url,
      health: n.health,
      error: n.error,
      latencyMs: n.latency_ms,
      hardware: n.hardware,
      scheduler: n.scheduler,
      modelCount: n.models.length,
      node: n,
      converterTools: n.converter_tools,
    })),
  ]
  const online = cluster.nodes.filter((n) => n.health === 'online').length

  return (
    <div className="mx-auto flex max-w-[75rem] flex-col gap-[0.875rem]">
      <div>
        <h1 className="text-2xl font-semibold">{t('cluster.title')}</h1>
        <p className="text-[0.8125rem] text-text-3">{t('cluster.subtitle')}</p>
      </div>

      <Card>
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <Toggle
            checked={cluster.enabled}
            disabled={!isAdmin}
            onChange={(enabled) => setSettings({ enabled })}
            label={t('cluster.enabled')}
            description={t('cluster.enabledDesc')}
          />
          <Toggle
            checked={cluster.serve_locally}
            disabled={!isAdmin || !cluster.enabled}
            onChange={(serve_locally) => setSettings({ serve_locally })}
            label={t('cluster.serveLocally')}
            description={t('cluster.serveLocallyDesc')}
          />
          <Toggle
            checked={cluster.accept_replicas}
            disabled={!isAdmin}
            onChange={(accept_replicas) => setSettings({ accept_replicas })}
            label={t('cluster.receive')}
            description={t('cluster.receiveDesc')}
          />
          <Toggle
            checked={Boolean(cluster.allow_worker_registration)}
            disabled={!isAdmin}
            onChange={(allow_worker_registration) => setSettings({ allow_worker_registration })}
            label={t('cluster.allowRegistration')}
            description={t('cluster.allowRegistrationDesc')}
          />
        </div>
      </Card>

      <Card
        title={t('cluster.nodes')}
        subtitle={t('cluster.nodesCount', { count: cluster.nodes.length, online })}
        bodyClassName="p-0"
        actions={
          isAdmin && (
            <Button size="sm" variant="primary" icon={<Plus className="size-3.5" />} onClick={() => setAdding(true)}>
              {t('cluster.addNode')}
            </Button>
          )
        }
      >
        {!cluster.enabled && cluster.nodes.length > 0 && (
          <div className="border-b border-line-soft px-[1.125rem] py-2.5">
            <InfoNote tone="amber">{t('cluster.offHint')}</InfoNote>
          </div>
        )}
        <div className="overflow-x-auto">
          <table className="model-library w-full text-left text-[0.8125rem] whitespace-nowrap">
            <thead className="text-[0.6562rem] tracking-wider text-text-3 uppercase">
              <tr className="border-b border-line-soft">
                <th className="px-[1.125rem] py-2 font-semibold">{t('cluster.colNode')}</th>
                <th className="px-2 py-2 font-semibold">{t('cluster.colStatus')}</th>
                <th className="px-2 py-2 font-semibold">{t('cluster.colGpus')}</th>
                <th className="px-2 py-2 font-semibold">{t('cluster.colVram')}</th>
                <th className="px-2 py-2 font-semibold">{t('cluster.colLoaded')}</th>
                <th className="px-2 py-2 font-semibold">{t('cluster.colCapabilities')}</th>
                <th className="px-2 py-2 font-semibold">{t('cluster.colLoad')}</th>
                <th className="px-2 py-2 text-right font-semibold">{t('cluster.colLatency')}</th>
                {isAdmin && (
                  <th className="py-2 pr-[1.125rem] pl-2 text-right font-semibold">
                    <span className="sr-only">{t('common.actions')}</span>
                  </th>
                )}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <NodeRow key={row.key} row={row} isAdmin={isAdmin} dimmed={row.node === null && cluster.enabled && !cluster.serve_locally} />
              ))}
            </tbody>
          </table>
        </div>
        {cluster.nodes.length === 0 && (
          <EmptyState icon={<Network className="size-6" />} title={t('cluster.noNodes')}>
            {t('cluster.noNodesHint')}
          </EmptyState>
        )}
      </Card>

      {isAdmin && cluster.nodes.length > 0 && <Replicas />}
      <InfoNote>
        <span className="font-semibold text-text">{t('cluster.howTitle')}. </span>
        {t('cluster.how')}
      </InfoNote>

      {adding && <AddNodeModal onClose={() => setAdding(false)} />}
    </div>
  )
}

function Replicas() {
  const { snapshot } = useAppData()
  const { nodes, replicate, transfers } = snapshot.cluster
  const [selected, setSelected] = useState('')
  const [draft, setDraft] = useState<string[] | null>(null)
  const [saving, setSaving] = useState(false)
  const worker = selected ? nodes.find(n => n.name === selected) : nodes[0]
  if (!worker) return <Button onClick={() => {setSelected(''); setDraft(null)}}>{t('cluster.worker')}</Button>
  const saved = replicate?.[worker.name] ?? []
  const ids = draft ?? saved
  const options = [...new Set([...snapshot.models.filter(m => !m.variant_of).map(m => m.id), ...saved])]
  const save = async () => {
    setSaving(true)
    if (await run(() => api.patch(`/api/cluster/nodes/${encodeURIComponent(worker.name)}`, { replicate: ids }))) setDraft(null)
    setSaving(false)
  }
  return (
    <Card title={t('cluster.copy')} subtitle={t('cluster.copyDesc')}>
      <div className="flex flex-wrap items-center gap-3">
        <Select className="max-w-full sm:w-64" value={worker.name} disabled={saving}
          ariaLabel={t('cluster.worker')} options={nodes.map(n => ({ value: n.name, label: n.name }))}
          onChange={name => { setSelected(name); setDraft(null) }} />
        <Button disabled={!draft || saving} onClick={save}>{t('cluster.saveCopies')}</Button>
      </div>
      <p className="mt-3 text-xs text-text-3 [overflow-wrap:anywhere]">{transfers?.[worker.name] || t('cluster.allow')}</p>
      <div className="mt-2 max-h-64 divide-y divide-line-soft overflow-y-auto">
        {options.map(id => (
          <label key={id} className="flex cursor-pointer flex-wrap items-center gap-2 py-2 text-sm">
            <input type="checkbox" checked={ids.includes(id)} disabled={saving}
              onChange={e => { setSelected(worker.name); setDraft(e.target.checked ? [...ids, id] : ids.filter(x => x !== id)) }} />
            <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{id}</span>
            <span className="text-xs text-text-3">{worker.models.some(m => m.id === id) ? t('cluster.present') : ids.includes(id) ? t('cluster.pending') : ''}</span>
          </label>
        ))}
      </div>
    </Card>
  )
}

function NodeRow({ row, isAdmin, dimmed }: { row: Row; isAdmin: boolean; dimmed: boolean }) {
  const gpus = row.hardware?.gpus.filter((g) => !g.is_integrated) ?? []
  const vramTotal = gpus.reduce((sum, g) => sum + g.vram_total_bytes, 0)
  const vramUsed = gpus.reduce((sum, g) => sum + g.vram_used_bytes, 0)
  const running = row.scheduler.models.reduce((sum, m) => sum + m.in_flight, 0)
  const queued = row.scheduler.queue.length
  const reachable = row.health === 'online'
  const node = row.node

  const remove = () =>
    node &&
    window.confirm(t('cluster.confirmRemove', { name: node.name })) &&
    run(() => api.del(`/api/cluster/nodes/${encodeURIComponent(node.name)}`), t('cluster.removed', { name: node.name }))
  const toggle = () => node && run(() => api.patch(`/api/cluster/nodes/${encodeURIComponent(node.name)}`, { enabled: !node.enabled }))

  return (
    <tr className={`border-b border-line-soft align-top last:border-0 ${dimmed ? 'opacity-50' : ''}`}>
      <td className="px-[1.125rem] py-2.5">
        <div className="font-medium text-text">{row.name}</div>
        {row.url && <div className="font-mono text-xs text-text-3">{row.url.replace(/\/v1$/, '')}</div>}
      </td>
      <td className="px-2 py-2.5">
        <span className="inline-flex items-center gap-1.5">
          <StatusDot tone={HEALTH_TONE[row.health]} />
          {t(`cluster.health.${row.health}`)}
        </span>
        {row.error && row.health !== 'online' && (
          <div className="max-w-[13.75rem] truncate text-xs text-red" title={row.error}>
            {row.error}
          </div>
        )}
      </td>
      <td className="px-2 py-2.5 text-text-2">{reachable || row.hardware ? gpuSummary(gpus) : '–'}</td>
      <td className="w-[10.625rem] px-2 py-2.5">
        {vramTotal > 0 ? (
          <>
            <div className="tabular text-text-2">
              {formatBytes(vramUsed)} <span className="text-text-3">/ {formatBytes(vramTotal)}</span>
            </div>
            <Meter
              className="mt-1.5"
              value={vramUsed}
              max={vramTotal}
              tone={vramUsed / vramTotal > VRAM_WARN_SHARE ? 'amber' : 'accent'}
              label={t('cluster.colVram')}
            />
          </>
        ) : (
          <span className="text-text-3">–</span>
        )}
      </td>
      <td className="px-2 py-2.5">
        {row.scheduler.models.length === 0 ? (
          <span className="text-text-3">{reachable ? t('cluster.nothingLoaded') : '–'}</span>
        ) : (
          <div className="flex max-w-[21.25rem] flex-wrap gap-1">
            {row.scheduler.models.slice(0, MAX_MODEL_BADGES).map((m) => (
              <Badge key={m.model_id} tone={m.phase === 'ready' ? 'accent' : 'amber'} title={m.model_id}>
                <span className="max-w-[20rem] truncate">{shortName(m.model_id)}</span>
              </Badge>
            ))}
            {row.scheduler.models.length > MAX_MODEL_BADGES && <Badge>+{row.scheduler.models.length - MAX_MODEL_BADGES}</Badge>}
          </div>
        )}
        {reachable && <div className="mt-1 text-xs text-text-3">{t('cluster.models', { count: row.modelCount })}</div>}
      </td>
      <td className="px-2 py-2.5">
        {(() => {
          const caps = capabilityChips(row.converterTools)
          return caps.length > 0 ? (
            <div className="flex flex-wrap gap-1">
              {caps.map((cap) => (
                <Badge key={cap} tone={cap === t('cluster.capMlx') ? 'violet' : 'neutral'}>
                  {cap}
                </Badge>
              ))}
            </div>
          ) : (
            <span className="text-text-3">–</span>
          )
        })()}
      </td>
      <td className="px-2 py-2.5">
        {!reachable ? (
          <span className="text-text-3">–</span>
        ) : running === 0 && queued === 0 ? (
          <span className="text-text-3">{t('cluster.idle')}</span>
        ) : (
          <div className="flex flex-col">
            <span className="text-text">{t('cluster.running', { count: running })}</span>
            {queued > 0 && <span className="text-xs text-amber">{t('cluster.queued', { count: queued })}</span>}
          </div>
        )}
      </td>
      <td className="tabular px-2 py-2.5 text-right text-text-2">
        {row.latencyMs != null && reachable ? `${formatNumber(row.latencyMs, 0)} ${t('units.ms')}` : '–'}
      </td>
      {isAdmin && (
        <td className="py-2.5 pr-[1.125rem] pl-2">
          {node && (
            <div className="flex justify-end gap-1.5">
              <Button
                size="sm"
                variant="ghost"
                icon={node.enabled ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
                onClick={toggle}
              >
                {node.enabled ? t('cluster.pause') : t('cluster.resume')}
              </Button>
              <Button size="sm" variant="ghost" title={t('cluster.remove')} icon={<Trash2 className="size-3.5" />} onClick={remove}>
                <span className="sr-only">{t('cluster.remove')}</span>
              </Button>
            </div>
          )}
        </td>
      )}
    </tr>
  )
}

/** "3× RTX 3090", or a comma list for mixed GPUs. */
function gpuSummary(gpus: Hardware['gpus']): string {
  return gpus.length === 0 ? t('cluster.noGpu') : gpuNames(gpus.map((g) => g.name))
}

function shortName(modelId: string): string {
  return modelId.split('/').pop() ?? modelId
}

interface TestResult {
  ok: boolean
  error?: string
  gpus?: string[]
  vram_total_bytes?: number
  models?: number
}

function AddNodeModal({ onClose }: { onClose: () => void }) {
  const [name, setName] = useState('')
  const [url, setUrl] = useState('')
  const [apiKey, setApiKey] = useState('')
  const [busy, setBusy] = useState(false)
  const [testing, setTesting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [test, setTest] = useState<TestResult | null>(null)
  const valid = name.trim().length > 0 && url.trim().length > 0

  const runTest = async () => {
    setTesting(true)
    setTest(null)
    try {
      setTest(await api.post<TestResult>('/api/cluster/test', { url: url.trim(), api_key: apiKey.trim() || null }))
    } catch (err) {
      setTest({ ok: false, error: errorMessage(err) })
    } finally {
      setTesting(false)
    }
  }

  const submit = async (e?: FormEvent) => {
    e?.preventDefault()
    if (!valid) return
    setBusy(true)
    setError(null)
    try {
      await api.post('/api/cluster/nodes', { name: name.trim(), url: url.trim(), api_key: apiKey.trim() || null })
      toast(t('cluster.added', { name: name.trim() }))
      onClose()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal
      title={t('cluster.addNode')}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="secondary" busy={testing} disabled={!url.trim()} onClick={runTest}>
            {t('cluster.test')}
          </Button>
          <Button variant="primary" busy={busy} disabled={!valid} onClick={() => submit()}>
            {t('cluster.add')}
          </Button>
        </>
      }
    >
      <form onSubmit={submit} className="flex flex-col gap-4">
        {error && <ErrorNote>{error}</ErrorNote>}
        <Field label={t('cluster.name')}>
          <TextInput autoFocus placeholder={t('cluster.namePlaceholder')} value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        <Field label={t('cluster.url')} hint={t('cluster.urlHint')}>
          <TextInput placeholder="http://gpu-2:1234" value={url} onChange={(e) => setUrl(e.target.value)} />
        </Field>
        <Field label={t('cluster.apiKey')} hint={t('cluster.apiKeyHint')}>
          <TextInput type="password" autoComplete="off" value={apiKey} onChange={(e) => setApiKey(e.target.value)} />
        </Field>
        {test && test.ok && (
          <InfoNote>
            {t('cluster.testOk', {
              count: test.models ?? 0,
              gpus: test.gpus && test.gpus.length > 0 ? gpuNames(test.gpus) : t('cluster.noGpu'),
              vram: formatBytes(test.vram_total_bytes ?? 0),
            })}
          </InfoNote>
        )}
        {test && !test.ok && <ErrorNote>{test.error}</ErrorNote>}
        <button type="submit" hidden />
      </form>
    </Modal>
  )
}

function gpuNames(names: string[]): string {
  const counts = new Map<string, number>()
  for (const n of names) counts.set(n, (counts.get(n) ?? 0) + 1)
  return [...counts].map(([name, count]) => (count > 1 ? t('cluster.gpuCount', { count, name }) : name)).join(', ')
}
