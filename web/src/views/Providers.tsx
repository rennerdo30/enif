import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Cloud, ListChecks, Pause, Play, Plus, Trash2 } from 'lucide-react'
import { api } from '../api'
import { Badge, Button, Card, EmptyState, ErrorNote, Field, InfoNote, Modal, Select, TextInput, cx } from '../components/ui'
import { formatCompact, formatCost, t } from '../i18n'
import { errorMessage, queryClient, run, toast, useCan } from '../state'
import type { ProviderKind, ProviderModel, ProviderView } from '../types'

export const PROVIDERS_KEY = ['providers'] as const
const MODEL_LIST_LIMIT = 400

/** Starting points for common providers; everything stays editable. */
const TEMPLATES: { id: string; label: string; name: string; kind: ProviderKind; baseUrl: string; needsKey: boolean }[] = [
  { id: 'openai', label: 'OpenAI', name: 'openai', kind: 'open_ai', baseUrl: 'https://api.openai.com/v1', needsKey: true },
  { id: 'openrouter', label: 'OpenRouter', name: 'openrouter', kind: 'open_ai', baseUrl: 'https://openrouter.ai/api/v1', needsKey: true },
  { id: 'anthropic', label: 'Anthropic', name: 'anthropic', kind: 'anthropic', baseUrl: 'https://api.anthropic.com/v1', needsKey: true },
  { id: 'gemini', label: 'Google Gemini', name: 'gemini', kind: 'gemini', baseUrl: 'https://generativelanguage.googleapis.com/v1beta', needsKey: true },
  { id: 'deepseek', label: 'DeepSeek', name: 'deepseek', kind: 'open_ai', baseUrl: 'https://api.deepseek.com/v1', needsKey: true },
  { id: 'groq', label: 'Groq', name: 'groq', kind: 'open_ai', baseUrl: 'https://api.groq.com/openai/v1', needsKey: true },
  { id: 'mistral', label: 'Mistral', name: 'mistral', kind: 'open_ai', baseUrl: 'https://api.mistral.ai/v1', needsKey: true },
  { id: 'together', label: 'Together', name: 'together', kind: 'open_ai', baseUrl: 'https://api.together.xyz/v1', needsKey: true },
  { id: 'runpod-serverless', label: t('providers.templateRunpodServerless'), name: 'runpod-serverless', kind: 'open_ai', baseUrl: 'https://api.runpod.ai/v2/<ENDPOINT_ID>/openai/v1', needsKey: true },
  { id: 'runpod-pod', label: t('providers.templateRunpodPod'), name: 'runpod-pod', kind: 'open_ai', baseUrl: 'https://<POD_ID>-1234.proxy.runpod.net/v1', needsKey: false },
  { id: 'vast-ai', label: t('providers.templateVastAi'), name: 'vast-ai', kind: 'open_ai', baseUrl: 'http://<HOST>:<PORT>/v1', needsKey: false },
  { id: 'modal', label: t('providers.templateModal'), name: 'modal', kind: 'open_ai', baseUrl: 'https://<WORKSPACE>--enif-serve.modal.run/v1', needsKey: false },
  { id: 'lambda-labs', label: t('providers.templateLambdaLabs'), name: 'lambda-labs', kind: 'open_ai', baseUrl: 'http://<HOST>:1234/v1', needsKey: false },
  { id: 'ollama', label: 'Ollama', name: 'ollama', kind: 'open_ai', baseUrl: 'http://localhost:11434/v1', needsKey: false },
  { id: 'custom', label: t('providers.custom'), name: '', kind: 'open_ai', baseUrl: '', needsKey: false },
]

const QUICK_TEMPLATE_IDS = [
  'runpod-serverless',
  'runpod-pod',
  'vast-ai',
  'modal',
  'lambda-labs',
  'openrouter',
  'groq',
  'together',
] as const

const KIND_LABEL: Record<ProviderKind, string> = {
  open_ai: t('providers.kind.openai'),
  anthropic: t('providers.kind.anthropic'),
  gemini: t('providers.kind.gemini'),
}

export function useProviders() {
  return useQuery({ queryKey: PROVIDERS_KEY, queryFn: () => api.get<ProviderView[]>('/api/providers') })
}

const refresh = () => queryClient.invalidateQueries({ queryKey: PROVIDERS_KEY })

export function ProvidersView() {
  const providers = useProviders()
  const isAdmin = useCan('admin')
  const [adding, setAdding] = useState(false)
  const [editing, setEditing] = useState<ProviderView | null>(null)

  return (
    <div className="mx-auto flex max-w-[75rem] flex-col gap-[0.875rem]">
      <div className="flex items-start gap-3">
        <div className="mr-auto">
          <h1 className="text-2xl font-semibold">{t('providers.title')}</h1>
          <p className="text-[0.8125rem] text-text-3">{t('providers.subtitle')}</p>
        </div>
        {isAdmin && (
          <Button variant="primary" icon={<Plus className="size-3.5" />} onClick={() => setAdding(true)}>
            {t('providers.add')}
          </Button>
        )}
      </div>

      {providers.isError && <ErrorNote>{errorMessage(providers.error)}</ErrorNote>}
      {providers.data && providers.data.length === 0 && (
        <Card>
          <EmptyState icon={<Cloud className="size-6" />} title={t('providers.empty')}>
            {t('providers.emptyHint')}
          </EmptyState>
        </Card>
      )}
      {providers.data?.map((p) => (
        <ProviderCard key={p.name} provider={p} isAdmin={isAdmin} onEditModels={() => setEditing(p)} />
      ))}
      <InfoNote>{t('providers.howTo')}</InfoNote>

      {adding && <AddProviderModal onClose={() => setAdding(false)} />}
      {editing && <ModelsModal provider={editing} onClose={() => setEditing(null)} />}
    </div>
  )
}

function ProviderCard({ provider: p, isAdmin, onEditModels }: { provider: ProviderView; isAdmin: boolean; onEditModels: () => void }) {
  const path = `/api/providers/${encodeURIComponent(p.name)}`
  const toggle = () => run(async () => {
    await api.patch(path, { enabled: !p.enabled })
    await refresh()
  })
  const remove = () =>
    window.confirm(t('providers.confirmRemove', { name: p.name })) &&
    run(async () => {
      await api.del(path)
      await refresh()
    }, t('providers.removed', { name: p.name }))
  const removeModel = (id: string) => run(async () => {
    await api.patch(path, { models: p.models.filter((m) => m.id !== id) })
    await refresh()
  })
  const showPrices = p.models.some((m) => m.input_price_per_mtok != null)

  return (
    <Card
      title={
        <span className="inline-flex items-center gap-2">
          {p.name}
          <Badge>{KIND_LABEL[p.kind]}</Badge>
          {!p.enabled && <Badge tone="amber">{t('providers.paused')}</Badge>}
          {!p.has_key && <Badge tone="neutral">{t('providers.noKey')}</Badge>}
        </span>
      }
      subtitle={<span className="font-mono">{p.base_url}</span>}
      bodyClassName="p-0"
      actions={
        isAdmin && (
          <>
            <Button size="sm" variant="secondary" icon={<ListChecks className="size-3.5" />} onClick={onEditModels}>
              {t('providers.chooseModels')}
            </Button>
            <Button size="sm" variant="ghost" icon={p.enabled ? <Pause className="size-3.5" /> : <Play className="size-3.5" />} onClick={toggle}>
              {p.enabled ? t('providers.pause') : t('providers.resume')}
            </Button>
            <Button size="sm" variant="ghost" title={t('providers.remove')} icon={<Trash2 className="size-3.5" />} onClick={remove}>
              <span className="sr-only">{t('providers.remove')}</span>
            </Button>
          </>
        )
      }
    >
      {p.models.length === 0 ? (
        <p className="px-[1.125rem] py-3 text-xs text-text-3">{t('providers.noModels')}</p>
      ) : (
        <table className="w-full text-left text-xs">
          <thead className="text-[0.6562rem] tracking-wider text-text-3 uppercase">
            <tr className="border-b border-line-soft">
              <th className="px-[1.125rem] py-2 font-semibold">{t('providers.colModel')}</th>
              {showPrices && <th className="px-2 py-2 text-right font-semibold">{t('providers.colInput')}</th>}
              {showPrices && <th className="px-2 py-2 text-right font-semibold">{t('providers.colOutput')}</th>}
              <th className="px-2 py-2 text-right font-semibold">{t('providers.colContext')}</th>
              {isAdmin && <th className="py-2 pr-[1.125rem] pl-2"><span className="sr-only">{t('common.actions')}</span></th>}
            </tr>
          </thead>
          <tbody>
            {p.models.map((m) => (
              <tr key={m.id} className="border-b border-line-soft last:border-0">
                <td className="px-[1.125rem] py-1.5 font-mono text-text">
                  {p.name}/{m.id}
                </td>
                {showPrices && <td className="tabular px-2 py-1.5 text-right text-text-2">{m.input_price_per_mtok != null ? formatCost(m.input_price_per_mtok) : '–'}</td>}
                {showPrices && <td className="tabular px-2 py-1.5 text-right text-text-2">{m.output_price_per_mtok != null ? formatCost(m.output_price_per_mtok) : '–'}</td>}
                <td className="tabular px-2 py-1.5 text-right text-text-2">{m.context_length ? formatCompact(m.context_length) : '–'}</td>
                {isAdmin && (
                  <td className="py-1.5 pr-[1.125rem] pl-2 text-right">
                    <Button size="sm" variant="ghost" title={t('providers.removeModel')} icon={<Trash2 className="size-3.5" />} onClick={() => removeModel(m.id)}>
                      <span className="sr-only">{t('providers.removeModel')}</span>
                    </Button>
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Card>
  )
}

interface Discovery {
  ok: boolean
  error?: string
  models?: ProviderModel[]
}

/** Searchable checklist of discovered models. */
function ModelPicker({
  models,
  selected,
  onChange,
}: {
  models: ProviderModel[]
  selected: Set<string>
  onChange: (s: Set<string>) => void
}) {
  const [filter, setFilter] = useState('')
  const shown = useMemo(() => {
    const f = filter.trim().toLowerCase()
    return (f ? models.filter((m) => m.id.toLowerCase().includes(f)) : models).slice(0, MODEL_LIST_LIMIT)
  }, [models, filter])
  const toggle = (id: string) => {
    const next = new Set(selected)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    onChange(next)
  }
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <TextInput placeholder={t('providers.filterModels')} value={filter} onChange={(e) => setFilter(e.target.value)} />
        <span className="shrink-0 text-xs text-text-3">{t('providers.selectedCount', { count: selected.size })}</span>
      </div>
      <ul className="max-h-[18.75rem] overflow-y-auto rounded-md border border-line">
        {shown.map((m) => (
          <li key={m.id}>
            <label className="flex cursor-pointer items-center gap-2 border-b border-line-soft px-3 py-1.5 text-xs last:border-0 hover:bg-hover">
              <input type="checkbox" checked={selected.has(m.id)} onChange={() => toggle(m.id)} />
              <span className="min-w-0 flex-1 truncate font-mono text-text" title={m.id}>{m.id}</span>
              {m.input_price_per_mtok != null && (
                <span className="tabular shrink-0 text-text-3">
                  {t('providers.pricePair', { input: formatCost(m.input_price_per_mtok), output: formatCost(m.output_price_per_mtok ?? 0) })}
                </span>
              )}
            </label>
          </li>
        ))}
      </ul>
    </div>
  )
}

function AddProviderModal({ onClose }: { onClose: () => void }) {
  const [template, setTemplate] = useState(TEMPLATES[0].id)
  const tpl = TEMPLATES.find((x) => x.id === template) ?? TEMPLATES[0]
  const [name, setName] = useState(tpl.name)
  const [kind, setKind] = useState<ProviderKind>(tpl.kind)
  const [baseUrl, setBaseUrl] = useState(tpl.baseUrl)
  const [apiKey, setApiKey] = useState('')
  const [discovery, setDiscovery] = useState<Discovery | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const pick = (id: string) => {
    const next = TEMPLATES.find((x) => x.id === id) ?? TEMPLATES[0]
    setTemplate(id)
    setName(next.name)
    setKind(next.kind)
    setBaseUrl(next.baseUrl)
    setDiscovery(null)
    setSelected(new Set())
  }
  const load = async () => {
    setLoading(true)
    setDiscovery(null)
    try {
      setDiscovery(await api.post<Discovery>('/api/providers/discover', { kind, base_url: baseUrl, api_key: apiKey || null }))
    } catch (err) {
      setDiscovery({ ok: false, error: errorMessage(err) })
    } finally {
      setLoading(false)
    }
  }
  const submit = async () => {
    setBusy(true)
    setError(null)
    try {
      const models = (discovery?.models ?? []).filter((m) => selected.has(m.id))
      await api.post('/api/providers', { name: name.trim(), kind, base_url: baseUrl, api_key: apiKey || null, models })
      await refresh()
      toast(t('providers.added', { name: name.trim() }))
      onClose()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal
      title={t('providers.add')}
      onClose={onClose}
      width="max-w-2xl"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>{t('common.cancel')}</Button>
          <Button variant="primary" busy={busy} disabled={!name.trim() || !baseUrl.trim()} onClick={submit}>
            {t('providers.add')}
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-4">
        {error && <ErrorNote>{error}</ErrorNote>}
        <div className="flex flex-col gap-1.5">
          <span className="text-xs font-medium text-text-2">{t('providers.quickTemplates')}</span>
          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
            {QUICK_TEMPLATE_IDS.map((id) => {
              const item = TEMPLATES.find((x) => x.id === id)
              if (!item) return null
              const active = template === id
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => pick(id)}
                  className={cx(
                    'inline-flex h-7 items-center justify-center truncate rounded-md border px-2 text-xs font-medium transition-colors',
                    active
                      ? 'border-accent/50 bg-accent-soft text-accent'
                      : 'border-line bg-raised text-text-2 hover:bg-hover hover:text-text',
                  )}
                >
                  {item.label}
                </button>
              )
            })}
          </div>
        </div>
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label={t('providers.template')}>
            <Select ariaLabel={t('providers.template')} value={template} onChange={pick} options={TEMPLATES.map((x) => ({ value: x.id, label: x.label }))} />
          </Field>
          <Field label={t('providers.name')} hint={t('providers.nameHint')}>
            <TextInput value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
        </div>
        {template === 'custom' && (
          <Field label={t('providers.protocol')}>
            <Select
              ariaLabel={t('providers.protocol')}
              value={kind}
              onChange={setKind}
              options={(['open_ai', 'anthropic', 'gemini'] as ProviderKind[]).map((k) => ({ value: k, label: KIND_LABEL[k] }))}
            />
          </Field>
        )}
        <Field label={t('providers.baseUrl')}>
          <TextInput className="font-mono" value={baseUrl} onChange={(e) => setBaseUrl(e.target.value)} placeholder="https://api.example.com/v1" />
        </Field>
        <Field label={t('providers.apiKey')} hint={tpl.needsKey ? t('providers.apiKeyHint') : t('providers.apiKeyOptional')}>
          <div className="flex gap-2">
            <TextInput type="password" autoComplete="off" value={apiKey} onChange={(e) => setApiKey(e.target.value)} />
            <Button variant="secondary" busy={loading} disabled={!baseUrl.trim()} onClick={load}>
              {t('providers.loadModels')}
            </Button>
          </div>
        </Field>
        {discovery && !discovery.ok && <ErrorNote>{discovery.error}</ErrorNote>}
        {discovery?.ok && discovery.models && (
          <ModelPicker models={discovery.models} selected={selected} onChange={setSelected} />
        )}
      </div>
    </Modal>
  )
}

function ModelsModal({ provider, onClose }: { provider: ProviderView; onClose: () => void }) {
  const discovery = useQuery({
    queryKey: ['provider-models', provider.name],
    queryFn: () => api.post<Discovery>('/api/providers/discover', { kind: provider.kind, name: provider.name }),
  })
  const [selected, setSelected] = useState<Set<string>>(new Set(provider.models.map((m) => m.id)))
  const [busy, setBusy] = useState(false)
  // Keep models the provider no longer lists (or that were added by hand) selectable.
  const all = useMemo(() => {
    const found = discovery.data?.models ?? []
    const known = new Set(found.map((m) => m.id))
    return [...provider.models.filter((m) => !known.has(m.id)), ...found]
  }, [discovery.data, provider.models])
  const save = async () => {
    setBusy(true)
    const byId = new Map([...all, ...provider.models].map((m) => [m.id, m]))
    const ok = await run(async () => {
      await api.patch(`/api/providers/${encodeURIComponent(provider.name)}`, { models: [...selected].map((id) => byId.get(id) ?? { id }) })
      await refresh()
    })
    setBusy(false)
    if (ok) onClose()
  }
  return (
    <Modal
      title={t('providers.modelsOf', { name: provider.name })}
      onClose={onClose}
      width="max-w-2xl"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>{t('common.cancel')}</Button>
          <Button variant="primary" busy={busy} onClick={save}>{t('providers.saveModels')}</Button>
        </>
      }
    >
      {discovery.isPending && <p className="text-xs text-text-3">{t('common.loading')}</p>}
      {discovery.data && !discovery.data.ok && <ErrorNote>{discovery.data.error}</ErrorNote>}
      {discovery.data && <ModelPicker models={all} selected={selected} onChange={setSelected} />}
    </Modal>
  )
}
