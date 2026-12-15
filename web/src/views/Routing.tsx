import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ArrowDown, ArrowUp, Plus, Route as RouteIcon, Trash2, X } from 'lucide-react'
import { api } from '../api'
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorNote,
  Field,
  InfoNote,
  NumberInput,
  Segmented,
  Select,
  TextInput,
  Toggle,
} from '../components/ui'
import { t } from '../i18n'
import { errorMessage, queryClient, useAppData, useCan } from '../state'
import type { ReasoningEffort, RouteCondition, RoutePreset, RouteRequestSettings, RouteRule } from '../types'
import { useProviders } from './Providers'

const PRESETS_KEY = ['presets'] as const
const TARGETS_LIST_ID = 'enif-route-targets'
const DEFAULT_LONG_CONTEXT = 32_000
const MAX_LONG_CONTEXT = 10_000_000
type ConditionType = RouteCondition['type']
const CONDITIONS: ConditionType[] = ['long_context', 'tools', 'images', 'reasoning']
const EFFORTS: ReasoningEffort[] = ['none', 'minimal', 'low', 'medium', 'high']

function emptyPreset(): RoutePreset {
  return { name: '', description: '', aliases: [], targets: [''], rules: [], enabled: true }
}

function cleanSettings(s?: RouteRequestSettings): RouteRequestSettings | undefined {
  if (!s) return undefined
  const out: RouteRequestSettings = {}
  if (s.reasoning_effort) out.reasoning_effort = s.reasoning_effort
  if (s.temperature != null) out.temperature = s.temperature
  if (s.top_p != null) out.top_p = s.top_p
  if (s.max_tokens != null) out.max_tokens = s.max_tokens
  if (Object.keys(out).length === 0) return undefined
  if (s.override_client) out.override_client = true
  return out
}

function hasAnySetting(s?: RouteRequestSettings): boolean {
  return cleanSettings(s) != null
}

/** Every model id a target can name: local, cluster and provider models. */
function useTargetOptions(): string[] {
  const { snapshot } = useAppData()
  const providers = useProviders()
  return useMemo(() => {
    const ids = new Set<string>()
    snapshot.models.forEach((m) => ids.add(m.id))
    snapshot.cluster.nodes.forEach((n) => n.models.forEach((m) => ids.add(m.id)))
    providers.data?.forEach((p) => p.models.forEach((m) => ids.add(`${p.name}/${m.id}`)))
    return [...ids].sort()
  }, [snapshot.models, snapshot.cluster.nodes, providers.data])
}

export function RoutingView() {
  const isAdmin = useCan('admin')
  const saved = useQuery({ queryKey: PRESETS_KEY, queryFn: () => api.get<RoutePreset[]>('/api/routing/presets') })
  const [draft, setDraft] = useState<RoutePreset[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const options = useTargetOptions()

  useEffect(() => {
    if (saved.data && draft === null) setDraft(saved.data)
  }, [saved.data, draft])
  const presets = draft ?? []
  const dirty = saved.data != null && JSON.stringify(saved.data) !== JSON.stringify(presets)
  const update = (i: number, p: RoutePreset) => setDraft(presets.map((x, j) => (j === i ? p : x)))

  const save = async () => {
    setBusy(true)
    setError(null)
    try {
      const payload = presets.map((p) => ({
        ...p,
        settings: cleanSettings(p.settings),
        rules: p.rules.map((r) => ({
          ...r,
          settings: cleanSettings(r.settings),
        })),
      }))
      await api.put('/api/routing/presets', payload)
      await queryClient.invalidateQueries({ queryKey: PRESETS_KEY })
      setDraft(null)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="mx-auto flex max-w-[75rem] flex-col gap-[0.875rem]">
      <div className="flex flex-wrap items-start gap-3">
        <div className="mr-auto">
          <h1 className="text-2xl font-semibold">{t('routing.title')}</h1>
          <p className="text-[0.8125rem] text-text-3">{t('routing.subtitle')}</p>
        </div>
        {isAdmin && (
          <>
            <Button icon={<Plus className="size-3.5" />} onClick={() => setDraft([...presets, emptyPreset()])}>
              {t('routing.add')}
            </Button>
            <Button variant="primary" busy={busy} disabled={!dirty} onClick={save}>
              {t('routing.save')}
            </Button>
          </>
        )}
      </div>
      <RoutePreview />
      {error && <ErrorNote>{error}</ErrorNote>}
      {saved.isError && <ErrorNote>{errorMessage(saved.error)}</ErrorNote>}

      <datalist id={TARGETS_LIST_ID}>
        {options.map((o) => (
          <option key={o} value={o} />
        ))}
      </datalist>

      {draft && presets.length === 0 && (
        <Card>
          <EmptyState icon={<RouteIcon className="size-6" />} title={t('routing.empty')}>
            {t('routing.emptyHint')}
          </EmptyState>
        </Card>
      )}
      {presets.map((p, i) => (
        <PresetCard
          key={i}
          preset={p}
          readOnly={!isAdmin}
          onChange={(np) => update(i, np)}
          onRemove={() => setDraft(presets.filter((_, j) => j !== i))}
        />
      ))}
      <InfoNote>{t('routing.howTo')}</InfoNote>
    </div>
  )
}

function RoutePreview() {
  const [body, setBody] = useState('{"model":"coder","reasoning_effort":"high","messages":[]}')
  const [result, setResult] = useState('')
  const test = async () => {
    try {
      const prediction = await api.post('/api/routing/simulate', JSON.parse(body))
      setResult(JSON.stringify(prediction, null, 2))
    } catch (err) { setResult(errorMessage(err)) }
  }
  return <details className="rounded-lg border border-line bg-surface p-3">
    <summary className="cursor-pointer font-medium">{t('routing.preview')}</summary>
    <p className="my-2 text-xs text-text-2">{t('routing.previewHelp')}</p>
    <textarea className="w-full rounded border border-line bg-input p-2 font-mono" aria-label={t('routing.preview')} value={body} onChange={e => {setBody(e.target.value); setResult('')}} />
    <Button size="sm" onClick={test}>{t('routing.simulate')}</Button>
    {result && <pre className="mt-2 whitespace-pre-wrap break-all">{result}</pre>}
  </details>
}

function PresetCard({
  preset: p,
  readOnly,
  onChange,
  onRemove,
}: {
  preset: RoutePreset
  readOnly: boolean
  onChange: (p: RoutePreset) => void
  onRemove: () => void
}) {
  const moveRule = (index: number, by: number) => {
    const rules = [...p.rules]
    rules.splice(index + by, 0, ...rules.splice(index, 1))
    onChange({ ...p, rules })
  }
  const setRule = (i: number, rule: RouteRule) =>
    onChange({ ...p, rules: p.rules.map((r, j) => (j === i ? rule : r)) })
  return (
    <Card
      title={
        <span className="inline-flex items-center gap-2">
          <span className="font-mono">{p.name || t('routing.unnamed')}</span>
          {!p.enabled && <Badge tone="amber">{t('routing.off')}</Badge>}
          {p.settings?.reasoning_effort && (
            <Badge tone="accent">{t(`routing.effort.${p.settings.reasoning_effort}`)}</Badge>
          )}
        </span>
      }
      actions={
        !readOnly && (
          <Button size="sm" variant="ghost" title={t('routing.remove')} icon={<Trash2 className="size-3.5" />} onClick={onRemove}>
            <span className="sr-only">{t('routing.remove')}</span>
          </Button>
        )
      }
    >
      <fieldset disabled={readOnly} className="flex flex-col gap-5">
        <div className="grid items-start gap-x-6 gap-y-4 md:grid-cols-3">
          <Field label={t('routing.name')} hint={t('routing.nameHint')}>
            <TextInput className="font-mono" value={p.name} placeholder="coder" onChange={(e) => onChange({ ...p, name: e.target.value })} />
          </Field>
          <Field label={t('routing.description')}>
            <TextInput value={p.description} onChange={(e) => onChange({ ...p, description: e.target.value })} />
          </Field>
          <Field label={t('routing.aliases')} hint={t('routing.aliasesHint')}>
            <TextInput
              className="font-mono"
              value={p.aliases.join(',')}
              placeholder="claude-*-haiku-*"
              onChange={(e) => onChange({ ...p, aliases: e.target.value.split(',') })}
            />
          </Field>
        </div>
        <Toggle checked={p.enabled} onChange={(enabled) => onChange({ ...p, enabled })} label={t('routing.enabled')} />
        <div className="flex flex-col gap-5">
          <Field label={t('routing.targets')} hint={t('routing.targetsHint')}>
            <TargetList targets={p.targets} onChange={(targets) => onChange({ ...p, targets })} />
          </Field>
          <Field label={t('routing.settings')} hint={t('routing.settingsHint')}>
            <RequestSettingsEditor
              settings={p.settings}
              disabled={readOnly}
              onChange={(settings) => onChange({ ...p, settings })}
            />
          </Field>
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-xs font-medium text-text-2">{t('routing.rules')}</span>
              {!readOnly && (
                <Button
                  size="sm"
                  variant="ghost"
                  icon={<Plus className="size-3.5" />}
                  onClick={() => onChange({ ...p, rules: [...p.rules, { when: { type: 'tools' }, targets: [''] }] })}
                >
                  {t('routing.addRule')}
                </Button>
              )}
            </div>
            {p.rules.length === 0 && <p className="text-xs text-text-3">{t('routing.noRules')}</p>}
            <div className="flex flex-col gap-2">
              {p.rules.map((rule, i) => (
                <div key={i} className="flex flex-col gap-2.5 rounded-md border border-line-soft p-3">
                  <div className="flex flex-wrap items-center gap-2">
                    {!readOnly && ([-1, 1] as const).map(by => <Button key={by} size="sm" variant="ghost" disabled={!p.rules[i + by]} onClick={() => moveRule(i, by)}>
                      {by < 0 ? <ArrowUp size={14}/> : <ArrowDown size={14}/>}<span className="sr-only">{t(by < 0 ? 'routing.up' : 'routing.down')}</span>
                    </Button>)}
                    <span className="text-xs text-text-3">{i+1}. {t('routing.when')}</span>
                    <Select
                      className="w-52"
                      ariaLabel={t('routing.condition')}
                      value={rule.when.type}
                      onChange={(type: ConditionType) =>
                        setRule(i, {
                          ...rule,
                          when:
                            type === 'long_context'
                              ? { type, min_tokens: DEFAULT_LONG_CONTEXT }
                              : type === 'reasoning'
                                ? { type }
                                : { type },
                        })
                      }
                      options={CONDITIONS.map((c) => ({ value: c, label: t(`routing.cond.${c}`) }))}
                    />
                    {rule.when.type === 'long_context' && (
                      <>
                        <NumberInput
                          className="w-28"
                          value={rule.when.min_tokens}
                          min={1}
                          max={MAX_LONG_CONTEXT}
                          onChange={(min_tokens) => setRule(i, { ...rule, when: { type: 'long_context', min_tokens } })}
                        />
                        <span className="text-xs text-text-3">{t('routing.tokensOrMore')}</span>
                      </>
                    )}
                    {rule.when.type === 'reasoning' && (
                      <Select
                        className="w-40"
                        ariaLabel={t('routing.effort')}
                        value={rule.when.effort ?? ''}
                        onChange={(v) =>
                          setRule(i, {
                            ...rule,
                            when: v ? { type: 'reasoning', effort: v as ReasoningEffort } : { type: 'reasoning' },
                          })
                        }
                        options={[
                          { value: '', label: t('routing.effortAny') },
                          ...EFFORTS.map((e) => ({ value: e, label: t(`routing.effort.${e}`) })),
                        ]}
                      />
                    )}
                    {!readOnly && (
                      <Button
                        size="sm"
                        variant="ghost"
                        className="ml-auto"
                        title={t('routing.removeRule')}
                        icon={<X className="size-3.5" />}
                        onClick={() => onChange({ ...p, rules: p.rules.filter((_, j) => j !== i) })}
                      >
                        <span className="sr-only">{t('routing.removeRule')}</span>
                      </Button>
                    )}
                  </div>
                  {(rule.and ?? []).map((cond,j) => {
                    const change = (next:RouteCondition) => setRule(i,{...rule,and:rule.and?.map((c,k) => j===k ? next:c)})
                    return <div key={j} className="flex flex-wrap items-center gap-2">
                      {t('routing.andLabel')}
                      <Select ariaLabel={t('routing.condition')} value={cond.type} onChange={(type:ConditionType)=>change(type==='long_context'?{type,min_tokens:DEFAULT_LONG_CONTEXT}:{type})}
                        options={CONDITIONS.map(c=>({value:c,label:t(`routing.cond.${c}`)}))}/>
                      {cond.type==='long_context' && <NumberInput value={cond.min_tokens} min={1} max={MAX_LONG_CONTEXT} onChange={min_tokens=>change({...cond,min_tokens})}/>}
                      {cond.type==='reasoning' && <Select ariaLabel={t('routing.effort')} value={cond.effort??''} onChange={v=>change({...cond,effort:v as ReasoningEffort || undefined})}
                        options={[{value:'',label:t('routing.effortAny')},...EFFORTS.map(e=>({value:e,label:t(`routing.effort.${e}`)}))]}/>}
                      <Button size="sm" variant="ghost" title={t('common.delete')} onClick={()=>setRule(i,{...rule,and:rule.and?.filter((_,k)=>k!==j)})}><X size={14}/></Button>
                    </div>
                  })}
                  {!readOnly && <Button className="self-start" size="sm" variant="ghost" onClick={()=>setRule(i,{...rule,and:[...(rule.and??[]),{type:rule.when.type==='tools'?'reasoning':'tools'}]})}>{t('routing.and')}</Button>}
                  <TargetList
                    targets={rule.targets.length > 0 ? rule.targets : ['']}
                    placeholder={t('routing.ruleTargetPlaceholder')}
                    onChange={(targets) => setRule(i, { ...rule, targets })}
                  />
                  <div className="border-t border-line-soft pt-2">
                    <div className="mb-1.5 text-[0.6875rem] font-medium text-text-3">{t('routing.ruleSettings')}</div>
                    <RequestSettingsEditor
                      settings={rule.settings}
                      disabled={readOnly}
                      onChange={(settings) => setRule(i, { ...rule, settings })}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </fieldset>
    </Card>
  )
}

function RequestSettingsEditor({
  settings,
  disabled,
  onChange,
}: {
  settings?: RouteRequestSettings
  disabled: boolean
  onChange: (next: RouteRequestSettings | undefined) => void
}) {
  const cur: RouteRequestSettings = settings ?? {}
  const patch = (next: RouteRequestSettings) => {
    const merged: RouteRequestSettings = { ...cur, ...next }
    if (!hasAnySetting(merged)) {
      onChange(undefined)
    } else {
      onChange(merged)
    }
  }
  const active = hasAnySetting(cur)
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-md border border-line-soft bg-raised/40 px-3 py-2">
      <label className="flex items-center gap-1.5 text-xs text-text-3">
        <span className="whitespace-nowrap">{t('routing.effort')}</span>
        <Select
          className="w-36"
          ariaLabel={t('routing.effort')}
          value={cur.reasoning_effort ?? ''}
          onChange={(v) => patch({ reasoning_effort: v ? (v as ReasoningEffort) : null })}
          options={[
            { value: '', label: t('routing.effortDefault') },
            ...EFFORTS.map((e) => ({ value: e, label: t(`routing.effort.${e}`) })),
          ]}
        />
      </label>
      <label className="flex items-center gap-1.5 text-xs text-text-3">
        <span>{t('routing.temp')}</span>
        <TextInput
          className="w-16 font-mono"
          inputMode="decimal"
          placeholder="–"
          value={cur.temperature == null ? '' : String(cur.temperature)}
          onChange={(e) => {
            const v = e.target.value.trim()
            const n = Number(v)
            patch({ temperature: v === '' || Number.isNaN(n) ? null : n })
          }}
        />
      </label>
      <label className="flex items-center gap-1.5 text-xs text-text-3">
        <span>{t('routing.topP')}</span>
        <TextInput
          className="w-16 font-mono"
          inputMode="decimal"
          placeholder="–"
          value={cur.top_p == null ? '' : String(cur.top_p)}
          onChange={(e) => {
            const v = e.target.value.trim()
            const n = Number(v)
            patch({ top_p: v === '' || Number.isNaN(n) ? null : n })
          }}
        />
      </label>
      <label className="flex items-center gap-1.5 text-xs text-text-3">
        <span className="whitespace-nowrap">{t('routing.maxTokens')}</span>
        <TextInput
          className="w-20 font-mono"
          inputMode="numeric"
          placeholder="–"
          value={cur.max_tokens == null ? '' : String(cur.max_tokens)}
          onChange={(e) => {
            const v = e.target.value.trim()
            const n = Number.parseInt(v, 10)
            patch({ max_tokens: v === '' || Number.isNaN(n) || n <= 0 ? null : n })
          }}
        />
      </label>
      {active && (
        <div className="ml-auto flex items-center gap-1.5">
          <Segmented<'default' | 'override'>
            ariaLabel={t('routing.applyMode')}
            disabled={disabled}
            value={cur.override_client ? 'override' : 'default'}
            onChange={(mode) => patch({ override_client: mode === 'override' })}
            options={[
              { value: 'default', label: t('routing.modeDefault') },
              { value: 'override', label: t('routing.modeOverride') },
            ]}
          />
        </div>
      )}
    </div>
  )
}

/** Ordered fallback list: the first target that answers serves the request. */
function TargetList({
  targets,
  placeholder,
  onChange,
}: {
  targets: string[]
  placeholder?: string
  onChange: (t: string[]) => void
}) {
  const move = (i: number, by: number) => {
    const next = [...targets]
    const [item] = next.splice(i, 1)
    next.splice(i + by, 0, item)
    onChange(next)
  }
  return (
    <div className="flex flex-col gap-1.5">
      {targets.map((target, i) => (
        <div key={i} className="flex items-center gap-1.5">
          <span className="tabular w-5 shrink-0 text-right text-xs text-text-3">{i + 1}.</span>
          <TextInput
            className="font-mono"
            list={TARGETS_LIST_ID}
            value={target}
            placeholder={placeholder ?? t('routing.targetPlaceholder')}
            aria-label={t('routing.targetN', { n: i + 1 })}
            onChange={(e) => onChange(targets.map((x, j) => (j === i ? e.target.value : x)))}
          />
          <Button size="sm" variant="ghost" title={t('routing.up')} disabled={i === 0} icon={<ArrowUp className="size-3.5" />} onClick={() => move(i, -1)}>
            <span className="sr-only">{t('routing.up')}</span>
          </Button>
          <Button size="sm" variant="ghost" title={t('routing.down')} disabled={i === targets.length - 1} icon={<ArrowDown className="size-3.5" />} onClick={() => move(i, 1)}>
            <span className="sr-only">{t('routing.down')}</span>
          </Button>
          <Button
            size="sm"
            variant="ghost"
            title={t('routing.removeTarget')}
            disabled={targets.length <= 1}
            icon={<X className="size-3.5" />}
            onClick={() => onChange(targets.filter((_, j) => j !== i))}
          >
            <span className="sr-only">{t('routing.removeTarget')}</span>
          </Button>
        </div>
      ))}
      <div>
        <Button size="sm" variant="ghost" icon={<Plus className="size-3.5" />} onClick={() => onChange([...targets, ''])}>
          {t('routing.addTarget')}
        </Button>
      </div>
    </div>
  )
}
