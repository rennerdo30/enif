import { useEffect, useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { ArrowDown, ArrowUp, Plus, Route as RouteIcon, Trash2, X } from 'lucide-react'
import { api } from '../api'
import { Badge, Button, Card, EmptyState, ErrorNote, Field, InfoNote, NumberInput, Select, TextInput, Toggle } from '../components/ui'
import { t } from '../i18n'
import { errorMessage, queryClient, useAppData, useCan } from '../state'
import type { RouteCondition, RoutePreset } from '../types'
import { useProviders } from './Providers'

const PRESETS_KEY = ['presets'] as const
const TARGETS_LIST_ID = 'enif-route-targets'
const DEFAULT_LONG_CONTEXT = 32_000
const MAX_LONG_CONTEXT = 10_000_000
type ConditionType = RouteCondition['type']
const CONDITIONS: ConditionType[] = ['long_context', 'tools', 'images', 'reasoning']

function emptyPreset(): RoutePreset {
  return { name: '', description: '', aliases: [], targets: [''], rules: [], enabled: true }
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
      await api.put('/api/routing/presets', presets)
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
      <div className="flex items-start gap-3">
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
  const setRule = (i: number, rule: RoutePreset['rules'][number]) =>
    onChange({ ...p, rules: p.rules.map((r, j) => (j === i ? rule : r)) })
  return (
    <Card
      title={
        <span className="inline-flex items-center gap-2">
          <span className="font-mono">{p.name || t('routing.unnamed')}</span>
          {!p.enabled && <Badge tone="amber">{t('routing.off')}</Badge>}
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
              value={p.aliases.join(', ')}
              placeholder="claude-*-haiku-*"
              onChange={(e) => onChange({ ...p, aliases: e.target.value.split(',').map((a) => a.trim()).filter(Boolean) })}
            />
          </Field>
        </div>
        <Toggle checked={p.enabled} onChange={(enabled) => onChange({ ...p, enabled })} label={t('routing.enabled')} />
        <div className="flex flex-col gap-5">
          <Field label={t('routing.targets')} hint={t('routing.targetsHint')}>
            <TargetList targets={p.targets} onChange={(targets) => onChange({ ...p, targets })} />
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
                <div key={i} className="rounded-md border border-line-soft p-2.5">
                  <div className="mb-2 flex flex-wrap items-center gap-2">
                    <span className="text-xs text-text-3">{t('routing.when')}</span>
                    <Select
                      className="w-56"
                      ariaLabel={t('routing.condition')}
                      value={rule.when.type}
                      onChange={(type: ConditionType) =>
                        setRule(i, {
                          ...rule,
                          when: type === 'long_context' ? { type, min_tokens: DEFAULT_LONG_CONTEXT } : { type },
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
                  <TargetList targets={rule.targets} onChange={(targets) => setRule(i, { ...rule, targets })} />
                </div>
              ))}
            </div>
          </div>
        </div>
      </fieldset>
    </Card>
  )
}

/** Ordered fallback list: the first target that answers serves the request. */
function TargetList({ targets, onChange }: { targets: string[]; onChange: (t: string[]) => void }) {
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
            placeholder={t('routing.targetPlaceholder')}
            aria-label={t('routing.targetN', { n: i + 1 })}
            onChange={(e) => onChange(targets.map((x, j) => (j === i ? e.target.value : x)))}
          />
          <Button size="sm" variant="ghost" title={t('routing.up')} disabled={i === 0} icon={<ArrowUp className="size-3.5" />} onClick={() => move(i, -1)}>
            <span className="sr-only">{t('routing.up')}</span>
          </Button>
          <Button size="sm" variant="ghost" title={t('routing.down')} disabled={i === targets.length - 1} icon={<ArrowDown className="size-3.5" />} onClick={() => move(i, 1)}>
            <span className="sr-only">{t('routing.down')}</span>
          </Button>
          <Button size="sm" variant="ghost" title={t('routing.removeTarget')} icon={<X className="size-3.5" />} onClick={() => onChange(targets.filter((_, j) => j !== i))}>
            <span className="sr-only">{t('routing.removeTarget')}</span>
          </Button>
        </div>
      ))}
      <Button size="sm" variant="ghost" className="self-start" icon={<Plus className="size-3.5" />} onClick={() => onChange([...targets, ''])}>
        {t('routing.addTarget')}
      </Button>
    </div>
  )
}
