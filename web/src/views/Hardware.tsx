import { useEffect, useState, type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Download, RotateCcw, Save, Undo2 } from 'lucide-react'
import { api } from '../api'
import {
  Badge,
  Button,
  Card,
  ErrorNote,
  Field,
  Meter,
  NumberInput,
  Overline,
  Segmented,
  Select,
  TextInput,
  Toggle,
} from '../components/ui'
import { formatBytes, formatNumber, t } from '../i18n'
import { searchParam } from '../router'
import { run, toast, useAppData, useCan } from '../state'
import type { Backend, GpuDetails, KvQuant, LoadPreset, MoeDirectIo, MoeOffloadMode, RuntimeChannel, SplitMode, VramEstimate } from '../types'
import { FitBadge } from './Models'
import { TuneButton, TunePanel, useTuneStatus } from './Tune'

const BACKENDS: Backend[] = ['auto', 'cuda', 'vulkan', 'rocm', 'metal', 'cpu']
const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072]
const DEFAULT_TARGET = '__default__'
const MAX_CONTEXT = 1_048_576
/** Smallest reusable chunk when cache reuse is switched on (llama.cpp's own presets use 256). */
const DEFAULT_CACHE_REUSE = 256
/** llama.cpp's default RAM for saved prompt caches, as the starting value when set by hand. */
const DEFAULT_PROMPT_CACHE_MIB = 8192
/** Starting value when the MTP draft length is set by hand. */
const DEFAULT_DRAFT_MAX = 3

export function HardwareView() {
  const { snapshot } = useAppData()
  const hw = snapshot.hardware
  return (
    <div className="mx-auto flex max-w-[93.75rem] flex-col gap-[0.875rem]">
      <div>
        <h1 className="text-2xl font-semibold">{t('nav.hardware')}</h1>
        <p className="text-xs text-text-3">
          {t('hardware.summary', {
            os: `${hw.os} / ${hw.arch}`,
            count: hw.gpus.length,
            backend: hw.recommended_backend.toUpperCase(),
          })}
        </p>
      </div>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(18.75rem,1fr))] gap-[0.875rem]">
        {hw.gpus.map((g) => (
          <Card key={g.index}>
            <Overline>
              {t('hardware.gpuIndex', { index: g.index })} · {g.is_integrated ? t('hardware.integrated') : t('hardware.discrete')} · {g.vendor.toUpperCase()}
            </Overline>
            <div className="mt-1 truncate text-[0.9375rem] font-semibold" title={g.name}>
              {g.name}
            </div>
            <UsageRow used={g.vram_used_bytes} total={g.vram_total_bytes} unit={t('hardware.vram')} />
            {g.details && <GpuDetailList details={g.details} />}
            <div className="mt-2 flex flex-wrap gap-1">
              {g.supported_backends.map((b) => (
                <Badge key={b}>{b.toUpperCase()}</Badge>
              ))}
            </div>
          </Card>
        ))}
        <Card>
          <Overline>{t('hardware.cpuCores', { physical: hw.cpu_physical_cores, logical: hw.cpu_logical_cores })}</Overline>
          <div className="mt-1 truncate text-[0.9375rem] font-semibold" title={hw.cpu_brand}>
            {hw.cpu_brand}
          </div>
          <UsageRow used={hw.ram_used_bytes} total={hw.ram_total_bytes} unit={t('hardware.ram')} extra={t('hardware.cpuUsage', { pct: formatNumber(hw.cpu_usage_percent, 0) })} />
        </Card>
      </div>
      <RuntimeCard />
      <PresetStudio />
    </div>
  )
}

function UsageRow({ used, total, unit, extra }: { used: number; total: number; unit: string; extra?: string }) {
  const ratio = total > 0 ? used / total : 0
  return (
    <div className="mt-3">
      <div className="flex items-baseline justify-between gap-2">
        <span className="tabular">
          <span className="text-[1.375rem] font-semibold">{formatNumber(used / 2 ** 30, 1)}</span>
          <span className="text-xs text-text-3"> / {formatBytes(total, 1)} {unit}</span>
        </span>
        <span className="tabular text-sm font-semibold text-accent">{extra ?? `${formatNumber(ratio * 100, 0)} %`}</span>
      </div>
      <Meter className="mt-2" value={used} max={total} tone={ratio > 0.92 ? 'red' : ratio > 0.8 ? 'amber' : 'accent'} label={unit} />
      <div className="tabular mt-1 font-mono text-xs text-text-3">{t('hardware.freeOf', { size: formatBytes(Math.max(0, total - used), 2) })}</div>
    </div>
  )
}

/** GPU temperature that turns the reading amber (most GPUs throttle in the 80s). */
const GPU_TEMP_WARN_C = 80

function ofMax(value: number | null | undefined, max: number | null | undefined, unit: string): string | null {
  if (value == null) return null
  return max != null && max > 0
    ? t('hardware.ofMax', { value: formatNumber(value, 0), max: formatNumber(max, 0), unit })
    : t('hardware.withUnit', { value: formatNumber(value, 0), unit })
}

function pcieLink(d: GpuDetails): string | null {
  if (d.pcie_gen == null && d.pcie_width == null) return null
  const now = t('hardware.pcieLink', { gen: d.pcie_gen ?? '?', width: d.pcie_width ?? '?' })
  const slower = (d.pcie_gen_max != null && d.pcie_gen != null && d.pcie_gen < d.pcie_gen_max) || (d.pcie_width_max != null && d.pcie_width != null && d.pcie_width < d.pcie_width_max)
  return slower ? t('hardware.pcieUpTo', { now, max: t('hardware.pcieLink', { gen: d.pcie_gen_max ?? '?', width: d.pcie_width_max ?? '?' }) }) : now
}

/** Load meter plus the readings and facts the driver reports (missing ones are left out). */
function GpuDetailList({ details: d }: { details: GpuDetails }) {
  const rows: { label: string; value: string | null; hint?: string; warn?: boolean }[] = [
    {
      label: t('hardware.temperature'),
      value: d.temperature_c != null ? t('hardware.celsius', { value: formatNumber(d.temperature_c, 0) }) : null,
      warn: d.temperature_c != null && d.temperature_c >= GPU_TEMP_WARN_C,
    },
    { label: t('hardware.power'), value: ofMax(d.power_draw_watts, d.power_limit_watts, 'W') },
    { label: t('hardware.fan'), value: d.fan_percent != null ? `${formatNumber(d.fan_percent, 0)} %` : null },
    { label: t('hardware.coreClock'), value: ofMax(d.core_clock_mhz, d.core_clock_max_mhz, 'MHz') },
    { label: t('hardware.memoryClock'), value: ofMax(d.memory_clock_mhz, d.memory_clock_max_mhz, 'MHz') },
    { label: t('hardware.pcie'), value: pcieLink(d), hint: t('hardware.pcieHint') },
    { label: t('hardware.perfState'), value: d.performance_state ?? null, hint: t('hardware.perfStateHint') },
    { label: t('hardware.cores'), value: d.cores != null ? formatNumber(d.cores, 0) : null },
    { label: t('hardware.driver'), value: d.driver_version ?? null },
    { label: t('hardware.firmware'), value: d.firmware_version ?? null },
    { label: t('hardware.computeCap'), value: d.compute_capability ?? null },
    { label: t('hardware.busId'), value: d.pci_bus_id ?? null },
  ]
  const shown = rows.filter((r) => r.value != null)
  const load = d.utilization_percent
  if (load == null && shown.length === 0) return null
  return (
    <div className="mt-3">
      {load != null && (
        <>
          <div className="flex items-baseline justify-between text-xs">
            <span className="text-text-3">{t('hardware.load')}</span>
            <span className="tabular font-semibold text-text">{formatNumber(load, 0)} %</span>
          </div>
          <Meter className="mt-1" value={load} max={100} tone="accent" label={t('hardware.load')} />
        </>
      )}
      {shown.length > 0 && (
        <dl className="mt-2.5 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-0.5 text-xs">
          {shown.map((r) => (
            <div key={r.label} className="contents">
              <dt className="text-text-3" title={r.hint}>
                {r.label}
              </dt>
              <dd className={`tabular truncate text-right ${r.warn ? 'text-amber' : 'text-text-2'}`} title={r.value ?? undefined}>
                {r.value}
              </dd>
            </div>
          ))}
        </dl>
      )}
    </div>
  )
}

const DEFAULT_CONTEXT_WARNING = 65_536

/** Warnings for a context length: beyond the model's trained length, or above the preset's own limit. */
export function contextWarnings(preset: LoadPreset, trained: number | null): string[] {
  const out: string[] = []
  if (trained && preset.context_length > trained && preset.rope_scaling === 'none') {
    out.push(t('preset.beyondTrained', { trained: formatNumber(trained, 0) }))
  }
  if (preset.context_warning_above != null && preset.context_length > preset.context_warning_above) {
    out.push(t('preset.aboveWarning', { limit: formatNumber(preset.context_warning_above, 0) }))
  }
  return out
}

/** Default sampling a preset can set (requests may still override them). */
const SAMPLING_FIELDS = [
  { key: 'temperature', label: 'preset.temperature' },
  { key: 'top_p', label: 'preset.topP' },
  { key: 'top_k', label: 'preset.topK' },
  { key: 'min_p', label: 'preset.minP' },
  { key: 'presence_penalty', label: 'preset.presencePenalty' },
  { key: 'repeat_penalty', label: 'preset.repeatPenalty' },
] as const

function RuntimeCard() {
  const { snapshot, config } = useAppData()
  const isAdmin = useCan('admin')
  const runtime = snapshot.runtime
  const install = snapshot.runtime_install
  const [backend, setBackend] = useState<Backend>(config.config.backend_preference)
  const savedChannel: RuntimeChannel = config.config.runtime_channel ?? 'official'
  const [channel, setChannel] = useState<RuntimeChannel>(savedChannel)
  const pinned = config.config.runtime_build ?? ''
  const [build, setBuild] = useState(pinned)
  const pct = install.total > 0 ? (install.downloaded / install.total) * 100 : 0
  const changeChannel = (next: RuntimeChannel) => {
    setChannel(next)
    if (next !== savedChannel && build === pinned) setBuild('')
  }
  // Channel and build pin are saved before installing, so later updates and the CLI use them.
  const installRuntime = () =>
    run(async () => {
      const value = build.trim()
      if (value !== pinned || channel !== savedChannel) {
        await api.put('/api/config', {
          config: { ...config.config, runtime_channel: channel, runtime_build: value || null },
          secrets: {},
        })
      }
      await api.post('/api/runtime/install', { backend, channel, build: value || null })
    })
  return (
    <Card
      title={t('runtime.title')}
      subtitle={t('runtime.subtitle')}
      actions={<Badge tone={runtime ? 'green' : 'amber'}>{runtime ? t('runtime.ready') : t('runtime.missing')}</Badge>}
    >
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="flex flex-col gap-3">
          <Overline>{t('runtime.backend')}</Overline>
          <Segmented
            ariaLabel={t('runtime.backend')}
            value={backend}
            onChange={setBackend}
            disabled={!isAdmin || install.active}
            options={BACKENDS.map((b) => ({ value: b, label: b === 'auto' ? t('runtime.auto') : b.toUpperCase() }))}
          />
          <p className="text-xs text-text-3">{t('runtime.autoHint', { backend: snapshot.hardware.recommended_backend.toUpperCase() })}</p>
          <div className="mt-1">
            <Overline>{t('runtime.channel')}</Overline>
          </div>
          <Segmented<RuntimeChannel>
            ariaLabel={t('runtime.channel')}
            value={channel}
            onChange={changeChannel}
            disabled={!isAdmin || install.active}
            options={[
              { value: 'official', label: t('runtime.channel.official') },
              { value: 'enif_fork', label: t('runtime.channel.enif_fork') },
            ]}
          />
          <p className="text-xs text-text-3">{t(`runtime.channelHint.${channel}`)}</p>
        </div>
        <div className="flex min-w-0 flex-col gap-3">
          <Overline>{t('runtime.active')}</Overline>
          {runtime ? (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone="accent">{runtime.backend.toUpperCase()}</Badge>
                {runtime.version && <Badge>{runtime.version}</Badge>}
                {(runtime.channel === 'enif_fork' || runtime.capabilities?.moe_pin) && (
                  <Badge tone="green">{t('runtime.badgeFork')}</Badge>
                )}
                <Badge>{t(`runtime.source_${runtime.source}`)}</Badge>
              </div>
              <code className="truncate font-mono text-xs text-text-2" title={runtime.path}>
                {runtime.path}
              </code>
            </>
          ) : (
            <p className="text-xs text-text-3">{t('runtime.missingHint')}</p>
          )}
          {install.active && (
            <div>
              <div className="flex justify-between text-xs">
                <span className="truncate text-text-2">{install.message}</span>
                {install.total > 0 && <span className="tabular text-text-3">{formatNumber(pct, 0)} %</span>}
              </div>
              <Meter className="mt-1.5" value={install.downloaded} max={install.total || 1} label={t('runtime.installing')} />
            </div>
          )}
          {install.error && <ErrorNote>{install.error}</ErrorNote>}
          {isAdmin && (
            <div className="flex flex-col gap-2">
              <Field label={t('runtime.build')} hint={t('runtime.buildHint')}>
                <TextInput
                  className="w-40 font-mono"
                  value={build}
                  placeholder={t('runtime.buildLatest')}
                  onChange={(e) => setBuild(e.target.value)}
                />
              </Field>
              <div className="flex flex-wrap gap-2">
                <Button variant="primary" icon={<Download className="size-3.5" />} busy={install.active} onClick={installRuntime}>
                  {runtime ? t('runtime.update') : t('runtime.install')}
                </Button>
                {runtime?.source === 'managed' && (
                  <Button
                    icon={<Undo2 className="size-3.5" />}
                    disabled={install.active}
                    onClick={() =>
                      run(async () => {
                        const res = await api.post<{ build: string }>('/api/runtime/rollback', { backend })
                        toast(t('runtime.rolledBack', { build: res.build }))
                      })
                    }
                  >
                    {t('runtime.rollback')}
                  </Button>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </Card>
  )
}

function Row({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex min-h-[2.125rem] flex-wrap items-center gap-x-4 gap-y-1.5 py-1">
      <div className="w-44 shrink-0">
        <div className="text-[0.8125rem] text-text">{label}</div>
        {hint && <div className="text-[0.6875rem] text-text-3">{hint}</div>}
      </div>
      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">{children}</div>
    </div>
  )
}

function PresetStudio() {
  const { snapshot, config } = useAppData()
  const canOperate = useCan('operator')
  const [target, setTarget] = useState<string>(() => searchParam('preset') ?? DEFAULT_TARGET)
  const saved = target === DEFAULT_TARGET ? config.config.default_preset : (config.config.model_presets[target] ?? config.config.default_preset)
  const [preset, setPreset] = useState<LoadPreset>(saved)
  const savedJson = JSON.stringify(saved)
  useEffect(() => setPreset(JSON.parse(savedJson) as LoadPreset), [savedJson, target])
  const dirty = JSON.stringify(preset) !== savedJson
  const hasOwn = target !== DEFAULT_TARGET && target in config.config.model_presets
  const set = <K extends keyof LoadPreset>(key: K, value: LoadPreset[K]) => setPreset((p) => ({ ...p, [key]: value }))
  const model = snapshot.models.find((m) => m.id === target)
  const maxLayers = model?.metadata?.block_count ?? 128
  const physical = snapshot.hardware.cpu_physical_cores
  const gpuCount = snapshot.hardware.gpus.filter((g) => !g.is_integrated).length

  const tune = useTuneStatus()
  const tuneRunning = tune.data?.phase === 'running'
  const tuneForTarget = tune.data != null && tune.data.model_id === target ? tune.data : null

  const estimate = useQuery({
    queryKey: ['estimate', target, preset],
    enabled: model != null,
    queryFn: () => api.post<VramEstimate>('/api/presets/estimate', { model_id: target, preset }),
    placeholderData: (prev) => prev,
  })

  const save = () =>
    run(() => api.post('/api/presets', { model_id: target === DEFAULT_TARGET ? null : target, preset }), t('preset.saved'))
  const reset = () =>
    target === DEFAULT_TARGET
      ? setPreset(saved)
      : run(() => api.post('/api/presets', { model_id: target, preset: null }), t('preset.resetDone'))

  return (
    <Card
      title={t('preset.title')}
      subtitle={t('preset.subtitle')}
      actions={
        <>
          <span className="text-xs whitespace-nowrap text-text-3">{t('preset.appliesTo')}</span>
          <Select
            className="w-72"
            ariaLabel={t('preset.appliesTo')}
            value={target}
            onChange={setTarget}
            options={[
              { value: DEFAULT_TARGET, label: t('preset.defaultTarget') },
              ...snapshot.models.map((m) => ({ value: m.id, label: m.display_name })),
            ]}
          />
          {canOperate && (
            <>
              {model && <TuneButton modelId={model.id} modelName={model.display_name} running={tuneRunning} />}
              <Button size="sm" variant="ghost" icon={<RotateCcw className="size-3.5" />} onClick={reset} disabled={target === DEFAULT_TARGET ? !dirty : !hasOwn}>
                {t('preset.reset')}
              </Button>
              <Button size="sm" variant="primary" icon={<Save className="size-3.5" />} onClick={save} disabled={!dirty}>
                {t('preset.save')}
              </Button>
            </>
          )}
        </>
      }
    >
      {target !== DEFAULT_TARGET && !hasOwn && <p className="mb-3 text-xs text-text-3">{t('preset.inherits')}</p>}
      <fieldset disabled={!canOperate} className="grid grid-cols-1 gap-x-10 xl:grid-cols-2">
        <div>
          <Row label={t('preset.gpuOffload')} hint={t('preset.gpuOffloadHint')}>
            <Toggle checked={preset.gpu_layers == null} onChange={(all) => set('gpu_layers', all ? null : Math.min(maxLayers, 32))} label={t('preset.allLayers')} />
            {preset.gpu_layers != null && (
              <NumberInput className="w-24" ariaLabel={t('preset.gpuOffload')} value={preset.gpu_layers} min={0} max={maxLayers} onChange={(v) => set('gpu_layers', v)} />
            )}
          </Row>
          <Row label={t('preset.context')}>
            <Segmented
              ariaLabel={t('preset.context')}
              value={CONTEXT_PRESETS.includes(preset.context_length) ? preset.context_length : 0}
              onChange={(v) => v && set('context_length', v)}
              options={CONTEXT_PRESETS.map((c) => ({ value: c, label: `${c / 1024}K` }))}
            />
            <NumberInput className="w-28" ariaLabel={t('preset.context')} value={preset.context_length} min={512} max={MAX_CONTEXT} onChange={(v) => set('context_length', v)} />
            {contextWarnings(preset, model?.metadata?.context_length ?? null).map((w) => (
              <span key={w} className="basis-full text-xs text-amber">{w}</span>
            ))}
          </Row>
          <Row label={t('preset.contextWarning')} hint={t('preset.contextWarningHint')}>
            <Toggle
              checked={preset.context_warning_above != null}
              onChange={(on) => set('context_warning_above', on ? Math.min(preset.context_length, DEFAULT_CONTEXT_WARNING) : null)}
              label={t('preset.contextWarningOn')}
            />
            {preset.context_warning_above != null && (
              <NumberInput
                className="w-28"
                ariaLabel={t('preset.contextWarning')}
                value={preset.context_warning_above}
                min={512}
                max={MAX_CONTEXT}
                onChange={(v) => set('context_warning_above', v)}
              />
            )}
          </Row>
          <Row label={t('preset.flashAttention')}>
            <Toggle checked={preset.flash_attention} onChange={(v) => set('flash_attention', v)} label={t('preset.flashAttentionHint')} />
          </Row>
          <Row label={t('preset.batch')}>
            <NumberInput className="w-24" ariaLabel={t('preset.batch')} value={preset.batch_size} min={32} max={16384} onChange={(v) => set('batch_size', v)} />
            <NumberInput className="w-24" ariaLabel={t('preset.ubatch')} value={preset.ubatch_size} min={32} max={16384} onChange={(v) => set('ubatch_size', v)} />
          </Row>
          <Row label={t('preset.memory')}>
            <Toggle checked={preset.mmap} onChange={(v) => set('mmap', v)} label="mmap" />
            <Toggle checked={preset.mlock} onChange={(v) => set('mlock', v)} label="mlock" />
            <Toggle checked={preset.embeddings} onChange={(v) => set('embeddings', v)} label={t('preset.embeddings')} />
          </Row>
          <Row label={t('preset.moeOffload')} hint={t('preset.moeOffloadHint')}>
            <Segmented<MoeOffloadMode>
              ariaLabel={t('preset.moeOffload')}
              value={preset.moe_offload}
              onChange={(v) => set('moe_offload', v)}
              options={[
                { value: 'auto', label: t('preset.auto') },
                { value: 'off', label: t('preset.off') },
                { value: 'all_cpu', label: t('preset.allCpu') },
                { value: 'first_n_layers', label: t('preset.firstN') },
              ]}
            />
            {preset.moe_offload === 'first_n_layers' && (
              <NumberInput className="w-20" ariaLabel={t('preset.firstN')} value={preset.moe_cpu_layers ?? 1} min={1} max={maxLayers} onChange={(v) => set('moe_cpu_layers', v)} />
            )}
          </Row>
        </div>
        <div>
          <Row label={t('preset.kvCache')} hint={t('preset.kvCacheHint')}>
            {(['kv_cache_k', 'kv_cache_v'] as const).map((key) => (
              <Segmented<KvQuant>
                key={key}
                ariaLabel={key}
                value={preset[key]}
                onChange={(v) => set(key, v)}
                options={[
                  { value: 'f16', label: 'f16' },
                  { value: 'q8_0', label: 'q8_0' },
                  { value: 'q4_0', label: 'q4_0' },
                ]}
              />
            ))}
          </Row>
          <Row label={t('preset.threads')}>
            <Toggle checked={preset.threads == null} onChange={(auto) => set('threads', auto ? null : physical)} label={t('preset.threadsAuto', { count: physical })} />
            {preset.threads != null && (
              <NumberInput className="w-20" ariaLabel={t('preset.threads')} value={preset.threads} min={1} max={snapshot.hardware.cpu_logical_cores} onChange={(v) => set('threads', v)} />
            )}
          </Row>
          <Row label={t('preset.split')} hint={gpuCount > 1 ? t('preset.splitHint', { count: gpuCount }) : t('preset.splitSingle')}>
            <Segmented<SplitMode>
              ariaLabel={t('preset.split')}
              value={preset.split_mode}
              onChange={(v) => set('split_mode', v)}
              options={[
                { value: 'layer', label: t('preset.splitLayer') },
                { value: 'row', label: t('preset.splitRow') },
                { value: 'none', label: t('preset.splitNone') },
              ]}
            />
            <TextInput
              className="w-36 font-mono"
              aria-label={t('preset.tensorSplit')}
              placeholder={gpuCount > 1 ? Array(gpuCount).fill('1').join(',') : '1'}
              value={preset.tensor_split ?? ''}
              onChange={(e) => set('tensor_split', e.target.value.trim() ? e.target.value : null)}
            />
          </Row>
          <Row label={t('preset.parallel')} hint={t('preset.parallelHint')}>
            <Toggle checked={preset.parallel_slots == null} onChange={(auto) => set('parallel_slots', auto ? null : 1)} label={t('preset.auto')} />
            {preset.parallel_slots != null && (
              <NumberInput className="w-20" ariaLabel={t('preset.parallel')} value={preset.parallel_slots} min={1} max={64} onChange={(v) => set('parallel_slots', v)} />
            )}
            <Toggle checked={preset.kv_unified ?? false} onChange={(v) => set('kv_unified', v)} label={t('preset.kvUnified')} />
          </Row>
          <Row label={t('preset.speculative')} hint={t('preset.speculativeHint')}>
            <Toggle
              checked={(preset.speculative ?? 'off') === 'mtp'}
              onChange={(on) => set('speculative', on ? 'mtp' : 'off')}
              label={t('preset.mtp')}
            />
            {preset.speculative === 'mtp' && (
              <>
                <Toggle
                  checked={preset.spec_draft_max == null}
                  onChange={(auto) => set('spec_draft_max', auto ? null : DEFAULT_DRAFT_MAX)}
                  label={t('preset.draftAuto')}
                />
                {preset.spec_draft_max != null && (
                  <NumberInput className="w-16" ariaLabel={t('preset.draftMax')} value={preset.spec_draft_max} min={1} max={16} onChange={(v) => set('spec_draft_max', v)} />
                )}
              </>
            )}
          </Row>
          <Row label={t('preset.promptCache')} hint={t('preset.promptCacheHint')}>
            <Toggle
              checked={preset.cache_reuse != null}
              onChange={(on) => set('cache_reuse', on ? DEFAULT_CACHE_REUSE : null)}
              label={t('preset.cacheReuse')}
            />
            {preset.cache_reuse != null && (
              <NumberInput className="w-20" ariaLabel={t('preset.cacheReuse')} value={preset.cache_reuse} min={1} max={8192} onChange={(v) => set('cache_reuse', v)} />
            )}
            <Toggle
              checked={preset.prompt_cache_ram_mib == null}
              onChange={(auto) => set('prompt_cache_ram_mib', auto ? null : DEFAULT_PROMPT_CACHE_MIB)}
              label={t('preset.cacheRamAuto')}
            />
            {preset.prompt_cache_ram_mib != null && (
              <>
                <NumberInput className="w-24" ariaLabel={t('preset.cacheRam')} value={preset.prompt_cache_ram_mib} min={0} max={1_048_576} onChange={(v) => set('prompt_cache_ram_mib', v)} />
                <span className="text-xs text-text-3">MiB</span>
              </>
            )}
          </Row>
          <Row label={t('preset.sampling')} hint={t('preset.samplingHint')}>
            {SAMPLING_FIELDS.map((f) => (
              <label key={f.key} className="flex items-center gap-1.5 text-xs text-text-3">
                {t(f.label)}
                <TextInput
                  className="w-16 font-mono"
                  inputMode="decimal"
                  placeholder="–"
                  value={preset[f.key] == null ? '' : String(preset[f.key])}
                  onChange={(e) => {
                    const v = e.target.value.trim()
                    const n = Number(v)
                    set(f.key, v === '' || Number.isNaN(n) ? null : n)
                  }}
                />
              </label>
            ))}
          </Row>
          <Row label={t('preset.moeCache')} hint={t('preset.moeCpuShareHint')}>
            <Toggle checked={preset.moe_cache_mib == null} onChange={(auto) => set('moe_cache_mib', auto ? null : 0)} label={t('preset.auto')} />
            {preset.moe_cache_mib != null && (
              <NumberInput className="w-28" ariaLabel={t('preset.moeCache')} value={preset.moe_cache_mib} min={0} max={1_048_576} onChange={(v) => set('moe_cache_mib', v)} />
            )}
            <Toggle
              checked={preset.moe_cache_cpu_share == null}
              onChange={(auto) => set('moe_cache_cpu_share', auto ? null : 0.95)}
              label={`${t('preset.moeCpuShare')}: ${t('preset.auto')}`}
            />
            {preset.moe_cache_cpu_share != null && (
              <label className="flex items-center gap-1 text-xs text-text-3">
                <NumberInput
                  className="w-20"
                  ariaLabel={t('preset.moeCpuShare')}
                  value={Math.round(preset.moe_cache_cpu_share * 100)}
                  min={0}
                  max={100}
                  onChange={(v) => set('moe_cache_cpu_share', Math.min(1, Math.max(0, v / 100)))}
                />
                %
              </label>
            )}
          </Row>
          <Row
            label={t('preset.moePin')}
            hint={snapshot.runtime?.capabilities?.moe_pin ? t('preset.moePinHint') : t('preset.moePinUnsupported')}
          >
            <Toggle
              checked={(preset.moe_pin_mib ?? 0) > 0}
              onChange={(on) => set('moe_pin_mib', on ? 4096 : null)}
              label={t('preset.moePin')}
            />
            {(preset.moe_pin_mib ?? 0) > 0 && (
              <>
                <NumberInput
                  className="w-28"
                  ariaLabel={t('preset.moePin')}
                  value={preset.moe_pin_mib ?? 4096}
                  min={256}
                  max={1_048_576}
                  onChange={(v) => set('moe_pin_mib', v)}
                />
                <Toggle
                  checked={preset.moe_pin_warmup == null}
                  onChange={(auto) => set('moe_pin_warmup', auto ? null : 256)}
                  label={t('preset.moePinWarmupAuto')}
                />
                {preset.moe_pin_warmup != null && (
                  <NumberInput
                    className="w-24"
                    ariaLabel={t('preset.moePinWarmup')}
                    value={preset.moe_pin_warmup}
                    min={16}
                    max={65536}
                    onChange={(v) => set('moe_pin_warmup', v)}
                  />
                )}
              </>
            )}
            <Toggle
              checked={(preset.moe_expert_stats ?? false) || (preset.moe_pin_mib ?? 0) > 0}
              onChange={(on) => set('moe_expert_stats', on)}
              label={t('preset.moeExpertStats')}
            />
          </Row>
          <Row label={t('preset.directIo')}>
            <Segmented<MoeDirectIo>
              ariaLabel={t('preset.directIo')}
              value={preset.moe_direct_io}
              onChange={(v) => set('moe_direct_io', v)}
              options={[
                { value: 'auto', label: t('preset.auto') },
                { value: 'force_on', label: t('preset.forceOn') },
                { value: 'force_off', label: t('preset.forceOff') },
              ]}
            />
          </Row>
          <Row label={t('preset.extraArgs')}>
            <TextInput
              className="font-mono"
              aria-label={t('preset.extraArgs')}
              placeholder="--seed 42"
              value={preset.extra_args.join(' ')}
              onChange={(e) => set('extra_args', e.target.value.split(/\s+/).filter(Boolean))}
            />
          </Row>
        </div>
      </fieldset>
      {tuneForTarget && <TunePanel status={tuneForTarget} canOperate={canOperate} />}
      {model && estimate.data && <BudgetBar estimate={estimate.data} />}
    </Card>
  )
}

function BudgetBar({ estimate }: { estimate: VramEstimate }) {
  const cap = Math.max(estimate.available_vram_bytes, estimate.total_required_bytes, 1)
  const parts = [
    { label: t('preset.budgetWeights'), bytes: estimate.weights_bytes, color: 'var(--slot-1)' },
    { label: t('preset.budgetKv'), bytes: estimate.kv_cache_bytes, color: 'var(--slot-4)' },
    { label: t('preset.budgetCompute'), bytes: estimate.compute_overhead_bytes, color: 'var(--slot-3)' },
  ]
  const plan = estimate.moe_plan
  return (
    <div className="mt-5 border-t border-line-soft pt-4">
      <div className="flex flex-wrap items-center gap-3">
        <Overline>{t('preset.budget')}</Overline>
        <div className="flex-1" />
        <span className="tabular text-xs text-text-2">
          {t('preset.budgetTotal', { need: formatBytes(estimate.total_required_bytes, 2), vram: formatBytes(estimate.available_vram_bytes, 2) })}
        </span>
        <FitBadge fit={estimate.fit} />
      </div>
      <div className="relative mt-2 flex h-3 gap-[0.125rem] overflow-hidden rounded bg-raised">
        {parts.map((p) => (
          <div key={p.label} className="slot-swatch h-full" style={{ width: `${(p.bytes / cap) * 100}%`, background: p.color }} title={`${p.label}: ${formatBytes(p.bytes, 2)}`} />
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs">
        {parts.map((p) => (
          <span key={p.label} className="flex items-center gap-1.5">
            <span className="slot-swatch size-2 rounded-sm" style={{ background: p.color }} />
            <span className="text-text-3">{p.label}</span>
            <span className="tabular text-text">{formatBytes(p.bytes, 2)}</span>
          </span>
        ))}
        {plan?.is_moe && plan.action !== 'none' && (
          <span className="text-amber">
            {typeof plan.action === 'object'
              ? t('preset.planFirstN', { layers: plan.action.first_n_layers, host: formatBytes(plan.host_expert_bytes, 2) })
              : t('preset.planAllCpu', { host: formatBytes(plan.host_expert_bytes, 2) })}
          </span>
        )}
      </div>
    </div>
  )
}
