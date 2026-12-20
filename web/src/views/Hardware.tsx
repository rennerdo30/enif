import { useEffect, useState } from 'react'
import { Download, Undo2 } from 'lucide-react'
import { api } from '../api'
import {
  Badge,
  Button,
  Card,
  ErrorNote,
  Field,
  Meter,
  Overline,
  Segmented,
  TextInput,
} from '../components/ui'
import { formatBytes, formatNumber, t } from '../i18n'
import { navigate, searchParam } from '../router'
import { run, toast, useAppData, useCan } from '../state'
import type { Backend, ConverterToolKind, CpuDetails, GpuDetails, ModelEngine, RuntimeChannel } from '../types'

const BACKENDS: Backend[] = ['auto', 'cuda', 'vulkan', 'rocm', 'metal', 'cpu']

export function HardwareView() {
  const { snapshot, config } = useAppData()
  const hw = snapshot.hardware
  const [backend, setBackend] = useState<Backend>(config.config.backend_preference)
  useEffect(() => {
    setBackend(config.config.backend_preference)
  }, [config.config.backend_preference])
  // Keep old /hardware?preset=<id> links working after Presets moved to its own page.
  useEffect(() => {
    const preset = searchParam('preset')
    if (preset) navigate(`/presets?preset=${encodeURIComponent(preset)}`)
  }, [])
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
          <Overline>
            {t('hardware.cpuCores', { physical: hw.cpu_physical_cores, logical: hw.cpu_logical_cores })}
            {hw.cpu_details?.vendor ? ` · ${hw.cpu_details.vendor.toUpperCase()}` : ''}
          </Overline>
          <div className="mt-1 truncate text-[0.9375rem] font-semibold" title={hw.cpu_brand}>
            {hw.cpu_brand}
          </div>
          <UsageRow used={hw.ram_used_bytes} total={hw.ram_total_bytes} unit={t('hardware.ram')} />
          <CpuDetailList usage={hw.cpu_usage_percent} details={hw.cpu_details} />
          {hw.cpu_details?.features && hw.cpu_details.features.length > 0 && (
            <div className="mt-2 flex flex-wrap gap-1">
              {hw.cpu_details.features.map((f) => (
                <Badge key={f}>{f}</Badge>
              ))}
            </div>
          )}
        </Card>
      </div>
      <RuntimeCard backend={backend} onBackendChange={setBackend} />
      <CompanionEnginesCard backend={backend} />
      <ConversionToolsCard />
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
const CPU_TEMP_WARN_C = 85

function formatUptime(secs: number): string {
  const days = Math.floor(secs / 86400)
  const hours = Math.floor((secs % 86400) / 3600)
  const mins = Math.floor((secs % 3600) / 60)
  if (days > 0) return `${days}d ${hours}h`
  if (hours > 0) return `${hours}h ${mins}m`
  return `${Math.max(1, mins)}m`
}

function formatCache(d: CpuDetails): string | null {
  const parts: string[] = []
  if (d.l2_cache_bytes && d.l2_cache_bytes > 0) parts.push(`L2 ${formatBytes(d.l2_cache_bytes, 0)}`)
  if (d.l3_cache_bytes && d.l3_cache_bytes > 0) parts.push(`L3 ${formatBytes(d.l3_cache_bytes, 0)}`)
  return parts.length > 0 ? parts.join(' · ') : null
}

function formatTopology(d: CpuDetails): string | null {
  const parts: string[] = []
  if (d.sockets != null && d.sockets > 0) parts.push(t('hardware.sockets', { count: d.sockets }))
  if (d.numa_nodes != null && d.numa_nodes > 0) parts.push(t('hardware.numaNodes', { count: d.numa_nodes }))
  return parts.length > 0 ? parts.join(' · ') : null
}

/** CPU load meter plus reported clock, thermal, cache, NUMA, swap and OS details. */
function CpuDetailList({ usage, details }: { usage: number; details?: CpuDetails }) {
  const d = details ?? {}
  const maxClock = d.max_frequency_mhz ?? (d.base_frequency_mhz && d.frequency_mhz && d.base_frequency_mhz > d.frequency_mhz ? d.base_frequency_mhz : null)
  const rows: { label: string; value: string | null; hint?: string; warn?: boolean }[] = [
    { label: t('hardware.cpuClock'), value: ofMax(d.frequency_mhz, maxClock, 'MHz') },
    {
      label: t('hardware.temperature'),
      value: d.temperature_c != null ? t('hardware.celsius', { value: formatNumber(d.temperature_c, 0) }) : null,
      warn: d.temperature_c != null && d.temperature_c >= CPU_TEMP_WARN_C,
    },
    { label: t('hardware.cpuCache'), value: formatCache(d) },
    { label: t('hardware.cpuTopology'), value: formatTopology(d) },
    {
      label: t('hardware.loadAvg'),
      value:
        d.load_avg_1m != null && d.load_avg_5m != null && d.load_avg_15m != null
          ? `${formatNumber(d.load_avg_1m, 2)} / ${formatNumber(d.load_avg_5m, 2)} / ${formatNumber(d.load_avg_15m, 2)}`
          : null,
      hint: t('hardware.loadAvgHint'),
    },
    {
      label: t('hardware.swap'),
      value:
        d.swap_total_bytes != null && d.swap_total_bytes > 0
          ? `${formatBytes(d.swap_used_bytes ?? 0, 1)} / ${formatBytes(d.swap_total_bytes, 1)}`
          : null,
    },
    { label: t('hardware.system'), value: d.os_version ?? null },
    { label: t('hardware.kernel'), value: d.kernel_version ?? null },
    { label: t('hardware.uptime'), value: d.uptime_seconds != null && d.uptime_seconds > 0 ? formatUptime(d.uptime_seconds) : null },
  ]
  const shown = rows.filter((r) => r.value != null)
  const load = Number.isFinite(usage) ? Math.min(100, Math.max(0, usage)) : 0
  return (
    <div className="mt-3">
      <div className="flex items-baseline justify-between text-xs">
        <span className="text-text-3">{t('hardware.load')}</span>
        <span className="tabular font-semibold text-text">{formatNumber(load, 0)} %</span>
      </div>
      <Meter className="mt-1" value={load} max={100} tone={load > 92 ? 'red' : load > 80 ? 'amber' : 'accent'} label={t('hardware.load')} />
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

function RuntimeCard({ backend, onBackendChange }: { backend: Backend; onBackendChange: (next: Backend) => void }) {
  const { snapshot, config } = useAppData()
  const isAdmin = useCan('admin')
  const runtime = snapshot.runtime
  const install = snapshot.runtime_install
  const savedChannel: RuntimeChannel = config.config.runtime_channel ?? 'official'
  const [channel, setChannel] = useState<RuntimeChannel>(savedChannel)
  const pinned = config.config.runtime_build ?? ''
  const [build, setBuild] = useState(pinned)
  const pct = install.total > 0 ? (install.downloaded / install.total) * 100 : 0
  const changeChannel = (next: RuntimeChannel) => {
    setChannel(next)
    if (next !== savedChannel && build === pinned) setBuild('')
  }
  // Backend, channel and build pin are saved before installing, so companion engines and the CLI use them.
  const installRuntime = () =>
    run(async () => {
      const value = build.trim()
      if (value !== pinned || channel !== savedChannel || backend !== config.config.backend_preference) {
        await api.put('/api/config', {
          config: {
            ...config.config,
            backend_preference: backend,
            runtime_channel: channel,
            runtime_build: value || null,
          },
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
            onChange={onBackendChange}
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
          {install.active && (install.engine ?? 'llama_cpp') === 'llama_cpp' && (
            <div>
              <div className="flex justify-between text-xs">
                <span className="truncate text-text-2">{install.message}</span>
                {install.total > 0 && <span className="tabular text-text-3">{formatNumber(pct, 0)} %</span>}
              </div>
              <Meter className="mt-1.5" value={install.downloaded} max={install.total || 1} label={t('runtime.installing')} />
            </div>
          )}
          {install.error && (install.engine ?? 'llama_cpp') === 'llama_cpp' && <ErrorNote>{install.error}</ErrorNote>}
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
                <Button variant="primary" icon={<Download className="size-3.5" />} busy={install.active && (install.engine ?? 'llama_cpp') === 'llama_cpp'} disabled={install.active} onClick={installRuntime}>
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

const COMPANION_ENGINES: { engine: Exclude<ModelEngine, 'llama_cpp'>; short: string }[] = [
  { engine: 'whisper_cpp', short: 'whisper.cpp' },
  { engine: 'stable_diffusion_cpp', short: 'stable-diffusion.cpp' },
  { engine: 'onnx', short: 'ONNX Runtime' },
  { engine: 'mlx', short: 'MLX' },
]

function isAppleSiliconHost(os: string, arch: string): boolean {
  const o = os.toLowerCase()
  const a = arch.toLowerCase()
  return (o === 'macos' || o === 'darwin') && (a === 'aarch64' || a === 'arm64')
}

function CompanionEnginesCard({ backend }: { backend: Backend }) {
  const { snapshot, config } = useAppData()
  const isAdmin = useCan('admin')
  const install = snapshot.runtime_install
  const pct = install.total > 0 ? (install.downloaded / install.total) * 100 : 0
  const mlxSupported = isAppleSiliconHost(snapshot.hardware.os, snapshot.hardware.arch)
  const installEngine = (engine: Exclude<ModelEngine, 'llama_cpp'>) =>
    run(async () => {
      if (engine !== 'mlx' && backend !== config.config.backend_preference) {
        await api.put('/api/config', {
          config: { ...config.config, backend_preference: backend },
          secrets: {},
        })
      }
      await api.post('/api/runtime/install', { engine, backend: engine === 'mlx' ? 'metal' : backend })
    })
  return (
    <Card title={t('runtime.enginesTitle')} subtitle={t('runtime.enginesSubtitle')}>
      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
        {COMPANION_ENGINES.map(({ engine, short }) => {
          const bin = snapshot.runtimes?.[engine]
          const unsupported = engine === 'mlx' && !mlxSupported
          const installingThis = install.active && install.engine === engine
          const errorThis = !install.active && install.engine === engine ? install.error : null
          const backendLabel = bin
            ? engine === 'onnx' && bin.backend === 'metal'
              ? 'APPLE COREML'
              : bin.backend.toUpperCase()
            : null
          const displayPath = bin?.library_path ?? bin?.path
          return (
            <div key={engine} className="flex min-w-0 flex-col gap-3 rounded-md border border-line-soft bg-raised/30 p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold">{t(`runtime.engine.${engine}`)}</span>
                {unsupported ? (
                  <Badge tone="neutral">{t('runtime.mlxUnsupported')}</Badge>
                ) : (
                  <Badge tone={bin ? 'green' : 'amber'}>{bin ? t('runtime.ready') : t('runtime.missing')}</Badge>
                )}
              </div>
              <p className="text-xs text-text-3">{t(`runtime.engine.${engine}.hint`)}</p>
              {unsupported ? (
                <p className="text-xs text-text-3">{t('runtime.mlxUnsupportedHint')}</p>
              ) : bin ? (
                <>
                  <div className="flex flex-wrap items-center gap-2">
                    {backendLabel && <Badge tone="accent">{backendLabel}</Badge>}
                    {bin.version && <Badge>{bin.version}</Badge>}
                    <Badge>{t(`runtime.source_${bin.source}`)}</Badge>
                  </div>
                  {displayPath && (
                    <code className="truncate font-mono text-xs text-text-2" title={displayPath}>
                      {displayPath}
                    </code>
                  )}
                </>
              ) : (
                <p className="text-xs text-text-3">{t('runtime.engineMissing')}</p>
              )}
              {installingThis && (
                <div>
                  <div className="flex justify-between text-xs">
                    <span className="truncate text-text-2">{install.message}</span>
                    {install.total > 0 && <span className="tabular text-text-3">{formatNumber(pct, 0)} %</span>}
                  </div>
                  <Meter className="mt-1.5" value={install.downloaded} max={install.total || 1} label={t('runtime.installing')} />
                </div>
              )}
              {errorThis && <ErrorNote>{errorThis}</ErrorNote>}
              {isAdmin && !unsupported && (
                <div className="mt-auto flex flex-wrap gap-2 pt-1">
                  <Button
                    size="sm"
                    variant={bin ? 'secondary' : 'primary'}
                    icon={<Download className="size-3.5" />}
                    busy={installingThis}
                    disabled={install.active}
                    onClick={() => installEngine(engine)}
                  >
                    {bin ? t('runtime.engineUpdate', { engine: short }) : t('runtime.engineInstall', { engine: short })}
                  </Button>
                  {bin?.source === 'managed' && (
                    <Button
                      size="sm"
                      icon={<Undo2 className="size-3.5" />}
                      disabled={install.active}
                      onClick={() =>
                        run(async () => {
                          const res = await api.post<{ build: string }>('/api/runtime/rollback', {
                            engine,
                            backend: bin.backend,
                          })
                          toast(t('runtime.rolledBack', { build: res.build }))
                        })
                      }
                    >
                      {t('runtime.rollback')}
                    </Button>
                  )}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </Card>
  )
}

function ConversionToolsCard() {
  const { snapshot } = useAppData()
  const isAdmin = useCan('admin')
  const tools = snapshot.converter_tools
  const install = snapshot.converter_install
  const pct = install && install.total > 0 ? (install.downloaded / install.total) * 100 : 0
  const quantReady = Boolean(tools?.llama_quantize)
  const imatrixReady = Boolean(tools?.llama_imatrix)
  const gguf = tools?.gguf_converter
  const mlx = tools?.mlx_converter
  const installingGguf = Boolean(install?.active && install.kind === 'gguf_converter')
  const installingMlx = Boolean(install?.active && install.kind === 'mlx_converter')
  const ggufError = install && !install.active && install.kind === 'gguf_converter' ? install.error : null
  const mlxError = install && !install.active && install.kind === 'mlx_converter' ? install.error : null

  const installTool = (kind: ConverterToolKind) =>
    run(() => api.post('/api/convert/tools/install', { kind }), t('hardware.toolsInstallStarted'))

  return (
    <Card title={t('hardware.toolsTitle')} subtitle={t('hardware.toolsSubtitle')}>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="flex min-w-0 flex-col gap-3 rounded-md border border-line-soft bg-raised/30 p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-semibold">{t('hardware.toolsQuantizerTitle')}</span>
            <Badge tone={quantReady ? 'green' : 'amber'}>{quantReady ? t('runtime.ready') : t('hardware.toolsMissingShort')}</Badge>
          </div>
          <p className="text-xs text-text-3">{t('hardware.toolsQuantizerHint')}</p>
          <div className="flex flex-col gap-1.5 text-xs">
            <div className="flex min-w-0 items-center justify-between gap-2">
              <span className="shrink-0 font-medium text-text-2">{t('hardware.toolsQuantizeBin')}</span>
              <Badge tone={quantReady ? 'green' : 'amber'}>{quantReady ? t('runtime.ready') : t('hardware.toolsMissingShort')}</Badge>
            </div>
            {tools?.llama_quantize && (
              <code className="truncate font-mono text-xs text-text-2" title={tools.llama_quantize}>
                {tools.llama_quantize}
              </code>
            )}
            <div className="mt-1 flex min-w-0 items-center justify-between gap-2">
              <span className="shrink-0 font-medium text-text-2">{t('hardware.toolsImatrixBin')}</span>
              <Badge tone={imatrixReady ? 'green' : 'amber'}>{imatrixReady ? t('runtime.ready') : t('hardware.toolsMissingShort')}</Badge>
            </div>
            {tools?.llama_imatrix && (
              <code className="truncate font-mono text-xs text-text-2" title={tools.llama_imatrix}>
                {tools.llama_imatrix}
              </code>
            )}
          </div>
        </div>

        <div className="flex min-w-0 flex-col gap-3 rounded-md border border-line-soft bg-raised/30 p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-semibold">{t('hardware.toolsGgufTitle')}</span>
            <Badge tone={gguf?.installed ? 'green' : 'amber'}>{gguf?.installed ? t('runtime.ready') : t('hardware.toolsMissingShort')}</Badge>
          </div>
          <p className="text-xs text-text-3">{t('hardware.toolsGgufHint')}</p>
          {gguf?.installed ? (
            <div className="flex min-w-0 flex-col gap-2">
              <div className="flex flex-wrap items-center gap-2">
                {gguf.version && <Badge>{gguf.version}</Badge>}
              </div>
              {gguf.script_path && (
                <code className="truncate font-mono text-xs text-text-2" title={`${t('hardware.toolsScriptPath')}: ${gguf.script_path}`}>
                  {gguf.script_path}
                </code>
              )}
              {gguf.python_path && (
                <code className="truncate font-mono text-xs text-text-3" title={`${t('hardware.toolsPythonPath')}: ${gguf.python_path}`}>
                  {gguf.python_path}
                </code>
              )}
            </div>
          ) : (
            <p className="text-xs text-text-3">{t('hardware.toolsGgufMissing')}</p>
          )}
          {installingGguf && install && (
            <div>
              <div className="flex justify-between gap-2 text-xs">
                <span className="truncate text-text-2">{install.message}</span>
                {install.total > 0 && <span className="tabular shrink-0 text-text-3">{formatNumber(pct, 0)} %</span>}
              </div>
              <Meter className="mt-1.5" value={install.downloaded} max={install.total || 1} label={t('hardware.toolsInstalling')} />
            </div>
          )}
          {ggufError && <ErrorNote>{ggufError}</ErrorNote>}
          {isAdmin && (
            <div className="mt-auto pt-1">
              <Button
                size="sm"
                variant={gguf?.installed ? 'secondary' : 'primary'}
                icon={<Download className="size-3.5" />}
                busy={installingGguf}
                disabled={Boolean(install?.active)}
                onClick={() => installTool('gguf_converter')}
              >
                {gguf?.installed ? t('hardware.toolsUpdate') : t('hardware.toolsInstall')}
              </Button>
            </div>
          )}
        </div>

        <div className="flex min-w-0 flex-col gap-3 rounded-md border border-line-soft bg-raised/30 p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-semibold">{t('hardware.toolsMlxTitle')}</span>
            {mlx && !mlx.supported ? (
              <Badge tone="neutral">{t('hardware.toolsMlxUnsupported')}</Badge>
            ) : (
              <Badge tone={mlx?.installed ? 'green' : 'amber'}>{mlx?.installed ? t('runtime.ready') : t('hardware.toolsMissingShort')}</Badge>
            )}
          </div>
          <p className="text-xs text-text-3">{t('hardware.toolsMlxHint')}</p>
          {mlx && !mlx.supported ? (
            <p className="text-xs text-text-3">{mlx.unsupported_reason ?? t('hardware.toolsMlxUnsupportedHint')}</p>
          ) : mlx?.installed ? (
            <div className="flex min-w-0 flex-col gap-2">
              <div className="flex flex-wrap items-center gap-2">
                {mlx.version && <Badge>{mlx.version}</Badge>}
              </div>
              {mlx.python_path && (
                <code className="truncate font-mono text-xs text-text-2" title={`${t('hardware.toolsPythonPath')}: ${mlx.python_path}`}>
                  {mlx.python_path}
                </code>
              )}
              {mlx.uv_path && (
                <code className="truncate font-mono text-xs text-text-3" title={`${t('hardware.toolsUvPath')}: ${mlx.uv_path}`}>
                  {mlx.uv_path}
                </code>
              )}
            </div>
          ) : (
            <p className="text-xs text-text-3">{t('hardware.toolsMlxMissing')}</p>
          )}
          {installingMlx && install && (
            <div>
              <div className="flex justify-between gap-2 text-xs">
                <span className="truncate text-text-2">{install.message}</span>
                {install.total > 0 && <span className="tabular shrink-0 text-text-3">{formatNumber(pct, 0)} %</span>}
              </div>
              <Meter className="mt-1.5" value={install.downloaded} max={install.total || 1} label={t('hardware.toolsInstalling')} />
            </div>
          )}
          {mlxError && <ErrorNote>{mlxError}</ErrorNote>}
          {isAdmin && mlx?.supported && (
            <div className="mt-auto pt-1">
              <Button
                size="sm"
                variant={mlx.installed ? 'secondary' : 'primary'}
                icon={<Download className="size-3.5" />}
                busy={installingMlx}
                disabled={Boolean(install?.active)}
                onClick={() => installTool('mlx_converter')}
              >
                {mlx.installed ? t('hardware.toolsUpdate') : t('hardware.toolsInstall')}
              </Button>
            </div>
          )}
        </div>
      </div>
    </Card>
  )
}
