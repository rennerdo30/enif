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
import type { Backend, GpuDetails, RuntimeChannel } from '../types'

const BACKENDS: Backend[] = ['auto', 'cuda', 'vulkan', 'rocm', 'metal', 'cpu']

export function HardwareView() {
  const { snapshot } = useAppData()
  const hw = snapshot.hardware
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
          <Overline>{t('hardware.cpuCores', { physical: hw.cpu_physical_cores, logical: hw.cpu_logical_cores })}</Overline>
          <div className="mt-1 truncate text-[0.9375rem] font-semibold" title={hw.cpu_brand}>
            {hw.cpu_brand}
          </div>
          <UsageRow used={hw.ram_used_bytes} total={hw.ram_total_bytes} unit={t('hardware.ram')} extra={t('hardware.cpuUsage', { pct: formatNumber(hw.cpu_usage_percent, 0) })} />
        </Card>
      </div>
      <RuntimeCard />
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
