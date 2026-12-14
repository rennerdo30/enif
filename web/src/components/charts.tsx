import { useEffect, useMemo, useRef, useState } from 'react'
import { formatBytes, formatNumber, formatTime, t } from '../i18n'
import type { RequestLog } from '../types'

export const SLOT_COLORS = ['var(--slot-1)', 'var(--slot-2)', 'var(--slot-3)', 'var(--slot-4)']

export function slotColor(index: number) {
  return SLOT_COLORS[index % SLOT_COLORS.length]
}

export interface VramSegment {
  key: string
  label: string
  bytes: number
  color: string
}

/** Stacked GPU memory bar: one segment per loaded model, a 2px surface gap between segments,
 *  and an optional marker for the scheduler's planning budget. */
export function VramBar({
  segments,
  total,
  budget,
}: {
  segments: VramSegment[]
  total: number
  budget?: number | null
}) {
  const [hover, setHover] = useState<VramSegment | null>(null)
  const scale = (b: number) => (total > 0 ? Math.max(0, (b / total) * 100) : 0)
  return (
    <div className="relative">
      <div className="flex h-3 w-full gap-[0.125rem] overflow-hidden rounded bg-raised" role="img" aria-label={t('server.vramBarLabel')}>
        {segments.map((s) => (
          <div
            key={s.key}
            className="slot-swatch h-full first:rounded-l last:rounded-r transition-[width] duration-500"
            style={{ width: `${scale(s.bytes)}%`, background: s.color, minWidth: s.bytes > 0 ? 3 : 0 }}
            onMouseEnter={() => setHover(s)}
            onMouseLeave={() => setHover(null)}
          />
        ))}
      </div>
      {budget != null && budget > 0 && budget < total && (
        <div
          className="pointer-events-none absolute -top-1 -bottom-1 w-[0.125rem] rounded bg-text-2"
          style={{ left: `${scale(budget)}%` }}
          title={t('server.budgetMarker')}
        />
      )}
      {hover && (
        <div className="pointer-events-none absolute -top-9 left-0 z-10 rounded-md border border-line bg-surface px-2 py-1 text-xs whitespace-nowrap shadow-panel">
          <span className="font-medium text-text">{hover.label}</span>
          <span className="tabular ml-2 text-text-2">{formatBytes(hover.bytes, 1)}</span>
        </div>
      )}
    </div>
  )
}

const CHART_H = 132
const PAD = { top: 12, right: 12, bottom: 22, left: 36 }
const MAX_POINTS = 40
const Y_TICKS = 4

/** Generation speed per completed request (tok/s), oldest left. One series, so no legend. */
export function ThroughputChart({ logs }: { logs: RequestLog[] }) {
  const wrap = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  const [hover, setHover] = useState<number | null>(null)
  const points = useMemo(
    () =>
      logs
        .filter((l) => l.tokens_per_sec != null && l.status < 400)
        .slice(0, MAX_POINTS)
        .reverse(),
    [logs],
  )

  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  if (points.length === 0) {
    return (
      <div ref={wrap} className="flex items-center justify-center text-xs text-text-3" style={{ height: CHART_H }}>
        {t('server.noThroughput')}
      </div>
    )
  }

  if (width === 0) return <div ref={wrap} style={{ height: CHART_H }} />
  const values = points.map((p) => p.tokens_per_sec ?? 0)
  const maxV = Math.max(...values) * 1.15 || 1
  const innerW = Math.max(10, width - PAD.left - PAD.right)
  const innerH = CHART_H - PAD.top - PAD.bottom
  const x = (i: number) => PAD.left + (points.length === 1 ? innerW / 2 : (i / (points.length - 1)) * innerW)
  const y = (v: number) => PAD.top + innerH - (v / maxV) * innerH
  const line = values.map((v, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ')
  const area = `${line} L${x(values.length - 1).toFixed(1)},${PAD.top + innerH} L${x(0).toFixed(1)},${PAD.top + innerH} Z`
  const avg = values.reduce((a, b) => a + b, 0) / values.length
  const ticks = Array.from({ length: Y_TICKS + 1 }, (_, i) => (maxV / Y_TICKS) * i)

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - rect.left
    let best = 0
    for (let i = 1; i < points.length; i++) if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) best = i
    setHover(best)
  }

  const hp = hover != null ? points[hover] : null
  return (
    <div ref={wrap} className="relative" style={{ height: CHART_H }}>
      <svg width={width} height={CHART_H} onMouseMove={onMove} onMouseLeave={() => setHover(null)} role="img" aria-label={t('server.throughputLabel')}>
        <defs>
          <linearGradient id="tp-fill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.22" />
            <stop offset="100%" stopColor="var(--accent)" stopOpacity="0" />
          </linearGradient>
        </defs>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={PAD.left} x2={width - PAD.right} y1={y(v)} y2={y(v)} stroke="var(--line-soft)" strokeWidth={1} />
            <text x={PAD.left - 6} y={y(v) + 3} textAnchor="end" fontSize={10} fill="var(--text-3)" className="tabular">
              {formatNumber(v, 0)}
            </text>
          </g>
        ))}
        <line
          x1={PAD.left}
          x2={width - PAD.right}
          y1={y(avg)}
          y2={y(avg)}
          stroke="var(--text-3)"
          strokeDasharray="4 4"
          strokeWidth={1}
        />
        <text x={width - PAD.right} y={y(avg) - 4} textAnchor="end" fontSize={10} fill="var(--text-2)">
          {t('server.avgTps', { value: formatNumber(avg, 1) })}
        </text>
        <path d={area} fill="url(#tp-fill)" />
        <path d={line} fill="none" stroke="var(--accent)" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
        <text x={PAD.left} y={CHART_H - 6} fontSize={10} fill="var(--text-3)">
          {formatTime(points[0].timestamp)}
        </text>
        <text x={width - PAD.right} y={CHART_H - 6} textAnchor="end" fontSize={10} fill="var(--text-3)">
          {formatTime(points[points.length - 1].timestamp)}
        </text>
        {hover != null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={PAD.top} y2={PAD.top + innerH} stroke="var(--line-strong)" strokeWidth={1} />
            <circle cx={x(hover)} cy={y(values[hover])} r={4.5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
          </g>
        )}
      </svg>
      {hp && hover != null && (
        <div
          className="pointer-events-none absolute top-0 z-10 rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs shadow-panel"
          style={{ left: Math.min(Math.max(x(hover) - 80, 0), width - 170), width: 170 }}
        >
          <div className="truncate font-medium text-text">{hp.model}</div>
          <div className="tabular text-text-2">
            {t('server.tpsValue', { value: formatNumber(hp.tokens_per_sec ?? 0, 1) })}
            {hp.ttft_ms != null && ` · ${t('server.ttftValue', { ms: formatNumber(hp.ttft_ms, 0) })}`}
          </div>
          <div className="text-text-3">{formatTime(hp.timestamp)}</div>
        </div>
      )}
    </div>
  )
}
