import { useEffect, useRef, useState } from 'react'

export interface BarSeries {
  key: string
  label: string
  color: string
}

export interface BarPoint {
  label: string
  values: Record<string, number>
}

const HEIGHT = 140
const PAD = { top: 10, right: 8, bottom: 20, left: 40 }
const GAP_PX = 2
const RADIUS = 3
const Y_TICKS = 3
const MAX_X_LABELS = 7
const MIN_SEGMENT_PX = 1
const NICE_STEPS = [1, 2, 2.5, 5, 10]

/** Rounds the axis maximum up so each of the Y_TICKS steps is a round number. */
function niceMax(value: number): number {
  const rawStep = value / Y_TICKS
  const magnitude = 10 ** Math.floor(Math.log10(rawStep))
  const step = (NICE_STEPS.find((s) => s * magnitude >= rawStep) ?? 10) * magnitude
  return Math.max(Y_TICKS, Math.ceil(step) * Y_TICKS)
}

/**
 * Stacked bars over time with a hover tooltip. Series are stacked bottom-up in the given order;
 * a 2px surface gap separates bars and stacked segments.
 */
export function StackedBars({
  points,
  series,
  format,
  ariaLabel,
}: {
  points: BarPoint[]
  series: BarSeries[]
  format: (v: number) => string
  ariaLabel: string
}) {
  const wrap = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(600)
  const [hover, setHover] = useState<number | null>(null)
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => setWidth(Math.max(200, entry.contentRect.width)))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const totals = points.map((p) => series.reduce((a, s) => a + (p.values[s.key] ?? 0), 0))
  const max = niceMax(Math.max(1, ...totals))
  const plotW = width - PAD.left - PAD.right
  const plotH = HEIGHT - PAD.top - PAD.bottom
  const slot = plotW / Math.max(1, points.length)
  const barW = Math.max(2, slot - GAP_PX)
  const y = (v: number) => PAD.top + plotH - (v / max) * plotH
  const labelEvery = Math.max(1, Math.ceil(points.length / MAX_X_LABELS))

  return (
    <div ref={wrap} className="relative">
      <svg width={width} height={HEIGHT} role="img" aria-label={ariaLabel} className="block max-w-full">
        {Array.from({ length: Y_TICKS + 1 }, (_, i) => {
          const v = (max / Y_TICKS) * i
          return (
            <g key={i}>
              <line x1={PAD.left} x2={width - PAD.right} y1={y(v)} y2={y(v)} stroke="var(--line-soft)" />
              <text x={PAD.left - 6} y={y(v) + 3} textAnchor="end" fontSize={10} fill="var(--text-3)">
                {format(v)}
              </text>
            </g>
          )
        })}
        {points.map((p, i) => {
          const x = PAD.left + i * slot + GAP_PX / 2
          let base = 0
          const visible = series.filter((s) => (p.values[s.key] ?? 0) > 0)
          return (
            <g key={i} opacity={hover == null || hover === i ? 1 : 0.55}>
              {visible.map((s, j) => {
                const v = p.values[s.key] ?? 0
                const top = y(base + v)
                const h = Math.max(MIN_SEGMENT_PX, y(base) - top - (j > 0 ? GAP_PX : 0))
                base += v
                const isTop = j === visible.length - 1
                return (
                  <rect
                    key={s.key}
                    x={x}
                    y={top}
                    width={barW}
                    height={h}
                    rx={isTop ? Math.min(RADIUS, barW / 2) : 0}
                    fill={s.color}
                  />
                )
              })}
              {i % labelEvery === 0 && (
                <text x={x + barW / 2} y={HEIGHT - 6} textAnchor="middle" fontSize={10} fill="var(--text-3)">
                  {p.label}
                </text>
              )}
              {/* Hit target covers the whole column, not just the bar. */}
              <rect
                x={PAD.left + i * slot}
                y={PAD.top}
                width={slot}
                height={plotH}
                fill="transparent"
                onMouseEnter={() => setHover(i)}
                onMouseLeave={() => setHover(null)}
              />
            </g>
          )
        })}
      </svg>
      {hover != null && points[hover] && (
        <div
          className="pointer-events-none absolute top-0 z-10 rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs shadow-panel"
          style={{
            left: Math.min(width - 160, Math.max(0, PAD.left + hover * slot + slot / 2 - 80)),
          }}
        >
          <div className="mb-1 font-medium text-text">{points[hover].label}</div>
          {series.map((s) => (
            <div key={s.key} className="flex items-center gap-2 whitespace-nowrap">
              <span className="size-2 rounded-sm" style={{ background: s.color }} />
              <span className="text-text-2">{s.label}</span>
              <span className="tabular ml-auto pl-3 text-text">{format(points[hover].values[s.key] ?? 0)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export function Legend({ series }: { series: BarSeries[] }) {
  return (
    <div className="flex items-center gap-3 text-xs text-text-3">
      {series.map((s) => (
        <span key={s.key} className="inline-flex items-center gap-1.5">
          <span className="size-2 rounded-sm" style={{ background: s.color }} />
          {s.label}
        </span>
      ))}
    </div>
  )
}

export interface LineSeries {
  key: string
  label: string
  color: string
  /** Optional secondary key drawn as a dashed peak line in the same color. */
  peakKey?: string
  peakLabel?: string
}

export interface LinePoint {
  label: string
  /** Null/undefined values indicate a gap (no telemetry samples in that bucket). */
  values: Record<string, number | null | undefined>
}

const LINE_HEIGHT = 160
const LINE_PAD = { top: 12, right: 10, bottom: 20, left: 48 }

/**
 * Multi-series time-series line chart with gap handling, optional dashed peak overlay,
 * single-point dots, and column hover tooltip.
 */
export function LineChart({
  points,
  series,
  format,
  ariaLabel,
  yMax,
  yMinMax = 1,
  fillArea = false,
}: {
  points: LinePoint[]
  series: LineSeries[]
  format: (v: number) => string
  ariaLabel: string
  /** Fixed axis ceiling (e.g. 100 for percentages); computed with `niceMax` when omitted. */
  yMax?: number
  yMinMax?: number
  fillArea?: boolean
}) {
  const wrap = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(600)
  const [hover, setHover] = useState<number | null>(null)
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => setWidth(Math.max(200, entry.contentRect.width)))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  let observedMax = yMinMax
  for (const p of points) {
    for (const s of series) {
      const v = p.values[s.key]
      if (v != null && v > observedMax) observedMax = v
      if (s.peakKey) {
        const pv = p.values[s.peakKey]
        if (pv != null && pv > observedMax) observedMax = pv
      }
    }
  }
  const max = yMax ?? niceMax(observedMax)
  const yTicks = yMax === 100 ? 4 : Y_TICKS
  const plotW = width - LINE_PAD.left - LINE_PAD.right
  const plotH = LINE_HEIGHT - LINE_PAD.top - LINE_PAD.bottom
  const count = Math.max(1, points.length)
  const slot = plotW / count
  const xAt = (i: number) => LINE_PAD.left + i * slot + slot / 2
  const yAt = (v: number) => LINE_PAD.top + plotH - (Math.min(max, Math.max(0, v)) / max) * plotH
  const baseY = LINE_PAD.top + plotH
  const labelEvery = Math.max(1, Math.ceil(points.length / MAX_X_LABELS))

  const buildSegments = (key: string): { i: number; x: number; y: number }[][] => {
    const segs: { i: number; x: number; y: number }[][] = []
    let cur: { i: number; x: number; y: number }[] = []
    points.forEach((p, i) => {
      const v = p.values[key]
      if (v != null && Number.isFinite(v)) {
        cur.push({ i, x: xAt(i), y: yAt(v) })
      } else if (cur.length > 0) {
        segs.push(cur)
        cur = []
      }
    })
    if (cur.length > 0) segs.push(cur)
    return segs
  }

  return (
    <div ref={wrap} className="relative">
      <svg width={width} height={LINE_HEIGHT} role="img" aria-label={ariaLabel} className="block max-w-full">
        {Array.from({ length: yTicks + 1 }, (_, i) => {
          const v = (max / yTicks) * i
          return (
            <g key={i}>
              <line x1={LINE_PAD.left} x2={width - LINE_PAD.right} y1={yAt(v)} y2={yAt(v)} stroke="var(--line-soft)" />
              <text x={LINE_PAD.left - 6} y={yAt(v) + 3} textAnchor="end" fontSize={10} fill="var(--text-3)">
                {format(v)}
              </text>
            </g>
          )
        })}

        {hover != null && (
          <line
            x1={xAt(hover)}
            x2={xAt(hover)}
            y1={LINE_PAD.top}
            y2={baseY}
            stroke="var(--line-strong)"
            strokeDasharray="2 2"
          />
        )}

        {series.map((s) => {
          const segs = buildSegments(s.key)
          const peakSegs = s.peakKey ? buildSegments(s.peakKey) : []
          return (
            <g key={s.key}>
              {fillArea &&
                segs.map((seg, idx) =>
                  seg.length >= 2 ? (
                    <path
                      key={`area-${idx}`}
                      d={`M${seg[0].x},${baseY} ${seg.map((pt) => `L${pt.x},${pt.y}`).join(' ')} L${seg[seg.length - 1].x},${baseY} Z`}
                      fill={s.color}
                      fillOpacity={0.12}
                    />
                  ) : null,
                )}
              {peakSegs.map((seg, idx) =>
                seg.length >= 2 ? (
                  <path
                    key={`peak-${idx}`}
                    d={`M${seg.map((pt) => `${pt.x},${pt.y}`).join(' L')}`}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={1.25}
                    strokeOpacity={0.55}
                    strokeDasharray="3 3"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                ) : (
                  <circle
                    key={`peak-dot-${idx}`}
                    cx={seg[0].x}
                    cy={seg[0].y}
                    r={2.5}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={1.25}
                    strokeOpacity={0.75}
                  />
                ),
              )}
              {segs.map((seg, idx) =>
                seg.length >= 2 ? (
                  <path
                    key={`line-${idx}`}
                    d={`M${seg.map((pt) => `${pt.x},${pt.y}`).join(' L')}`}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={2}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                ) : (
                  <circle key={`dot-${idx}`} cx={seg[0].x} cy={seg[0].y} r={3.25} fill={s.color} />
                ),
              )}
              {hover != null &&
                points[hover]?.values[s.key] != null && (
                  <circle
                    cx={xAt(hover)}
                    cy={yAt(points[hover].values[s.key] as number)}
                    r={3.5}
                    fill={s.color}
                    stroke="var(--surface)"
                    strokeWidth={1.5}
                  />
                )}
            </g>
          )
        })}

        {points.map((p, i) => (
          <g key={i}>
            {i % labelEvery === 0 && (
              <text x={xAt(i)} y={LINE_HEIGHT - 6} textAnchor="middle" fontSize={10} fill="var(--text-3)">
                {p.label}
              </text>
            )}
            <rect
              x={LINE_PAD.left + i * slot}
              y={LINE_PAD.top}
              width={slot}
              height={plotH}
              fill="transparent"
              onMouseEnter={() => setHover(i)}
              onMouseLeave={() => setHover(null)}
            />
          </g>
        ))}
      </svg>
      {hover != null &&
        points[hover] &&
        series.some((s) => points[hover].values[s.key] != null || (s.peakKey && points[hover].values[s.peakKey] != null)) && (
          <div
            className="pointer-events-none absolute top-0 z-10 rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs shadow-panel"
            style={{
              left: Math.min(width - 190, Math.max(0, xAt(hover) - 95)),
            }}
          >
            <div className="mb-1 font-medium text-text">{points[hover].label}</div>
            {series.map((s) => {
              const v = points[hover].values[s.key]
              const pv = s.peakKey ? points[hover].values[s.peakKey] : null
              if (v == null && pv == null) return null
              return (
                <div key={s.key} className="flex items-center gap-2 whitespace-nowrap">
                  <span className="size-2 rounded-sm" style={{ background: s.color }} />
                  <span className="max-w-[9rem] truncate text-text-2">{s.label}</span>
                  <span className="tabular ml-auto pl-3 text-text">
                    {v != null ? format(v) : '–'}
                    {pv != null && s.peakLabel ? ` (${s.peakLabel.toLowerCase()} ${format(pv)})` : ''}
                  </span>
                </div>
              )
            })}
          </div>
        )}
    </div>
  )
}
