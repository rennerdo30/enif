import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Trash2 } from 'lucide-react'
import { api } from '../api'
import { Legend, StackedBars, type BarSeries } from '../components/bars'
import { Badge, Button, Card, EmptyState, ErrorNote, Segmented, Stat, StatusDot } from '../components/ui'
import {
  formatBucket,
  formatCompact,
  formatCost,
  formatDuration,
  formatNumber,
  formatPercent,
  formatTime,
  t,
} from '../i18n'
import { errorMessage, queryClient, run, useCan } from '../state'
import type { StatsBreakdown, StatsRange, StatsReport } from '../types'

const RANGES: StatsRange[] = ['24h', '7d', '30d', '90d']
const REFRESH_MS = 15_000
const ERROR_RATE_WARN = 0.05
/** A client this rarely served from the prompt cache likely changes the start of every prompt. */
const CACHE_HIT_WARN = 0.1
/** Requests before a low cache hit rate counts as a pattern, not a cold start. */
const CACHE_WARN_MIN_REQUESTS = 20
const ROWS_PER_TABLE = 8

/** Last path segment of a model id (`org/repo/file` → `file`); the full id shows on hover. */
function shortModel(id: string): string {
  return id.split('/').pop() || id
}

const REQUEST_SERIES: BarSeries[] = [
  { key: 'ok', label: t('stats.succeeded'), color: 'var(--accent)' },
  { key: 'failed', label: t('stats.failed'), color: 'var(--red)' },
]
const TOKEN_SERIES: BarSeries[] = [
  { key: 'input', label: t('stats.input'), color: 'var(--slot-1)' },
  { key: 'output', label: t('stats.output'), color: 'var(--slot-2)' },
]

export function StatsView() {
  const [range, setRange] = useState<StatsRange>('24h')
  const isAdmin = useCan('admin')
  const key = ['stats', range] as const
  const stats = useQuery({
    queryKey: key,
    queryFn: () => api.get<StatsReport>(`/api/stats?range=${range}`),
    refetchInterval: REFRESH_MS,
  })
  const clear = () =>
    window.confirm(t('stats.confirmClear')) &&
    run(async () => {
      await api.del('/api/stats')
      await queryClient.invalidateQueries({ queryKey: ['stats'] })
    }, t('stats.cleared'))

  return (
    <div className="mx-auto flex max-w-[75rem] flex-col gap-[0.875rem]">
      <div className="flex flex-wrap items-center gap-3">
        <div className="mr-auto">
          <h1 className="text-2xl font-semibold">{t('stats.title')}</h1>
          <p className="text-[0.8125rem] text-text-3">{t('stats.subtitle')}</p>
        </div>
        <Segmented
          ariaLabel={t('stats.range')}
          value={range}
          onChange={setRange}
          options={RANGES.map((r) => ({ value: r, label: t(`stats.range.${r}`) }))}
        />
        {isAdmin && (
          <Button size="sm" variant="ghost" icon={<Trash2 className="size-3.5" />} onClick={clear}>
            {t('stats.clear')}
          </Button>
        )}
      </div>

      {stats.isError && <ErrorNote>{errorMessage(stats.error)}</ErrorNote>}
      {stats.data && <Report report={stats.data} />}
    </div>
  )
}

function Report({ report }: { report: StatsReport }) {
  const tt = report.totals
  if (tt.requests === 0) {
    return (
      <Card>
        <EmptyState title={t('stats.empty')}>{t('stats.emptyHint')}</EmptyState>
      </Card>
    )
  }
  const points = report.series.map((p) => ({
    label: formatBucket(p.start, report.step_hours),
    values: { ok: p.requests - p.errors, failed: p.errors, input: p.prompt_tokens, output: p.completion_tokens },
  }))
  return (
    <>
      <Card>
        <div className="grid grid-cols-2 gap-x-8 gap-y-4 sm:grid-cols-3 lg:grid-cols-6">
          <Stat
            label={t('stats.requests')}
            value={formatCompact(tt.requests)}
            hint={
              <span className={tt.error_rate > ERROR_RATE_WARN ? 'text-red' : undefined}>
                {t('stats.failedShare', { share: formatPercent(tt.error_rate) })}
              </span>
            }
          />
          <Stat
            label={t('stats.tokens')}
            value={formatCompact(tt.prompt_tokens + tt.completion_tokens)}
            hint={t('stats.inOut', { input: formatCompact(tt.prompt_tokens), output: formatCompact(tt.completion_tokens) })}
          />
          <Stat
            label={t('stats.cacheHits')}
            value={tt.cache_hit_rate != null ? formatPercent(tt.cache_hit_rate) : '–'}
            hint={tt.cached_tokens > 0 ? t('stats.cachedTokens', { tokens: formatCompact(tt.cached_tokens) }) : t('stats.noCacheData')}
          />
          <Stat
            label={t('stats.latency')}
            value={tt.latency_p50_ms != null ? formatDuration(tt.latency_p50_ms) : '–'}
            hint={tt.latency_p95_ms != null ? t('stats.p95', { value: formatDuration(tt.latency_p95_ms) }) : undefined}
          />
          <Stat
            label={t('stats.firstToken')}
            value={tt.ttft_p50_ms != null ? formatDuration(tt.ttft_p50_ms) : '–'}
            hint={tt.ttft_p95_ms != null ? t('stats.p95', { value: formatDuration(tt.ttft_p95_ms) }) : undefined}
          />
          <Stat
            label={t('stats.speed')}
            value={tt.avg_tokens_per_sec != null ? formatNumber(tt.avg_tokens_per_sec, 1) : '–'}
            unit={tt.avg_tokens_per_sec != null ? t('units.tps') : undefined}
            hint={
              tt.avg_prefill_tokens_per_sec != null
                ? t('stats.prefill', { value: formatNumber(tt.avg_prefill_tokens_per_sec, 0) })
                : undefined
            }
          />
        </div>
        {(tt.cost_usd > 0 || tt.queued_requests > 0) && (
          <div className="mt-4 flex flex-wrap gap-x-6 gap-y-1 border-t border-line-soft pt-3 text-xs text-text-3">
            {tt.cost_usd > 0 && (
              <span>
                {t('stats.cost')} <span className="tabular text-text">{formatCost(tt.cost_usd)}</span>
              </span>
            )}
            {tt.queued_requests > 0 && (
              <span>
                {t('stats.queued', { count: tt.queued_requests })}{' '}
                {tt.avg_queue_ms != null && (
                  <span className="text-text">{t('stats.avgWait', { value: formatDuration(tt.avg_queue_ms) })}</span>
                )}
              </span>
            )}
          </div>
        )}
      </Card>

      <div className="grid gap-[0.875rem] lg:grid-cols-2">
        <Card title={t('stats.requestsOverTime')} actions={<Legend series={REQUEST_SERIES} />}>
          <StackedBars points={points} series={REQUEST_SERIES} format={formatCompact} ariaLabel={t('stats.requestsOverTime')} />
        </Card>
        <Card title={t('stats.tokensOverTime')} actions={<Legend series={TOKEN_SERIES} />}>
          <StackedBars points={points} series={TOKEN_SERIES} format={formatCompact} ariaLabel={t('stats.tokensOverTime')} />
        </Card>
      </div>

      <div className="grid gap-[0.875rem] lg:grid-cols-2">
        <BreakdownCard title={t('stats.byModel')} rows={report.by_model} labelOf={shortModel} />
        <BreakdownCard title={t('stats.byClient')} rows={report.by_client} flagLowCache />
        <BreakdownCard title={t('stats.byRoute')} rows={report.by_route} labelOf={(k) => (k === 'local' ? t('stats.thisServer') : k)} />
        {report.by_preset.length > 0 ? (
          <BreakdownCard title={t('stats.byPreset')} rows={report.by_preset} />
        ) : (
          <BreakdownCard title={t('stats.byEndpoint')} rows={report.by_endpoint} mono />
        )}
      </div>

      <FailuresCard report={report} />
    </>
  )
}

function BreakdownCard({
  title,
  rows,
  labelOf = (k) => k,
  mono,
  flagLowCache,
}: {
  title: string
  rows: StatsBreakdown[]
  labelOf?: (key: string) => string
  mono?: boolean
  /** Mark rows whose prompts rarely come from the cache (useful per client). */
  flagLowCache?: boolean
}) {
  const showCost = rows.some((r) => r.cost_usd > 0)
  const showCache = rows.some((r) => r.cache_hit_rate != null)
  return (
    <Card title={title} bodyClassName="p-0">
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs whitespace-nowrap">
          <thead className="text-[0.6562rem] tracking-wider text-text-3 uppercase">
            <tr className="border-b border-line-soft">
              <th className="px-[1.125rem] py-2 font-semibold">{t('stats.colName')}</th>
              <th className="px-2 py-2 text-right font-semibold">{t('stats.colRequests')}</th>
              <th className="px-2 py-2 text-right font-semibold">{t('stats.colTokens')}</th>
              {showCache && <th className="px-2 py-2 text-right font-semibold">{t('stats.colCache')}</th>}
              <th className="px-2 py-2 text-right font-semibold">{t('stats.colP95')}</th>
              <th className={`py-2 text-right font-semibold ${showCost ? 'px-2' : 'pr-[1.125rem] pl-2'}`}>{t('stats.colFailed')}</th>
              {showCost && <th className="py-2 pr-[1.125rem] pl-2 text-right font-semibold">{t('stats.colCost')}</th>}
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, ROWS_PER_TABLE).map((r) => (
              <tr key={r.key} className="border-b border-line-soft last:border-0">
                <td className={`w-full max-w-0 truncate px-[1.125rem] py-2 text-text ${mono ? 'font-mono' : ''}`} title={r.key}>
                  {labelOf(r.key)}
                </td>
                <td className="tabular px-2 py-2 text-right text-text">{formatNumber(r.requests, 0)}</td>
                <td className="tabular px-2 py-2 text-right text-text-2">{formatCompact(r.prompt_tokens + r.completion_tokens)}</td>
                {showCache &&
                  (flagLowCache && r.cache_hit_rate != null && r.cache_hit_rate < CACHE_HIT_WARN && r.requests >= CACHE_WARN_MIN_REQUESTS ? (
                    <td className="tabular cursor-help px-2 py-2 text-right text-amber" title={t('stats.lowCacheHint')}>
                      {formatPercent(r.cache_hit_rate)}
                    </td>
                  ) : (
                    <td className="tabular px-2 py-2 text-right text-text-2">
                      {r.cache_hit_rate != null ? formatPercent(r.cache_hit_rate) : '–'}
                    </td>
                  ))}
                <td className="tabular px-2 py-2 text-right text-text-2">
                  {r.latency_p95_ms != null ? formatDuration(r.latency_p95_ms) : '–'}
                </td>
                <td
                  className={`tabular py-2 text-right ${showCost ? 'px-2' : 'pr-[1.125rem] pl-2'} ${r.error_rate > ERROR_RATE_WARN ? 'text-red' : 'text-text-3'}`}
                >
                  {r.errors > 0 ? formatPercent(r.error_rate) : '–'}
                </td>
                {showCost && (
                  <td className="tabular py-2 pr-[1.125rem] pl-2 text-right text-text-2">{r.cost_usd > 0 ? formatCost(r.cost_usd) : '–'}</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

function FailuresCard({ report }: { report: StatsReport }) {
  const codes = report.by_status.filter((s) => Number(s.key) >= 400)
  return (
    <Card
      title={t('stats.failures')}
      subtitle={report.failures.length === 0 ? t('stats.noFailures') : undefined}
      bodyClassName="p-0"
      actions={
        codes.length > 0 ? (
          <div className="flex gap-1">
            {codes.map((c) => (
              <Badge key={c.key} tone={c.key === '429' || c.key === '503' ? 'amber' : 'red'}>
                {c.key} × {formatNumber(c.requests, 0)}
              </Badge>
            ))}
          </div>
        ) : undefined
      }
    >
      {report.failures.length > 0 && (
        <div className="max-h-[20rem] overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-surface text-[0.6562rem] tracking-wider text-text-3 uppercase">
              <tr>
                <th className="px-[1.125rem] py-2 font-semibold">{t('requests.time')}</th>
                <th className="px-2 py-2 font-semibold">{t('requests.status')}</th>
                <th className="px-2 py-2 font-semibold">{t('requests.model')}</th>
                <th className="px-2 py-2 font-semibold">{t('stats.colClient')}</th>
                <th className="px-2 py-2 pr-[1.125rem] font-semibold">{t('stats.colError')}</th>
              </tr>
            </thead>
            <tbody>
              {report.failures.map((f, i) => (
                <tr key={`${f.timestamp}-${i}`} className="border-t border-line-soft align-top">
                  <td className="tabular px-[1.125rem] py-2 font-mono whitespace-nowrap text-text-2">{formatTime(f.timestamp)}</td>
                  <td className="px-2 py-2 whitespace-nowrap">
                    <span className="inline-flex items-center gap-1.5">
                      <StatusDot tone={f.status === 429 || f.status === 503 ? 'amber' : 'red'} />
                      <span className="tabular font-mono">{f.status}</span>
                    </span>
                  </td>
                  <td className="max-w-[13.75rem] truncate px-2 py-2 text-text-2" title={f.model}>
                    {shortModel(f.model)}
                  </td>
                  <td className="px-2 py-2 whitespace-nowrap text-text-2">{f.client}</td>
                  <td className="px-2 py-2 pr-[1.125rem] text-text">{f.error}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  )
}
