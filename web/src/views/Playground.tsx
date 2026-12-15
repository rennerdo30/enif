import { useRef, useState } from 'react'
import { Eraser, Send, Square } from 'lucide-react'
import { Button, Card, EmptyState, Field, InfoNote, NumberInput, Select, cx, inputClass } from '../components/ui'
import { formatNumber, t } from '../i18n'
import { getCsrfToken } from '../api'
import { useAppData, useCan } from '../state'

interface Message {
  role: 'user' | 'assistant'
  content: string
}

const DEFAULT_MAX_TOKENS = 1024
const DEFAULT_TEMPERATURE = 0.7

export function PlaygroundView() {
  const { snapshot } = useAppData()
  const canInfer = useCan('operator')
  const ready = snapshot.slots.filter((s) => s.status === 'ready').map((s) => s.model_id)
  const options = [...new Set([...ready, ...snapshot.models.map((m) => m.id)])]
  const [model, setModel] = useState('')
  const chosen = model && options.includes(model) ? model : (options[0] ?? '')
  const [system, setSystem] = useState('')
  const [input, setInput] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [temperature, setTemperature] = useState(DEFAULT_TEMPERATURE)
  const [maxTokens, setMaxTokens] = useState(DEFAULT_MAX_TOKENS)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [stats, setStats] = useState<{ ttft: number | null; tps: number | null } | null>(null)
  const abort = useRef<AbortController | null>(null)

  const send = async () => {
    const text = input.trim()
    if (!text || !chosen) return
    const history: Message[] = [...messages, { role: 'user', content: text }]
    setMessages([...history, { role: 'assistant', content: '' }])
    setInput('')
    setBusy(true)
    setError(null)
    setStats(null)
    const controller = new AbortController()
    abort.current = controller
    const started = performance.now()
    let firstToken: number | null = null
    let tokens: number | undefined
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      const csrf = getCsrfToken()
      if (csrf) headers['X-CSRF-Token'] = csrf
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers,
        credentials: 'same-origin',
        signal: controller.signal,
        body: JSON.stringify({
          model: chosen,
          stream: true,
          temperature,
          max_tokens: maxTokens,
          messages: [...(system.trim() ? [{ role: 'system', content: system }] : []), ...history],
        }),
      })
      if (!res.ok || !res.body) {
        const body = await res.text()
        let message = body
        try {
          message = (JSON.parse(body) as { error?: { message?: string } }).error?.message ?? body
        } catch {
          /* plain-text error */
        }
        throw new Error(`${res.status}: ${message}`)
      }
      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        let nl: number
        while ((nl = buffer.indexOf('\n')) >= 0) {
          const line = buffer.slice(0, nl).trim()
          buffer = buffer.slice(nl + 1)
          if (!line.startsWith('data:')) continue
          const data = line.slice(5).trim()
          if (data === '[DONE]') continue
          try {
            const frame = JSON.parse(data)
            if (frame.error) throw new Error(frame.error.message ?? String(frame.error))
            tokens = frame.usage?.completion_tokens ?? frame.timings?.predicted_n ?? tokens
            const delta = frame.choices?.[0]?.delta?.content
            if (delta) {
              firstToken ??= performance.now()
              setMessages((m) => {
                const copy = [...m]
                const last = copy[copy.length - 1]
                copy[copy.length - 1] = { ...last, content: last.content + delta }
                return copy
              })
            }
          } catch (err) {
            if (!(err instanceof SyntaxError)) throw err
          }
        }
      }
      const end = performance.now()
      setStats({
        ttft: firstToken != null ? firstToken - started : null,
        tps: firstToken != null && tokens ? tokens / Math.max(0.001, (end - firstToken) / 1000) : null,
      })
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
      abort.current = null
    }
  }

  return (
    <div className="mx-auto flex h-full max-w-[75rem] flex-col gap-[0.875rem]">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="text-2xl font-semibold">{t('nav.playground')}</h1>
        <span className="text-xs text-text-3">{t('playground.subtitle')}</span>
      </div>
      {!canInfer && <InfoNote tone="amber">{t('playground.viewerNote')}</InfoNote>}
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-[0.875rem] lg:grid-cols-[minmax(0,1fr)_22rem]">
        <Card
          className="min-h-[26.25rem]"
          bodyClassName="flex min-h-0 flex-col p-0"
          title={t('playground.chat')}
          actions={
            <Button size="sm" variant="ghost" icon={<Eraser className="size-3.5" />} onClick={() => setMessages([])} disabled={busy || messages.length === 0}>
              {t('playground.clear')}
            </Button>
          }
        >
          <div className="min-h-0 flex-1 overflow-y-auto px-[1.125rem] py-4">
            {messages.length === 0 ? (
              <EmptyState title={t('playground.empty')}>{t('playground.emptyHint')}</EmptyState>
            ) : (
              <div className="flex flex-col gap-3">
                {messages.map((m, i) => (
                  <div key={i} className={cx('max-w-[85%] rounded-lg px-3 py-2 text-[0.8125rem] whitespace-pre-wrap', m.role === 'user' ? 'self-end bg-accent-soft text-text' : 'self-start bg-raised text-text')}>
                    {m.content || (busy && i === messages.length - 1 ? '…' : '')}
                  </div>
                ))}
              </div>
            )}
            {error && <div className="mt-3 rounded-md bg-red-soft px-3 py-2 text-xs text-red">{error}</div>}
          </div>
          <div className="flex items-end gap-2 border-t border-line-soft p-3">
            <textarea
              aria-label={t('playground.message')}
              placeholder={t('playground.placeholder')}
              value={input}
              disabled={!canInfer}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  void send()
                }
              }}
              rows={2}
              className={cx(inputClass, 'h-auto min-h-[3.25rem] w-full resize-y py-2')}
            />
            {busy ? (
              <Button variant="secondary" icon={<Square className="size-3.5" />} onClick={() => abort.current?.abort()}>
                {t('playground.stop')}
              </Button>
            ) : (
              <Button variant="primary" icon={<Send className="size-3.5" />} onClick={send} disabled={!canInfer || !input.trim() || !chosen}>
                {t('playground.send')}
              </Button>
            )}
          </div>
        </Card>
        <Card title={t('playground.settings')}>
          <div className="flex flex-col gap-4">
            <Field label={t('requests.model')} hint={ready.includes(chosen) ? t('playground.loadedHint') : t('playground.jitHint')}>
              <Select
                ariaLabel={t('requests.model')}
                value={chosen}
                onChange={setModel}
                options={options.map((id) => ({ value: id, label: snapshot.models.find((m) => m.id === id)?.display_name ?? id }))}
              />
            </Field>
            <Field label={t('playground.system')}>
              <textarea value={system} onChange={(e) => setSystem(e.target.value)} rows={4} className={cx(inputClass, 'h-auto w-full resize-y py-2')} />
            </Field>
            <Field label={t('playground.temperature', { value: formatNumber(temperature, 2) })}>
              <input type="range" min={0} max={2} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} className="accent-[var(--accent-fill)]" />
            </Field>
            <Field label={t('playground.maxTokens')}>
              <NumberInput value={maxTokens} min={1} max={131072} onChange={setMaxTokens} />
            </Field>
            {stats && (
              <div className="grid grid-cols-2 gap-3 border-t border-line-soft pt-3 text-xs">
                <div>
                  <div className="text-text-3">{t('requests.ttft')}</div>
                  <div className="tabular text-[0.9375rem] font-semibold">{stats.ttft != null ? `${formatNumber(stats.ttft, 0)} ${t('units.ms')}` : '–'}</div>
                </div>
                <div>
                  <div className="text-text-3">{t('requests.speed')}</div>
                  <div className="tabular text-[0.9375rem] font-semibold">{stats.tps != null ? `${formatNumber(stats.tps, 1)} ${t('units.tps')}` : '–'}</div>
                </div>
              </div>
            )}
          </div>
        </Card>
      </div>
    </div>
  )
}
