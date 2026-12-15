import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { Check, Copy, Loader2, X } from 'lucide-react'
import { t } from '../i18n'

export function cx(...parts: (string | false | null | undefined)[]) {
  return parts.filter(Boolean).join(' ')
}

export function Card({
  title,
  subtitle,
  actions,
  children,
  className,
  bodyClassName,
}: {
  title?: ReactNode
  subtitle?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
  bodyClassName?: string
}) {
  return (
    <section className={cx('flex min-w-0 flex-col rounded-[0.625rem] border border-line bg-surface', className)}>
      {(title || actions) && (
        <header className="flex min-h-12 flex-wrap items-center gap-3 border-b border-line-soft px-[1.125rem] py-2.5">
          <div className="flex min-w-0 flex-auto flex-wrap items-baseline gap-2">
            {title && <h2 className="break-words text-[0.9375rem] font-semibold text-text">{title}</h2>}
            {subtitle && <span className="text-xs text-text-3">{subtitle}</span>}
          </div>
          {actions && <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={cx('min-w-0 flex-1 p-[1.125rem]', bodyClassName)}>{children}</div>
    </section>
  )
}

type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger'

export function Button({
  children,
  onClick,
  variant = 'secondary',
  size = 'md',
  disabled,
  busy,
  icon,
  type = 'button',
  title,
  className,
}: {
  children?: ReactNode
  onClick?: () => void
  variant?: ButtonVariant
  size?: 'sm' | 'md'
  disabled?: boolean
  busy?: boolean
  icon?: ReactNode
  type?: 'button' | 'submit' | 'reset'
  title?: string
  className?: string
}) {
  const styles: Record<ButtonVariant, string> = {
    primary: 'bg-accent-fill text-on-accent hover:bg-accent-fill-hover border-transparent',
    secondary: 'bg-raised text-text border-line hover:bg-hover',
    ghost: 'bg-transparent text-text-2 border-transparent hover:bg-hover hover:text-text',
    danger: 'bg-red-soft text-red border-transparent hover:brightness-110',
  }
  return (
    <button
      type={type}
      title={title}
      onClick={onClick}
      disabled={disabled || busy}
      className={cx(
        'inline-flex shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-md border font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50',
        size === 'sm' ? 'h-[1.625rem] px-2.5 text-xs' : 'h-[1.875rem] px-3 text-[0.8125rem]',
        styles[variant],
        className,
      )}
    >
      {busy ? <Loader2 className="size-3.5 animate-spin" aria-hidden /> : icon}
      {children}
    </button>
  )
}

type Tone = 'neutral' | 'accent' | 'green' | 'amber' | 'red' | 'violet'

const toneClass: Record<Tone, string> = {
  neutral: 'bg-raised text-text-2 border-line',
  accent: 'bg-accent-soft text-accent border-transparent',
  green: 'bg-green-soft text-green border-transparent',
  amber: 'bg-amber-soft text-amber border-transparent',
  red: 'bg-red-soft text-red border-transparent',
  violet: 'bg-violet-soft text-violet border-transparent',
}

export function Badge({ tone = 'neutral', children, title }: { tone?: Tone; children: ReactNode; title?: string }) {
  return (
    <span
      title={title}
      className={cx(
        'inline-flex h-5 shrink-0 items-center gap-1 whitespace-nowrap rounded border px-1.5 text-[0.6875rem] font-semibold',
        toneClass[tone],
      )}
    >
      {children}
    </span>
  )
}

export function StatusDot({ tone }: { tone: Tone }) {
  const color: Record<Tone, string> = {
    neutral: 'bg-text-3',
    accent: 'bg-accent',
    green: 'bg-green',
    amber: 'bg-amber',
    red: 'bg-red',
    violet: 'bg-violet',
  }
  return <span aria-hidden className={cx('inline-block size-2 shrink-0 rounded-full', color[tone])} />
}

export function Toggle({
  checked,
  onChange,
  label,
  description,
  disabled,
}: {
  checked: boolean
  onChange: (v: boolean) => void
  label: ReactNode
  description?: ReactNode
  disabled?: boolean
}) {
  const id = useId()
  return (
    <div className="flex items-start gap-3">
      <button
        id={id}
        role="switch"
        type="button"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={cx(
          'relative mt-0.5 h-5 w-9 shrink-0 rounded-full border transition-colors disabled:opacity-50',
          checked ? 'border-transparent bg-accent-fill' : 'border-line-strong bg-input',
        )}
      >
        <span
          className={cx(
            'absolute top-1/2 size-3.5 -translate-y-1/2 rounded-full transition-all',
            checked ? 'left-[1.125rem] bg-on-accent' : 'left-[0.1875rem] bg-text-3',
          )}
        />
      </button>
      <label htmlFor={id} className="min-w-0 cursor-pointer">
        <span className="block text-[0.8125rem] text-text">{label}</span>
        {description && <span className="block text-xs text-text-3">{description}</span>}
      </label>
    </div>
  )
}

export function Segmented<T extends string | number>({
  value,
  options,
  onChange,
  disabled,
  ariaLabel,
}: {
  value: T
  options: { value: T; label: ReactNode }[]
  onChange: (v: T) => void
  disabled?: boolean
  ariaLabel?: string
}) {
  return (
    <div role="radiogroup" aria-label={ariaLabel} className="inline-flex max-w-full flex-wrap rounded-md border border-line bg-input p-0.5">
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          disabled={disabled}
          onClick={() => onChange(o.value)}
          className={cx(
            'h-[1.5rem] whitespace-nowrap rounded px-2.5 text-xs font-medium transition-colors disabled:opacity-50',
            o.value === value ? 'bg-raised text-text shadow-sm' : 'text-text-3 hover:text-text',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Field({
  label,
  hint,
  children,
  className,
}: {
  label: ReactNode
  hint?: ReactNode
  children: ReactNode
  className?: string
}) {
  return (
    <label className={cx('flex min-w-0 flex-col gap-1.5', className)}>
      <span className="text-xs font-medium text-text-2">{label}</span>
      {children}
      {hint && <span className="text-xs text-text-3">{hint}</span>}
    </label>
  )
}

export const inputClass =
  'h-[1.875rem] min-w-0 rounded-md border border-line bg-input px-2.5 text-[0.8125rem] text-text placeholder:text-text-4 focus:border-accent focus:outline-none disabled:opacity-60'

/** Inputs fill their container unless the caller sets an explicit width class. */
function widthOf(className?: string) {
  return className && /(^|\s)w-/.test(className) ? '' : 'w-full'
}

export function TextInput(props: React.InputHTMLAttributes<HTMLInputElement>) {
  return <input {...props} className={cx(inputClass, widthOf(props.className), props.className)} />
}

export function Select<T extends string>({
  value,
  onChange,
  options,
  className,
  ariaLabel,
  disabled,
}: {
  value: T
  onChange: (v: T) => void
  options: { value: T; label: string }[]
  className?: string
  ariaLabel?: string
  disabled?: boolean
}) {
  return (
    <select
      aria-label={ariaLabel}
      disabled={disabled}
      value={value}
      onChange={(e) => onChange(e.target.value as T)}
      className={cx(inputClass, widthOf(className), 'cursor-pointer pr-7', className)}
    >
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  )
}

/// Integer input that commits on blur/Enter and clamps to [min, max].
export function NumberInput({
  value,
  onChange,
  min,
  max,
  step = 1,
  className,
  ariaLabel,
  disabled,
}: {
  value: number
  onChange: (v: number) => void
  min?: number
  max?: number
  step?: number
  className?: string
  ariaLabel?: string
  disabled?: boolean
}) {
  const [draft, setDraft] = useState(String(value))
  useEffect(() => setDraft(String(value)), [value])
  const commit = () => {
    let n = Number(draft)
    if (!Number.isFinite(n)) n = value
    if (min !== undefined) n = Math.max(min, n)
    if (max !== undefined) n = Math.min(max, n)
    setDraft(String(n))
    if (n !== value) onChange(n)
  }
  return (
    <input
      aria-label={ariaLabel}
      inputMode="numeric"
      disabled={disabled}
      value={draft}
      step={step}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === 'Enter' && commit()}
      className={cx(inputClass, widthOf(className), 'tabular font-mono', className)}
    />
  )
}

export function Meter({
  value,
  max,
  tone = 'accent',
  className,
  label,
}: {
  value: number
  max: number
  tone?: Tone
  className?: string
  label?: string
}) {
  const pct = max > 0 ? Math.min(100, Math.max(0, (value / max) * 100)) : 0
  const color: Record<Tone, string> = {
    neutral: 'bg-text-3',
    accent: 'bg-accent-fill',
    green: 'bg-green',
    amber: 'bg-amber',
    red: 'bg-red',
    violet: 'bg-violet',
  }
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuenow={Math.round(pct)}
      aria-valuemin={0}
      aria-valuemax={100}
      className={cx('h-1.5 w-full overflow-hidden rounded-full bg-raised', className)}
    >
      <div className={cx('h-full rounded-full transition-[width] duration-500', color[tone])} style={{ width: `${pct}%` }} />
    </div>
  )
}

export function CopyButton({ value, label }: { value: string; label?: string }) {
  const [copied, setCopied] = useState(false)
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(timer.current), [])
  return (
    <Button
      size="sm"
      variant="secondary"
      icon={copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
      onClick={() => {
        void navigator.clipboard?.writeText(value).then(() => {
          setCopied(true)
          window.clearTimeout(timer.current)
          timer.current = window.setTimeout(() => setCopied(false), 1500)
        })
      }}
    >
      {copied ? t('common.copied') : (label ?? t('common.copy'))}
    </Button>
  )
}

export function Modal({
  title,
  onClose,
  children,
  footer,
  width = 'max-w-lg',
}: {
  title: ReactNode
  onClose: () => void
  children: ReactNode
  footer?: ReactNode
  width?: string
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div role="dialog" aria-modal className={cx('w-full rounded-[0.625rem] border border-line bg-surface shadow-panel', width)}>
        <header className="flex items-center gap-3 border-b border-line-soft px-[1.125rem] py-3">
          <h2 className="flex-1 text-[0.9375rem] font-semibold">{title}</h2>
          <button aria-label={t('common.close')} onClick={onClose} className="rounded p-1 text-text-3 hover:bg-hover hover:text-text">
            <X className="size-4" />
          </button>
        </header>
        <div className="max-h-[70vh] overflow-y-auto p-[1.125rem]">{children}</div>
        {footer && <footer className="flex justify-end gap-2 border-t border-line-soft px-[1.125rem] py-3">{footer}</footer>}
      </div>
    </div>
  )
}

export function EmptyState({ icon, title, children }: { icon?: ReactNode; title: ReactNode; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-10 text-center">
      {icon && <div className="text-text-4">{icon}</div>}
      <p className="text-[0.8125rem] font-medium text-text-2">{title}</p>
      {children && <div className="max-w-md text-xs text-text-3">{children}</div>}
    </div>
  )
}

export function Stat({ label, value, unit, hint }: { label: ReactNode; value: ReactNode; unit?: ReactNode; hint?: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="truncate text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">{label}</div>
      <div className="mt-1 flex items-baseline gap-1.5">
        <span className="tabular text-[1.375rem] leading-none font-semibold text-text">{value}</span>
        {unit && <span className="truncate text-xs text-text-3">{unit}</span>}
      </div>
      {hint && <div className="mt-1 truncate text-xs text-text-3">{hint}</div>}
    </div>
  )
}

export function Overline({ children }: { children: ReactNode }) {
  return <div className="text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">{children}</div>
}

export function ErrorNote({ children }: { children: ReactNode }) {
  return <div className="rounded-md border border-transparent bg-red-soft px-3 py-2 text-xs text-red">{children}</div>
}

export function InfoNote({ children, tone = 'accent' }: { children: ReactNode; tone?: 'accent' | 'amber' }) {
  return (
    <div className={cx('rounded-md px-3 py-2 text-xs', tone === 'accent' ? 'bg-accent-soft text-text-2' : 'bg-amber-soft text-amber')}>
      {children}
    </div>
  )
}
