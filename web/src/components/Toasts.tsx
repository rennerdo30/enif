import { CircleAlert, CircleCheck, X } from 'lucide-react'
import { t } from '../i18n'
import { dismissToast, useToasts } from '../state'
import { cx } from './ui'

export function Toasts() {
  const toasts = useToasts()
  return (
    <div aria-live="polite" className="pointer-events-none fixed right-4 bottom-4 z-[60] flex w-[22.5rem] max-w-[calc(100vw-2rem)] flex-col gap-2">
      {toasts.map((item) => (
        <div
          key={item.id}
          role={item.isError ? 'alert' : 'status'}
          className={cx(
            'pointer-events-auto flex items-start gap-2.5 rounded-lg border bg-surface px-3 py-2.5 text-[0.8125rem] shadow-panel',
            item.isError ? 'border-red/40' : 'border-line',
          )}
        >
          {item.isError ? (
            <CircleAlert className="mt-0.5 size-4 shrink-0 text-red" aria-hidden />
          ) : (
            <CircleCheck className="mt-0.5 size-4 shrink-0 text-green" aria-hidden />
          )}
          <span className="min-w-0 flex-1 break-words text-text">{item.message}</span>
          <button aria-label={t('common.close')} onClick={() => dismissToast(item.id)} className="text-text-3 hover:text-text">
            <X className="size-3.5" />
          </button>
        </div>
      ))}
    </div>
  )
}
