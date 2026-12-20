import { useEffect, useSyncExternalStore } from 'react'
import { QueryClient, useQuery } from '@tanstack/react-query'
import { ApiError, api, setCsrfToken } from './api'
import { t } from './i18n'
import type { AuthStatus, ControlEvent, Role, Snapshot, StateResponse } from './types'

const MAX_RETRIES = 2
const EVENT_RECONNECT_MS = 3000
const TOAST_MS = 5000

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: (count, error) =>
        !(error instanceof ApiError && (error.status === 401 || error.status === 403)) && count < MAX_RETRIES,
    },
  },
})

export const AUTH_KEY = ['auth'] as const
export const STATE_KEY = ['state'] as const

export function useAuthStatus() {
  return useQuery({
    queryKey: AUTH_KEY,
    queryFn: async () => {
      const status = await api.get<AuthStatus>('/api/auth/status')
      setCsrfToken(status.me?.csrf_token)
      return status
    },
  })
}

export function useAppState(enabled: boolean) {
  return useQuery({
    queryKey: STATE_KEY,
    enabled,
    queryFn: async () => {
      const state = await api.get<StateResponse>('/api/state')
      setCsrfToken(state.me.csrf_token)
      return state
    },
  })
}

/** Current snapshot (only call below the authenticated shell, where it is loaded). */
export function useSnapshot(): Snapshot {
  const { data } = useAppState(true)
  if (!data) throw new Error('state not loaded')
  return data.snapshot
}

export function useAppData(): StateResponse {
  const { data } = useAppState(true)
  if (!data) throw new Error('state not loaded')
  return data
}

const RANK: Record<Role, number> = { viewer: 0, operator: 1, admin: 2 }

export function useCan(min: Role): boolean {
  const { data } = useAppState(true)
  const role = data?.me.role
  return role != null && RANK[role] >= RANK[min]
}

function patchSnapshot(patch: (s: Snapshot) => Snapshot) {
  queryClient.setQueryData<StateResponse>(STATE_KEY, (old) => (old ? { ...old, snapshot: patch(old.snapshot) } : old))
}

let lastConvertToast: string | null = null

function applyEvent(event: ControlEvent) {
  switch (event.type) {
    case 'gateway':
      return patchSnapshot((s) => ({ ...s, gateway: event.data }))
    case 'hardware':
      return patchSnapshot((s) => ({ ...s, hardware: event.data }))
    case 'runtime':
      return patchSnapshot((s) => ({ ...s, runtime: event.data }))
    case 'runtimes':
      return patchSnapshot((s) => ({ ...s, runtimes: event.data }))
    case 'runtime_install':
      return patchSnapshot((s) => ({ ...s, runtime_install: event.data }))
    case 'converter_tools':
      return patchSnapshot((s) => ({ ...s, converter_tools: event.data }))
    case 'converter_install':
      return patchSnapshot((s) => ({ ...s, converter_install: event.data }))
    case 'convert': {
      patchSnapshot((s) => ({ ...s, convert: event.data }))
      const job = event.data
      if (job.phase === 'done' || job.phase === 'failed') {
        const key = `${job.id}:${job.phase}`
        if (lastConvertToast !== key) {
          lastConvertToast = key
          if (job.phase === 'done') {
            toast(t('convert.toastDone', { target: job.target_label }))
          } else {
            toast(t('convert.toastFailed', { target: job.target_label, error: job.error ?? t('convert.phase.failed') }), true)
          }
        }
      }
      return
    }
    case 'models':
      return patchSnapshot((s) => ({ ...s, models: event.data }))
    case 'slots':
      return patchSnapshot((s) => ({ ...s, slots: event.data }))
    case 'scheduler':
      return patchSnapshot((s) => ({ ...s, scheduler: event.data }))
    case 'logs':
      return patchSnapshot((s) => ({ ...s, logs: event.data }))
    case 'downloads':
      return patchSnapshot((s) => ({ ...s, downloads: event.data }))
    case 'cluster':
      return patchSnapshot((s) => ({ ...s, cluster: event.data }))
    case 'config_changed':
      return void queryClient.invalidateQueries({ queryKey: STATE_KEY })
    case 'toast':
      return toast(event.data.message, event.data.is_error)
    case 'model_load_finished':
      return event.data.error
        ? toast(t('models.loadFailed', { model: event.data.model_id, error: event.data.error }), true)
        : toast(t('models.loaded', { model: event.data.model_id }))
  }
}

/** Keeps the cached snapshot live via the server-sent event stream. */
export function useLiveEvents(enabled: boolean) {
  useEffect(() => {
    if (!enabled) return
    let source: EventSource | null = null
    let retry: number | undefined
    let closed = false
    const connect = () => {
      source = new EventSource('/api/events')
      source.onmessage = (msg) => {
        try {
          applyEvent(JSON.parse(msg.data) as ControlEvent)
        } catch {
          /* ignore malformed frames */
        }
      }
      source.onerror = () => {
        source?.close()
        if (closed) return
        // Re-validate the session (it may have expired) and resync, then reconnect.
        void queryClient.invalidateQueries({ queryKey: AUTH_KEY })
        void queryClient.invalidateQueries({ queryKey: STATE_KEY })
        retry = window.setTimeout(connect, EVENT_RECONNECT_MS)
      }
    }
    connect()
    return () => {
      closed = true
      window.clearTimeout(retry)
      source?.close()
    }
  }, [enabled])
}

// ---------------------------------------------------------------------------
// Toasts
// ---------------------------------------------------------------------------

export interface ToastItem {
  id: number
  message: string
  isError: boolean
}

let toasts: ToastItem[] = []
let nextToastId = 1
const listeners = new Set<() => void>()

function emitToasts() {
  for (const l of listeners) l()
}

export function toast(message: string, isError = false) {
  const id = nextToastId++
  toasts = [...toasts.slice(-3), { id, message, isError }]
  emitToasts()
  window.setTimeout(() => dismissToast(id), TOAST_MS)
}

export function dismissToast(id: number) {
  toasts = toasts.filter((x) => x.id !== id)
  emitToasts()
}

export function useToasts(): ToastItem[] {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    () => toasts,
  )
}

/** Runs an API action and reports failures as an error toast. Returns whether it succeeded. */
export async function run(action: () => Promise<unknown>, success?: string): Promise<boolean> {
  try {
    await action()
    if (success) toast(success)
    return true
  } catch (err) {
    toast(errorMessage(err), true)
    return false
  }
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.status === 0 ? t('common.networkError') : err.message
  return err instanceof Error ? err.message : String(err)
}
