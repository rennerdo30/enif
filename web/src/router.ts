import { useSyncExternalStore } from 'react'

export type Route = 'server' | 'stats' | 'cluster' | 'routing' | 'providers' | 'models' | 'presets' | 'hardware' | 'playground' | 'settings' | 'access' | 'login'

const ROUTES: Record<string, Route> = {
  '/': 'server',
  '/server': 'server',
  '/stats': 'stats',
  '/cluster': 'cluster',
  '/routing': 'routing',
  '/providers': 'providers',
  '/models': 'models',
  '/presets': 'presets',
  '/hardware': 'hardware',
  '/playground': 'playground',
  '/settings': 'settings',
  '/access': 'access',
  '/login': 'login',
}

const listeners = new Set<() => void>()
window.addEventListener('popstate', () => listeners.forEach((l) => l()))

export function navigate(path: string) {
  if (path === window.location.pathname + window.location.search) return
  window.history.pushState(null, '', path)
  listeners.forEach((l) => l())
}

export function usePath(): string {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    () => window.location.pathname,
  )
}

export function routeOf(path: string): Route {
  return ROUTES[path] ?? 'server'
}

export function searchParam(name: string): string | null {
  return new URLSearchParams(window.location.search).get(name)
}
