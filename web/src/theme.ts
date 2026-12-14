import { useSyncExternalStore } from 'react'

export type ThemeChoice = 'system' | 'dark' | 'light'

const STORAGE_KEY = 'enif.theme'
const listeners = new Set<() => void>()
const media = window.matchMedia('(prefers-color-scheme: light)')

function stored(): ThemeChoice {
  const v = window.localStorage.getItem(STORAGE_KEY)
  return v === 'dark' || v === 'light' ? v : 'system'
}

export function effectiveTheme(choice: ThemeChoice = stored()): 'dark' | 'light' {
  if (choice !== 'system') return choice
  return media.matches ? 'light' : 'dark'
}

export function applyTheme() {
  document.documentElement.dataset.theme = effectiveTheme()
}

export function setTheme(choice: ThemeChoice) {
  if (choice === 'system') window.localStorage.removeItem(STORAGE_KEY)
  else window.localStorage.setItem(STORAGE_KEY, choice)
  applyTheme()
  listeners.forEach((l) => l())
}

media.addEventListener('change', () => {
  applyTheme()
  listeners.forEach((l) => l())
})

export function useTheme(): 'dark' | 'light' {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    () => effectiveTheme(),
  )
}
