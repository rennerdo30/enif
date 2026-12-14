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

/** Text size on top of the automatic, window-width based scaling. */
export type TextSize = 'smaller' | 'default' | 'larger'

const TEXT_SIZE_KEY = 'enif.textSize'
const TEXT_SCALE: Record<TextSize, number> = { smaller: 0.9, default: 1, larger: 1.15 }
export const TEXT_SIZES: TextSize[] = ['smaller', 'default', 'larger']
const sizeListeners = new Set<() => void>()

function storedTextSize(): TextSize {
  const v = window.localStorage.getItem(TEXT_SIZE_KEY)
  return v === 'smaller' || v === 'larger' ? v : 'default'
}

export function applyTextSize() {
  document.documentElement.style.setProperty('--ui-scale', String(TEXT_SCALE[storedTextSize()]))
}

export function setTextSize(size: TextSize) {
  if (size === 'default') window.localStorage.removeItem(TEXT_SIZE_KEY)
  else window.localStorage.setItem(TEXT_SIZE_KEY, size)
  applyTextSize()
  sizeListeners.forEach((l) => l())
}

export function useTextSize(): TextSize {
  return useSyncExternalStore(
    (cb) => {
      sizeListeners.add(cb)
      return () => sizeListeners.delete(cb)
    },
    storedTextSize,
  )
}

/** Order of the theme button: back to following the system after the two fixed themes. */
export const THEME_CHOICES: ThemeChoice[] = ['system', 'dark', 'light']

/** The theme the user picked, including "follow the system". */
export function useThemeChoice(): ThemeChoice {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    stored,
  )
}

export function useTheme(): 'dark' | 'light' {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    () => effectiveTheme(),
  )
}
