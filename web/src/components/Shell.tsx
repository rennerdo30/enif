import { useState, type ReactNode } from 'react'
import { Cpu, KeyRound, Layers, LogOut, Moon, Radio, Settings, Sun, TerminalSquare, UserRound } from 'lucide-react'
import { api } from '../api'
import { formatBytes, formatNumber, t } from '../i18n'
import { navigate, routeOf, usePath, type Route } from '../router'
import { AUTH_KEY, STATE_KEY, queryClient, run, useAppData, useCan } from '../state'
import { setTheme, useTheme } from '../theme'
import { AccessView } from '../views/Access'
import { HardwareView } from '../views/Hardware'
import { ModelsView } from '../views/Models'
import { PlaygroundView } from '../views/Playground'
import { ServerView } from '../views/Server'
import { SettingsView } from '../views/Settings'
import { AccountModal } from './AccountModal'
import { Button, StatusDot, cx } from './ui'

interface NavItem {
  route: Route
  path: string
  label: string
  icon: ReactNode
  count?: number
}

export function Shell() {
  const path = usePath()
  const route = routeOf(path)
  const { snapshot, me } = useAppData()
  const isAdmin = useCan('admin')
  const ready = snapshot.slots.filter((s) => s.status === 'ready').length
  const activeDownloads = snapshot.downloads.filter(
    (d) => d.status === 'queued' || d.status === 'downloading' || d.status === 'verifying',
  ).length

  const hosting: NavItem[] = [
    { route: 'server', path: '/', label: t('nav.server'), icon: <Radio className="size-[18px]" />, count: ready },
    { route: 'models', path: '/models', label: t('nav.models'), icon: <Layers className="size-[18px]" />, count: activeDownloads },
    { route: 'hardware', path: '/hardware', label: t('nav.hardware'), icon: <Cpu className="size-[18px]" /> },
    { route: 'playground', path: '/playground', label: t('nav.playground'), icon: <TerminalSquare className="size-[18px]" /> },
  ]
  const admin: NavItem[] = isAdmin
    ? [
        { route: 'settings', path: '/settings', label: t('nav.settings'), icon: <Settings className="size-[18px]" /> },
        { route: 'access', path: '/access', label: t('nav.access'), icon: <KeyRound className="size-[18px]" /> },
      ]
    : []

  const view = (() => {
    switch (route) {
      case 'models':
        return <ModelsView />
      case 'hardware':
        return <HardwareView />
      case 'playground':
        return <PlaygroundView />
      case 'settings':
        return isAdmin ? <SettingsView /> : <ServerView />
      case 'access':
        return isAdmin ? <AccessView /> : <ServerView />
      default:
        return <ServerView />
    }
  })()

  return (
    <div className="flex h-full min-h-0">
      <aside className="flex w-[228px] shrink-0 flex-col bg-chrome">
        <a
          href="/"
          onClick={(e) => {
            e.preventDefault()
            navigate('/')
          }}
          className="flex h-16 items-center gap-3 px-5"
        >
          <img src="/favicon.svg" alt="" className="size-8" />
          <span className="text-[19px] font-semibold tracking-[-0.02em]" style={{ fontStretch: '88%' }}>
            Enif
          </span>
        </a>
        <nav className="flex flex-1 flex-col gap-6 overflow-y-auto px-3 pt-2" aria-label={t('nav.label')}>
          <NavGroup items={hosting} route={route} />
          {admin.length > 0 && <NavGroup label={t('nav.groupAdmin')} items={admin} route={route} />}
        </nav>
        <RuntimeFooter />
        <UserFooter username={me.user?.display_name || me.username} role={me.role} local={me.source === 'local_trust'} />
      </aside>
      <div className="flex min-w-0 flex-1 flex-col border-l border-line-soft">
        <StatusStrip />
        {me.source === 'local_trust' && (
          <div className="flex shrink-0 flex-wrap items-center gap-3 border-b border-line-soft bg-amber-soft px-6 py-2 text-[12.5px] text-amber">
            <span className="min-w-0 flex-1">{t('auth.secureBanner')}</span>
            <Button size="sm" variant="secondary" onClick={() => navigate('/setup')}>
              {t('auth.secureAction')}
            </Button>
          </div>
        )}
        <main className="min-h-0 flex-1 overflow-y-auto px-6 pt-5 pb-10">{view}</main>
      </div>
    </div>
  )
}

function NavGroup({ label, items, route }: { label?: string; items: NavItem[]; route: Route }) {
  return (
    <div>
      {label && <div className="px-3 pb-2 text-[12px] font-medium text-text-4">{label}</div>}
      <ul className="flex flex-col gap-0.5">
        {items.map((item) => {
          const active = item.route === route
          return (
            <li key={item.route}>
              <a
                href={item.path}
                onClick={(e) => {
                  e.preventDefault()
                  navigate(item.path)
                }}
                aria-current={active ? 'page' : undefined}
                className={cx(
                  'relative flex h-10 items-center gap-3 rounded-lg px-3 text-[13.5px] transition-colors',
                  active ? 'bg-raised font-medium text-text' : 'text-text-2 hover:bg-hover/60 hover:text-text',
                )}
              >
                {active && <span className="absolute top-2.5 bottom-2.5 -left-3 w-[3px] rounded-r-full bg-accent-fill" />}
                <span className={active ? 'text-accent' : 'text-text-3'}>{item.icon}</span>
                <span className="flex-1 truncate">{item.label}</span>
                {item.count ? (
                  <span className="readout min-w-5 rounded-full bg-sky-soft px-1.5 py-0.5 text-center text-[12px] text-sky">
                    {item.count}
                  </span>
                ) : null}
              </a>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

function RuntimeFooter() {
  const { snapshot } = useAppData()
  const gpu = snapshot.hardware.gpus.find((g) => !g.is_integrated) ?? snapshot.hardware.gpus[0]
  const gpuCount = snapshot.hardware.gpus.filter((g) => !g.is_integrated).length
  const runtime = snapshot.runtime
  return (
    <div className="mx-3 mb-2 rounded-xl bg-surface/60 px-3.5 py-3">
      <div className="flex items-center gap-2">
        <StatusDot tone={runtime ? 'green' : 'amber'} />
        <span className="truncate text-[12.5px] font-medium text-text">
          {runtime ? `llama.cpp ${runtime.backend.toUpperCase()}` : t('nav.runtimeMissing')}
        </span>
        {runtime?.version && <span className="ml-auto text-[12px] text-text-3">{runtime.version}</span>}
      </div>
      <div className="mt-1 truncate text-[12px] text-text-3" title={gpu?.name}>
        {gpu ? (gpuCount > 1 ? t('nav.gpuCount', { count: gpuCount, name: gpu.name }) : gpu.name) : t('hardware.cpuOnly')}
      </div>
    </div>
  )
}

function UserFooter({ username, role, local }: { username: string; role: string | null; local: boolean }) {
  const [account, setAccount] = useState(false)
  const { snapshot } = useAppData()
  const signOut = () =>
    run(async () => {
      await api.post('/api/auth/logout')
      queryClient.removeQueries({ queryKey: STATE_KEY })
      await queryClient.invalidateQueries({ queryKey: AUTH_KEY })
      navigate('/')
    })
  return (
    <div className="flex items-center gap-2 border-t border-line-soft px-3 py-3">
      <button
        onClick={() => !local && setAccount(true)}
        disabled={local}
        className="flex min-w-0 flex-1 items-center gap-2.5 rounded-lg px-1.5 py-1 text-left hover:bg-hover/60 disabled:hover:bg-transparent"
        title={local ? t('auth.localTrustHint') : t('account.title')}
      >
        <span className="flex size-8 shrink-0 items-center justify-center rounded-full bg-raised text-text-2">
          <UserRound className="size-4" aria-hidden />
        </span>
        <span className="min-w-0">
          <span className="block truncate text-[13px] font-medium text-text">{local ? t('auth.localTrust') : username}</span>
          <span className="block truncate text-[12px] text-text-3">
            {role ? t(`role.${role as 'admin'}`) : ''} <span className="text-text-4">v{snapshot.version}</span>
          </span>
        </span>
      </button>
      {!local && (
        <button aria-label={t('auth.signOut')} title={t('auth.signOut')} onClick={signOut} className="rounded-lg p-2 text-text-3 hover:bg-hover hover:text-text">
          <LogOut className="size-4" />
        </button>
      )}
      {account && <AccountModal onClose={() => setAccount(false)} />}
    </div>
  )
}

function StatusStrip() {
  const { snapshot } = useAppData()
  const theme = useTheme()
  const hw = snapshot.hardware
  const discrete = hw.gpus.filter((g) => !g.is_integrated)
  const gpus = discrete.length > 0 ? discrete : hw.gpus
  const vramTotal = gpus.reduce((a, g) => a + g.vram_total_bytes, 0)
  const vramUsed = gpus.reduce((a, g) => a + g.vram_used_bytes, 0)
  const gw = snapshot.gateway
  const queued = snapshot.scheduler.queue.length
  return (
    <header className="flex h-14 shrink-0 items-center gap-5 border-b border-line-soft bg-canvas px-6">
      <div className="flex min-w-0 items-center gap-2.5">
        <span className="relative flex size-2.5">
          {gw.running && <span className="absolute inline-flex size-full animate-ping rounded-full bg-green opacity-40" />}
          <span className={cx('relative inline-flex size-2.5 rounded-full', gw.running ? 'bg-green' : gw.error ? 'bg-red' : 'bg-text-4')} />
        </span>
        <span className="text-[13.5px] font-semibold">
          {gw.running ? t('server.serving') : gw.error ? t('server.error') : t('server.stopped')}
        </span>
        {gw.endpoint && <span className="hidden truncate text-[13px] text-text-3 md:inline">{gw.endpoint}</span>}
      </div>
      {queued > 0 && (
        <span className="rounded-full bg-amber-soft px-2.5 py-1 text-[12.5px] font-medium text-amber">{t('server.queuedCount', { count: queued })}</span>
      )}
      <div className="flex-1" />
      {vramTotal > 0 && <StripMeter label={t('hardware.vram')} used={vramUsed} total={vramTotal} />}
      <StripMeter label={t('hardware.ram')} used={hw.ram_used_bytes} total={hw.ram_total_bytes} />
      <button
        aria-label={t('common.toggleTheme')}
        title={t('common.toggleTheme')}
        onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
        className="rounded-lg p-2 text-text-3 hover:bg-hover hover:text-text"
      >
        {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
      </button>
    </header>
  )
}

function StripMeter({ label, used, total }: { label: string; used: number; total: number }) {
  const ratio = total > 0 ? used / total : 0
  const color = ratio > 0.92 ? 'bg-red' : ratio > 0.8 ? 'bg-amber' : 'bg-sky'
  return (
    <div className="hidden items-center gap-2.5 lg:flex" title={`${formatBytes(used, 1)} / ${formatBytes(total, 1)}`}>
      <span className="text-[12.5px] text-text-3">{label}</span>
      <div className="h-1.5 w-24 overflow-hidden rounded-full bg-raised">
        <div className={cx('h-full rounded-full transition-[width] duration-700', color)} style={{ width: `${Math.min(100, ratio * 100)}%` }} />
      </div>
      <span className="readout w-12 text-[15px] text-text">{formatNumber(ratio * 100, 0)}%</span>
    </div>
  )
}
