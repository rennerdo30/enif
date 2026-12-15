import { useEffect, useState, type ReactNode } from 'react'
import {
  Menu, X, ChartColumn,
  Cloud,
  Route as RouteIcon,
  Cpu,
  KeyRound,
  Layers,
  LogOut,
  Monitor,
  Moon,
  ALargeSmall,
  Network,
  Server,
  Settings,
  SlidersHorizontal,
  Sun,
  TerminalSquare,
  UserRound,
} from 'lucide-react'
import { api } from '../api'
import { formatBytes, t } from '../i18n'
import { navigate, routeOf, usePath, type Route } from '../router'
import { AUTH_KEY, STATE_KEY, queryClient, run, useAppData, useCan } from '../state'
import { TEXT_SIZES, THEME_CHOICES, setTextSize, setTheme, useTextSize, useThemeChoice } from '../theme'
import { AccessView } from '../views/Access'
import { ClusterView } from '../views/Cluster'
import { StatsView } from '../views/Stats'
import { ProvidersView } from '../views/Providers'
import { RoutingView } from '../views/Routing'
import { HardwareView } from '../views/Hardware'
import { ModelsView } from '../views/Models'
import { PresetsView } from '../views/Presets'
import { PlaygroundView } from '../views/Playground'
import { ServerView } from '../views/Server'
import { SettingsView } from '../views/Settings'
import { AccountModal } from './AccountModal'
import { Badge, Button, Meter, StatusDot, cx } from './ui'

interface NavItem {
  route: Route
  path: string
  label: string
  icon: ReactNode
  badge?: number
}

export function Shell() {
  const path = usePath()
  const [drawer, open] = useState(false)
  useEffect(() => {
    const close = (e: KeyboardEvent) => { if (e.key === 'Escape') open(false) }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [])
  const route = routeOf(path)
  const { snapshot, me } = useAppData()
  const isAdmin = useCan('admin')
  const ready = snapshot.slots.filter((s) => s.status === 'ready').length
  const activeDownloads = snapshot.downloads.filter((d) =>
    d.status === 'queued' || d.status === 'downloading' || d.status === 'verifying',
  ).length

  const hosting: NavItem[] = [
    { route: 'server', path: '/', label: t('nav.server'), icon: <Server className="size-4" />, badge: ready },
    { route: 'stats', path: '/stats', label: t('nav.stats'), icon: <ChartColumn className="size-4" /> },
    {
      route: 'cluster',
      path: '/cluster',
      label: t('nav.cluster'),
      icon: <Network className="size-4" />,
      badge: snapshot.cluster.enabled ? snapshot.cluster.nodes.filter((n) => n.health === 'online').length : 0,
    },
    { route: 'routing', path: '/routing', label: t('nav.routing'), icon: <RouteIcon className="size-4" /> },
    { route: 'providers', path: '/providers', label: t('nav.providers'), icon: <Cloud className="size-4" /> },
    { route: 'models', path: '/models', label: t('nav.models'), icon: <Layers className="size-4" />, badge: activeDownloads },
    { route: 'presets', path: '/presets', label: t('nav.presets'), icon: <SlidersHorizontal className="size-4" /> },
    { route: 'hardware', path: '/hardware', label: t('nav.hardware'), icon: <Cpu className="size-4" /> },
  ]
  const utility: NavItem[] = [
    { route: 'playground', path: '/playground', label: t('nav.playground'), icon: <TerminalSquare className="size-4" /> },
  ]
  const admin: NavItem[] = isAdmin
    ? [
        { route: 'settings', path: '/settings', label: t('nav.settings'), icon: <Settings className="size-4" /> },
        { route: 'access', path: '/access', label: t('nav.access'), icon: <KeyRound className="size-4" /> },
      ]
    : []

  const view = (() => {
    switch (route) {
      case 'stats':
        return <StatsView />
      case 'routing':
        return <RoutingView />
      case 'providers':
        return <ProvidersView />
      case 'cluster':
        return <ClusterView />
      case 'models':
        return <ModelsView />
      case 'presets':
        return <PresetsView />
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
      {drawer && <button aria-label={t('common.close')} onClick={() => open(false)} className="fixed inset-0 z-30 bg-black/50 xl:hidden" />}
      <aside onClick={e => { if ((e.target as HTMLElement).closest('a')) open(false) }}
        className={cx('w-[13.25rem] shrink-0 flex-col border-r border-line bg-chrome xl:static xl:flex', drawer ? 'fixed inset-y-0 left-0 z-40 flex' : 'hidden')}>
        <div className="flex h-12 items-center gap-2.5 px-4">
          <button className="p-1 xl:hidden" aria-label={t('common.close')} onClick={() => open(false)}><X size={18} /></button>
          <img src="/favicon.svg" alt="" className="size-6" />
          <span className="text-[0.9375rem] font-semibold tracking-tight">Enif</span>
        </div>
        <nav className="flex flex-1 flex-col gap-5 overflow-y-auto px-2.5 pt-3" aria-label={t('nav.label')}>
          <NavGroup label={t('nav.groupHosting')} items={hosting} route={route} />
          <NavGroup label={t('nav.groupUtility')} items={utility} route={route} />
          {admin.length > 0 && <NavGroup label={t('nav.groupAdmin')} items={admin} route={route} />}
        </nav>
        <RuntimeFooter />
        <UserFooter username={me.user?.display_name || me.username} role={me.role} local={me.source === 'local_trust'} />
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar menu={() => open(true)} />
        {me.source === 'local_trust' && (
          <div className="flex shrink-0 flex-wrap items-center gap-3 border-b border-line bg-amber-soft px-5 py-2 text-xs text-amber">
            <span className="min-w-0 flex-1">{t('auth.secureBanner')}</span>
            <Button size="sm" variant="secondary" onClick={() => navigate('/setup')}>
              {t('auth.secureAction')}
            </Button>
          </div>
        )}
        <main key={route} className="min-h-0 flex-1 overflow-y-auto p-3 sm:p-5">{view}</main>
      </div>
    </div>
  )
}

function NavGroup({ label, items, route }: { label: string; items: NavItem[]; route: Route }) {
  return (
    <div>
      <div className="px-2.5 pb-1.5 text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">{label}</div>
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
                  'relative flex h-9 items-center gap-2.5 rounded-md px-2.5 text-[0.8125rem] transition-colors',
                  active ? 'bg-raised font-medium text-text' : 'text-text-2 hover:bg-hover hover:text-text',
                )}
              >
                {active && <span className="absolute top-2 bottom-2 -left-2.5 w-[0.1875rem] rounded-r bg-accent" />}
                <span className={active ? 'text-accent' : 'text-text-3'}>{item.icon}</span>
                <span className="flex-1 truncate">{item.label}</span>
                {item.badge ? <Badge tone={active ? 'accent' : 'neutral'}>{item.badge}</Badge> : null}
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
  const runtime = snapshot.runtime
  return (
    <div className="border-t border-line px-4 py-3">
      <div className="flex items-center justify-between">
        <span className="text-[0.6562rem] font-semibold tracking-wider text-text-3 uppercase">{t('nav.runtime')}</span>
        <StatusDot tone={runtime ? 'green' : 'amber'} />
      </div>
      <div className="mt-1 truncate text-xs font-semibold text-text">
        {runtime
          ? `${runtime.backend.toUpperCase()}${runtime.version ? ` · ${runtime.version}` : ''}`
          : t('nav.runtimeMissing')}
      </div>
      <div className="truncate text-xs text-text-3">{gpu?.name ?? t('hardware.cpuOnly')}</div>
      <div className="mt-1 text-[0.6875rem] text-text-4">v{snapshot.version}</div>
    </div>
  )
}

function UserFooter({ username, role, local }: { username: string; role: string | null; local: boolean }) {
  const [account, setAccount] = useState(false)
  const signOut = () =>
    run(async () => {
      await api.post('/api/auth/logout')
      queryClient.removeQueries({ queryKey: STATE_KEY })
      await queryClient.invalidateQueries({ queryKey: AUTH_KEY })
      navigate('/')
    })
  return (
    <div className="flex items-center gap-2 border-t border-line px-3 py-2.5">
      <button
        onClick={() => !local && setAccount(true)}
        disabled={local}
        className="flex min-w-0 flex-1 items-center gap-2 rounded-md px-1 py-1 text-left hover:bg-hover disabled:hover:bg-transparent"
        title={local ? t('auth.localTrustHint') : t('account.title')}
      >
        <UserRound className="size-4 shrink-0 text-text-3" aria-hidden />
        <span className="min-w-0">
          <span className="block truncate text-xs font-medium text-text">{local ? t('auth.localTrust') : username}</span>
          <span className="block truncate text-[0.6875rem] text-text-3">{role ? t(`role.${role as 'admin'}`) : ''}</span>
        </span>
      </button>
      {!local && (
        <button aria-label={t('auth.signOut')} title={t('auth.signOut')} onClick={signOut} className="rounded p-1.5 text-text-3 hover:bg-hover hover:text-text">
          <LogOut className="size-4" />
        </button>
      )}
      {account && <AccountModal onClose={() => setAccount(false)} />}
    </div>
  )
}

function TopBar({menu}: {menu: () => void}) {
  const { snapshot } = useAppData()
  const themeChoice = useThemeChoice()
  const textSize = useTextSize()
  const hw = snapshot.hardware
  const discrete = hw.gpus.filter((g) => !g.is_integrated)
  const gpus = discrete.length > 0 ? discrete : hw.gpus
  const vramTotal = gpus.reduce((a, g) => a + g.vram_total_bytes, 0)
  const vramUsed = gpus.reduce((a, g) => a + g.vram_used_bytes, 0)
  const gw = snapshot.gateway
  const queued = snapshot.scheduler.queue.length
  return (
    <header className="flex h-12 shrink-0 items-center gap-2 border-b border-line bg-chrome px-3 sm:gap-4 sm:px-5">
      <button className="p-1 xl:hidden" onClick={menu} aria-label={t('nav.label')}><Menu size={19} /></button>
      <div className="flex h-[1.875rem] items-center gap-2 rounded-full border border-line bg-surface pr-3 pl-2.5">
        <StatusDot tone={gw.running ? 'green' : gw.error ? 'red' : 'neutral'} />
        <span className="text-xs font-semibold">
          {gw.running ? t('server.serving') : gw.error ? t('server.error') : t('server.stopped')}
        </span>
        {gw.endpoint && <span className="hidden font-mono text-xs text-text-3 md:inline">{gw.endpoint.replace(/\/v1$/, '')}</span>}
      </div>
      {queued > 0 && <Badge tone="amber">{t('server.queuedCount', { count: queued })}</Badge>}
      <div className="flex-1" />
      {vramTotal > 0 && <TopMeter label={t('hardware.vram')} used={vramUsed} total={vramTotal} />}
      <TopMeter label={t('hardware.ram')} used={hw.ram_used_bytes} total={hw.ram_total_bytes} />
      <button
        aria-label={t('common.textSize', { size: t(`common.textSize.${textSize}`) })}
        title={t('common.textSize', { size: t(`common.textSize.${textSize}`) })}
        onClick={() => setTextSize(TEXT_SIZES[(TEXT_SIZES.indexOf(textSize) + 1) % TEXT_SIZES.length])}
        className="rounded-md p-1.5 text-text-3 hover:bg-hover hover:text-text"
      >
        <ALargeSmall className="size-4" />
      </button>
      <button
        aria-label={t('common.theme', { name: t(`common.theme.${themeChoice}`) })}
        title={t('common.theme', { name: t(`common.theme.${themeChoice}`) })}
        onClick={() => setTheme(THEME_CHOICES[(THEME_CHOICES.indexOf(themeChoice) + 1) % THEME_CHOICES.length])}
        className="rounded-md p-1.5 text-text-3 hover:bg-hover hover:text-text"
      >
        {themeChoice === 'system' ? <Monitor className="size-4" /> : themeChoice === 'dark' ? <Moon className="size-4" /> : <Sun className="size-4" />}
      </button>
    </header>
  )
}

function TopMeter({ label, used, total }: { label: string; used: number; total: number }) {
  const ratio = total > 0 ? used / total : 0
  return (
    <div className="hidden w-40 lg:block">
      <div className="flex items-baseline justify-between text-[0.6875rem]">
        <span className="font-semibold tracking-wider text-text-3 uppercase">{label}</span>
        <span className="tabular text-text-2">
          {formatBytes(used, 1)} / {formatBytes(total, 1)}
        </span>
      </div>
      <Meter className="mt-1" value={used} max={total} tone={ratio > 0.92 ? 'red' : ratio > 0.8 ? 'amber' : 'accent'} label={label} />
    </div>
  )
}
