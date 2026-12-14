import { useState, type FormEvent, type ReactNode } from 'react'
import { LogIn } from 'lucide-react'
import { api, setCsrfToken } from '../api'
import { Button, ErrorNote, Field, InfoNote, TextInput } from '../components/ui'
import { t } from '../i18n'
import { navigate, searchParam } from '../router'
import { AUTH_KEY, errorMessage, queryClient } from '../state'
import type { AuthStatus, Me } from '../types'

export function AuthCard({ title, subtitle, children }: { title: string; subtitle?: string; children: ReactNode }) {
  return (
    <div className="hero-panel flex min-h-full items-center justify-center p-6">
      <div className="w-full max-w-[400px]">
        <div className="mb-8 flex flex-col items-center gap-3">
          <img src="/favicon.svg" alt="" className="size-16 drop-shadow-[0_10px_28px_rgba(244,190,79,0.18)]" />
          <span className="page-title text-[34px]">Enif</span>
        </div>
        <div className="rounded-2xl border border-line-soft bg-surface/95 p-7 shadow-panel backdrop-blur">
          <h1 className="text-[18px] font-semibold">{title}</h1>
          {subtitle && <p className="mt-1 text-[13px] text-text-3">{subtitle}</p>}
          <div className="mt-5">{children}</div>
        </div>
      </div>
    </div>
  )
}

export async function finishSignIn(me: Me) {
  setCsrfToken(me.csrf_token)
  window.history.replaceState(null, '', '/')
  await queryClient.invalidateQueries({ queryKey: AUTH_KEY })
  navigate('/')
}

export function LoginView({ status }: { status: AuthStatus }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(searchParam('error'))

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const me = await api.post<Me>('/api/auth/login', { username, password })
      await finishSignIn(me)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  const next = window.location.pathname === '/login' ? '/' : window.location.pathname
  const noMethod = !status.local_login && !status.oidc

  return (
    <AuthCard title={t('auth.signInTitle')} subtitle={t('auth.signInSubtitle')}>
      <div className="flex flex-col gap-4">
        {error && <ErrorNote>{error}</ErrorNote>}
        {status.oidc && (
          <Button
            variant={status.local_login ? 'secondary' : 'primary'}
            className="h-9 w-full"
            icon={<LogIn className="size-4" />}
            onClick={() => window.location.assign(`/api/auth/oidc/login?next=${encodeURIComponent(next)}`)}
          >
            {t('auth.continueWith', { provider: status.oidc.name })}
          </Button>
        )}
        {status.oidc && status.local_login && (
          <div className="flex items-center gap-3 text-[11px] text-text-4">
            <span className="h-px flex-1 bg-line" />
            {t('auth.or')}
            <span className="h-px flex-1 bg-line" />
          </div>
        )}
        {status.local_login && (
          <form onSubmit={submit} className="flex flex-col gap-3">
            <Field label={t('auth.username')}>
              <TextInput autoFocus autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} />
            </Field>
            <Field label={t('auth.password')}>
              <TextInput type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} />
            </Field>
            <Button type="submit" variant="primary" className="mt-1 h-9 w-full" busy={busy} disabled={!username || !password}>
              {t('auth.signIn')}
            </Button>
          </form>
        )}
        {status.proxy && !status.local_login && !status.oidc && <InfoNote>{t('auth.proxyOnly')}</InfoNote>}
        {noMethod && !status.proxy && <InfoNote tone="amber">{t('auth.noMethod')}</InfoNote>}
      </div>
    </AuthCard>
  )
}
