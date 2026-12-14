import { useState, type FormEvent } from 'react'
import { api } from '../api'
import { Button, ErrorNote, Field, InfoNote, TextInput } from '../components/ui'
import { t } from '../i18n'
import { searchParam } from '../router'
import { errorMessage } from '../state'
import type { AuthStatus, Me } from '../types'
import { AuthCard, finishSignIn } from './Login'

const MIN_PASSWORD = 8

export function SetupView({ status }: { status: AuthStatus }) {
  const [username, setUsername] = useState('admin')
  const [password, setPassword] = useState('')
  const [confirm, setConfirm] = useState('')
  const [token, setToken] = useState(searchParam('token') ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const mismatch = confirm.length > 0 && password !== confirm
  const valid =
    username.trim().length > 0 &&
    password.length >= MIN_PASSWORD &&
    password === confirm &&
    (!status.setup_requires_token || token.trim().length > 0)

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const me = await api.post<Me>('/api/auth/setup', {
        username: username.trim(),
        password,
        token: status.setup_requires_token ? token.trim() : undefined,
      })
      await finishSignIn(me)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <AuthCard title={t('setup.title')} subtitle={t('setup.subtitle')}>
      <form onSubmit={submit} className="flex flex-col gap-3">
        {error && <ErrorNote>{error}</ErrorNote>}
        {status.setup_requires_token && (
          <>
            <InfoNote>{t('setup.tokenHint')}</InfoNote>
            <Field label={t('setup.token')}>
              <TextInput autoComplete="off" spellCheck={false} className="font-mono" value={token} onChange={(e) => setToken(e.target.value)} />
            </Field>
          </>
        )}
        <Field label={t('auth.username')}>
          <TextInput autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} />
        </Field>
        <Field label={t('auth.password')} hint={t('auth.passwordHint', { min: MIN_PASSWORD })}>
          <TextInput type="password" autoFocus autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <Field label={t('account.confirmPassword')} hint={mismatch ? t('auth.passwordMismatch') : undefined}>
          <TextInput type="password" autoComplete="new-password" value={confirm} onChange={(e) => setConfirm(e.target.value)} />
        </Field>
        <Button type="submit" variant="primary" className="mt-1 h-9 w-full" busy={busy} disabled={!valid}>
          {t('setup.create')}
        </Button>
        <p className="text-center text-[0.6875rem] text-text-3">{t('setup.cliHint')}</p>
      </form>
    </AuthCard>
  )
}
