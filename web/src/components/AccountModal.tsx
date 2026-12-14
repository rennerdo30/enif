import { useState } from 'react'
import { api, setCsrfToken } from '../api'
import { t } from '../i18n'
import { AUTH_KEY, queryClient, run, useAppData } from '../state'
import type { Me } from '../types'
import { Button, Field, InfoNote, Modal, TextInput } from './ui'

const MIN_PASSWORD = 8

export function AccountModal({ onClose }: { onClose: () => void }) {
  const { me } = useAppData()
  const [current, setCurrent] = useState('')
  const [next, setNext] = useState('')
  const [confirm, setConfirm] = useState('')
  const [busy, setBusy] = useState(false)
  const hasPassword = me.user?.has_password ?? false
  const mismatch = confirm.length > 0 && next !== confirm
  const valid = next.length >= MIN_PASSWORD && next === confirm && (!hasPassword || current.length > 0)

  const submit = async () => {
    setBusy(true)
    const ok = await run(async () => {
      const res = await api.post<Me>('/api/auth/password', { current, new: next })
      setCsrfToken(res.csrf_token)
      await queryClient.invalidateQueries({ queryKey: AUTH_KEY })
    }, t('account.passwordChanged'))
    setBusy(false)
    if (ok) onClose()
  }

  return (
    <Modal
      title={t('account.title')}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="primary" disabled={!valid} busy={busy} onClick={submit}>
            {t('account.changePassword')}
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-4">
        <div className="text-[0.8125rem]">
          <div className="font-semibold">{me.user?.display_name || me.username}</div>
          <div className="text-xs text-text-3">
            {me.user?.email ?? me.username} · {me.role ? t(`role.${me.role}`) : ''}
          </div>
        </div>
        {me.user?.sso_linked && !hasPassword && <InfoNote>{t('account.ssoOnly')}</InfoNote>}
        {hasPassword && (
          <Field label={t('account.currentPassword')}>
            <TextInput type="password" autoComplete="current-password" value={current} onChange={(e) => setCurrent(e.target.value)} />
          </Field>
        )}
        <Field label={t('account.newPassword')} hint={t('auth.passwordHint', { min: MIN_PASSWORD })}>
          <TextInput type="password" autoComplete="new-password" value={next} onChange={(e) => setNext(e.target.value)} />
        </Field>
        <Field label={t('account.confirmPassword')} hint={mismatch ? t('auth.passwordMismatch') : undefined}>
          <TextInput type="password" autoComplete="new-password" value={confirm} onChange={(e) => setConfirm(e.target.value)} />
        </Field>
      </div>
    </Modal>
  )
}
