import { useState, type FormEvent } from 'react'
import { useQuery } from '@tanstack/react-query'
import { KeyRound, Pencil, Plus, ShieldOff, Trash2, UserPlus } from 'lucide-react'
import { api } from '../api'
import {
  Badge,
  Button,
  Card,
  CopyButton,
  EmptyState,
  ErrorNote,
  Field,
  InfoNote,
  Modal,
  NumberInput,
  Select,
  TextInput,
} from '../components/ui'
import { formatDate, t } from '../i18n'
import { errorMessage, queryClient, run, useAppData } from '../state'
import type { ApiKeyInfo, KeyScope, PublicUser, Role } from '../types'

const USERS_KEY = ['users'] as const
const KEYS_KEY = ['keys'] as const
const ROLES: Role[] = ['viewer', 'operator', 'admin']
const SCOPES: KeyScope[] = ['inference', 'viewer', 'operator', 'admin']
const MIN_PASSWORD = 8

export function AccessView() {
  return (
    <div className="mx-auto flex max-w-[75rem] flex-col gap-[0.875rem]">
      <h1 className="text-2xl font-semibold">{t('nav.access')}</h1>
      <UsersCard />
      <KeysCard />
    </div>
  )
}

function UsersCard() {
  const { me } = useAppData()
  const users = useQuery({ queryKey: USERS_KEY, queryFn: () => api.get<{ users: PublicUser[] }>('/api/users') })
  const [adding, setAdding] = useState(false)
  const [resetting, setResetting] = useState<PublicUser | null>(null)
  const refresh = () => queryClient.invalidateQueries({ queryKey: USERS_KEY })
  const patch = (id: string, body: Record<string, unknown>) => run(async () => {
    await api.patch(`/api/users/${id}`, body)
    await refresh()
  })
  const remove = (u: PublicUser) =>
    window.confirm(t('access.confirmDelete', { name: u.username })) &&
    run(async () => {
      await api.del(`/api/users/${u.id}`)
      await refresh()
    }, t('access.deleted', { name: u.username }))

  return (
    <Card
      title={t('access.users')}
      subtitle={t('access.usersSub')}
      bodyClassName="p-0"
      actions={
        <Button size="sm" variant="primary" icon={<UserPlus className="size-3.5" />} onClick={() => setAdding(true)}>
          {t('access.addUser')}
        </Button>
      }
    >
      {users.isError && (
        <div className="p-[1.125rem]">
          <ErrorNote>{errorMessage(users.error)}</ErrorNote>
        </div>
      )}
      {users.data && users.data.users.length === 0 && (
        <EmptyState icon={<UserPlus className="size-6" />} title={t('access.noUsers')}>
          {t('access.noUsersHint')}
        </EmptyState>
      )}
      {users.data && users.data.users.length > 0 && (
        <div className="overflow-x-auto">
          <table className="model-library w-full text-left text-[0.8125rem] [overflow-wrap:anywhere]">
            <thead className="text-[0.6562rem] tracking-wider text-text-3 uppercase">
              <tr className="border-b border-line-soft">
                <th className="px-[1.125rem] py-2 font-semibold">{t('access.colUser')}</th>
                <th className="px-2 py-2 font-semibold">{t('access.colRole')}</th>
                <th className="px-2 py-2 font-semibold">{t('access.colSignIn')}</th>
                <th className="px-2 py-2 font-semibold">{t('access.colLast')}</th>
                <th className="py-2 pr-[1.125rem] pl-2 text-right font-semibold">
                  <span className="sr-only">{t('common.actions')}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {users.data.users.map((u) => {
                const self = u.id === me.user?.id
                return (
                  <tr key={u.id} className="border-b border-line-soft last:border-0">
                    <td className="px-[1.125rem] py-2.5">
                      <div className="flex items-center gap-2">
                        <span className="font-medium">{u.display_name || u.username}</span>
                        {self && <Badge tone="accent">{t('access.you')}</Badge>}
                        {u.disabled && <Badge tone="red">{t('access.disabled')}</Badge>}
                      </div>
                      <div className="text-xs text-text-3">{u.email ?? u.username}</div>
                    </td>
                    <td className="px-2 py-2.5">
                      <Select
                        className="w-32"
                        ariaLabel={t('access.colRole')}
                        value={u.role}
                        disabled={self}
                        onChange={(role) => patch(u.id, { role })}
                        options={ROLES.map((r) => ({ value: r, label: t(`role.${r}`) }))}
                      />
                    </td>
                    <td className="px-2 py-2.5">
                      <div className="flex gap-1">
                        {u.has_password && <Badge>{t('access.password')}</Badge>}
                        {u.sso_linked && <Badge tone="violet">{t('access.sso')}</Badge>}
                        {!u.has_password && !u.sso_linked && <Badge>{t('access.proxyUser')}</Badge>}
                      </div>
                    </td>
                    <td className="px-2 py-2.5 text-xs text-text-2">{u.last_login_at ? formatDate(u.last_login_at) : t('access.never')}</td>
                    <td className="py-2.5 pr-[1.125rem] pl-2">
                      <div className="flex flex-wrap justify-end gap-1.5">
                        <Button size="sm" variant="ghost" icon={<KeyRound className="size-3.5" />} onClick={() => setResetting(u)}>
                          {t('access.setPassword')}
                        </Button>
                        {!self && (
                          <Button size="sm" variant="ghost" icon={<ShieldOff className="size-3.5" />} onClick={() => patch(u.id, { disabled: !u.disabled })}>
                            {u.disabled ? t('access.enable') : t('access.disable')}
                          </Button>
                        )}
                        {!self && (
                          <Button size="sm" variant="ghost" title={t('common.delete')} icon={<Trash2 className="size-3.5" />} onClick={() => remove(u)}>
                            <span className="sr-only">{t('common.delete')}</span>
                          </Button>
                        )}
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      {adding && <AddUserModal onClose={() => setAdding(false)} onDone={refresh} />}
      {resetting && <PasswordModal user={resetting} onClose={() => setResetting(null)} />}
    </Card>
  )
}

function AddUserModal({ onClose, onDone }: { onClose: () => void; onDone: () => void }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [role, setRole] = useState<Role>('viewer')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const valid = username.trim().length > 0 && (password.length === 0 || password.length >= MIN_PASSWORD)
  const submit = async (e?: FormEvent) => {
    e?.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await api.post('/api/users', { username: username.trim(), password: password || null, role })
      onDone()
      onClose()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal
      title={t('access.addUser')}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="primary" busy={busy} disabled={!valid} onClick={() => submit()}>
            {t('access.create')}
          </Button>
        </>
      }
    >
      <form onSubmit={submit} className="flex flex-col gap-4">
        {error && <ErrorNote>{error}</ErrorNote>}
        <Field label={t('auth.username')}>
          <TextInput autoFocus value={username} onChange={(e) => setUsername(e.target.value)} />
        </Field>
        <Field label={t('auth.password')} hint={t('access.passwordOptional', { min: MIN_PASSWORD })}>
          <TextInput type="password" autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <Field label={t('access.colRole')} hint={t(`role.${role}Desc`)}>
          <Select ariaLabel={t('access.colRole')} value={role} onChange={setRole} options={ROLES.map((r) => ({ value: r, label: t(`role.${r}`) }))} />
        </Field>
      </form>
    </Modal>
  )
}

function PasswordModal({ user, onClose }: { user: PublicUser; onClose: () => void }) {
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const submit = async () => {
    setBusy(true)
    const ok = await run(() => api.patch(`/api/users/${user.id}`, { password }), t('access.passwordSet', { name: user.username }))
    setBusy(false)
    if (ok) onClose()
  }
  return (
    <Modal
      title={t('access.setPasswordFor', { name: user.username })}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="primary" busy={busy} disabled={password.length < MIN_PASSWORD} onClick={submit}>
            {t('access.setPassword')}
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <Field label={t('account.newPassword')} hint={t('auth.passwordHint', { min: MIN_PASSWORD })}>
          <TextInput type="password" autoFocus autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <p className="text-xs text-text-3">{t('access.passwordSignsOut')}</p>
      </div>
    </Modal>
  )
}

function parseModelList(raw: string): string[] {
  return raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
}

function KeysCard() {
  const keys = useQuery({ queryKey: KEYS_KEY, queryFn: () => api.get<{ keys: ApiKeyInfo[] }>('/api/keys') })
  const [creating, setCreating] = useState(false)
  const [editing, setEditing] = useState<ApiKeyInfo | null>(null)
  const [created, setCreated] = useState<{ name: string; secret: string } | null>(null)
  const refresh = () => queryClient.invalidateQueries({ queryKey: KEYS_KEY })
  const revoke = (k: ApiKeyInfo) =>
    window.confirm(t('access.confirmRevoke', { name: k.name })) &&
    run(async () => {
      await api.del(`/api/keys/${k.id}`)
      await refresh()
    }, t('access.revoked', { name: k.name }))

  return (
    <Card
      title={t('access.keys')}
      subtitle={t('access.keysSub')}
      bodyClassName="p-0"
      actions={
        <Button size="sm" variant="primary" icon={<Plus className="size-3.5" />} onClick={() => setCreating(true)}>
          {t('access.createKey')}
        </Button>
      }
    >
      {keys.data && keys.data.keys.length === 0 && (
        <EmptyState icon={<KeyRound className="size-6" />} title={t('access.noKeys')}>
          {t('access.noKeysHint')}
        </EmptyState>
      )}
      {keys.data && keys.data.keys.length > 0 && (
        <ul>
          {keys.data.keys.map((k) => {
            const allowed = k.allowed_models ?? []
            return (
              <li key={k.id} className="flex flex-wrap items-center gap-4 [overflow-wrap:anywhere] border-b border-line-soft px-[1.125rem] py-2.5 last:border-0">
                <div className="min-w-0 flex-[1_1_14rem]">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium">{k.name}</span>
                    <Badge tone={k.scope === 'inference' ? 'accent' : k.scope === 'admin' ? 'red' : 'neutral'}>{t(`scope.${k.scope}`)}</Badge>
                    {k.rate_limit_rpm != null && k.rate_limit_rpm > 0 && (
                      <Badge>{t('access.rpmBadge', { count: k.rate_limit_rpm })}</Badge>
                    )}
                    {k.rate_limit_tpm != null && k.rate_limit_tpm > 0 && (
                      <Badge>{t('access.tpmBadge', { count: k.rate_limit_tpm })}</Badge>
                    )}
                    {allowed.length > 0 && (
                      <Badge tone="violet" title={allowed.join(', ')}>
                        {t('access.modelsCount', { count: allowed.length })}
                      </Badge>
                    )}
                  </div>
                  <div className="font-mono text-xs text-text-3">{k.display}</div>
                  {allowed.length > 0 && (
                    <div className="mt-0.5 truncate font-mono text-[0.6875rem] text-text-3" title={allowed.join(', ')}>
                      {allowed.join(', ')}
                    </div>
                  )}
                </div>
                <div className="text-right text-xs text-text-3">
                  <div>{t('access.createdBy', { date: formatDate(k.created_at), user: k.created_by ?? t('access.cli') })}</div>
                  <div>{k.expires_at ? t('access.expires', { date: formatDate(k.expires_at) }) : t('access.noExpiry')}</div>
                  {k.last_used_at !== undefined && (
                    <div>{k.last_used_at ? t('access.lastUsed', { date: formatDate(k.last_used_at) }) : t('access.neverUsed')}</div>
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  <Button size="sm" variant="ghost" title={t('access.editKey')} icon={<Pencil className="size-3.5" />} onClick={() => setEditing(k)}>
                    <span className="sr-only">{t('access.editKey')}</span>
                  </Button>
                  <Button size="sm" variant="danger" onClick={() => revoke(k)}>
                    {t('access.revoke')}
                  </Button>
                </div>
              </li>
            )
          })}
        </ul>
      )}
      {creating && (
        <CreateKeyModal
          onClose={() => setCreating(false)}
          onCreated={(name, secret) => {
            setCreating(false)
            setCreated({ name, secret })
            void refresh()
          }}
        />
      )}
      {editing && (
        <EditKeyModal
          apiKey={editing}
          onClose={() => setEditing(null)}
          onSaved={() => {
            setEditing(null)
            void refresh()
          }}
        />
      )}
      {created && (
        <Modal title={t('access.keyCreated', { name: created.name })} onClose={() => setCreated(null)} footer={<Button variant="primary" onClick={() => setCreated(null)}>{t('common.done')}</Button>}>
          <div className="flex flex-col gap-3">
            <InfoNote tone="amber">{t('access.copyNow')}</InfoNote>
            <div className="flex items-center gap-2 rounded-md border border-line bg-input px-3 py-2">
              <code className="min-w-0 flex-1 font-mono text-xs break-all">{created.secret}</code>
              <CopyButton value={created.secret} />
            </div>
          </div>
        </Modal>
      )}
    </Card>
  )
}

function CreateKeyModal({ onClose, onCreated }: { onClose: () => void; onCreated: (name: string, secret: string) => void }) {
  const [name, setName] = useState('')
  const [scope, setScope] = useState<KeyScope>('inference')
  const [days, setDays] = useState(0)
  const [rpm, setRpm] = useState(0)
  const [tpm, setTpm] = useState(0)
  const [modelsDraft, setModelsDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const submit = async () => {
    setBusy(true)
    setError(null)
    try {
      const allowedModels = parseModelList(modelsDraft)
      const res = await api.post<{ secret: string }>('/api/keys', {
        name: name.trim(),
        scope,
        expires_in_days: days > 0 ? days : null,
        rate_limit_rpm: rpm > 0 ? rpm : null,
        rate_limit_tpm: tpm > 0 ? tpm : null,
        allowed_models: allowedModels,
      })
      onCreated(name.trim(), res.secret)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal
      title={t('access.createKey')}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="primary" busy={busy} disabled={!name.trim()} onClick={submit}>
            {t('access.create')}
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-4">
        {error && <ErrorNote>{error}</ErrorNote>}
        <Field label={t('access.keyName')}>
          <TextInput autoFocus placeholder={t('access.keyNamePlaceholder')} value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        <Field label={t('access.scope')} hint={t(`scope.${scope}Desc`)}>
          <Select ariaLabel={t('access.scope')} value={scope} onChange={setScope} options={SCOPES.map((s) => ({ value: s, label: t(`scope.${s}`) }))} />
        </Field>
        <Field label={t('access.expiresIn')} hint={t('access.expiresHint')}>
          <NumberInput value={days} min={0} max={3650} onChange={setDays} />
        </Field>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <Field label={t('access.rpmLimit')} hint={t('access.rpmLimitHint')}>
            <NumberInput value={rpm} min={0} max={1_000_000} onChange={setRpm} />
          </Field>
          <Field label={t('access.tpmLimit')} hint={t('access.tpmLimitHint')}>
            <NumberInput value={tpm} min={0} max={100_000_000} onChange={setTpm} />
          </Field>
        </div>
        <Field label={t('access.allowedModels')} hint={t('access.allowedModelsHint')}>
          <TextInput
            className="font-mono"
            placeholder={t('access.allowedModelsPlaceholder')}
            value={modelsDraft}
            onChange={(e) => setModelsDraft(e.target.value)}
          />
        </Field>
      </div>
    </Modal>
  )
}

function EditKeyModal({ apiKey, onClose, onSaved }: { apiKey: ApiKeyInfo; onClose: () => void; onSaved: () => void }) {
  const [rpm, setRpm] = useState(apiKey.rate_limit_rpm ?? 0)
  const [tpm, setTpm] = useState(apiKey.rate_limit_tpm ?? 0)
  const [modelsDraft, setModelsDraft] = useState((apiKey.allowed_models ?? []).join(', '))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const submit = async () => {
    setBusy(true)
    setError(null)
    try {
      const ok = await run(
        () =>
          api.updateKey(apiKey.id, {
            rate_limit_rpm: rpm > 0 ? rpm : null,
            rate_limit_tpm: tpm > 0 ? tpm : null,
            allowed_models: parseModelList(modelsDraft),
          }),
        t('access.keyUpdated', { name: apiKey.name }),
      )
      if (ok) onSaved()
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal
      title={t('access.editKeyFor', { name: apiKey.name })}
      onClose={onClose}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="primary" busy={busy} onClick={submit}>
            {t('common.save')}
          </Button>
        </>
      }
    >
      <div className="flex flex-col gap-4">
        {error && <ErrorNote>{error}</ErrorNote>}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <Field label={t('access.rpmLimit')} hint={t('access.rpmLimitHint')}>
            <NumberInput value={rpm} min={0} max={1_000_000} onChange={setRpm} />
          </Field>
          <Field label={t('access.tpmLimit')} hint={t('access.tpmLimitHint')}>
            <NumberInput value={tpm} min={0} max={100_000_000} onChange={setTpm} />
          </Field>
        </div>
        <Field label={t('access.allowedModels')} hint={t('access.allowedModelsHint')}>
          <TextInput
            className="font-mono"
            placeholder={t('access.allowedModelsPlaceholder')}
            value={modelsDraft}
            onChange={(e) => setModelsDraft(e.target.value)}
          />
        </Field>
      </div>
    </Modal>
  )
}
