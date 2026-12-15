import { useEffect, useState, type ReactNode } from 'react'
import { RotateCw, Save } from 'lucide-react'
import { api } from '../api'
import {
  Badge,
  Button,
  Card,
  CopyButton,
  Field,
  InfoNote,
  NumberInput,
  Segmented,
  Select,
  TextInput,
  Toggle,
} from '../components/ui'
import { t } from '../i18n'
import { run, toast, useAppData } from '../state'
import type { AppConfig, Role } from '../types'

const SECONDS_PER_MINUTE = 60
const IDLE_OPTIONS = [0, 300, 1800, 3600, 14400]
const ROLE_OPTIONS: Role[] = ['viewer', 'operator', 'admin']

type Secrets = { hf_token?: string; api_key?: string; oidc_client_secret?: string }

function ListInput({value,onChange}:{value:string[];onChange:(items:string[])=>void}) {
  const [editing,setEditing]=useState<string>()
  return <TextInput className="font-mono" value={editing ?? value.join(', ')}
    onBlur={()=>setEditing(undefined)}
    onChange={e=>{setEditing(e.target.value);onChange(textToList(e.target.value))}}/>
}

function textToList(text: string) {
  return text
    .split(/[,\n]/)
    .map((s) => s.trim())
    .filter(Boolean)
}

export function SettingsView() {
  const { config } = useAppData()
  const savedJson = JSON.stringify(config.config)
  const [draft, setDraft] = useState<AppConfig>(config.config)
  const [secrets, setSecrets] = useState<Secrets>({})
  const [busy, setBusy] = useState(false)
  const [restartNeeded, setRestartNeeded] = useState(false)
  useEffect(() => setDraft(JSON.parse(savedJson) as AppConfig), [savedJson])
  const dirty = JSON.stringify(draft) !== savedJson || Object.keys(secrets).length > 0

  const update = (fn: (c: AppConfig) => void) =>
    setDraft((prev) => {
      const next = structuredClone(prev)
      fn(next)
      return next
    })

  const save = async () => {
    setBusy(true)
    await run(async () => {
      const res = await api.put<{ restart_required: boolean }>('/api/config', { config: draft, secrets })
      setSecrets({})
      if (res.restart_required) setRestartNeeded(true)
      toast(t('settings.saved'))
    })
    setBusy(false)
  }

  const restart = () =>
    run(async () => {
      const res = await api.post<{ host: string; port: number }>('/api/gateway/restart')
      setRestartNeeded(false)
      toast(t('settings.restarting'))
      if (String(res.port) !== window.location.port && window.location.port !== '') {
        const host = res.host === '0.0.0.0' || res.host === '::' ? window.location.hostname : res.host
        window.setTimeout(() => window.location.assign(`${window.location.protocol}//${host}:${res.port}/settings`), 1500)
      }
    })

  const srv = draft.server
  const oidc = draft.auth.oidc
  const proxy = draft.auth.proxy
  const callback = `${(draft.web.public_url || window.location.origin).replace(/\/$/, '')}/api/auth/oidc/callback`

  return (
    <div className="mx-auto flex max-w-[68.75rem] flex-col gap-[0.875rem] pb-16">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="flex-1 text-2xl font-semibold">{t('nav.settings')}</h1>
        <Button variant="primary" icon={<Save className="size-3.5" />} onClick={save} busy={busy} disabled={!dirty}>
          {t('settings.save')}
        </Button>
      </div>
      {restartNeeded && (
        <InfoNote tone="amber">
          <div className="flex flex-wrap items-center gap-3">
            <span className="flex-1">{t('settings.restartNeeded')}</span>
            <Button size="sm" icon={<RotateCw className="size-3.5" />} onClick={restart}>
              {t('settings.restartNow')}
            </Button>
          </div>
        </InfoNote>
      )}

      <Section title={t('settings.gateway')} description={t('settings.gatewayDesc')}>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Field label={t('settings.listen')} hint={t('settings.listenHint')}>
            <Segmented
              ariaLabel={t('settings.listen')}
              value={srv.host === '0.0.0.0' ? 'lan' : srv.host === '127.0.0.1' ? 'local' : 'custom'}
              onChange={(v) => v !== 'custom' && update((c) => void (c.server.host = v === 'lan' ? '0.0.0.0' : '127.0.0.1'))}
              options={[
                { value: 'local', label: t('settings.localhost') },
                { value: 'lan', label: t('settings.network') },
                { value: 'custom', label: t('settings.custom') },
              ]}
            />
          </Field>
          <Field label={t('settings.host')}>
            <TextInput className="font-mono" value={srv.host} onChange={(e) => update((c) => void (c.server.host = e.target.value))} />
          </Field>
          <Field label={t('settings.port')}>
            <NumberInput value={srv.port} min={1} max={65535} onChange={(v) => update((c) => void (c.server.port = v))} />
          </Field>
        </div>
        <Toggle checked={srv.cors_enabled} onChange={(v) => update((c) => void (c.server.cors_enabled = v))} label={t('settings.cors')} description={t('settings.corsDesc')} />
      </Section>

      <Section title={t('settings.scheduling')} description={t('settings.schedulingDesc')}>
        <Toggle checked={srv.auto_recovery} onChange={(v) => update((c) => void (c.server.auto_recovery = v))} label={t('settings.recovery')} description={t('settings.recoveryDesc')} />
        <Toggle checked={srv.predictive_loading} disabled={!srv.jit_load} onChange={(v) => update((c) => void (c.server.predictive_loading = v))} label={t('settings.predict')} description={t('settings.predictDesc')} />
        <Toggle checked={srv.automatic_health_checks} onChange={(v) => update((c) => void (c.server.automatic_health_checks = v))} label={t('settings.checks')} description={t('settings.checksDesc')} />
        <Toggle checked={srv.jit_load} onChange={(v) => update((c) => void (c.server.jit_load = v))} label={t('settings.jit')} description={t('settings.jitDesc')} />
        <Toggle
          checked={srv.vram_aware_scheduling}
          onChange={(v) => update((c) => void (c.server.vram_aware_scheduling = v))}
          label={t('settings.vramAware')}
          description={t('settings.vramAwareDesc')}
        />
        <Field label={t('settings.reserve')} hint={t('settings.reserveHint')}><NumberInput value={srv.reserve_mib_per_gpu ?? 0} min={0} max={1048576} onChange={v => update(c => void (c.server.reserve_mib_per_gpu=v))}/></Field>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
          <Field label={t('settings.maxModels')} hint={t('settings.maxModelsHint')}>
            <NumberInput value={srv.max_loaded_models} min={1} max={64} onChange={(v) => update((c) => void (c.server.max_loaded_models = v))} />
          </Field>
          <Field label={t('settings.idleUnload')}>
            <Select
              ariaLabel={t('settings.idleUnload')}
              value={String(srv.idle_ttl_secs)}
              onChange={(v) => update((c) => void (c.server.idle_ttl_secs = Number(v)))}
              options={[...new Set([...IDLE_OPTIONS, srv.idle_ttl_secs])].map((s) => ({
                value: String(s),
                label: s === 0 ? t('settings.never') : t('settings.minutes', { count: Math.round(s / SECONDS_PER_MINUTE) }),
              }))}
            />
          </Field>
          <Field label={t('settings.queueTimeout')} hint={t('settings.seconds')}>
            <NumberInput value={srv.queue_timeout_secs} min={1} max={86400} onChange={(v) => update((c) => void (c.server.queue_timeout_secs = v))} />
          </Field>
          <Field label={t('settings.queueLength')}>
            <NumberInput value={srv.max_queue_length} min={1} max={100000} onChange={(v) => update((c) => void (c.server.max_queue_length = v))} />
          </Field>
        </div>
      </Section>

      <Section title={t('settings.apiAccess')} description={t('settings.apiAccessDesc')}>
        <Toggle
          checked={draft.auth.require_api_key}
          onChange={(v) => update((c) => void (c.auth.require_api_key = v))}
          label={t('settings.requireKey')}
          description={t('settings.requireKeyDesc')}
        />
        <SecretField
          label={t('settings.legacyKey')}
          hint={t('settings.legacyKeyHint')}
          isSet={config.secrets.api_key}
          value={secrets.api_key}
          onChange={(v) => setSecrets((s) => ({ ...s, api_key: v }))}
        />
      </Section>

      <Section title={t('settings.storage')} description={t('settings.storageDesc')}>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <Field label={t('settings.modelsDir')}>
            <TextInput className="font-mono" value={draft.models_dir} onChange={(e) => update((c) => void (c.models_dir = e.target.value))} />
          </Field>
          <Field label={t('settings.extraDirs')} hint={t('settings.listHint')}>
            <ListInput value={draft.extra_model_dirs} onChange={items => update(c => void (c.extra_model_dirs = items))} />
          </Field>
          <Field label={t('settings.runtimeDir')}>
            <TextInput className="font-mono" value={draft.runtime_dir} onChange={(e) => update((c) => void (c.runtime_dir = e.target.value))} />
          </Field>
          <Field label={t('settings.customBinary')} hint={t('settings.customBinaryHint')}>
            <TextInput
              className="font-mono"
              value={draft.custom_llama_server_path ?? ''}
              onChange={(e) => update((c) => void (c.custom_llama_server_path = e.target.value.trim() ? e.target.value : null))}
            />
          </Field>
        </div>
        <SecretField
          label={t('settings.hfToken')}
          hint={t('settings.hfTokenHint')}
          isSet={config.secrets.hf_token}
          value={secrets.hf_token}
          onChange={(v) => setSecrets((s) => ({ ...s, hf_token: v }))}
        />
      </Section>

      <Section title={t('settings.web')} description={t('settings.webDesc')}>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <Field label={t('settings.publicUrl')} hint={t('settings.publicUrlHint')}>
            <TextInput
              className="font-mono"
              placeholder="https://enif.example.com"
              value={draft.web.public_url ?? ''}
              onChange={(e) => update((c) => void (c.web.public_url = e.target.value.trim() ? e.target.value.trim() : null))}
            />
          </Field>
          <Field label={t('settings.sessionHours')}>
            <NumberInput value={draft.web.session_ttl_hours} min={1} max={8760} onChange={(v) => update((c) => void (c.web.session_ttl_hours = v))} />
          </Field>
          <Field label={t('settings.trustedProxies')} hint={t('settings.listHint')}>
            <ListInput value={draft.web.trusted_proxies} onChange={items => update(c => void (c.web.trusted_proxies = items))} />
          </Field>
        </div>
        <Toggle
          checked={draft.web.trust_proxy_headers}
          onChange={(v) => update((c) => void (c.web.trust_proxy_headers = v))}
          label={t('settings.trustHeaders')}
          description={t('settings.trustHeadersDesc')}
        />
      </Section>

      <Section title={t('settings.signIn')} description={t('settings.signInDesc')}>
        <Toggle checked={draft.auth.local_login} onChange={(v) => update((c) => void (c.auth.local_login = v))} label={t('settings.localLogin')} description={t('settings.localLoginDesc')} />

        <SubSection title={t('settings.oidc')} badge={oidc.enabled ? t('settings.enabled') : undefined}>
          <Toggle checked={oidc.enabled} onChange={(v) => update((c) => void (c.auth.oidc.enabled = v))} label={t('settings.oidcEnable')} description={t('settings.oidcDesc')} />
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <Field label={t('settings.oidcName')}>
              <TextInput value={oidc.display_name} onChange={(e) => update((c) => void (c.auth.oidc.display_name = e.target.value))} />
            </Field>
            <Field label={t('settings.oidcIssuer')} hint={t('settings.oidcIssuerHint')}>
              <TextInput className="font-mono" placeholder="https://gitlab.example.com" value={oidc.issuer_url} onChange={(e) => update((c) => void (c.auth.oidc.issuer_url = e.target.value.trim()))} />
            </Field>
            <Field label={t('settings.oidcClientId')}>
              <TextInput className="font-mono" value={oidc.client_id} onChange={(e) => update((c) => void (c.auth.oidc.client_id = e.target.value.trim()))} />
            </Field>
            <SecretField
              label={t('settings.oidcSecret')}
              hint={t('settings.oidcSecretHint')}
              isSet={config.secrets.oidc_client_secret}
              value={secrets.oidc_client_secret}
              onChange={(v) => setSecrets((s) => ({ ...s, oidc_client_secret: v }))}
            />
            <Field label={t('settings.oidcScopes')} hint={t('settings.listHint')}>
              <ListInput value={oidc.scopes} onChange={items => update(c => void (c.auth.oidc.scopes = items))} />
            </Field>
            <Field label={t('settings.oidcGroupsClaim')}>
              <TextInput className="font-mono" value={oidc.groups_claim} onChange={(e) => update((c) => void (c.auth.oidc.groups_claim = e.target.value.trim()))} />
            </Field>
            <Field label={t('settings.allowedGroups')} hint={t('settings.allowedGroupsHint')}>
              <ListInput value={oidc.allowed_groups} onChange={items => update(c => void (c.auth.oidc.allowed_groups = items))} />
            </Field>
            <Field label={t('settings.adminGroups')}>
              <ListInput value={oidc.admin_groups} onChange={items => update(c => void (c.auth.oidc.admin_groups = items))} />
            </Field>
            <Field label={t('settings.operatorGroups')}>
              <ListInput value={oidc.operator_groups} onChange={items => update(c => void (c.auth.oidc.operator_groups = items))} />
            </Field>
            <Field label={t('settings.defaultRole')}>
              <Select
                ariaLabel={t('settings.defaultRole')}
                value={oidc.default_role}
                onChange={(v) => update((c) => void (c.auth.oidc.default_role = v))}
                options={ROLE_OPTIONS.map((r) => ({ value: r, label: t(`role.${r}`) }))}
              />
            </Field>
          </div>
          <Toggle
            checked={oidc.auto_create_users}
            onChange={(v) => update((c) => void (c.auth.oidc.auto_create_users = v))}
            label={t('settings.autoCreate')}
            description={t('settings.autoCreateDesc')}
          />
          <div className="flex flex-wrap items-center gap-2 rounded-md border border-line-soft bg-input px-3 py-2">
            <span className="text-xs text-text-3">{t('settings.callbackUrl')}</span>
            <code className="min-w-0 flex-1 truncate font-mono text-xs">{callback}</code>
            <CopyButton value={callback} />
          </div>
        </SubSection>

        <SubSection title={t('settings.proxyAuth')} badge={proxy.enabled ? t('settings.enabled') : undefined}>
          <Toggle checked={proxy.enabled} onChange={(v) => update((c) => void (c.auth.proxy.enabled = v))} label={t('settings.proxyEnable')} description={t('settings.proxyDesc')} />
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Field label={t('settings.userHeader')}>
              <TextInput className="font-mono" value={proxy.user_header} onChange={(e) => update((c) => void (c.auth.proxy.user_header = e.target.value.trim()))} />
            </Field>
            <Field label={t('settings.emailHeader')}>
              <TextInput className="font-mono" value={proxy.email_header} onChange={(e) => update((c) => void (c.auth.proxy.email_header = e.target.value.trim()))} />
            </Field>
            <Field label={t('settings.groupsHeader')}>
              <TextInput className="font-mono" value={proxy.groups_header} onChange={(e) => update((c) => void (c.auth.proxy.groups_header = e.target.value.trim()))} />
            </Field>
            <Field label={t('settings.adminGroups')}>
              <ListInput value={proxy.admin_groups} onChange={items => update(c => void (c.auth.proxy.admin_groups = items))} />
            </Field>
            <Field label={t('settings.operatorGroups')}>
              <ListInput value={proxy.operator_groups} onChange={items => update(c => void (c.auth.proxy.operator_groups = items))} />
            </Field>
            <Field label={t('settings.defaultRole')}>
              <Select
                ariaLabel={t('settings.defaultRole')}
                value={proxy.default_role}
                onChange={(v) => update((c) => void (c.auth.proxy.default_role = v))}
                options={ROLE_OPTIONS.map((r) => ({ value: r, label: t(`role.${r}`) }))}
              />
            </Field>
          </div>
          <p className="text-xs text-text-3">{t('settings.proxyTrustNote')}</p>
        </SubSection>
      </Section>
    </div>
  )
}

function Section({ title, description, children }: { title: string; description: string; children: ReactNode }) {
  return (
    <Card title={title} subtitle={description}>
      <div className="flex flex-col gap-4">{children}</div>
    </Card>
  )
}

function SubSection({ title, badge, children }: { title: string; badge?: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-4 border-t border-line-soft pt-4">
      <div className="flex items-center gap-2">
        <h3 className="text-[0.8125rem] font-semibold">{title}</h3>
        {badge && <Badge tone="green">{badge}</Badge>}
      </div>
      {children}
    </div>
  )
}

/** Write-only secret: shows whether a value is stored; typing replaces it, "Clear" removes it. */
function SecretField({
  label,
  hint,
  isSet,
  value,
  onChange,
}: {
  label: string
  hint?: string
  isSet: boolean
  value: string | undefined
  onChange: (v: string | undefined) => void
}) {
  const cleared = value === ''
  return (
    <Field label={label} hint={hint}>
      <div className="flex gap-2">
        <TextInput
          type="password"
          autoComplete="off"
          placeholder={cleared ? t('settings.willClear') : isSet ? t('settings.secretSet') : t('settings.secretUnset')}
          value={value ?? ''}
          onChange={(e) => onChange(e.target.value === '' ? undefined : e.target.value)}
        />
        {isSet && !cleared && (
          <Button variant="ghost" onClick={() => onChange('')}>
            {t('settings.clear')}
          </Button>
        )}
      </div>
    </Field>
  )
}
