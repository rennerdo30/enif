import type { ReactNode } from 'react'
import { Loader2 } from 'lucide-react'
import { Shell } from './components/Shell'
import { Toasts } from './components/Toasts'
import { ErrorNote } from './components/ui'
import { t } from './i18n'
import { usePath } from './router'
import { errorMessage, useAppState, useAuthStatus, useLiveEvents } from './state'
import { LoginView } from './views/Login'
import { SetupView } from './views/Setup'

export function App() {
  const auth = useAuthStatus()
  const path = usePath()
  const signedIn = !!auth.data?.me
  const state = useAppState(signedIn)
  useLiveEvents(signedIn && state.isSuccess)

  let content: ReactNode
  if (auth.isPending || (signedIn && state.isPending)) {
    content = <Splash />
  } else if (auth.isError) {
    content = <Centered><ErrorNote>{errorMessage(auth.error)}</ErrorNote></Centered>
  } else if (auth.data.setup_required && (!signedIn || path === '/setup')) {
    content = <SetupView status={auth.data} />
  } else if (!signedIn) {
    content = <LoginView status={auth.data} />
  } else if (state.isError) {
    content = <Centered><ErrorNote>{errorMessage(state.error)}</ErrorNote></Centered>
  } else {
    content = <Shell />
  }

  return (
    <>
      {content}
      <Toasts />
    </>
  )
}

function Centered({ children }: { children: ReactNode }) {
  return <div className="flex h-full items-center justify-center p-6">{children}</div>
}

function Splash() {
  return (
    <Centered>
      <div className="flex items-center gap-2 text-text-3">
        <Loader2 className="size-4 animate-spin" aria-hidden />
        {t('common.loading')}
      </div>
    </Centered>
  )
}
