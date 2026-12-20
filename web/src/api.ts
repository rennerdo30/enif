import type { KeyLimitsPatch } from './types'

// HTTP client for the Enif management API. Session cookies are HttpOnly; the CSRF token the
// server hands out with the session is echoed on every state-changing request.

let csrfToken: string | null = null

export function setCsrfToken(token: string | null | undefined) {
  csrfToken = token ?? null
}

export function getCsrfToken(): string | null {
  return csrfToken
}

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

type Method = 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'

async function request<T>(method: Method, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  if (method !== 'GET' && csrfToken) headers['X-CSRF-Token'] = csrfToken
  let response: Response
  try {
    response = await fetch(path, {
      method,
      headers,
      credentials: 'same-origin',
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError(0, 'network')
  }
  const text = await response.text()
  const data = text ? safeJson(text) : null
  if (!response.ok) {
    const message =
      (data && typeof data === 'object' && 'error' in data && typeof data.error === 'string'
        ? data.error
        : data && typeof data === 'object' && 'error' in data && typeof data.error === 'object'
          ? String((data.error as { message?: unknown }).message ?? '')
          : '') || response.statusText
    throw new ApiError(response.status, message)
  }
  return data as T
}

function safeJson(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return text
  }
}

function nodeQuery(node?: string | null): string {
  const n = node?.trim()
  return n ? `?node=${encodeURIComponent(n)}` : ''
}

export type DiscoverFormat = 'gguf' | 'safetensors' | 'mlx'

export const api = {
  get: <T>(path: string) => request<T>('GET', path),
  post: <T>(path: string, body?: unknown) => request<T>('POST', path, body ?? {}),
  put: <T>(path: string, body: unknown) => request<T>('PUT', path, body),
  patch: <T>(path: string, body: unknown) => request<T>('PATCH', path, body),
  del: <T>(path: string) => request<T>('DELETE', path),
  convertTools: <T>(node?: string | null) => request<T>('GET', `/api/convert/tools${nodeQuery(node)}`),
  convertStatus: <T>(node?: string | null) => request<T>('GET', `/api/convert${nodeQuery(node)}`),
  convertPlan: <T>(body: Record<string, unknown>, node?: string | null) => {
    const n = node?.trim()
    return request<T>('POST', '/api/convert/plan', n ? { ...body, node: n } : body)
  },
  convertStart: <T>(body: Record<string, unknown>, node?: string | null) => {
    const n = node?.trim()
    return request<T>('POST', '/api/convert', n ? { ...body, node: n } : body)
  },
  convertCancel: <T>(node?: string | null) => request<T>('DELETE', `/api/convert${nodeQuery(node)}`),
  installConvertTool: <T>(kind: string, node?: string | null) => {
    const n = node?.trim()
    return request<T>('POST', '/api/convert/tools/install', n ? { kind, node: n } : { kind })
  },
  updateKey: <T>(id: string, body: KeyLimitsPatch) =>
    request<T>('PATCH', `/api/keys/${encodeURIComponent(id)}`, body),
}
