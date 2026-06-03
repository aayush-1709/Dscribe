/**
 * Typed API client for the Dscribe FastAPI backend.
 *
 * All functions throw an Error with a human-readable message on failure.
 * Import individual named exports or the default `api` object.
 */

import type {
  GenerateResponse,
  IngestionResult,
  RunResult,
  IterationStatus,
  SessionLiveStatus,
} from '@/types'

const BASE = (process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000').replace(/\/$/, '')

// ---------------------------------------------------------------------------
// Core fetch wrapper
// ---------------------------------------------------------------------------

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${BASE}${path}`
  let res: Response
  try {
    res = await fetch(url, { ...init })
  } catch (networkErr) {
    throw new Error(
      `Cannot reach the Dscribe backend at ${BASE}. ` +
        `Make sure the API server is running (uvicorn backend.main:app --reload). ` +
        `Network error: ${networkErr}`
    )
  }

  if (!res.ok) {
    let detail: string
    try {
      const body = await res.json()
      detail = body.detail ?? body.message ?? body.error ?? res.statusText
    } catch {
      detail = res.statusText
    }
    throw new Error(`[${res.status}] ${detail}`)
  }

  return res.json() as Promise<T>
}

// ---------------------------------------------------------------------------
// Ingestion
// ---------------------------------------------------------------------------

/**
 * Upload one or more PDF files and create / extend a session.
 *
 * The backend wraps the result as { session_id, ingestion_result: {...} }.
 * We flatten this so callers always receive a plain IngestionResult where
 * `session_id` is the top-level field (same id as in `ingestion_result`).
 */
export async function ingest(files: File[], sessionId?: string): Promise<IngestionResult> {
  const form = new FormData()
  for (const f of files) form.append('files', f)
  if (sessionId) form.append('session_id', sessionId)

  // Backend returns: { session_id: str, ingestion_result: IngestionResult }
  const raw = await request<{ session_id: string; ingestion_result: IngestionResult }>(
    '/api/ingest',
    { method: 'POST', body: form }
  )

  // Flatten: merge the nested object, with the top-level session_id winning
  return {
    successful_docs: [],
    failed_docs: [],
    total_chunks: 0,
    doc_type_summary: {},
    ...(raw.ingestion_result ?? {}),
    session_id: raw.session_id,
  }
}

/**
 * Send a chat message about a generated discharge summary.
 * The backend uses Gemini + the stored session summary as context.
 */
export async function chat(
  sessionId: string,
  message: string,
  history: Array<{ role: string; content: string }>
): Promise<{ reply: string }> {
  return request<{ reply: string }>(`/api/session/${sessionId}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, history }),
  })
}

// ---------------------------------------------------------------------------
// Agent — synchronous generation (waits for result, may take 1-5 min)
// ---------------------------------------------------------------------------

/**
 * Run the full agent loop synchronously and wait for the complete result.
 * Recommended for production; call this after a successful `ingest`.
 * Long-running (1-5 min) — keep the connection open.
 */
export async function generate(sessionId: string): Promise<GenerateResponse> {
  return request<GenerateResponse>(`/api/session/${sessionId}/generate`, {
    method: 'POST',
    // No default timeout — let the backend's SESSION_TIMEOUT_SECONDS govern it
  })
}

// ---------------------------------------------------------------------------
// Agent — async/background flow (fire-and-forget + SSE progress)
// ---------------------------------------------------------------------------

/**
 * Start the agent in the background.  Returns immediately with stream/result URLs.
 * Use `streamStatus` to follow progress, then `getResult` when done.
 */
export async function run(sessionId: string): Promise<RunResult> {
  return request<RunResult>(`/api/session/${sessionId}/run`, { method: 'POST' })
}

/**
 * Open an SSE (Server-Sent Events) connection for live iteration updates.
 * The `onMessage` callback receives each `SessionLiveStatus` event.
 * Returns a cleanup function; call it to close the connection.
 *
 * @example
 *   const close = streamStatus(sessionId, (evt) => setLive(evt))
 *   // later:
 *   close()
 */
export function streamStatus(
  sessionId: string,
  onMessage: (status: SessionLiveStatus) => void,
  onError?: (err: Event) => void,
  onComplete?: () => void
): () => void {
  const es = new EventSource(`${BASE}/api/session/${sessionId}/status/stream`)

  es.onmessage = (event) => {
    try {
      const data: SessionLiveStatus = JSON.parse(event.data)
      onMessage(data)
      if (data.event === 'complete' || data.event === 'error') {
        es.close()
        onComplete?.()
      }
    } catch {
      // non-JSON keep-alive ping — ignore
    }
  }

  es.onerror = (err) => {
    onError?.(err)
    es.close()
  }

  return () => es.close()
}

// ---------------------------------------------------------------------------
// Results & status
// ---------------------------------------------------------------------------

/**
 * Get the full result after the background agent has finished.
 * Returns HTTP 202 (still running) or the result dict when done.
 */
export async function getResult(sessionId: string): Promise<Record<string, unknown>> {
  return request<Record<string, unknown>>(`/api/session/${sessionId}/result`)
}

export async function getIterations(sessionId: string): Promise<IterationStatus> {
  return request<IterationStatus>(`/api/session/${sessionId}/iterations`)
}

// ---------------------------------------------------------------------------
// Conflicts & reconciliation
// ---------------------------------------------------------------------------

export async function getConflicts(sessionId: string) {
  return request<{ conflicts: unknown[]; total: number }>(`/api/session/${sessionId}/conflicts`)
}

export async function getReconciliation(sessionId: string) {
  return request(`/api/session/${sessionId}/reconciliation`)
}

// ---------------------------------------------------------------------------
// Trace
// ---------------------------------------------------------------------------

export async function getTrace(sessionId: string, format: 'json' | 'summary' = 'summary') {
  return request(`/api/session/${sessionId}/trace?format=${format}`)
}

export async function getTraceFlags(sessionId: string) {
  return request(`/api/session/${sessionId}/trace/flags`)
}

export function getTraceExportUrl(sessionId: string): string {
  return `${BASE}/api/session/${sessionId}/trace/export`
}

// ---------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------

export async function health(): Promise<{
  gemini_available: boolean
  sessions_active: number
  uptime_seconds: number
}> {
  return request('/api/health')
}

// ---------------------------------------------------------------------------
// Default export
// ---------------------------------------------------------------------------

const api = { ingest, generate, run, streamStatus, getResult, getIterations, getConflicts, getReconciliation, getTrace, getTraceFlags, getTraceExportUrl, chat, health }
export default api
