'use client'

import React, { useState, useEffect, useCallback, useRef } from 'react'
import { TopNav } from '@/components/top-nav'
import { BottomStatusBar } from '@/components/bottom-status-bar'
import { LeftSidebar } from '@/components/left-sidebar'
import { AnalysisPanel } from '@/components/chat-panel'
import { DischargeSummaryDisplay } from '@/components/discharge-summary-display'
import { ingest, run, streamStatus, getResult, generate } from '@/lib/api'
import type { GenerateResponse, IngestionResult, SessionLiveStatus } from '@/types'

// ---------------------------------------------------------------------------
// App-level state machine
// ---------------------------------------------------------------------------

type AppState = 'idle' | 'uploading' | 'generating' | 'complete' | 'error'

interface StatusInfo {
  type: 'idle' | 'processing' | 'complete' | 'warning'
  message: string
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function deriveStatus(appState: AppState, live: SessionLiveStatus | null, error: string | null, result: GenerateResponse | null): StatusInfo {
  if (appState === 'error') return { type: 'warning', message: error ?? 'An error occurred.' }
  if (appState === 'uploading') return { type: 'processing', message: 'Uploading documents…' }
  if (appState === 'generating') {
    if (live) return { type: 'processing', message: `Generating summary — step ${live.iteration}/${live.max_iterations} (${Math.round(live.progress_percent)}%)` }
    return { type: 'processing', message: 'Starting agent…' }
  }
  if (appState === 'complete' && result) {
    const flags = result.flags?.length ?? 0
    const conflicts = result.conflicts?.length ?? 0
    if (result.status === 'FAILED') return { type: 'warning', message: 'Generation failed. Partial data may be available.' }
    if (result.is_partial) return { type: 'warning', message: `Summary is incomplete. ${result.partial_warning ?? ''}` }
    if (conflicts > 0) return { type: 'warning', message: `Summary ready — ${conflicts} conflict(s) require clinician review.` }
    if (flags > 0) return { type: 'warning', message: `Summary ready — ${flags} clinical flag(s) require attention.` }
    return { type: 'complete', message: `Discharge summary ready. Generated in ${result.elapsed_seconds?.toFixed(0) ?? '?'}s.` }
  }
  return { type: 'idle', message: 'Upload patient documents to generate a discharge summary.' }
}

function extractPatientHeader(result: GenerateResponse | null): { name: string; mrn: string; admissionDate: string; dischargeDate: string } | null {
  if (!result?.discharge_summary) return null
  const s = result.discharge_summary as Record<string, unknown>

  // Try common key patterns the agent might use
  const name = (s.patient_name ?? s.name ?? (s.patient_demographics as Record<string, unknown> | undefined)?.name ?? '') as string
  const mrn = (s.mrn ?? s.MRN ?? (s.patient_demographics as Record<string, unknown> | undefined)?.mrn ?? '') as string
  const admissionDate = (s.admission_date ?? s.admissionDate ?? (s.admission_details as Record<string, unknown> | undefined)?.admission_date ?? '') as string
  const dischargeDate = (s.discharge_date ?? s.dischargeDate ?? (s.admission_details as Record<string, unknown> | undefined)?.discharge_date ?? '') as string

  if (!name && !mrn) return null
  return { name: name || 'Unknown Patient', mrn: mrn || '—', admissionDate: admissionDate || '—', dischargeDate: dischargeDate || '—' }
}

// ---------------------------------------------------------------------------
// Page component
// ---------------------------------------------------------------------------

export default function DscribePage() {
  const [appState, setAppState] = useState<AppState>('idle')
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [ingestResult, setIngestResult] = useState<IngestionResult | null>(null)
  const [liveStatus, setLiveStatus] = useState<SessionLiveStatus | null>(null)
  const [result, setResult] = useState<GenerateResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  // Keep ref for SSE cleanup
  const sseCloseRef = useRef<(() => void) | null>(null)

  // Cleanup SSE on unmount
  useEffect(() => () => { sseCloseRef.current?.() }, [])

  // ---------------------------------------------------------------------------
  // Upload handler (called by LeftSidebar)
  // ---------------------------------------------------------------------------

  const handleUpload = useCallback(async (files: File[]) => {
    if (!files.length) return

    setAppState('uploading')
    setError(null)
    setResult(null)
    setLiveStatus(null)

    try {
      const ingested = await ingest(files)
      setIngestResult(ingested)
      setSessionId(ingested.session_id)
      setAppState('generating')

      // Start SSE stream for live progress
      const close = streamStatus(
        ingested.session_id,
        (status) => setLiveStatus(status),
        () => { /* SSE error — the generate call will surface any real error */ },
        () => { /* SSE complete — handled below when generate() resolves */ }
      )
      sseCloseRef.current = close

      // Run generation synchronously (waits for full result)
      // This also starts the agent on the backend. Timeout is controlled server-side.
      const generated = await generate(ingested.session_id)

      // Close SSE stream now that we have the full result
      close()
      sseCloseRef.current = null

      setResult(generated)
      setAppState('complete')
    } catch (err) {
      sseCloseRef.current?.()
      sseCloseRef.current = null
      setError(err instanceof Error ? err.message : String(err))
      setAppState('error')
    }
  }, [])

  // ---------------------------------------------------------------------------
  // Derived values
  // ---------------------------------------------------------------------------

  const status = deriveStatus(appState, liveStatus, error, result)
  const patientHeader = extractPatientHeader(result)
  const flagCount = result?.flags?.length ?? (result?.conflicts?.filter(c => c.severity === 'HIGH').length ?? 0)

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------

  return (
    <div className="flex flex-col h-screen bg-background">
      {/* Top Navigation */}
      <TopNav flagCount={flagCount} sessionId={sessionId} />

      {/* Main Content — Three Panel Layout */}
      <div className="flex flex-1 overflow-hidden">

        {/* Left Sidebar — Upload & Session */}
        <div className="hidden lg:block">
          <LeftSidebar
            onUpload={handleUpload}
            isUploading={appState === 'uploading' || appState === 'generating'}
            sessionId={sessionId}
            ingestResult={ingestResult}
          />
        </div>

        {/* Centre — Discharge Summary */}
        <div className="flex-1 overflow-y-auto bg-white">
          {appState === 'idle' ? (
            /* Upload prompt */
            <div className="flex flex-col items-center justify-center h-full gap-6 text-center px-8">
              <div className="w-16 h-16 rounded-2xl bg-primary/10 flex items-center justify-center">
                <span className="text-3xl font-bold text-primary">D</span>
              </div>
              <div>
                <h2 className="text-2xl font-bold text-foreground mb-2">Welcome to Dscribe</h2>
                <p className="text-muted-foreground max-w-md">
                  Upload patient PDF documents in the left sidebar to generate an AI-assisted
                  discharge summary. All clinical content is sourced directly from your documents.
                </p>
              </div>
              <p className="text-xs text-muted-foreground border border-dashed rounded-lg px-4 py-2">
                Supports: Admission notes, lab reports, medication charts, consultation sheets, progress notes
              </p>
            </div>
          ) : (
            <div className="max-w-4xl mx-auto px-6 py-6">
              {/* Patient Header */}
              <div className="mb-6 pb-6 border-b border-border">
                {patientHeader ? (
                  <>
                    <h2 className="text-2xl font-bold text-foreground mb-2">
                      Discharge Summary — {patientHeader.name}
                    </h2>
                    <div className="grid grid-cols-3 gap-4 mt-4">
                      <div>
                        <p className="text-xs font-semibold text-muted-foreground uppercase">MRN</p>
                        <p className="text-sm font-medium text-foreground">{patientHeader.mrn}</p>
                      </div>
                      <div>
                        <p className="text-xs font-semibold text-muted-foreground uppercase">Admission</p>
                        <p className="text-sm font-medium text-foreground">{patientHeader.admissionDate}</p>
                      </div>
                      <div>
                        <p className="text-xs font-semibold text-muted-foreground uppercase">Discharge</p>
                        <p className="text-sm font-medium text-foreground">{patientHeader.dischargeDate}</p>
                      </div>
                    </div>
                  </>
                ) : (
                  <h2 className="text-2xl font-bold text-foreground mb-2">Discharge Summary</h2>
                )}
              </div>

              <DischargeSummaryDisplay
                result={result}
                isLoading={appState === 'generating'}
                liveStatus={liveStatus}
              />
            </div>
          )}
        </div>

        {/* Right Panel — Agent Analysis */}
        <div className="hidden lg:block">
          <AnalysisPanel
            result={result}
            liveStatus={liveStatus}
            isGenerating={appState === 'generating'}
            ingestResult={ingestResult}
            error={error}
          />
        </div>
      </div>

      {/* Bottom Status Bar */}
      <BottomStatusBar status={status.type} message={status.message} />
    </div>
  )
}
