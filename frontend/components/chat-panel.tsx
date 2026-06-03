'use client'

/**
 * Right-side panel with two tabs:
 *   • "Insights"  — agent run stats, conflicts, flags, reconciliation, etc.
 *   • "Chat"      — Gemini-powered Q&A using the generated summary as context.
 */

import React, { useState, useRef, useEffect, useCallback } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle,
  FileText,
  Flag,
  FlaskConical,
  Info,
  Loader,
  MessageCircle,
  Pill,
  Send,
} from 'lucide-react'
import { Card } from './ui/card'
import { Button } from './ui/button'
import { chat } from '@/lib/api'
import { getTraceExportUrl } from '@/lib/api'
import type { GenerateResponse, IngestionResult, SessionLiveStatus } from '@/types'

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------

interface AnalysisPanelProps {
  result: GenerateResponse | null
  liveStatus: SessionLiveStatus | null
  isGenerating: boolean
  ingestResult: IngestionResult | null
  error: string | null
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

type BadgeVariant = 'default' | 'danger' | 'warning' | 'success' | 'info'

function Badge({ label, variant = 'default' }: { label: string; variant?: BadgeVariant }) {
  const styles: Record<BadgeVariant, string> = {
    default: 'bg-muted text-muted-foreground',
    danger:  'bg-red-100 text-red-700',
    warning: 'bg-orange-100 text-orange-700',
    success: 'bg-green-100 text-green-700',
    info:    'bg-blue-100 text-blue-700',
  }
  return <span className={`text-xs px-2 py-0.5 rounded font-semibold ${styles[variant]}`}>{label}</span>
}

function SectionHeader({ icon: Icon, title }: { icon: React.ElementType; title: string }) {
  return (
    <div className="flex items-center gap-2 pb-2 border-b border-border">
      <Icon className="w-4 h-4 text-primary" />
      <h3 className="text-sm font-semibold text-foreground">{title}</h3>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between items-baseline">
      <span className="text-xs text-muted-foreground">{label}</span>
      <span className="text-xs font-semibold text-foreground">{value}</span>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Insights tab
// ---------------------------------------------------------------------------

function LiveProgress({ liveStatus }: { liveStatus: SessionLiveStatus | null }) {
  return (
    <div className="flex-1 overflow-y-auto p-4 space-y-4">
      <div className="flex items-center gap-2">
        <Loader className="w-4 h-4 text-primary animate-spin" />
        <span className="text-sm font-semibold text-foreground">Agent running…</span>
      </div>
      {liveStatus ? (
        <>
          <div>
            <div className="flex justify-between text-xs text-muted-foreground mb-1">
              <span>Iteration {liveStatus.iteration} / {liveStatus.max_iterations}</span>
              <span>{Math.round(liveStatus.progress_percent ?? 0)}%</span>
            </div>
            <div className="h-2 w-full rounded-full bg-muted overflow-hidden">
              <div
                className="h-full bg-primary rounded-full transition-all duration-500"
                style={{ width: `${liveStatus.progress_percent ?? 0}%` }}
              />
            </div>
          </div>
          <div className="space-y-1.5">
            <Stat label="Current step" value={liveStatus.current_step || '—'} />
            <Stat label="Flags raised"  value={String(liveStatus.flags_raised ?? 0)} />
            <Stat label="Tokens used"   value={(liveStatus.tokens_used ?? 0).toLocaleString()} />
            {liveStatus.economy_mode && (
              <p className="text-xs text-orange-600 flex items-center gap-1">
                <AlertTriangle className="w-3 h-3" />
                Economy mode active (token budget low)
              </p>
            )}
          </div>
        </>
      ) : (
        <p className="text-xs text-muted-foreground">Waiting for first iteration…</p>
      )}
    </div>
  )
}

function InsightsContent({ result, ingestResult }: { result: GenerateResponse; ingestResult: IngestionResult | null }) {
  const trace     = result.trace_summary
  const recon     = result.reconciliation_result
  const conflicts = result.conflicts ?? []
  const flags     = result.flags ?? []
  const pending   = result.missing_data_report?.pending_items ?? []
  const missing   = result.missing_data_report?.missing_sections ?? []

  return (
    <div className="flex-1 overflow-y-auto p-4 space-y-5">

      {/* Run summary */}
      <div className="space-y-2">
        <SectionHeader icon={Activity} title="Agent Run Summary" />
        <div className="space-y-1.5">
          <Stat label="Status"       value={result.status} />
          <Stat label="Duration"     value={`${result.elapsed_seconds?.toFixed(0) ?? '—'}s`} />
          <Stat label="Iterations"   value={String(result.total_iterations ?? '—')} />
          <Stat label="Tokens (est)" value={(result.total_tokens_estimated ?? 0).toLocaleString()} />
          {trace && (
            <>
              <Stat label="Agent steps" value={String(trace.total_steps)} />
              <Stat label="Replans"     value={String(trace.replan_count)} />
              {trace.error_count > 0 && <Stat label="Errors" value={String(trace.error_count)} />}
            </>
          )}
          {result.economy_mode_triggered && (
            <p className="text-xs text-orange-600 flex items-center gap-1 pt-1">
              <AlertTriangle className="w-3 h-3" />
              Economy mode was triggered
            </p>
          )}
        </div>
      </div>

      {/* Ingested documents */}
      {ingestResult && Object.keys(ingestResult.doc_type_summary ?? {}).length > 0 && (
        <div className="space-y-2">
          <SectionHeader icon={FileText} title="Ingested Documents" />
          <div className="space-y-1">
            {Object.entries(ingestResult.doc_type_summary ?? {}).map(([type, count]) => (
              <div key={type} className="flex justify-between text-xs">
                <span className="text-muted-foreground capitalize">{type.replace(/_/g, ' ').toLowerCase()}</span>
                <span className="font-medium text-foreground">{count}</span>
              </div>
            ))}
            <div className="flex justify-between text-xs pt-1 border-t border-border">
              <span className="text-muted-foreground">Total chunks</span>
              <span className="font-semibold text-foreground">{ingestResult.total_chunks ?? 0}</span>
            </div>
          </div>
        </div>
      )}

      {/* Conflicts */}
      {conflicts.length > 0 && (
        <div className="space-y-2">
          <SectionHeader icon={AlertTriangle} title={`Conflicts (${conflicts.length})`} />
          <div className="space-y-1.5">
            {conflicts.map((c) => (
              <div key={c.conflict_id} className="text-xs rounded-lg border border-orange-200 bg-orange-50 p-2 space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <span className="font-semibold text-orange-800 capitalize">
                    {c.field_name.replace(/_/g, ' ')}
                  </span>
                  <Badge label={c.severity} variant={c.severity === 'HIGH' ? 'danger' : 'warning'} />
                </div>
                <p className="text-orange-700">{c.explanation}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Flags */}
      {flags.length > 0 && (
        <div className="space-y-2">
          <SectionHeader icon={Flag} title={`Flags (${flags.length})`} />
          <div className="space-y-1.5">
            {flags.map((f, i) => (
              <div key={i} className="text-xs rounded-lg border border-border bg-muted/30 p-2 flex gap-1.5">
                <AlertTriangle className="w-3 h-3 text-orange-500 flex-shrink-0 mt-0.5" />
                <span className="text-foreground">{typeof f === 'string' ? f : JSON.stringify(f)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Medication reconciliation */}
      {recon && (
        <div className="space-y-2">
          <SectionHeader icon={Pill} title="Medication Changes" />
          <div className="space-y-1">
            {(['CONTINUED', 'MODIFIED', 'STOPPED', 'NEW'] as const).map((s) => {
              const n = recon.summary_counts?.[s] ?? 0
              if (!n) return null
              const map = { CONTINUED: { v: 'success' as BadgeVariant, l: 'Continued' }, MODIFIED: { v: 'warning' as BadgeVariant, l: 'Modified' }, STOPPED: { v: 'danger' as BadgeVariant, l: 'Stopped' }, NEW: { v: 'info' as BadgeVariant, l: 'New' } }
              return (
                <div key={s} className="flex justify-between text-xs">
                  <Badge label={map[s].l} variant={map[s].v} />
                  <span className="font-semibold text-foreground">{n}</span>
                </div>
              )
            })}
            {(recon.flags?.length ?? 0) > 0 && (
              <p className="text-xs text-orange-600 flex items-center gap-1 pt-1">
                <AlertTriangle className="w-3 h-3" />
                {recon.flags.length} medication flag(s) require review
              </p>
            )}
          </div>
        </div>
      )}

      {/* Missing / pending */}
      {(pending.length > 0 || missing.length > 0) && (
        <div className="space-y-2">
          <SectionHeader icon={FlaskConical} title="Missing / Pending" />
          <div className="space-y-1.5">
            {pending.map((p, i) => (
              <div key={i} className="text-xs rounded-lg border border-yellow-200 bg-yellow-50 p-2">
                <span className="font-semibold text-yellow-800">[PENDING] {p.test_name}</span>
                {p.date_sent && <span className="text-yellow-700 ml-1">— sent {p.date_sent}</span>}
              </div>
            ))}
            {missing.map((m, i) => (
              <div key={i} className="text-xs rounded-lg border border-border bg-muted/30 p-2 flex gap-1.5">
                <Info className="w-3 h-3 text-muted-foreground flex-shrink-0 mt-0.5" />
                <span className="text-muted-foreground capitalize">{m.section_name.replace(/_/g, ' ')}: not found</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Trace export */}
      {result.session_id && (
        <div className="space-y-2">
          <SectionHeader icon={FileText} title="Audit Trail" />
          <a
            href={getTraceExportUrl(result.session_id)}
            target="_blank"
            rel="noopener noreferrer"
            className="text-xs text-primary hover:underline flex items-center gap-1"
          >
            <FileText className="w-3 h-3" />
            Download full agent trace (.txt)
          </a>
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Chat tab
// ---------------------------------------------------------------------------

interface ChatMsg {
  id: string
  role: 'user' | 'assistant'
  content: string
}

function ChatContent({ sessionId }: { sessionId: string }) {
  const [messages, setMessages] = useState<ChatMsg[]>([
    {
      id: '0',
      role: 'assistant',
      content: 'Hello! I can answer questions about the generated discharge summary. What would you like to know?',
    },
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const sendMessage = useCallback(async () => {
    const text = input.trim()
    if (!text || loading) return

    const userMsg: ChatMsg = { id: Date.now().toString(), role: 'user', content: text }
    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setLoading(true)

    try {
      const history = messages.map((m) => ({ role: m.role, content: m.content }))
      const { reply } = await chat(sessionId, text, history)
      setMessages((prev) => [
        ...prev,
        { id: (Date.now() + 1).toString(), role: 'assistant', content: reply },
      ])
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: (Date.now() + 1).toString(),
          role: 'assistant',
          content: `Sorry, I couldn't get a response. ${err instanceof Error ? err.message : 'Please try again.'}`,
        },
      ])
    } finally {
      setLoading(false)
    }
  }, [input, loading, messages, sessionId])

  return (
    <>
      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3">
        {messages.map((msg) => (
          <div key={msg.id} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            <div
              className={`max-w-[80%] px-3 py-2 rounded-lg text-sm ${
                msg.role === 'user'
                  ? 'bg-primary text-white rounded-br-none'
                  : 'bg-muted text-foreground rounded-bl-none'
              }`}
            >
              {msg.content}
            </div>
          </div>
        ))}
        {loading && (
          <div className="flex justify-start">
            <div className="bg-muted text-foreground px-3 py-2 rounded-lg rounded-bl-none flex items-center gap-2">
              <Loader className="w-3 h-3 animate-spin" />
              <span className="text-sm text-muted-foreground">Thinking…</span>
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="p-3 border-t border-border space-y-2 flex-shrink-0">
        <div className="flex gap-2">
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && sendMessage()}
            placeholder="Ask about this summary…"
            disabled={loading}
            className="flex-1 text-sm rounded-md border border-input bg-background px-3 py-2 focus:outline-none focus:ring-2 focus:ring-ring disabled:opacity-50"
          />
          <Button
            onClick={sendMessage}
            size="icon"
            disabled={loading || !input.trim()}
            className="bg-primary hover:bg-primary/90 text-white flex-shrink-0"
          >
            <Send className="w-4 h-4" />
          </Button>
        </div>
        <p className="text-xs text-muted-foreground">
          AI assistant — always verify with source documents.
        </p>
      </div>
    </>
  )
}

function NoChatYet() {
  return (
    <div className="flex-1 flex flex-col items-center justify-center p-6 gap-3 text-center">
      <MessageCircle className="w-8 h-8 text-muted-foreground/40" />
      <p className="text-sm text-muted-foreground">
        Generate a discharge summary first, then chat with the AI about the results.
      </p>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Main export
// ---------------------------------------------------------------------------

export function AnalysisPanel({ result, liveStatus, isGenerating, ingestResult, error }: AnalysisPanelProps) {
  const [tab, setTab] = useState<'insights' | 'chat'>('insights')

  const tabClass = (active: boolean) =>
    `flex-1 text-xs font-medium py-2 transition-colors ${
      active
        ? 'text-primary border-b-2 border-primary'
        : 'text-muted-foreground hover:text-foreground border-b border-border'
    }`

  return (
    <div className="w-96 bg-white border-l border-border flex flex-col h-full">
      {/* Header */}
      <div className="h-14 px-4 border-b border-border flex items-center gap-2 flex-shrink-0">
        <Activity className="w-4 h-4 text-primary" />
        <h2 className="text-sm font-semibold text-foreground flex-1">Agent Analysis</h2>
        {isGenerating && (
          <span className="text-xs text-muted-foreground flex items-center gap-1">
            <Loader className="w-3 h-3 animate-spin" />
            Running
          </span>
        )}
        {result && !isGenerating && (
          <Badge
            label={result.status}
            variant={result.status === 'COMPLETE' ? 'success' : result.status === 'PARTIAL' ? 'warning' : 'danger'}
          />
        )}
      </div>

      {/* Tabs */}
      <div className="flex flex-shrink-0 border-b border-border">
        <button onClick={() => setTab('insights')} className={tabClass(tab === 'insights')}>
          Insights
        </button>
        <button onClick={() => setTab('chat')} className={tabClass(tab === 'chat')}>
          Chat
        </button>
      </div>

      {/* Error state */}
      {error && tab === 'insights' && (
        <div className="flex-1 p-4">
          <Card className="p-4 border-destructive bg-red-50">
            <div className="flex gap-2">
              <AlertTriangle className="w-4 h-4 text-destructive flex-shrink-0" />
              <div>
                <p className="text-sm font-semibold text-destructive">Error</p>
                <p className="text-xs text-destructive/80 mt-1">{error}</p>
              </div>
            </div>
          </Card>
        </div>
      )}

      {/* Insights tab content */}
      {!error && tab === 'insights' && (
        isGenerating
          ? <LiveProgress liveStatus={liveStatus} />
          : result
            ? <InsightsContent result={result} ingestResult={ingestResult} />
            : (
              <div className="flex-1 flex flex-col items-center justify-center p-6 gap-3 text-center">
                <CheckCircle className="w-8 h-8 text-muted-foreground/40" />
                <p className="text-sm text-muted-foreground">
                  Upload documents and generate a summary to see agent insights here.
                </p>
              </div>
            )
      )}

      {/* Chat tab content */}
      {tab === 'chat' && (
        result?.session_id
          ? <ChatContent sessionId={result.session_id} />
          : <NoChatYet />
      )}
    </div>
  )
}

export default AnalysisPanel
