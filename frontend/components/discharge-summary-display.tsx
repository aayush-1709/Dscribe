'use client'

import React from 'react'
import { AlertTriangle, Clock, CheckCircle, AlertCircle } from 'lucide-react'
import { DischargeSummarySection } from './discharge-summary-section'
import { Card } from './ui/card'
import { Skeleton } from './ui/skeleton'
import type { GenerateResponse, MedicationChange, DiffTableRow, Conflict, SessionLiveStatus } from '@/types'

// ---------------------------------------------------------------------------
// Props
// ---------------------------------------------------------------------------

interface DischargeSummaryDisplayProps {
  result: GenerateResponse | null
  isLoading: boolean
  liveStatus: SessionLiveStatus | null
}

// ---------------------------------------------------------------------------
// Helpers — detect special value types from the agent
// ---------------------------------------------------------------------------

function isMissing(v: unknown): boolean {
  return typeof v === 'string' && (v.startsWith('[MISSING') || v.includes('Not found in source'))
}

function isPending(v: unknown): boolean {
  return typeof v === 'string' && v.startsWith('[PENDING')
}

function isConflict(v: unknown): boolean {
  return typeof v === 'string' && v.startsWith('[CONFLICT')
}

function renderValue(v: unknown): React.ReactNode {
  if (v == null) return <span className="text-muted-foreground italic">—</span>
  if (typeof v === 'object') return <pre className="text-xs whitespace-pre-wrap">{JSON.stringify(v, null, 2)}</pre>
  const s = String(v)
  if (isMissing(s)) return <span className="text-destructive text-xs italic">{s}</span>
  if (isPending(s)) return <span className="text-orange-600 text-xs italic">{s}</span>
  if (isConflict(s)) return <span className="text-orange-700 text-xs font-semibold">{s}</span>
  return s
}

// Convert a dict section to DischargeSummarySection-compatible field array
function dictToFields(obj: Record<string, unknown>) {
  return Object.entries(obj).map(([key, val]) => ({
    label: key.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()),
    value: Array.isArray(val)
      ? val.map(String).join(', ')
      : typeof val === 'object' && val !== null
        ? JSON.stringify(val)
        : String(val ?? '—'),
    warning: isPending(val) || isConflict(val),
    warningMessage: isConflict(val) ? 'Conflict — clinician must resolve' : undefined,
  }))
}

// Known top-level section keys and display labels (order matters)
const KNOWN_SECTIONS: Array<{ key: string; label: string }> = [
  { key: 'patient_demographics', label: 'Patient Demographics' },
  { key: 'demographics',         label: 'Patient Demographics' },
  { key: 'admission_details',    label: 'Admission Details' },
  { key: 'diagnoses',            label: 'Diagnoses' },
  { key: 'principal_diagnosis',  label: 'Principal Diagnosis' },
  { key: 'hospital_course',      label: 'Hospital Course' },
  { key: 'procedures',           label: 'Procedures & Interventions' },
  { key: 'investigations',       label: 'Key Investigations' },
  { key: 'laboratory_results',   label: 'Laboratory Results' },
  { key: 'allergies',            label: 'Allergies' },
  { key: 'pending_investigations', label: 'Pending Investigations' },
  { key: 'pending_results',      label: 'Pending Results' },
  { key: 'follow_up_instructions', label: 'Follow-up Plan' },
  { key: 'follow_up',            label: 'Follow-up Plan' },
  { key: 'discharge_condition',  label: 'Discharge Condition & Instructions' },
  { key: 'discharge_instructions', label: 'Discharge Instructions' },
]

// Medication-specific keys — rendered separately
const MED_KEYS = new Set(['discharge_medications', 'medications', 'medication_list'])

// ---------------------------------------------------------------------------
// Loading skeleton
// ---------------------------------------------------------------------------

function SummarySkeleton({ liveStatus }: { liveStatus: SessionLiveStatus | null }) {
  return (
    <div className="space-y-4">
      {liveStatus && (
        <Card className="p-4 border border-primary/30 bg-primary/5">
          <div className="flex items-center gap-3">
            <Clock className="w-5 h-5 text-primary animate-pulse flex-shrink-0" />
            <div>
              <p className="text-sm font-semibold text-primary">Generating discharge summary…</p>
              <p className="text-xs text-muted-foreground mt-0.5">
                Step {liveStatus.iteration} of {liveStatus.max_iterations} &nbsp;·&nbsp;
                {Math.round(liveStatus.progress_percent)}% complete &nbsp;·&nbsp;
                {liveStatus.current_step || 'processing'}
              </p>
              <div className="mt-2 h-1.5 w-full rounded-full bg-muted overflow-hidden">
                <div
                  className="h-full bg-primary rounded-full transition-all duration-500"
                  style={{ width: `${liveStatus.progress_percent}%` }}
                />
              </div>
            </div>
          </div>
        </Card>
      )}
      {[1, 2, 3, 4].map((i) => (
        <div key={i} className="space-y-2">
          <Skeleton className="h-5 w-40" />
          <Skeleton className="h-20 w-full" />
        </div>
      ))}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Medication diff table
// ---------------------------------------------------------------------------

function MedicationDiffTable({ changes, diffTable }: { changes: MedicationChange[]; diffTable: DiffTableRow[] }) {
  const rows = diffTable.length ? diffTable : changes.map((c) => ({
    drug: `${c.medication.name}${c.medication.dose ? ` ${c.medication.dose}` : ''}`,
    change: c.status,
    reason: c.reason ?? (c.status === 'CONTINUED' ? '—' : 'Not documented ⚑'),
    flag: c.flag?.message,
  }))

  if (!rows.length) return null

  const changeColors: Record<string, string> = {
    CONTINUED: 'bg-green-100 text-green-700',
    MODIFIED:  'bg-orange-100 text-orange-700',
    STOPPED:   'bg-red-100 text-red-700',
    NEW:       'bg-blue-100 text-blue-700',
  }

  return (
    <Card className="p-5 border border-border">
      <h3 className="text-base font-semibold text-foreground mb-3">Medication Reconciliation</h3>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-border text-left">
              <th className="pb-2 text-xs font-semibold text-muted-foreground uppercase w-1/2">Drug</th>
              <th className="pb-2 text-xs font-semibold text-muted-foreground uppercase w-1/6">Change</th>
              <th className="pb-2 text-xs font-semibold text-muted-foreground uppercase">Reason / Note</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {rows.map((row, i) => (
              <tr key={i} className={row.flag ? 'bg-orange-50' : ''}>
                <td className="py-2 pr-2 text-sm font-medium text-foreground">{row.drug}</td>
                <td className="py-2 pr-2">
                  <span className={`text-xs px-2 py-0.5 rounded font-medium ${changeColors[row.change] ?? 'bg-muted text-muted-foreground'}`}>
                    {row.change}
                  </span>
                </td>
                <td className="py-2 text-xs text-muted-foreground">
                  {row.flag ? (
                    <span className="text-orange-700 flex items-center gap-1">
                      <AlertTriangle className="w-3 h-3 flex-shrink-0" />
                      {row.reason}
                    </span>
                  ) : row.reason}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------------------
// Conflict list
// ---------------------------------------------------------------------------

function ConflictCards({ conflicts }: { conflicts: Conflict[] }) {
  if (!conflicts.length) return null

  const severityStyle: Record<string, { border: string; bg: string; badge: string; text: string }> = {
    HIGH:   { border: 'border-destructive', bg: 'bg-red-50',    badge: 'bg-red-100 text-red-700',    text: 'text-destructive' },
    MEDIUM: { border: 'border-orange-300',  bg: 'bg-orange-50', badge: 'bg-orange-100 text-orange-700', text: 'text-orange-700' },
    LOW:    { border: 'border-yellow-300',  bg: 'bg-yellow-50', badge: 'bg-yellow-100 text-yellow-700', text: 'text-yellow-700' },
  }

  return (
    <Card className="p-5 border-2 border-orange-300 bg-orange-50">
      <div className="flex items-center gap-2 mb-3">
        <AlertTriangle className="w-5 h-5 text-orange-600" />
        <h3 className="text-base font-semibold text-foreground">
          {conflicts.length} Cross-Document Conflict{conflicts.length > 1 ? 's' : ''} Detected
        </h3>
      </div>
      <p className="text-xs text-orange-700 mb-3">
        These conflicts could not be resolved by the agent. Clinician review is mandatory.
      </p>
      <div className="space-y-2">
        {conflicts.map((c) => {
          const style = severityStyle[c.severity] ?? severityStyle.MEDIUM
          return (
            <div key={c.conflict_id} className={`p-3 bg-white border ${style.border} rounded space-y-2`}>
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-sm text-foreground capitalize">
                  {c.field_name.replace(/_/g, ' ')}
                </span>
                <span className={`text-xs px-2 py-0.5 rounded font-semibold ${style.badge}`}>
                  {c.severity} · {c.conflict_type}
                </span>
              </div>
              <p className={`text-xs ${style.text}`}>{c.explanation}</p>
              {c.values.map((v, i) => (
                <p key={i} className="text-xs text-muted-foreground">
                  <span className="font-medium">{v.source_doc}:</span> {v.stated_value}
                </p>
              ))}
            </div>
          )
        })}
      </div>
    </Card>
  )
}

// ---------------------------------------------------------------------------
// Generic summary section renderer
// ---------------------------------------------------------------------------

function SummarySection({ sectionKey, label, data }: { sectionKey: string; label: string; data: unknown }) {
  if (data == null) return null

  // Flat string
  if (typeof data === 'string') {
    return (
      <DischargeSummarySection
        title={label}
        fields={[{ label: label, value: data }]}
      />
    )
  }

  // Array of strings or objects
  if (Array.isArray(data)) {
    if (!data.length) return null
    const fields = data.map((item, i) => ({
      label: typeof item === 'object' && item !== null && 'label' in item
        ? String((item as Record<string, unknown>).label)
        : `${label} ${i + 1}`,
      value: typeof item === 'string' ? item : JSON.stringify(item),
    }))
    return <DischargeSummarySection title={label} fields={fields} />
  }

  // Dict
  if (typeof data === 'object') {
    const fields = dictToFields(data as Record<string, unknown>)
    if (!fields.length) return null
    return <DischargeSummarySection title={label} fields={fields} />
  }

  return null
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

export function DischargeSummaryDisplay({ result, isLoading, liveStatus }: DischargeSummaryDisplayProps) {
  if (isLoading) return <SummarySkeleton liveStatus={liveStatus} />

  if (!result) return null

  const summary = result.discharge_summary as Record<string, unknown> | null

  // ── Draft warning ──────────────────────────────────────────────────────────
  const topWarnings: React.ReactNode[] = []

  topWarnings.push(
    <Card key="draft" className="border border-muted bg-muted/30 p-3">
      <p className="text-xs text-muted-foreground font-semibold uppercase tracking-wide">
        ⚠ {result.warning}
      </p>
    </Card>
  )

  if (result.is_partial && result.partial_warning) {
    topWarnings.push(
      <Card key="partial" className="border-2 border-orange-400 bg-orange-50 p-4">
        <div className="flex gap-3">
          <AlertCircle className="w-5 h-5 text-orange-600 flex-shrink-0 mt-0.5" />
          <div>
            <h4 className="font-semibold text-orange-700 mb-1">Incomplete Summary</h4>
            <p className="text-sm text-orange-700">{result.partial_warning}</p>
          </div>
        </div>
      </Card>
    )
  }

  // Detect LAMA from summary or flags
  const isLama =
    result.flags?.some((f) => typeof f === 'string' && f.toLowerCase().includes('lama')) ||
    (summary && Object.values(summary).some(
      (v) => typeof v === 'string' && v.toUpperCase().includes('LAMA')
    ))

  if (isLama) {
    topWarnings.push(
      <Card key="lama" className="border-2 border-destructive bg-red-50 p-4">
        <div className="flex gap-3">
          <AlertTriangle className="w-5 h-5 text-destructive flex-shrink-0 mt-0.5" />
          <div>
            <h4 className="font-semibold text-destructive mb-1">Left Against Medical Advice (LAMA)</h4>
            <p className="text-sm text-destructive/90">
              Patient discharged LAMA. Follow-up and monitoring critical.
            </p>
          </div>
        </div>
      </Card>
    )
  }

  // ── Summary sections ───────────────────────────────────────────────────────

  const sections: React.ReactNode[] = []
  const renderedKeys = new Set<string>()

  if (summary) {
    // Render known sections in order
    for (const { key, label } of KNOWN_SECTIONS) {
      if (key in summary && !MED_KEYS.has(key)) {
        sections.push(
          <SummarySection key={key} sectionKey={key} label={label} data={summary[key]} />
        )
        renderedKeys.add(key)
      }
    }

    // Render discharge medications separately (formatted)
    for (const medKey of MED_KEYS) {
      if (medKey in summary) {
        const meds = summary[medKey]
        const fields = Array.isArray(meds)
          ? meds.map((m: unknown, i: number) => {
              if (typeof m === 'string') return { label: `Medication ${i + 1}`, value: m }
              const mo = m as Record<string, unknown>
              return {
                label: String(mo.name ?? `Medication ${i + 1}`),
                value: [mo.dose, mo.route, mo.frequency, mo.duration].filter(Boolean).join(' · ') || '—',
              }
            })
          : typeof meds === 'string'
            ? [{ label: 'Medications', value: meds }]
            : []
        if (fields.length) {
          sections.push(
            <DischargeSummarySection key={medKey} title="Discharge Medications" fields={fields} />
          )
        }
        renderedKeys.add(medKey)
      }
    }

    // Render any remaining unknown keys
    for (const [key, val] of Object.entries(summary)) {
      if (renderedKeys.has(key)) continue
      const label = key.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
      sections.push(
        <SummarySection key={key} sectionKey={key} label={label} data={val} />
      )
    }
  }

  // No sections at all — show placeholder
  if (!summary && !result.is_partial) {
    sections.push(
      <Card key="nosummary" className="p-6 text-center text-muted-foreground text-sm">
        The agent did not produce a structured summary. Check the trace for details.
      </Card>
    )
  }

  // ── Medication reconciliation diff table ───────────────────────────────────
  const recon = result.reconciliation_result
  if (recon?.changes?.length || recon?.diff_table?.length) {
    sections.push(
      <MedicationDiffTable
        key="recon"
        changes={recon.changes ?? []}
        diffTable={recon.diff_table ?? []}
      />
    )
  }

  // ── Insulin safety flag ────────────────────────────────────────────────────
  if (recon?.insulin_flag) {
    sections.push(
      <Card key="insulin" className="p-4 border-2 border-orange-300 bg-orange-50">
        <div className="flex gap-2">
          <AlertTriangle className="w-4 h-4 text-orange-600 flex-shrink-0 mt-0.5" />
          <p className="text-sm text-orange-700">{recon.insulin_flag.message}</p>
        </div>
      </Card>
    )
  }

  // ── Cross-document conflicts ───────────────────────────────────────────────
  if (result.conflicts?.length) {
    sections.push(<ConflictCards key="conflicts" conflicts={result.conflicts} />)
  }

  // ── Clinical flags ─────────────────────────────────────────────────────────
  const clinicalFlags = result.flags?.filter((f) => typeof f === 'string') ?? []
  if (clinicalFlags.length) {
    sections.push(
      <DischargeSummarySection
        key="flags"
        title="Clinical Flags"
        fields={clinicalFlags.map((f, i) => ({
          label: `Flag ${i + 1}`,
          value: f,
          warning: true,
        }))}
      />
    )
  }

  // ── Pending items from missing data report ─────────────────────────────────
  const pending = result.missing_data_report?.pending_items ?? []
  if (pending.length) {
    sections.push(
      <DischargeSummarySection
        key="pending"
        title="Pending Investigations"
        fields={pending.map((p) => ({
          label: p.test_name,
          value: [p.date_sent ? `Sent ${p.date_sent}` : null, p.context_quote].filter(Boolean).join(' — ') || '—',
          warning: true,
          warningMessage: 'Result not yet available',
        }))}
      />
    )
  }

  return (
    <div className="space-y-4 overflow-y-auto pr-4">
      {topWarnings}
      {sections}
      <div className="h-4" />
    </div>
  )
}
