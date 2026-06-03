// ---------------------------------------------------------------------------
// API response types — mirror the Pydantic models in the Python backend.
// ---------------------------------------------------------------------------

// ── Ingestion ──────────────────────────────────────────────────────────────

export interface IngestionResult {
  session_id: string
  successful_docs: ExtractedDocument[]
  failed_docs: IngestionError[]
  total_chunks: number
  doc_type_summary: Record<string, number>
}

export interface ExtractedDocument {
  doc_id: string
  doc_type: string
  content: string
  source_filename: string
  chunk_index: number
  page_range?: [number, number]
  confidence?: number
}

export interface IngestionError {
  filename: string
  error: string
  reason?: string
}

// ── Generation ─────────────────────────────────────────────────────────────

export interface GenerateResponse {
  session_id: string
  status: 'COMPLETE' | 'PARTIAL' | 'FAILED'
  discharge_summary: Record<string, unknown> | null
  validation_result: ValidationResult | null
  reconciliation_result: ReconciliationResult | null
  conflicts: Conflict[]
  missing_data_report: MissingDataReport | null
  trace_summary: TraceSummary | null
  trace_url: string
  flags: string[]
  warning: string
  total_iterations: number
  total_tokens_estimated: number
  economy_mode_triggered: boolean
  is_partial: boolean
  partial_warning: string | null
  elapsed_seconds: number
}

// ── Validation ─────────────────────────────────────────────────────────────

export interface ValidationResult {
  total_fields: number
  verified_count: number
  missing_count: number
  inferred_count: number
  conflict_count: number
  validated_summary: Record<string, unknown>
}

// ── Missing data ───────────────────────────────────────────────────────────

export interface MissingDataReport {
  pending_items: PendingItem[]
  missing_sections: MissingSection[]
  field_errors: FieldValidationError[]
  report_text: string
}

export interface PendingItem {
  test_name: string
  date_sent?: string
  source_document?: string
  context_quote?: string
  status: string
}

export interface MissingSection {
  section_name: string
  severity: string
  message: string
  flag_id?: string
}

export interface FieldValidationError {
  field_name: string
  severity: string
  current_value?: string
  message: string
}

// ── Reconciliation ─────────────────────────────────────────────────────────

export interface ReconciliationResult {
  admission_medications: Medication[]
  discharge_medications: Medication[]
  changes: MedicationChange[]
  flags: ReconciliationFlag[]
  summary_counts: Record<string, number>
  diff_table: DiffTableRow[]
  insulin_flag?: ReconciliationFlag | null
}

export interface Medication {
  name: string
  dose?: string | null
  route?: string | null
  frequency?: string | null
  duration?: string | null
  indication?: string | null
  source_quote?: string | null
  source_document?: string | null
}

export interface MedicationChange {
  medication: Medication
  status: 'CONTINUED' | 'MODIFIED' | 'STOPPED' | 'NEW'
  admission_details?: Medication | null
  discharge_details?: Medication | null
  reason?: string | null
  reason_source?: string | null
  flag?: ReconciliationFlag | null
}

export interface ReconciliationFlag {
  flag_id: string
  medication_name: string
  status: string
  message: string
  severity: string
}

export interface DiffTableRow {
  drug: string
  change: string
  reason: string
  flag?: string
}

// ── Conflicts ──────────────────────────────────────────────────────────────

export interface Conflict {
  conflict_id: string
  conflict_type: string
  field_name: string
  values: ConflictValue[]
  severity: 'HIGH' | 'MEDIUM' | 'LOW'
  explanation: string
  resolution: null
  clinician_action_required: boolean
  flag_message: string
}

export interface ConflictValue {
  source_doc: string
  stated_value: string
  page_number?: number | null
  context_quote?: string | null
}

// ── Trace ──────────────────────────────────────────────────────────────────

export interface TraceSummary {
  session_id: string
  total_steps: number
  total_duration_ms: number
  total_tokens: number
  flags_by_type: Record<string, number>
  step_type_breakdown: Record<string, number>
  critical_moments: unknown[]
  completion_status: string
  plan_steps_count: number
  replan_count: number
  error_count: number
  warning_count: number
}

// ── Live SSE status ────────────────────────────────────────────────────────

export interface SessionLiveStatus {
  event: 'iteration_update' | 'economy_mode' | 'complete' | 'error'
  session_id: string
  iteration: number
  max_iterations: number
  current_step: string
  progress_percent: number
  flags_raised: number
  tokens_used: number
  economy_mode: boolean
  result_available?: boolean
  partial_result?: boolean
}

// ── Run result ─────────────────────────────────────────────────────────────

export interface RunResult {
  session_id: string
  status: string
  stream_url: string
  result_url: string
  message?: string
}

export interface IterationStatus {
  session_id: string
  current_iteration: number
  max_iterations: number
  remaining_iterations: number
  replan_count: number
  is_at_risk: boolean
  estimated_completion: number
  tokens_used: number
  economy_mode: boolean
  iteration_history: IterationRecord[]
}

export interface IterationRecord {
  iteration: number
  action: string
  success: boolean
  duration_ms: number
  flags_raised: number
  tokens_estimate: number
  timestamp: string
  note: string
}
