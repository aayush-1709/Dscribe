# Dscribe — AI-Powered Medical Discharge Summary Generator

This  is a full-stack clinical AI application that ingests patient PDF documents (admission notes, lab reports, medication charts, nursing notes, etc.) and uses an autonomous LLM agent to produce a structured, verified discharge summary — complete with conflict detection, medication reconciliation, and a full audit trail.

> ⚠ **All generated content is a DRAFT ONLY. Every summary requires clinician verification before clinical use.**

---

## Table of Contents

1. [Tech Stack](#tech-stack)
2. [Project Structure](#project-structure)
3. [Architecture Overview](#architecture-overview)
4. [Ingestion Pipeline](#ingestion-pipeline)
5. [Agent Loop](#agent-loop)
6. [Safety & Guardrails](#safety--guardrails)
7. [Observability & Tracing](#observability--tracing)
8. [API Reference](#api-reference)
9. [Frontend](#frontend)
10. [Configuration](#configuration)
11. [Running Locally](#running-locally)

---

## Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | Google Gemini (`gemini-2.5-flash`) via `google-generativeai` SDK |
| **Backend** | Python 3.11 · FastAPI · Pydantic v2 · asyncio |
| **PDF Extraction** | pdfplumber (text PDFs) · PyMuPDF/fitz + Gemini Vision (scanned PDFs) |
| **Frontend** | Next.js 16 · React · Tailwind CSS · Radix UI · TypeScript |
| **Session Storage** | In-memory (server process lifetime) |
| **Async Transport** | Server-Sent Events (SSE) for live agent progress |

---

## Project Structure

```
project/
├── backend/
│   ├── main.py                        # FastAPI app + CORS + routers
│   ├── config.py                      # All env-var configuration
│   ├── api/
│   │   ├── session_store.py           # In-memory session store
│   │   └── routes/
│   │       ├── ingest.py              # POST /api/ingest
│   │       ├── agent.py               # POST /api/session/{id}/run · generate · result
│   │       ├── chat.py                # POST /api/session/{id}/chat
│   │       ├── trace.py               # GET  /api/session/{id}/trace
│   │       ├── conflicts.py           # GET  /api/session/{id}/conflicts
│   │       ├── reconciliation.py      # GET  /api/session/{id}/reconciliation
│   │       ├── health.py              # GET  /api/health
│   │       └── tools.py               # Tool inspection endpoints
│   ├── ingestion/
│   │   ├── ingestion_pipeline.py      # Orchestrates extract → classify → chunk
│   │   ├── pdf_extractor.py           # pdfplumber + Gemini Vision OCR
│   │   ├── document_classifier.py     # Keyword + Gemini doc-type classification
│   │   ├── chunker.py                 # Splits IngestedDocument → DocumentChunks
│   │   └── models.py                  # Pydantic models: IngestedDocument, DocumentChunk …
│   ├── agent/
│   │   ├── loop.py                    # Core agentic execution engine
│   │   ├── controller.py              # Hard limits, timeout, SSE live status
│   │   ├── planner.py                 # Gemini-based plan generation
│   │   ├── guardrails.py              # No-fabrication verification
│   │   ├── tracer.py                  # Full observability / audit trail
│   │   ├── state.py                   # AgentState, AgentResult, PlanStep …
│   │   ├── prompts.py                 # All Gemini prompt builders
│   │   ├── resilience.py              # Timeout, retry, circuit-breaker
│   │   ├── conflict_detector.py       # Cross-document conflict detection
│   │   ├── medication_reconciliation.py # Admission ↔ discharge med diff
│   │   ├── missing_data_handler.py    # Pending tests, missing field tracking
│   │   └── tools/
│   │       ├── base.py                # BaseTool ABC
│   │       ├── registry.py            # Tool registry + execution guard
│   │       ├── field_extractor.py     # Extract specific clinical fields
│   │       ├── conflict_checker.py    # Check a specific field for conflicts
│   │       ├── drug_interaction.py    # Flag known drug interactions
│   │       └── escalation.py         # Escalation / LAMA / hard-stop tool
│   └── models/
│       └── discharge_summary.py       # DischargeSummary Pydantic model
└── frontend/
    ├── app/
    │   ├── layout.tsx                 # Root layout, metadata, viewport
    │   └── page.tsx                   # Main page — state machine orchestration
    ├── components/
    │   ├── left-sidebar.tsx           # File upload + session info
    │   ├── discharge-summary-display.tsx  # Dynamic summary renderer
    │   ├── chat-panel.tsx             # Insights tab + real Gemini chat tab
    │   ├── top-nav.tsx                # Nav with live flag count
    │   ├── bottom-status-bar.tsx      # Live status / progress bar
    │   └── ui/                        # shadcn/ui primitives
    ├── lib/
    │   ├── api.ts                     # Typed API client for all endpoints
    │   └── utils.ts                   # cn() helper
    ├── types/
    │   └── index.ts                   # TypeScript types mirroring backend Pydantic models
    └── .env.local                     # NEXT_PUBLIC_API_URL
```

---

## Architecture Overview

```
                        ┌─────────────────────────────┐
                        │         Browser              │
                        │   Next.js 16 (React)         │
                        │                              │
                        │  ┌──────────┐ ┌───────────┐  │
                        │  │Left Panel│ │Right Panel│  │
                        │  │(Upload)  │ │(Insights/ │  │
                        │  │          │ │ Chat)     │  │
                        │  └────┬─────┘ └─────┬─────┘  │
                        │       │       SSE    │        │
                        └───────┼─────────────┼────────┘
                                │             │ GET /status/stream
                    POST /ingest│             │ POST /chat
                    POST /generate             │
                                │             │
                        ┌───────▼─────────────▼────────┐
                        │         FastAPI Backend        │
                        │                               │
                        │  ┌────────────────────────┐   │
                        │  │  Ingestion Pipeline     │   │
                        │  │  PDF → chunks → session │   │
                        │  └────────────┬───────────┘   │
                        │               │               │
                        │  ┌────────────▼───────────┐   │
                        │  │  AgentController        │   │
                        │  │  (limits + timeout)     │   │
                        │  └────────────┬───────────┘   │
                        │               │               │
                        │  ┌────────────▼───────────┐   │
                        │  │  AgentLoop              │   │
                        │  │  Plan → Execute → Replan│   │
                        │  └────────────┬───────────┘   │
                        │               │               │
                        │  ┌────────────▼───────────┐   │
                        │  │  Google Gemini          │   │
                        │  │  gemini-2.5-flash       │   │
                        │  └────────────────────────┘   │
                        └───────────────────────────────┘
```

---

## Ingestion Pipeline

**Endpoint:** `POST /api/ingest`  
**Input:** One or more PDF files (multipart/form-data)  
**Output:** `session_id` + ingestion stats (chunk count, doc types, failures)

### Stages

```
UploadFile (PDF)
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  1. PDFExtractor                                    │
│     Per page:                                       │
│       a) pdfplumber  → native text layer            │
│          if chars >= 50  → use directly (fast)      │
│       b) else PyMuPDF render → PIL Image            │
│          → Gemini Vision OCR (rate-limited: 4s gap) │
│          429 detection → auto-wait retry_delay+2s   │
└────────────────────┬────────────────────────────────┘
                     │  IngestedDocument
                     ▼
┌─────────────────────────────────────────────────────┐
│  2. DocumentClassifier                              │
│     Phase 1 (free): keyword matching over 10 types  │
│       ≥ 2 keyword hits → classify with conf 0.70+   │
│     Phase 2 (Gemini): only if keywords insufficient │
│       → JSON prompt, rate-limited (4s gap)          │
│     Types: admission_note · lab_report ·            │
│       medication_chart · discharge_summary ·        │
│       progress_note · nursing_notes ·               │
│       consultation_sheet · radiology_report ·       │
│       icu_chart · procedure_chart · unknown         │
└────────────────────┬────────────────────────────────┘
                     │  doc_type set on IngestedDocument
                     ▼
┌─────────────────────────────────────────────────────┐
│  3. DocumentChunker                                 │
│     Splits full_text into overlapping chunks        │
│     Each chunk: doc_id · doc_type · content ·       │
│                 source_filename · chunk_index       │
└────────────────────┬────────────────────────────────┘
                     │  list[ExtractedDocument]
                     ▼
                SessionStore (in-memory)
```

---

## Agent Loop

**Endpoint:** `POST /api/session/{session_id}/generate`  
**Runs:** Synchronously — waits for full result (up to `SESSION_TIMEOUT_SECONDS`)  
**Alternative:** `POST /api/session/{session_id}/run` (background) + SSE stream

### Execution Model

```
AgentController.run_with_controls(loop)
      │
      │  Creates AgentTracer (observability)
      │  Enforces hard limits:
      │    • MAX_ITERATIONS   = 25
      │    • MAX_REPLAN_COUNT = 3
      │    • SESSION_TIMEOUT  = 300s
      │    • TOKEN_BUDGET     = 100,000 (estimated)
      │    • MAX_ERRORS       = 3 consecutive
      │
      └──▶ AgentLoop.run()
                │
                ▼
         ┌─────────────────────────────────────────┐
         │  PHASE 1: Planning                      │
         │  Planner.generate_plan(documents)       │
         │  → Gemini sees all doc types + sizes    │
         │  → Returns ordered list of PlanSteps:   │
         │     extract_field, verify, reconcile,   │
         │     conflict_detection, compile_summary │
         └──────────────┬──────────────────────────┘
                        │
                ┌───────▼──────────────────────────────┐
                │  PHASE 2: Execution Loop             │
                │  while not should_terminate():        │
                │                                      │
                │  1. Pick next pending PlanStep       │
                │  2. _execute_step(step)              │
                │     • Calls Gemini with source docs  │
                │     • Gemini returns action + params │
                │     • ToolRegistry.execute(tool,     │
                │         params, tracer)              │
                │  3. Update state.findings + flags    │
                │  4. _emit_trace() → AgentTracer      │
                │  5. _replan(last_result)             │
                │     • Gemini decides: continue /     │
                │       add_step / replan / HARD_STOP  │
                │  6. Merge new steps into plan        │
                └───────┬──────────────────────────────┘
                        │
                ┌───────▼──────────────────────────────┐
                │  PHASE 3: Compilation                │
                │  Gemini compiles all findings into   │
                │  a structured DischargeSummary JSON  │
                └──────────────────────────────────────┘
```

### Available Agent Tools

| Tool | Description |
|---|---|
| `field_extractor` | Extracts a specific clinical field (diagnosis, labs, medications, etc.) from source chunks using Gemini |
| `conflict_checker` | Checks a specific field across multiple source documents for contradictions |
| `drug_interaction` | Flags known dangerous drug interactions in the medication list |
| `escalation` | Triggers a LAMA flag, hard stop, or human review escalation |

### Replanning

After each step, the agent calls Gemini with the current state and asks: *"What should I do next?"* Possible decisions:

- **`continue`** — proceed with next planned step
- **`add_step`** — insert a new step (e.g., after finding an unexpected conflict)
- **`replan`** — regenerate the entire remaining plan
- **`compile_summary`** — all required data found, compile and exit
- **`HARD_STOP`** — critical safety issue, abort and escalate

---

## Safety & Guardrails

### No-Fabrication Guardrail (`guardrails.py`)

Every extracted field passes through `FabricationGuard.check_field()` before being accepted:

1. The extracted value is sent back to Gemini with the source chunks
2. Gemini must identify the **exact source quote** supporting the value
3. If no quote is found → field is marked `[MISSING - not found in source]`
4. Result logged to AgentTracer with severity `WARNING` or `ERROR`

### Conflict Detection (`conflict_detector.py`)

Runs after extraction to find cross-document contradictions:

- Same field (e.g., admission date) stated differently in two documents
- Severity graded: `HIGH` / `MEDIUM` / `LOW`
- Fields: `clinician_action_required: true` for HIGH severity
- All conflicts included in the API response for clinician review

### Medication Reconciliation (`medication_reconciliation.py`)

- Parses admission medications from admission notes
- Parses discharge medications from medication chart / discharge summary
- Produces a diff table: `CONTINUED` / `MODIFIED` / `STOPPED` / `NEW`
- Flags insulin presence (requires independent dose verification)
- Flags medications stopped without documented reason

### Missing Data Handler (`missing_data_handler.py`)

Tracks fields not found in any source document and pending tests (e.g., culture results awaited). Included in `missing_data_report` in the response.

---

## Observability & Tracing

Every agent decision, tool call, and Gemini interaction is logged to a `RichTraceEntry`:

```
RichTraceEntry {
  trace_id, session_id, iteration, timestamp,
  step_type     (PLAN / EXTRACT / VERIFY / RECONCILE / CONFLICT_CHECK /
                 TOOL_CALL / REPLAN / ESCALATION / COMPILE / HARD_STOP /
                 VALIDATION / FLAG_RAISED / ERROR / WARNING),
  reasoning,          ← why this step was taken
  action_chosen,      ← what was done
  inputs  / result,   ← full data in / out
  next_decision,      ← what the agent decided to do next
  duration_ms, tokens_used, cumulative_tokens,
  flags_raised,       ← list of clinical flags triggered
  severity            (INFO / WARNING / ERROR / CRITICAL)
}
```

### Trace Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/session/{id}/trace?format=human` | Human-readable audit log |
| `GET /api/session/{id}/trace?format=json` | Full structured JSON trace |
| `GET /api/session/{id}/trace?format=summary` | Aggregated stats (steps, tokens, flags) |
| `GET /api/session/{id}/trace/export` | Download as `.txt` file |
| `GET /api/session/{id}/trace/flags` | Only entries that raised flags |
| `GET /api/session/{id}/trace/critical` | Only WARNING / ERROR / CRITICAL entries |
| `GET /api/session/{id}/trace/health` | Completeness check, gaps, missing tool results |

---

## API Reference

### Ingestion

```
POST /api/ingest
  Body:    multipart/form-data   files[]: PDF files
           query:  session_id?   (append to existing session)
  Returns: { session_id, ingestion_result: { successful_docs, failed_docs,
             total_chunks, doc_type_summary } }
```

### Agent Execution

```
POST /api/session/{session_id}/generate        ← synchronous, waits for result
POST /api/session/{session_id}/run             ← background task, returns immediately
GET  /api/session/{session_id}/status/stream   ← SSE live progress
GET  /api/session/{session_id}/result          ← completed result (or 202 if running)
GET  /api/session/{session_id}/iterations      ← iteration history + metrics
```

### Results

```
GET  /api/session/{session_id}/conflicts       ← cross-document conflicts list
GET  /api/session/{session_id}/reconciliation  ← medication reconciliation diff
```

### Chat (Q&A)

```
POST /api/session/{session_id}/chat
  Body:    { message: str, history: [{role, content}] }
  Returns: { reply: str, session_id: str }
  Note:    Uses Gemini with the compiled summary as context.
           Requires a prior /generate call.
```

### Utilities

```
GET  /api/health                               ← backend health + active sessions
GET  /api/session/{session_id}/trace           ← full trace (see Observability)
```

### Generate Response Shape

```json
{
  "session_id": "...",
  "status": "COMPLETE | PARTIAL | FAILED",
  "discharge_summary": { ... },
  "validation_result":  { ... },
  "reconciliation_result": {
    "admission_medications": [...],
    "discharge_medications": [...],
    "changes": [...],
    "diff_table": [...],
    "flags": [...],
    "insulin_flag": null | { ... }
  },
  "conflicts": [
    {
      "conflict_type": "...",
      "field_name": "...",
      "severity": "HIGH | MEDIUM | LOW",
      "explanation": "...",
      "values": [{ "source_doc": "...", "stated_value": "..." }],
      "clinician_action_required": true
    }
  ],
  "missing_data_report": { "pending_items": [...], "missing_sections": [...] },
  "trace_summary": { "total_steps": 18, "total_tokens": 12000, ... },
  "trace_url": "/api/session/.../trace",
  "flags": ["LAMA discharge", "Insulin present — verify dose"],
  "warning": "DRAFT ONLY — All content requires clinician verification",
  "total_iterations": 12,
  "total_tokens_estimated": 14200,
  "economy_mode_triggered": false,
  "is_partial": false,
  "elapsed_seconds": 87.4
}
```

---

## Frontend

The UI is a three-panel single-page application:

```
┌──────────────────┬───────────────────────────────┬──────────────────┐
│  Left Sidebar    │       Centre Panel             │   Right Panel    │
│                  │                                │                  │
│  ▸ PDF Upload    │  Discharge Summary             │  [ Insights ]    │
│    Drag & drop   │  ─────────────────             │  Agent stats     │
│    File list     │  Draft warning banner          │  Conflicts       │
│    → Ingest      │  LAMA alert (if applicable)    │  Flags           │
│                  │  Patient demographics          │  Medication diff │
│  ▸ Session info  │  Diagnoses                     │  Pending items   │
│    Doc types     │  Hospital course               │  Trace export    │
│    Chunk count   │  Medications (diff table)      │  ──────────────  │
│    Session ID    │  Conflicts (highlighted)       │  [ Chat ]        │
│                  │  Flags                         │  Gemini Q&A      │
│                  │  Pending investigations        │  about the       │
│                  │  Follow-up plan                │  summary         │
└──────────────────┴───────────────────────────────┴──────────────────┘
                   [ Bottom status bar — live progress ]
```

### State Machine (`app/page.tsx`)

```
idle
  │  user drops PDFs + clicks "Generate Summary"
  ▼
uploading    → POST /api/ingest
  │  session_id received
  ▼
generating   → POST /api/session/{id}/generate (long-running)
             → SSE stream /api/session/{id}/status/stream (progress bar)
  │  result received
  ▼
complete     → display discharge_summary + conflicts + flags + analysis
  │  (or)
  ▼
error        → show error card with message
```

---

## Configuration

All settings in `.env` (copy from `.env.example`):

```env
# LLM
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-2.5-flash      # model for agent + classification
GEMINI_TEMPERATURE=0.1
GEMINI_TIMEOUT=60

# OCR (optional override — defaults to GEMINI_MODEL)
OCR_MODEL=gemini-2.5-flash
OCR_INTER_PAGE_DELAY=4.0           # seconds between Vision OCR calls (free tier: 4.0)

# Agent loop limits
MAX_ITERATIONS=25
MAX_CONSECUTIVE_ERRORS=3
MAX_PLAN_STEPS=20
MAX_REPLAN_COUNT=3

# Token budget
MAX_TOKENS_PER_GEMINI_CALL=8192
MAX_TOTAL_TOKENS_PER_SESSION=100000
TOKEN_ECONOMY_THRESHOLD=0.90       # switch to economy mode at 90% of budget

# Session
SESSION_TIMEOUT_SECONDS=300        # 5-minute hard wall-clock limit
MAX_CONCURRENT_SESSIONS=10

# Server
API_HOST=0.0.0.0
API_PORT=8000
ALLOWED_ORIGINS=http://localhost:3000

# Logging
LOG_LEVEL=INFO
```

Frontend (`.env.local` inside `frontend/`):

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Running Locally

### Prerequisites

- Python 3.11+
- Node.js 18+
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Clone & configure

```bash
git clone <repo>
cd project
cp .env.example .env
# Edit .env and set GEMINI_API_KEY
```

### 2. Backend

```powershell
# From project root
backend\venv\Scripts\activate          # Windows
# source backend/venv/bin/activate     # macOS/Linux

pip install -r backend\requirements.txt

uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: http://localhost:8000/docs

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

App available at: http://localhost:3000

### Usage Flow

1. Open http://localhost:3000
2. Drop one or more patient PDFs in the **left sidebar**
3. Click **"Generate Summary"**
4. Watch live progress in the status bar and right-panel Insights tab
5. Review the discharge summary in the centre panel
6. Check **conflicts** (orange cards) and **flags** — all require clinician sign-off
7. Use the **Chat tab** to ask questions about the summary
8. Download the full **agent trace** from the Insights tab for audit purposes

---

## Key Design Principles

| Principle | Implementation |
|---|---|
| **No fabrication** | Every field verified against source quotes via `FabricationGuard` |
| **Dynamic orchestration** | The agent plans and replans based on what it finds — not a hardcoded pipeline |
| **Full observability** | Every LLM decision logged to `RichTraceEntry` — downloadable audit trail |
| **Graceful degradation** | Partial results returned on timeout/error, never a silent failure |
| **Rate-limit resilience** | OCR and classifier calls rate-limited; 429 errors trigger auto-retry with Gemini-suggested delay |
| **Clinical safety** | LAMA flags, drug interaction checks, insulin safety flags, mandatory "DRAFT ONLY" watermark |
