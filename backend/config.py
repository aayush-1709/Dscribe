"""
Global configuration for the Dscribe backend.
All tunable constants live here so the rest of the codebase never hard-codes values.
Load order: module defaults → .env file → real environment variables.
"""

import os
from dotenv import load_dotenv

# Load .env from the project root (one level above backend/)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

# ─── Gemini / LLM ────────────────────────────────────────────────────────────

# API key injected via .env; never commit the actual key
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# Model name – swap to "gemini-1.5-flash" for cheaper/faster dev runs
MODEL_NAME: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Lower temperature → more deterministic clinical extraction
GEMINI_TEMPERATURE: float = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))

# Hard ceiling for a single Gemini call (seconds)
GEMINI_TIMEOUT: int = int(os.getenv("GEMINI_TIMEOUT", "60"))

# Timeout for each individual Gemini call (resilience layer)
GEMINI_TIMEOUT_SECONDS: float = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))

# Timeout for PDF extraction operations (seconds)
PDF_EXTRACTION_TIMEOUT_SECONDS: float = float(os.getenv("PDF_EXTRACTION_TIMEOUT_SECONDS", "60"))

# Minimum seconds to wait between successive Gemini Vision OCR calls.
# Free-tier gemini-1.5-flash allows ~15 RPM → 4 s gap keeps us safely under that.
OCR_INTER_PAGE_DELAY: float = float(os.getenv("OCR_INTER_PAGE_DELAY", "4.0"))

# Model used specifically for PDF Vision OCR (can be lighter than the main agent model)
OCR_MODEL_NAME: str = os.getenv("OCR_MODEL", os.getenv("GEMINI_MODEL", "gemini-1.5-flash"))

# Timeout for tool executions (seconds)
TOOL_EXECUTION_TIMEOUT_SECONDS: float = float(os.getenv("TOOL_EXECUTION_TIMEOUT_SECONDS", "30"))

# Maximum retry attempts for transient failures
MAX_RETRIES: int = int(os.getenv("MAX_RETRIES", "3"))

# Exponential backoff base (seconds): wait = BACKOFF_BASE ^ attempt_number
BACKOFF_BASE: float = float(os.getenv("BACKOFF_BASE", "2.0"))

# ─── Agent loop ──────────────────────────────────────────────────────────────

# Absolute iteration ceiling – safety guard, should never be hit in normal flow
MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", "25"))

# Maximum steps Gemini is allowed to put in a single plan
MAX_PLAN_STEPS: int = int(os.getenv("MAX_PLAN_STEPS", "20"))

# Maximum number of times the agent may replan (add new steps) mid-execution
MAX_REPLAN_COUNT: int = int(os.getenv("MAX_REPLAN_COUNT", "3"))

# How many consecutive Gemini failures to tolerate before aborting the loop
MAX_CONSECUTIVE_ERRORS: int = int(os.getenv("MAX_CONSECUTIVE_ERRORS", "3"))

# ─── Token budgets ───────────────────────────────────────────────────────────

# Approximate token ceiling for a single Gemini call
MAX_TOKENS_PER_GEMINI_CALL: int = int(os.getenv("MAX_TOKENS_PER_GEMINI_CALL", "8192"))

# Total estimated token budget across the full agent session
MAX_TOTAL_TOKENS_PER_SESSION: int = int(os.getenv("MAX_TOTAL_TOKENS_PER_SESSION", "100000"))

# When estimated token usage exceeds this fraction, switch to economy mode
TOKEN_ECONOMY_THRESHOLD: float = float(os.getenv("TOKEN_ECONOMY_THRESHOLD", "0.90"))

# ─── Session / concurrency limits ────────────────────────────────────────────

# Wall-clock timeout for a full agent session (seconds); 5 minutes default
SESSION_TIMEOUT_SECONDS: float = float(os.getenv("SESSION_TIMEOUT_SECONDS", "300"))

# Maximum simultaneous agent sessions this process will run
MAX_CONCURRENT_SESSIONS: int = int(os.getenv("MAX_CONCURRENT_SESSIONS", "10"))

# ─── Upload / ingestion limits ────────────────────────────────────────────────

# Maximum size of a single uploaded PDF file (megabytes)
MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))

# Maximum number of files that can be uploaded to one session
MAX_FILES_PER_SESSION: int = int(os.getenv("MAX_FILES_PER_SESSION", "20"))

# ─── FastAPI / server ────────────────────────────────────────────────────────

API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))

# CORS origins that the frontend is allowed from
ALLOWED_ORIGINS: list[str] = os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:3000"
).split(",")

# ─── Logging ─────────────────────────────────────────────────────────────────

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
