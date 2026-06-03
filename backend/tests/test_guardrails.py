"""
Unit tests for the no-fabrication guardrail system.

Tests are self-contained: all Gemini API calls are intercepted by
unittest.mock.AsyncMock so no real network calls are made.

Run with:
    pytest backend/tests/test_guardrails.py -v

Dependencies:
    pip install pytest pytest-asyncio
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.agent.guardrails import (
    ConflictFlag,
    FabricationGuard,
    GuardResult,
    MissingField,
    SummaryValidator,
    ValidationResult,
    _extract_leaf_fields,
    _is_validatable,
)
from backend.agent.state import ExtractedDocument


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _make_chunk(doc_type: str, content: str) -> ExtractedDocument:
    """Factory for lightweight test ExtractedDocument objects."""
    return ExtractedDocument(
        doc_id=f"test-{doc_type}",
        doc_type=doc_type,
        content=content,
        confidence=1.0,
    )


def _gemini_response(verdict: str, evidence: str | None = None, conflict: str | None = None) -> MagicMock:
    """Return a mock Gemini response object that yields the given verdict JSON."""
    payload: dict[str, Any] = {
        "verdict": verdict,
        "evidence_quote": evidence,
        "source_location": "test_doc page 1",
        "conflict_details": conflict,
    }
    mock_resp = MagicMock()
    mock_resp.text = json.dumps(payload)
    return mock_resp


# ─── FabricationGuard tests ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_not_found_when_value_absent_from_source() -> None:
    """
    A value that is NOT present in any source chunk must produce verdict NOT_FOUND.

    The source document contains information about John Smith; we query a completely
    different value ("Jane Doe") which is not mentioned anywhere.
    """
    source_chunks = [
        _make_chunk("admission_note", "Patient: John Smith, MRN-001. Admitted 26 Feb 2026.")
    ]

    # Mock Gemini to return NOT_FOUND (as it would when the value is absent)
    mock_response = _gemini_response("NOT_FOUND", evidence=None)

    with patch("backend.agent.guardrails.genai.GenerativeModel") as MockModel:
        mock_instance = MagicMock()
        mock_instance.generate_content_async = AsyncMock(return_value=mock_response)
        MockModel.return_value = mock_instance

        guard = FabricationGuard()
        result = await guard.check_field(
            field_name="patient_name",
            value="Jane Doe",
            source_chunks=source_chunks,
        )

    assert isinstance(result, GuardResult)
    assert result.verdict == "NOT_FOUND", (
        f"Expected NOT_FOUND for a value absent from source, got {result.verdict}"
    )
    assert result.field_name == "patient_name"
    assert result.claimed_value == "Jane Doe"
    assert result.evidence_quote is None


@pytest.mark.asyncio
async def test_conflicted_when_sources_disagree() -> None:
    """
    When two source documents contain different values for the same field,
    the verdict must be CONFLICTED and conflict_details must be populated.

    In this scenario, one document says the patient is 67 and another says 68.
    """
    source_chunks = [
        _make_chunk("admission_note", "Patient age: 67 years."),
        _make_chunk("nursing_notes", "Patient age recorded as 68 years on nursing intake form."),
    ]

    conflict_description = "admission_note states 67; nursing_notes states 68"
    mock_response = _gemini_response(
        "CONFLICTED",
        evidence=None,
        conflict=conflict_description,
    )

    with patch("backend.agent.guardrails.genai.GenerativeModel") as MockModel:
        mock_instance = MagicMock()
        mock_instance.generate_content_async = AsyncMock(return_value=mock_response)
        MockModel.return_value = mock_instance

        guard = FabricationGuard()
        result = await guard.check_field(
            field_name="patient_age",
            value="67",
            source_chunks=source_chunks,
        )

    assert isinstance(result, GuardResult)
    assert result.verdict == "CONFLICTED", (
        f"Expected CONFLICTED for disagreeing sources, got {result.verdict}"
    )
    assert result.conflict_details == conflict_description, (
        "conflict_details must be propagated from the Gemini response"
    )


@pytest.mark.asyncio
async def test_missing_field_inserted_for_not_found_in_validate_summary() -> None:
    """
    When SummaryValidator processes a summary and a field returns NOT_FOUND,
    that field's value in the validated_summary must be replaced with the
    MissingField.message sentinel string, and the field must appear in
    ValidationResult.missing_fields.
    """
    source_chunks = [
        _make_chunk("admission_note", "Patient: John Smith, MRN-001.")
    ]

    # Summary contains a field that will be NOT_FOUND in the sources
    summary: dict[str, Any] = {
        "discharge_summary": {
            "demographics": {
                "name": "John Smith",
                "allergies": "Penicillin",   # NOT in source chunks → NOT_FOUND
            }
        },
        "summary_confidence": 0.9,
        "missing_information": [],
        "clinical_flags": [],
    }

    # First call: name → VERIFIED, second call: allergies → NOT_FOUND
    verified_response = _gemini_response("VERIFIED", evidence="Patient: John Smith")
    not_found_response = _gemini_response("NOT_FOUND")

    call_count = 0

    async def side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        # The validator processes fields in tree-walk order (name first, allergies second)
        if call_count == 1:
            return verified_response
        return not_found_response

    with patch("backend.agent.guardrails.genai.GenerativeModel") as MockModel:
        mock_instance = MagicMock()
        mock_instance.generate_content_async = AsyncMock(side_effect=side_effect)
        MockModel.return_value = mock_instance

        validator = SummaryValidator()
        result = await validator.validate_summary(summary, source_chunks)

    # --- Assertions ---

    assert isinstance(result, ValidationResult)

    # At least one field must have been identified as missing
    assert result.missing_count >= 1, (
        f"Expected missing_count >= 1, got {result.missing_count}"
    )

    # The missing field must appear in missing_fields
    missing_names = [mf.field_name for mf in result.missing_fields]
    assert any("allergies" in name for name in missing_names), (
        f"'allergies' field should be in missing_fields; got {missing_names}"
    )

    # The validated_summary must have the MissingField sentinel in place of the original value
    validated_demos = result.validated_summary.get("discharge_summary", {}).get("demographics", {})
    allergies_val = validated_demos.get("allergies", "")
    assert "MISSING" in str(allergies_val), (
        f"Expected MissingField sentinel in validated summary; got '{allergies_val}'"
    )

    # The original VERIFIED field must be preserved unchanged
    assert validated_demos.get("name") == "John Smith", (
        "VERIFIED fields must not be altered in the validated summary"
    )


# ─── Model unit tests ─────────────────────────────────────────────────────────

def test_missing_field_default_message() -> None:
    """MissingField must produce the canonical sentinel message by default."""
    mf = MissingField(field_name="primary_diagnosis")
    assert "MISSING" in mf.message
    assert "Clinician input required" in mf.message


def test_conflict_flag_default_message() -> None:
    """ConflictFlag must produce the canonical conflict message by default."""
    cf = ConflictFlag(field_name="discharge_date")
    assert "CONFLICT" in cf.message
    assert "Clinician must resolve" in cf.message


def test_is_validatable_filters_null_and_numeric() -> None:
    """_is_validatable should skip null, empty, and pure-numeric values."""
    assert _is_validatable("John Smith") is True
    assert _is_validatable("Metformin 500mg") is True
    assert _is_validatable(None) is False
    assert _is_validatable("") is False
    assert _is_validatable("null") is False
    assert _is_validatable("0.95") is False   # confidence score
    assert _is_validatable(3.14) is False      # numeric


def test_extract_leaf_fields_nested_dict() -> None:
    """_extract_leaf_fields must correctly walk nested dicts and lists."""
    obj = {
        "demographics": {
            "name": "Alice",
            "age": "45",
        },
        "diagnoses": ["DKA", "Pyelonephritis"],
    }
    pairs = dict(_extract_leaf_fields(obj, prefix=""))
    assert pairs.get("demographics.name") == "Alice"
    assert pairs.get("demographics.age") == "45"
    assert pairs.get("diagnoses[0]") == "DKA"
    assert pairs.get("diagnoses[1]") == "Pyelonephritis"


def test_guard_result_empty_value_skips_api_call() -> None:
    """
    FabricationGuard.check_field must return NOT_FOUND immediately for empty
    values without making a Gemini call.
    """
    import asyncio

    with patch("backend.agent.guardrails.genai.GenerativeModel") as MockModel:
        mock_instance = MagicMock()
        mock_instance.generate_content_async = AsyncMock()
        MockModel.return_value = mock_instance

        guard = FabricationGuard()
        result = asyncio.get_event_loop().run_until_complete(
            guard.check_field("some_field", "", source_chunks=[])
        )

    assert result.verdict == "NOT_FOUND"
    # The Gemini API must NOT have been called for an empty value
    mock_instance.generate_content_async.assert_not_called()
