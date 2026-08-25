"""
AgriIntel AI
============

Reusable evidence and explainability UI components.

Purpose
-------
This module provides presentation-layer utilities for displaying
AgriIntel evidence and reasoning outputs in a clear, human-readable
form.

Responsibilities
----------------
1. Safely parse evidence structures produced by the reasoning layer.
2. Convert analytical codes into readable labels.
3. Render supporting evidence.
4. Render implementation constraints.
5. Render evidence gaps.
6. Render knowledge-base relationships.
7. Render compact reasoning traces.
8. Render evidence completeness information.

Important
---------
This module MUST NOT:

- determine investment opportunities;
- classify constraints;
- calculate confidence;
- generate recommendations;
- modify reasoning outputs;
- contain investment decision rules.

Those responsibilities belong to ``src/reasoning`` and
``src/knowledge``.

This module only explains and presents what AgriIntel already knows
or has concluded.
"""

from __future__ import annotations

import ast
from typing import Any, Iterable, Optional

import pandas as pd
import streamlit as st


# ============================================================
# DISPLAY CONSTANTS
# ============================================================

SEVERITY_DISPLAY = {
    "none": "No Material Constraint",
    "low": "Low",
    "moderate": "Moderate",
    "medium": "Moderate",
    "high": "High",
    "severe": "Severe",
    "critical": "Critical",
    "unknown": "Unknown",
}


CONFIDENCE_DISPLAY = {
    "very_low_confidence": "Very Low Confidence",
    "low_confidence": "Low Confidence",
    "moderate_confidence": "Moderate Confidence",
    "medium_confidence": "Moderate Confidence",
    "high_confidence": "High Confidence",
    "very_high_confidence": "Very High Confidence",
}


EVIDENCE_LABELS = {
    "climate_water": "Climate & Water",
    "vegetation": "Vegetation Condition",
    "soil_moisture": "Soil Moisture",
    "water_resources": "Water Resources",
    "production_system": "Agricultural Production System",
    "market_access": "Market Access",
    "market_conditions": "Market Conditions",
    "infrastructure": "Infrastructure",
    "transport_connectivity": "Transport Connectivity",
    "population": "Population & Demand",
    "population_exposure": "Population Exposure",
    "land": "Land Characteristics",
    "soil": "Soil Characteristics",
    "livelihoods": "Livelihood Systems",
    "conflict": "Conflict & Insecurity",
    "accessibility": "Accessibility",
    "hydrology": "Hydrology",
}


INTERNAL_RELATIONSHIP_FIELDS = {
    "relationship_id",
    "relationship_type",
    "investment_id",
    "investment_ids",
    "investments",
    "constraint_id",
    "constraint_family",
}


# ============================================================
# GENERIC VALUE HELPERS
# ============================================================

def _is_missing(value: Any) -> bool:
    """
    Safely determine whether a scalar value is missing.
    """

    if value is None:
        return True

    try:
        result = pd.isna(value)

        if isinstance(result, bool):
            return result

    except (TypeError, ValueError):
        pass

    return False


def _safe_text(
    value: Any,
    default: str = "",
) -> str:
    """
    Convert a scalar value into safe display text.
    """

    if _is_missing(value):
        return default

    text = str(value).strip()

    return text if text else default


def _safe_numeric(
    value: Any,
    default: float = 0.0,
) -> float:
    """
    Convert a value into a finite numeric value.
    """

    try:
        numeric = float(value)

        if pd.isna(numeric):
            return default

        return numeric

    except (TypeError, ValueError):
        return default


def _humanize_code(value: Any) -> str:
    """
    Convert a machine-readable analytical code into readable text.
    """

    text = _safe_text(
        value,
        default="",
    )

    if not text:
        return ""

    text = (
        text
        .replace("_", " ")
        .replace("-", " ")
    )

    text = " ".join(
        text.split()
    )

    if not text:
        return ""

    return text[0].upper() + text[1:]


def _evidence_label(value: Any) -> str:
    """
    Return a readable evidence-dimension label.
    """

    code = _safe_text(
        value,
        default="",
    )

    if not code:
        return ""

    return EVIDENCE_LABELS.get(
        code,
        _humanize_code(code),
    )


# ============================================================
# STRUCTURE PARSING
# ============================================================

def parse_structure(value: Any) -> Any:
    """
    Parse serialized Python list/dictionary structures safely.

    Reasoning outputs may reach the application as actual Python
    containers or as their serialized string representations.
    """

    current = value

    for _ in range(3):

        if not isinstance(
            current,
            str,
        ):
            break

        text = current.strip()

        if not text:
            return ""

        looks_structured = (
            (
                text.startswith("[")
                and text.endswith("]")
            )
            or (
                text.startswith("{")
                and text.endswith("}")
            )
            or (
                text.startswith("(")
                and text.endswith(")")
            )
        )

        if not looks_structured:
            break

        try:
            parsed = ast.literal_eval(
                text
            )

        except (
            ValueError,
            SyntaxError,
        ):
            break

        if parsed == current:
            break

        current = parsed

    return current


def flatten_items(
    value: Any,
) -> list[Any]:
    """
    Flatten nested sequence structures while preserving dictionaries.
    """

    value = parse_structure(
        value
    )

    if _is_missing(value):
        return []

    if isinstance(
        value,
        dict,
    ):
        return [value]

    if isinstance(
        value,
        (
            list,
            tuple,
            set,
        ),
    ):

        output: list[Any] = []

        for item in value:

            output.extend(
                flatten_items(
                    item
                )
            )

        return output

    return [value]


def clean_string_list(
    value: Any,
) -> list[str]:
    """
    Convert list-like content into clean, de-duplicated strings.

    Dictionary structures are deliberately excluded.
    """

    output: list[str] = []

    for item in flatten_items(
        value
    ):

        if isinstance(
            item,
            dict,
        ):
            continue

        text = _safe_text(
            item,
            default="",
        )

        if (
            text
            and text not in output
        ):
            output.append(
                text
            )

    return output


def extract_dicts(
    value: Any,
) -> list[dict[str, Any]]:
    """
    Recover dictionaries from nested or serialized structures.
    """

    output: list[dict[str, Any]] = []

    for item in flatten_items(
        value
    ):

        item = parse_structure(
            item
        )

        if isinstance(
            item,
            dict,
        ):
            output.append(
                item
            )

    return output


# ============================================================
# EVIDENCE FORMATTING
# ============================================================

def format_evidence_value(
    value: Any,
) -> str:
    """
    Convert an analytical evidence value into readable text.
    """

    if isinstance(
        value,
        bool,
    ):
        return (
            "Yes"
            if value
            else "No"
        )

    text = _safe_text(
        value,
        default="",
    )

    if not text:
        return ""

    replacements = {
        "limited_market_access":
            "Limited marketplace accessibility",

        "some_connectivity_constraint":
            "Some transport connectivity constraint",

        "low_connectivity":
            "Low transport connectivity",

        "very_low_connectivity":
            "Very low transport connectivity",

        "multiple_interacting_constraints":
            "Multiple interacting constraints",

        "persistent_single_signal_water_stress":
            "Persistent water-stress signal",

        "no_current_opportunity_signal":
            "No current opportunity signal",
    }

    normalised = text.lower()

    if normalised in replacements:

        return replacements[
            normalised
        ]

    return _humanize_code(
        text
    )


def format_evidence_statement(
    value: Any,
) -> str:
    """
    Convert evidence expressions into readable statements.

    Example
    -------
    ``market_access: limited_market_access`` becomes:

    ``Market access: Limited marketplace accessibility``
    """

    text = _safe_text(
        value,
        default="",
    )

    if not text:
        return ""

    if ":" in text:

        key, raw_value = text.split(
            ":",
            1,
        )

        key_label = _evidence_label(
            key.strip()
        )

        value_label = (
            format_evidence_value(
                raw_value.strip()
            )
        )

        if (
            key_label
            and value_label
        ):

            return (
                f"{key_label}: "
                f"{value_label}"
            )

    return format_evidence_value(
        text
    )


# ============================================================
# KNOWLEDGE RELATIONSHIPS
# ============================================================

def relationship_to_evidence(
    relationship: dict[str, Any],
) -> list[str]:
    """
    Convert a knowledge-base relationship into readable evidence.

    Internal IDs and machine metadata are intentionally hidden.
    """

    output: list[str] = []

    supporting = flatten_items(
        relationship.get(
            "supporting_evidence"
        )
    )

    qualifying = flatten_items(
        relationship.get(
            "qualifying_evidence"
        )
    )

    for item in supporting:

        if isinstance(
            item,
            dict,
        ):
            continue

        statement = (
            format_evidence_statement(
                item
            )
        )

        if (
            statement
            and statement not in output
        ):
            output.append(
                statement
            )

    for item in qualifying:

        if isinstance(
            item,
            dict,
        ):
            continue

        statement = (
            format_evidence_statement(
                item
            )
        )

        if statement:

            statement = (
                "Qualifying evidence: "
                f"{statement}"
            )

            if statement not in output:

                output.append(
                    statement
                )

    if not output:

        title = _safe_text(
            relationship.get(
                "relationship_title"
            ),
            default="",
        )

        description = _safe_text(
            relationship.get(
                "description"
            ),
            default="",
        )

        if title:
            output.append(
                title
            )

        elif description:
            output.append(
                description
            )

    return output


def extract_supporting_evidence(
    record: Any,
) -> list[str]:
    """
    Extract readable supporting evidence from a recommendation record.

    Parameters
    ----------
    record
        pandas Series, dictionary, or dictionary-like record.

    Returns
    -------
    list[str]
        Clean user-facing evidence statements.
    """

    if isinstance(
        record,
        pd.Series,
    ):

        getter = record.get

    elif isinstance(
        record,
        dict,
    ):

        getter = record.get

    else:

        return []

    output: list[str] = []

    raw_evidence = flatten_items(
        getter(
            "supporting_evidence"
        )
    )

    for item in raw_evidence:

        item = parse_structure(
            item
        )

        if isinstance(
            item,
            dict,
        ):

            statements = (
                relationship_to_evidence(
                    item
                )
            )

        else:

            statement = (
                format_evidence_statement(
                    item
                )
            )

            statements = (
                [statement]
                if statement
                else []
            )

        for statement in statements:

            if (
                statement
                and statement not in output
            ):

                output.append(
                    statement
                )

    relationships = flatten_items(
        getter(
            "supporting_relationships"
        )
    )

    for relationship in relationships:

        relationship = (
            parse_structure(
                relationship
            )
        )

        if isinstance(
            relationship,
            dict,
        ):

            statements = (
                relationship_to_evidence(
                    relationship
                )
            )

        else:

            raw_text = _safe_text(
                relationship,
                default="",
            )

            if (
                raw_text.startswith("{")
                or raw_text.startswith("[")
            ):

                statements = []

            else:

                statement = (
                    format_evidence_statement(
                        raw_text
                    )
                )

                statements = (
                    [statement]
                    if statement
                    else []
                )

        for statement in statements:

            if (
                statement
                and statement not in output
            ):

                output.append(
                    statement
                )

    return output


# ============================================================
# CONSTRAINT EXTRACTION
# ============================================================

def extract_constraints(
    value: Any,
) -> list[dict[str, Any]]:
    """
    Extract implementation-constraint dictionaries.
    """

    return extract_dicts(
        value
    )


def normalise_severity(
    value: Any,
) -> str:
    """
    Standardize constraint severity labels.
    """

    severity = (
        _safe_text(
            value,
            default="unknown",
        )
        .lower()
        .strip()
    )

    aliases = {
        "medium": "moderate",
        "med": "moderate",
        "n/a": "unknown",
        "na": "unknown",
        "": "unknown",
    }

    return aliases.get(
        severity,
        severity,
    )


# ============================================================
# MISSING EVIDENCE
# ============================================================

def extract_missing_evidence(
    record: Any,
) -> list[str]:
    """
    Return readable missing-evidence labels.
    """

    if isinstance(
        record,
        pd.Series,
    ):

        getter = record.get

    elif isinstance(
        record,
        dict,
    ):

        getter = record.get

    else:

        return []

    labels = clean_string_list(
        getter(
            "missing_evidence_labels"
        )
    )

    if not labels:

        codes = clean_string_list(
            getter(
                "missing_evidence"
            )
        )

        labels = [
            _evidence_label(
                code
            )
            for code in codes
        ]

    output: list[str] = []

    for label in labels:

        clean = _safe_text(
            label,
            default="",
        )

        if (
            clean
            and clean not in output
        ):

            output.append(
                clean
            )

    return output


# ============================================================
# EVIDENCE COMPLETENESS
# ============================================================

def render_evidence_completeness(
    completeness_score: Any,
    title: str = "Evidence Completeness",
    show_progress: bool = True,
) -> None:
    """
    Render evidence completeness as a percentage and progress bar.

    Scores may be supplied either as proportions (0–1) or
    percentages (0–100).
    """

    score = _safe_numeric(
        completeness_score,
        default=0.0,
    )

    if score <= 1:
        percentage = score * 100
    else:
        percentage = score

    percentage = max(
        0.0,
        min(
            100.0,
            percentage,
        ),
    )

    st.caption(
        title
    )

    st.markdown(
        f"### {percentage:.0f}%"
    )

    if show_progress:

        st.progress(
            percentage / 100.0
        )


# ============================================================
# SUPPORTING EVIDENCE RENDERER
# ============================================================

def render_supporting_evidence(
    record: Any,
    title: str = "Supporting Evidence",
    empty_message: Optional[str] = None,
) -> None:
    """
    Render clean supporting evidence for one analytical record.
    """

    evidence = (
        extract_supporting_evidence(
            record
        )
    )

    st.markdown(
        f"#### {title}"
    )

    if not evidence:

        if empty_message:

            st.caption(
                empty_message
            )

        else:

            st.caption(
                "No explicit supporting evidence is recorded "
                "for this assessment."
            )

        return

    for statement in evidence:

        st.markdown(
            f"- {statement}"
        )


# ============================================================
# CONSTRAINT RENDERER
# ============================================================

def render_constraints(
    value: Any,
    title: str = "Implementation Constraints",
    empty_message: Optional[str] = None,
) -> None:
    """
    Render implementation constraints using native Streamlit elements.

    Native rendering is deliberately used instead of HTML so that
    serialized HTML can never leak into the dashboard.
    """

    constraints = extract_constraints(
        value
    )

    st.markdown(
        f"#### {title}"
    )

    if not constraints:

        if empty_message:

            st.caption(
                empty_message
            )

        else:

            st.caption(
                "No material implementation constraint is recorded."
            )

        return

    for index, constraint in enumerate(
        constraints
    ):

        constraint_title = _safe_text(
            constraint.get(
                "constraint_title"
            ),
            default="Observed constraint",
        )

        severity = normalise_severity(
            constraint.get(
                "severity"
            )
        )

        severity_display = (
            SEVERITY_DISPLAY.get(
                severity,
                _humanize_code(
                    severity
                ),
            )
        )

        st.markdown(
            f"**{constraint_title} — "
            f"{severity_display}**"
        )

        evidence = _safe_text(
            constraint.get(
                "evidence"
            ),
            default="",
        )

        if evidence:

            clean_evidence = (
                format_evidence_statement(
                    evidence
                )
            )

            if clean_evidence:

                st.caption(
                    f"Evidence: "
                    f"{clean_evidence}"
                )

        interpretation = _safe_text(
            constraint.get(
                "interpretation"
            ),
            default="",
        )

        if interpretation:

            st.write(
                interpretation
            )

        if (
            index
            < len(constraints) - 1
        ):

            st.markdown("---")


# ============================================================
# MISSING EVIDENCE RENDERER
# ============================================================

def render_missing_evidence(
    record: Any,
    title: str = "Evidence Still Needed",
    empty_message: Optional[str] = None,
) -> None:
    """
    Render evidence dimensions that remain unavailable or incomplete.
    """

    missing = (
        extract_missing_evidence(
            record
        )
    )

    st.markdown(
        f"#### {title}"
    )

    if not missing:

        if empty_message:

            st.caption(
                empty_message
            )

        else:

            st.caption(
                "No explicit evidence gap is recorded "
                "for this assessment."
            )

        return

    for dimension in missing:

        st.markdown(
            f"- {dimension}"
        )


# ============================================================
# KNOWLEDGE RELATIONSHIP RENDERER
# ============================================================

def render_knowledge_relationships(
    value: Any,
    title: str = "Knowledge Relationships",
    show_description: bool = True,
) -> None:
    """
    Render explainable knowledge-base relationships.

    Internal identifiers are not displayed.
    """

    relationships = extract_dicts(
        value
    )

    st.markdown(
        f"#### {title}"
    )

    if not relationships:

        st.caption(
            "No explicit knowledge relationship is recorded."
        )

        return

    for index, relationship in enumerate(
        relationships
    ):

        relationship_title = _safe_text(
            relationship.get(
                "relationship_title"
            ),
            default=(
                f"Evidence relationship "
                f"{index + 1}"
            ),
        )

        st.markdown(
            f"**{relationship_title}**"
        )

        if show_description:

            description = _safe_text(
                relationship.get(
                    "description"
                ),
                default="",
            )

            if description:

                st.write(
                    description
                )

        supporting = (
            relationship_to_evidence(
                relationship
            )
        )

        if supporting:

            for statement in supporting:

                if (
                    statement
                    != relationship_title
                ):

                    st.markdown(
                        f"- {statement}"
                    )

        if (
            index
            < len(relationships) - 1
        ):

            st.markdown("---")


# ============================================================
# REASONING TRACE
# ============================================================

def render_reasoning_trace(
    record: Any,
    title: str = "Decision Reasoning",
) -> None:
    """
    Render a compact explanation of how an AgriIntel assessment
    should be interpreted.

    This renderer presents existing outputs only. It does not
    recalculate or infer a recommendation.
    """

    if isinstance(
        record,
        pd.Series,
    ):

        getter = record.get

    elif isinstance(
        record,
        dict,
    ):

        getter = record.get

    else:

        st.info(
            "No reasoning record is available."
        )

        return

    st.markdown(
        f"#### {title}"
    )

    opportunity = _safe_text(
        getter(
            "opportunity_status"
        ),
        default="",
    )

    recommendation = _safe_text(
        getter(
            "recommendation_label"
        ),
        default="",
    )

    confidence_class = _safe_text(
        getter(
            "confidence_class"
        ),
        default="",
    )

    confidence_pct = getter(
        "confidence_pct"
    )

    constraint_status = _safe_text(
        getter(
            "constraint_status"
        ),
        default="",
    )

    severity = normalise_severity(
        getter(
            "highest_constraint_severity"
        )
    )

    col1, col2 = st.columns(
        2
    )

    with col1:

        if opportunity:

            st.caption(
                "Opportunity Signal"
            )

            st.markdown(
                f"**{_humanize_code(opportunity)}**"
            )

        if recommendation:

            st.caption(
                "Recommendation"
            )

            st.markdown(
                f"**{recommendation}**"
            )

    with col2:

        if confidence_class:

            confidence_display = (
                CONFIDENCE_DISPLAY.get(
                    confidence_class,
                    _humanize_code(
                        confidence_class
                    ),
                )
            )

            if not _is_missing(
                confidence_pct
            ):

                confidence_display = (
                    f"{confidence_display} "
                    f"({_safe_numeric(confidence_pct):.0f}%)"
                )

            st.caption(
                "Evidentiary Confidence"
            )

            st.markdown(
                f"**{confidence_display}**"
            )

        if constraint_status:

            st.caption(
                "Constraint Assessment"
            )

            constraint_display = (
                _humanize_code(
                    constraint_status
                )
            )

            severity_display = (
                SEVERITY_DISPLAY.get(
                    severity,
                    _humanize_code(
                        severity
                    ),
                )
            )

            st.markdown(
                f"**{constraint_display} "
                f"• {severity_display}**"
            )

    narrative = _safe_text(
        getter(
            "recommendation_narrative"
        ),
        default="",
    )

    if narrative:

        st.markdown(
            "##### Interpretation"
        )

        st.write(
            narrative
        )

    reasons = clean_string_list(
        getter(
            "recommendation_reasons"
        )
    )

    if reasons:

        st.markdown(
            "##### Why AgriIntel reached this assessment"
        )

        for reason in reasons:

            st.markdown(
                f"- {reason}"
            )


# ============================================================
# COMPLETE EVIDENCE PANEL
# ============================================================

def render_evidence_panel(
    record: Any,
    show_reasoning: bool = True,
    show_supporting_evidence: bool = True,
    show_constraints: bool = True,
    show_missing_evidence: bool = True,
    show_relationships: bool = False,
) -> None:
    """
    Render a complete reusable evidence/explainability panel.

    This is the primary high-level component intended for use by
    ``app/views/explainability.py`` and other AgriIntel views.
    """

    if record is None:

        st.info(
            "No evidence record is available."
        )

        return

    if show_reasoning:

        render_reasoning_trace(
            record
        )

    if show_supporting_evidence:

        st.divider()

        render_supporting_evidence(
            record
        )

    if show_constraints:

        st.divider()

        if isinstance(
            record,
            pd.Series,
        ):

            constraints = record.get(
                "constraints"
            )

        elif isinstance(
            record,
            dict,
        ):

            constraints = record.get(
                "constraints"
            )

        else:

            constraints = None

        render_constraints(
            constraints
        )

    if show_missing_evidence:

        st.divider()

        render_missing_evidence(
            record
        )

    if show_relationships:

        if isinstance(
            record,
            pd.Series,
        ):

            relationships = record.get(
                "supporting_relationships"
            )

        elif isinstance(
            record,
            dict,
        ):

            relationships = record.get(
                "supporting_relationships"
            )

        else:

            relationships = None

        st.divider()

        render_knowledge_relationships(
            relationships
        )


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "clean_string_list",
    "extract_constraints",
    "extract_missing_evidence",
    "extract_supporting_evidence",
    "flatten_items",
    "format_evidence_statement",
    "format_evidence_value",
    "normalise_severity",
    "parse_structure",
    "relationship_to_evidence",
    "render_constraints",
    "render_evidence_completeness",
    "render_evidence_panel",
    "render_knowledge_relationships",
    "render_missing_evidence",
    "render_reasoning_trace",
    "render_supporting_evidence",
]