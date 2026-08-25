"""
AgriIntel AI
============

Investment Explorer page.

This page provides an investment-family-centred view of the
AgriIntel decision outputs.

Responsibilities
----------------
1. Allow the user to select an investment family.
2. Summarize the national decision picture for that investment.
3. Show where active investment signals occur.
4. Compare recommendation classes across analysis units.
5. Display evidentiary confidence.
6. Surface implementation constraints.
7. Surface remaining evidence gaps.
8. Present detailed unit-level recommendations.

Important
---------
This module is presentation-oriented.

It MUST NOT:

- calculate investment opportunities;
- calculate confidence;
- derive constraints;
- determine recommendations;
- contain country-specific analytical thresholds.

Analytical reasoning belongs under ``src/reasoning``.
Data access belongs under ``app/services``.
Reusable UI belongs under ``app/components``.
"""

from __future__ import annotations

import ast
from typing import Any

import pandas as pd
import streamlit as st


# ============================================================
# APPLICATION SERVICES
# ============================================================

from app.services.data_service import (
    get_recommendations_dataframe,
    get_unit_map_data,
)

from app.components.maps import (
    create_investment_recommendation_map,
    create_investment_confidence_map,
)

# ============================================================
# REUSABLE COMPONENTS
# ============================================================

from app.components.cards import (
    render_kpi_row,
    render_recommendation_card,
    render_confidence_card,
    render_constraint_card,
    render_evidence_gap_card,
    render_status_card,
    render_list_card,
)


# ============================================================
# CONSTANTS
# ============================================================

ACTIVE_RECOMMENDATIONS = {
    "Prioritize",
    "Conditional Priority",
    "Investigate Further",
    "Monitor",
}

RECOMMENDATION_ORDER = {
    "Prioritize": 1,
    "Conditional Priority": 2,
    "Investigate Further": 3,
    "Monitor": 4,
    "No Current Signal": 5,
}

SEVERITY_ORDER = {
    "critical": 5,
    "very_high": 4,
    "high": 3,
    "moderate": 2,
    "low": 1,
    "none": 0,
}

SEVERITY_DISPLAY = {
    "critical": "Critical",
    "very_high": "Very High",
    "high": "High",
    "moderate": "Moderate",
    "low": "Low",
    "none": "None",
}

EVIDENCE_LABEL_FALLBACK = {
    "production_system": "Agricultural Production System",
    "water_resources": "Water Resources",
    "value_chain": "Value Chain and Commercial Activity",
    "value_chain_commercial_activity": "Value Chain and Commercial Activity",
    "energy_access": "Energy Access",
    "environmental_safeguards": "Environmental Safeguards",
    "institutions_services": "Institutions and Agricultural Services",
    "institutions_agricultural_services": "Institutions and Agricultural Services",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def _safe_text(
    value: Any,
    default: str = "—",
) -> str:
    """
    Convert a value into clean display text.
    """

    if value is None:
        return default

    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return default

    return text


def _safe_numeric(
    value: Any,
    default: float = 0.0,
) -> float:
    """
    Safely convert a value to float.
    """

    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass

    try:
        return float(value)

    except (TypeError, ValueError):
        return default


def _safe_int(
    value: Any,
    default: int = 0,
) -> int:
    """
    Safely convert a value to integer.
    """

    try:
        return int(round(float(value)))

    except (TypeError, ValueError):
        return default


def _humanize_code(
    value: Any,
) -> str:
    """
    Convert machine-readable codes into display labels.
    """

    text = _safe_text(
        value,
        default="Unknown",
    )

    return (
        text
        .replace("_", " ")
        .strip()
        .title()
    )


def _normalise_severity(
    value: Any,
) -> str:
    """
    Normalize constraint severity.
    """

    text = (
        _safe_text(
            value,
            default="none",
        )
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    if text not in SEVERITY_ORDER:
        return "none"

    return text


def _format_snapshot_date(
    value: Any,
) -> str:
    """
    Format snapshot date for display.
    """

    if value is None:
        return "—"

    try:
        parsed = pd.to_datetime(
            value,
            errors="coerce",
        )

        if pd.isna(parsed):
            return _safe_text(value)

        return parsed.strftime(
            "%d %B %Y"
        )

    except Exception:
        return _safe_text(value)


def _parse_list_like(
    value: Any,
) -> list[Any]:
    """
    Convert list-like values into Python lists.

    Handles:
    - Python lists;
    - tuples;
    - sets;
    - string representations of lists;
    - scalar strings.
    """

    if value is None:
        return []

    if isinstance(
        value,
        list,
    ):
        return value

    if isinstance(
        value,
        tuple,
    ):
        return list(value)

    if isinstance(
        value,
        set,
    ):
        return list(value)

    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    if isinstance(
        value,
        str,
    ):

        text = value.strip()

        if not text:
            return []

        try:
            parsed = ast.literal_eval(
                text
            )

            if isinstance(
                parsed,
                list,
            ):
                return parsed

            if isinstance(
                parsed,
                tuple,
            ):
                return list(parsed)

            if isinstance(
                parsed,
                dict,
            ):
                return [parsed]

        except (
            ValueError,
            SyntaxError,
        ):
            pass

        return [text]

    return [value]


def _parse_dict_list(
    value: Any,
) -> list[dict[str, Any]]:
    """
    Convert a list-like field into a list of dictionaries.
    """

    items = _parse_list_like(
        value
    )

    output = []

    for item in items:

        if isinstance(
            item,
            dict,
        ):
            output.append(item)

    return output


def _clean_string_list(
    value: Any,
) -> list[str]:
    """
    Convert a list-like field into clean strings.
    """

    items = _parse_list_like(
        value
    )

    output = []

    for item in items:

        if isinstance(
            item,
            dict,
        ):
            continue

        text = _safe_text(
            item,
            default="",
        )

        if text:
            output.append(text)

    return output


def _parse_any_structure(value: Any) -> Any:
    """
    Repeatedly parse string representations of Python containers.

    This is deliberately presentation-only. It prevents serialized
    dictionaries/lists produced upstream from leaking into the UI.
    """

    current = value

    for _ in range(3):

        if not isinstance(current, str):
            break

        text = current.strip()

        if not text:
            return ""

        if not (
            (text.startswith("[") and text.endswith("]"))
            or (text.startswith("{") and text.endswith("}"))
            or (text.startswith("(") and text.endswith(")"))
        ):
            break

        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            break

        if parsed == current:
            break

        current = parsed

    return current


def _flatten_items(value: Any) -> list[Any]:
    """
    Flatten nested list/tuple/set containers while preserving dictionaries.
    """

    value = _parse_any_structure(value)

    if value is None:
        return []

    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    if isinstance(value, dict):
        return [value]

    if isinstance(value, (list, tuple, set)):

        output = []

        for item in value:
            output.extend(_flatten_items(item))

        return output

    return [value]


def _sentence_case_label(value: Any) -> str:
    """
    Convert an analytical code into a readable label without changing meaning.
    """

    text = _safe_text(value, default="").strip()

    if not text:
        return ""

    text = text.replace("_", " ").replace("-", " ")
    text = " ".join(text.split())

    if not text:
        return ""

    return text[0].upper() + text[1:]


def _format_evidence_value(value: Any) -> str:
    """
    Convert a machine-readable evidence value into concise display text.
    """

    if isinstance(value, bool):
        return "Yes" if value else "No"

    text = _safe_text(value, default="").strip()

    if not text:
        return ""

    lowered = text.lower()

    replacements = {
        "limited_market_access": "Limited marketplace accessibility",
        "some_connectivity_constraint": "Some transport connectivity constraint",
        "low_connectivity": "Low transport connectivity",
        "very_low_connectivity": "Very low transport connectivity",
        "multiple_interacting_constraints": "Multiple interacting constraints",
    }

    if lowered in replacements:
        return replacements[lowered]

    return _sentence_case_label(text)


def _format_evidence_statement(value: Any) -> str:
    """
    Turn an evidence code/value pair into a user-facing statement.

    Examples
    --------
    market_access: limited_market_access
        -> Market access: Limited marketplace accessibility

    multiple_interacting_constraints: True
        -> Multiple interacting constraints: Yes
    """

    text = _safe_text(value, default="").strip()

    if not text:
        return ""

    if ":" in text:

        key, raw_value = text.split(":", 1)

        key_label = _sentence_case_label(key)
        value_label = _format_evidence_value(raw_value)

        if key_label and value_label:
            return f"{key_label}: {value_label}"

    return _format_evidence_value(text)


def _relationship_to_display_items(
    relationship: dict[str, Any],
) -> list[str]:
    """
    Convert a knowledge-base relationship dictionary into concise,
    decision-facing evidence statements.

    Internal metadata such as relationship_id, relationship_type,
    investment codes and raw dictionaries are intentionally not shown.
    """

    output: list[str] = []

    title = _safe_text(
        relationship.get("relationship_title"),
        default="",
    )

    description = _safe_text(
        relationship.get("description"),
        default="",
    )

    supporting = _flatten_items(
        relationship.get("supporting_evidence")
    )

    qualifying = _flatten_items(
        relationship.get("qualifying_evidence")
    )

    for item in supporting:

        if isinstance(item, dict):
            continue

        statement = _format_evidence_statement(item)

        if statement and statement not in output:
            output.append(statement)

    for item in qualifying:

        if isinstance(item, dict):
            continue

        statement = _format_evidence_statement(item)

        if statement:
            statement = f"Qualifying evidence: {statement}"

            if statement not in output:
                output.append(statement)

    # If the relationship contains no explicit evidence strings,
    # fall back to its readable title/description rather than the raw dict.
    if not output and title:
        output.append(title)

    if not output and description:
        output.append(description)

    return output


def _extract_supporting_evidence(
    row: pd.Series,
) -> list[str]:
    """
    Build clean supporting-evidence statements for one recommendation.

    Handles both:
    - supporting_evidence;
    - supporting_relationships.

    Serialized dictionaries are parsed and summarized rather than printed.
    """

    output: list[str] = []

    raw_evidence = _flatten_items(
        row.get("supporting_evidence")
    )

    for item in raw_evidence:

        if isinstance(item, dict):

            for statement in _relationship_to_display_items(item):

                if statement not in output:
                    output.append(statement)

            continue

        statement = _format_evidence_statement(item)

        if statement and statement not in output:
            output.append(statement)

    raw_relationships = _flatten_items(
        row.get("supporting_relationships")
    )

    for item in raw_relationships:

        item = _parse_any_structure(item)

        if isinstance(item, dict):

            for statement in _relationship_to_display_items(item):

                if statement not in output:
                    output.append(statement)

            continue

        # A plain-text relationship is acceptable only when it is not
        # a serialized Python container.
        statement = _safe_text(item, default="").strip()

        if (
            statement
            and not statement.startswith("{")
            and not statement.startswith("[")
            and statement not in output
        ):
            output.append(_format_evidence_statement(statement))

    return output


def _extract_constraints(
    value: Any,
) -> list[dict[str, Any]]:
    """
    Robustly recover constraint dictionaries from nested/serialized values.
    """

    output: list[dict[str, Any]] = []

    for item in _flatten_items(value):

        item = _parse_any_structure(item)

        if isinstance(item, dict):
            output.append(item)

    return output


def _render_native_constraint(
    constraint: dict[str, Any],
) -> None:
    """
    Render one implementation constraint with native Streamlit elements.

    This intentionally avoids HTML-based card rendering so HTML source
    can never appear as visible dashboard text.
    """

    title = _safe_text(
        constraint.get("constraint_title"),
        default="Observed constraint",
    )

    severity = _normalise_severity(
        constraint.get("severity")
    )

    severity_display = SEVERITY_DISPLAY.get(
        severity,
        _humanize_code(severity),
    )

    evidence = _safe_text(
        constraint.get("evidence"),
        default="",
    )

    interpretation = _safe_text(
        constraint.get("interpretation"),
        default="",
    )

    st.markdown(f"**{title} — {severity_display}**")

    if evidence:

        clean_evidence = _format_evidence_statement(evidence)

        if clean_evidence:
            st.caption(f"Evidence: {clean_evidence}")

    if interpretation:
        st.write(interpretation)


def _clean_missing_evidence_labels(
    row: pd.Series,
) -> list[str]:
    """
    Return readable, de-duplicated missing-evidence labels.
    """

    labels = _clean_string_list(
        row.get("missing_evidence_labels")
    )

    if not labels:

        codes = _clean_string_list(
            row.get("missing_evidence")
        )

        labels = [
            EVIDENCE_LABEL_FALLBACK.get(
                code,
                _humanize_code(code),
            )
            for code in codes
        ]

    output: list[str] = []

    for label in labels:

        clean = _safe_text(label, default="").strip()

        if clean and clean not in output:
            output.append(clean)

    return output


# ============================================================
# DATA PREPARATION
# ============================================================

def _prepare_recommendations(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare recommendation data for display.

    This function performs presentation-layer normalization only.
    It does not alter analytical classifications.
    """

    df = dataframe.copy()

    required_columns = [
        "adm1_name",
        "investment_id",
        "investment_name",
        "recommendation_label",
        "confidence_pct",
        "confidence_class",
        "highest_constraint_severity",
        "opportunity_status",
        "recommendation_narrative",
        "recommendation_reasons",
        "next_action",
        "supporting_relationships",
        "supporting_evidence",
        "constraints",
        "missing_evidence",
        "missing_evidence_labels",
        "snapshot_date",
    ]

    for column in required_columns:

        if column not in df.columns:
            df[column] = None

    df["adm1_name"] = (
        df["adm1_name"]
        .astype(str)
        .str.strip()
    )

    df["investment_name"] = (
        df["investment_name"]
        .astype(str)
        .str.strip()
    )

    df["recommendation_label"] = (
        df["recommendation_label"]
        .fillna("No Current Signal")
        .astype(str)
        .str.strip()
    )

    df["confidence_pct"] = pd.to_numeric(
        df["confidence_pct"],
        errors="coerce",
    )

    df["highest_constraint_severity"] = (
        df["highest_constraint_severity"]
        .apply(_normalise_severity)
    )

    df["_recommendation_rank"] = (
        df["recommendation_label"]
        .map(RECOMMENDATION_ORDER)
        .fillna(999)
    )

    df["_severity_rank"] = (
        df["highest_constraint_severity"]
        .map(SEVERITY_ORDER)
        .fillna(0)
    )

    df["_active_signal"] = (
        df["recommendation_label"]
        .isin(ACTIVE_RECOMMENDATIONS)
    )

    return df


# ============================================================
# INVESTMENT SUMMARY HELPERS
# ============================================================

def _build_unit_summary(
    investment_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the analysis-unit decision table for one investment.
    """

    if investment_df.empty:

        return pd.DataFrame(
            columns=[
                "Analysis Unit",
                "Recommendation",
                "Confidence",
                "Constraint Severity",
                "Opportunity Status",
            ]
        )

    summary = investment_df[
        [
            "adm1_name",
            "recommendation_label",
            "confidence_pct",
            "highest_constraint_severity",
            "opportunity_status",
            "_recommendation_rank",
            "_severity_rank",
        ]
    ].copy()

    summary = summary.sort_values(
        by=[
            "_recommendation_rank",
            "confidence_pct",
            "_severity_rank",
            "adm1_name",
        ],
        ascending=[
            True,
            False,
            False,
            True,
        ],
        na_position="last",
    )

    summary["Confidence"] = (
        summary["confidence_pct"]
        .apply(
            lambda x:
                f"{x:.0f}%"
                if pd.notna(x)
                else "—"
        )
    )

    summary["Constraint Severity"] = (
        summary[
            "highest_constraint_severity"
        ]
        .map(SEVERITY_DISPLAY)
        .fillna("None")
    )

    summary["Opportunity Status"] = (
        summary[
            "opportunity_status"
        ]
        .apply(_humanize_code)
    )

    summary = summary.rename(
        columns={
            "adm1_name": "Analysis Unit",
            "recommendation_label": "Recommendation",
        }
    )

    return summary[
        [
            "Analysis Unit",
            "Recommendation",
            "Confidence",
            "Constraint Severity",
            "Opportunity Status",
        ]
    ]


def _build_recommendation_distribution(
    investment_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Count recommendation classes for the selected investment.
    """

    counts = (
        investment_df[
            "recommendation_label"
        ]
        .value_counts()
        .rename_axis(
            "Recommendation"
        )
        .reset_index(
            name="Analysis Units"
        )
    )

    counts["_rank"] = (
        counts[
            "Recommendation"
        ]
        .map(RECOMMENDATION_ORDER)
        .fillna(999)
    )

    counts = (
        counts
        .sort_values(
            "_rank"
        )
        .drop(
            columns="_rank"
        )
    )

    return counts


def _build_constraint_summary(
    active_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate implementation constraints for the investment.

    Constraint records are already produced by the reasoning layer.
    This function only summarizes them for display.
    """

    records = []

    for _, row in active_df.iterrows():

        unit_name = _safe_text(
            row.get(
                "adm1_name"
            )
        )

        constraints = _extract_constraints(
            row.get(
                "constraints"
            )
        )

        for constraint in constraints:

            title = _safe_text(
                constraint.get(
                    "constraint_title"
                ),
                default="Observed constraint",
            )

            severity = _normalise_severity(
                constraint.get(
                    "severity"
                )
            )

            evidence = _safe_text(
                constraint.get(
                    "evidence"
                ),
                default="",
            )

            interpretation = _safe_text(
                constraint.get(
                    "interpretation"
                ),
                default="",
            )

            records.append(
                {
                    "Analysis Unit": unit_name,
                    "Constraint": title,
                    "Severity": severity,
                    "Evidence": evidence,
                    "Interpretation": interpretation,
                }
            )

    if not records:

        return pd.DataFrame(
            columns=[
                "Constraint",
                "Occurrences",
                "Highest Severity",
            ]
        )

    raw = pd.DataFrame(
        records
    )

    raw["_severity_rank"] = (
        raw["Severity"]
        .map(SEVERITY_ORDER)
        .fillna(0)
    )

    summary_records = []

    for title, group in raw.groupby(
        "Constraint",
        dropna=False,
    ):

        highest_rank = (
            group["_severity_rank"]
            .max()
        )

        highest_severity = "none"

        for severity, rank in SEVERITY_ORDER.items():

            if rank == highest_rank:
                highest_severity = severity
                break

        summary_records.append(
            {
                "Constraint": title,
                "Occurrences": int(
                    group[
                        "Analysis Unit"
                    ].nunique()
                ),
                "Highest Severity": (
                    SEVERITY_DISPLAY.get(
                        highest_severity,
                        _humanize_code(
                            highest_severity
                        ),
                    )
                ),
                "_severity_rank": highest_rank,
            }
        )

    summary = pd.DataFrame(
        summary_records
    )

    summary = summary.sort_values(
        by=[
            "_severity_rank",
            "Occurrences",
            "Constraint",
        ],
        ascending=[
            False,
            False,
            True,
        ],
    )

    return summary.drop(
        columns="_severity_rank"
    )


def _build_evidence_gap_summary(
    active_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize missing evidence for active assessments.
    """

    records = []

    for _, row in active_df.iterrows():

        unit_name = _safe_text(
            row.get(
                "adm1_name"
            )
        )

        labels = _clean_string_list(
            row.get(
                "missing_evidence_labels"
            )
        )

        codes = _clean_string_list(
            row.get(
                "missing_evidence"
            )
        )

        if labels:

            dimensions = labels

        else:

            dimensions = [
                EVIDENCE_LABEL_FALLBACK.get(
                    code,
                    _humanize_code(code),
                )
                for code in codes
            ]

        for dimension in dimensions:

            records.append(
                {
                    "Analysis Unit": unit_name,
                    "Evidence Dimension": dimension,
                }
            )

    if not records:

        return pd.DataFrame(
            columns=[
                "Evidence Dimension",
                "Active Assessments Missing Evidence",
            ]
        )

    raw = (
        pd.DataFrame(
            records
        )
        .drop_duplicates()
    )

    summary = (
        raw.groupby(
            "Evidence Dimension",
            as_index=False,
        )
        .agg(
            **{
                "Active Assessments Missing Evidence": (
                    "Analysis Unit",
                    "nunique",
                )
            }
        )
    )

    summary = summary.sort_values(
        by=[
            "Active Assessments Missing Evidence",
            "Evidence Dimension",
        ],
        ascending=[
            False,
            True,
        ],
    )

    return summary


# ============================================================
# PAGE SECTION: HEADER
# ============================================================

def _render_page_header(
    investment_name: str,
    snapshot_date: Any,
) -> None:
    """
    Render the Investment Explorer header.
    """

    st.title(
        "Investment Explorer"
    )

    st.caption(
        "Explore how a selected agricultural investment family "
        "is assessed across administrative analysis units. "
        "Opportunity signals, evidentiary confidence, implementation "
        "constraints and evidence gaps remain separate so that the "
        "decision logic stays transparent."
    )

    st.markdown(
        f"### {investment_name}"
    )

    st.caption(
        f"Evidence snapshot: "
        f"{_format_snapshot_date(snapshot_date)}"
    )


# ============================================================
# PAGE SECTION: KPI SUMMARY
# ============================================================

def _render_kpis(
    investment_df: pd.DataFrame,
    active_df: pd.DataFrame,
) -> None:
    """
    Render investment-family KPI summary.
    """

    total_units = (
        investment_df[
            "adm1_name"
        ]
        .nunique()
    )

    active_units = (
        active_df[
            "adm1_name"
        ]
        .nunique()
    )

    conditional = int(
        (
            investment_df[
                "recommendation_label"
            ]
            == "Conditional Priority"
        ).sum()
    )

    investigate = int(
        (
            investment_df[
                "recommendation_label"
            ]
            == "Investigate Further"
        ).sum()
    )

    monitor = int(
        (
            investment_df[
                "recommendation_label"
            ]
            == "Monitor"
        ).sum()
    )

    if active_df.empty:

        mean_confidence = "—"

    else:

        mean_value = (
            active_df[
                "confidence_pct"
            ]
            .mean()
        )

        mean_confidence = (
            f"{mean_value:.0f}%"
            if pd.notna(mean_value)
            else "—"
        )

    render_kpi_row(
        [
            {
                "label": "Analysis Units",
                "value": total_units,
                "help": (
                    "Administrative analysis units assessed "
                    "for this investment family."
                ),
            },
            {
                "label": "Active Signals",
                "value": active_units,
                "help": (
                    "Analysis units currently classified as "
                    "Prioritize, Conditional Priority, "
                    "Investigate Further or Monitor."
                ),
            },
            {
                "label": "Conditional Priorities",
                "value": conditional,
                "help": (
                    "Units where the opportunity signal is sufficiently "
                    "material to warrant attention but conditions or "
                    "evidence require qualification."
                ),
            },
            {
                "label": "Investigate Further",
                "value": investigate,
                "help": (
                    "Units where the current evidence warrants "
                    "additional investigation."
                ),
            },
            {
                "label": "Monitor",
                "value": monitor,
                "help": (
                    "Units with emerging signals that should continue "
                    "to be monitored."
                ),
            },
            {
                "label": "Mean Confidence",
                "value": mean_confidence,
                "help": (
                    "Mean evidentiary confidence across active "
                    "investment signals."
                ),
            },
        ]
    )


# ============================================================
# PAGE SECTION: INTERPRETATION
# ============================================================

def _render_interpretation(
    investment_name: str,
    investment_df: pd.DataFrame,
    active_df: pd.DataFrame,
) -> None:
    """
    Render a concise investment-family interpretation.
    """

    st.subheader(
        "Investment Interpretation"
    )

    total_units = (
        investment_df[
            "adm1_name"
        ]
        .nunique()
    )

    active_units = (
        active_df[
            "adm1_name"
        ]
        .nunique()
    )

    conditional = int(
        (
            investment_df[
                "recommendation_label"
            ]
            == "Conditional Priority"
        ).sum()
    )

    investigate = int(
        (
            investment_df[
                "recommendation_label"
            ]
            == "Investigate Further"
        ).sum()
    )

    monitor = int(
        (
            investment_df[
                "recommendation_label"
            ]
            == "Monitor"
        ).sum()
    )

    st.markdown(
        f"Current evidence identifies **{active_units} active "
        f"{investment_name} signals across {total_units} analysis "
        f"units**."
    )

    st.markdown(
        f"The current decision picture includes "
        f"**{conditional} Conditional Priorities**, "
        f"**{investigate} recommendations requiring further "
        f"investigation**, and **{monitor} Monitor signals**."
    )

    if not active_df.empty:

        top_row = (
            active_df
            .sort_values(
                by=[
                    "_recommendation_rank",
                    "confidence_pct",
                    "_severity_rank",
                    "adm1_name",
                ],
                ascending=[
                    True,
                    False,
                    False,
                    True,
                ],
                na_position="last",
            )
            .iloc[0]
        )

        unit_name = _safe_text(
            top_row.get(
                "adm1_name"
            )
        )

        recommendation = _safe_text(
            top_row.get(
                "recommendation_label"
            )
        )

        confidence = _safe_numeric(
            top_row.get(
                "confidence_pct"
            )
        )

        st.markdown(
            f"The leading current assessment is **{unit_name}**, "
            f"classified as **{recommendation}** with "
            f"**{confidence:.0f}% evidentiary confidence**."
        )

        mean_confidence = (
            active_df[
                "confidence_pct"
            ]
            .mean()
        )

        if pd.notna(
            mean_confidence
        ):

            st.markdown(
                f"Mean confidence across active signals is "
                f"**{mean_confidence:.0f}%**."
            )

    else:

        st.info(
            "Current evidence does not identify an active signal "
            "for this investment family in any analysis unit."
        )

    st.caption(
        "Confidence describes the strength and completeness of the "
        "evidence supporting an assessment. It does not represent "
        "implementation feasibility. Constraints are assessed separately."
    )


# ============================================================
# PAGE SECTION: DECISION DISTRIBUTION
# ============================================================

def _render_decision_distribution(
    investment_df: pd.DataFrame,
) -> None:
    """
    Render recommendation distribution.
    """

    st.subheader(
        "National Decision Picture"
    )

    distribution = (
        _build_recommendation_distribution(
            investment_df
        )
    )

    if distribution.empty:

        st.info(
            "No recommendation distribution is available."
        )

        return

    chart_df = (
        distribution
        .set_index(
            "Recommendation"
        )
    )

    st.bar_chart(
        chart_df[
            "Analysis Units"
        ],
        horizontal=True,
        use_container_width=True,
    )

    st.caption(
        "The distribution shows how the selected investment family "
        "is currently classified across all administrative analysis units."
    )


# ============================================================
# PAGE SECTION: UNIT DECISION TABLE
# ============================================================

def _render_unit_decision_table(
    investment_df: pd.DataFrame,
) -> None:
    """
    Render all unit-level assessments for the investment.
    """

    st.subheader(
        "Where Investment Attention Is Emerging"
    )

    summary = (
        _build_unit_summary(
            investment_df
        )
    )

    if summary.empty:

        st.info(
            "No unit-level assessments are available."
        )

        return

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
        height=520,
    )

    st.caption(
        "All analysis units remain visible, including those with "
        "No Current Signal. This preserves the complete national "
        "assessment rather than displaying only positive signals."
    )

# ============================================================
# PAGE SECTION: GEOGRAPHIC INVESTMENT INTELLIGENCE
# ============================================================

def _render_geographic_intelligence(
    map_data,
    recommendations: pd.DataFrame,
    investment_name: str,
) -> None:
    """
    Render the geographic decision picture for the selected
    investment family.

    Geography comes from the same prepared geospatial dataset
    used by the working National Investment Intelligence page.
    """

    st.subheader(
        "Geographic Investment Intelligence"
    )

    st.caption(
        "Compare the geographic recommendation pattern with the "
        "confidence of the underlying evidence."
    )

    if map_data is None or len(map_data) == 0:

        st.info(
            "Geographic decision data are currently unavailable."
        )

        return

    map_measure = st.selectbox(
        "Map measure",
        options=[
            "Recommendation Status",
            "Evidentiary Confidence",
        ],
        index=0,
        key="investment_geographic_map_measure",
        help=(
            "Recommendation Status shows the current decision "
            "classification for this investment family. "
            "Evidentiary Confidence shows the strength and "
            "completeness of evidence supporting the assessment."
        ),
    )

    try:

        if map_measure == "Recommendation Status":

            fig = create_investment_recommendation_map(
                map_data=map_data,
                recommendations=recommendations,
                investment_name=investment_name,
            )

        else:

            fig = create_investment_confidence_map(
                map_data=map_data,
                recommendations=recommendations,
                investment_name=investment_name,
            )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "displayModeBar": False,
            },
        )

    except Exception as exc:

        st.warning(
            "The investment map could not be rendered."
        )

        with st.expander(
            "Map diagnostic information",
            expanded=False,
        ):
            st.exception(exc)

        return

    if map_measure == "Recommendation Status":

        st.caption(
            "The map displays the current recommendation for this "
            "investment family in each analysis unit. No Current "
            "Signal units remain visible so that the complete "
            "national assessment is preserved."
        )

    else:

        st.caption(
            "Confidence represents the strength and completeness "
            "of the evidence supporting the assessment. It should "
            "not be interpreted as implementation feasibility, "
            "investment suitability or probability of project success."
        )


# ============================================================
# PAGE SECTION: CONSTRAINTS AND EVIDENCE GAPS
# ============================================================

def _render_constraints_and_gaps(
    active_df: pd.DataFrame,
) -> None:
    """
    Render investment-wide constraints and evidence gaps.
    """

    st.divider()

    col1, col2 = st.columns(
        2,
        gap="large",
    )

    with col1:

        st.subheader(
            "Implementation Constraints"
        )

        constraint_summary = (
            _build_constraint_summary(
                active_df
            )
        )

        if constraint_summary.empty:

            st.info(
                "No implementation constraints are currently recorded "
                "for active assessments of this investment family."
            )

        else:

            st.dataframe(
                constraint_summary,
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            "Constraints describe implementation conditions that may "
            "affect feasibility, cost, sequencing or project design. "
            "They do not automatically invalidate an opportunity."
        )

    with col2:

        st.subheader(
            "Evidence Still Needed"
        )

        gap_summary = (
            _build_evidence_gap_summary(
                active_df
            )
        )

        if gap_summary.empty:

            st.info(
                "No material evidence gaps are currently recorded "
                "for active assessments of this investment family."
            )

        else:

            st.dataframe(
                gap_summary,
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            "Evidence gaps are not treated as negative evidence. "
            "They identify information that would strengthen the "
            "assessment, increase confidence or enable a more "
            "definitive recommendation."
        )


# ============================================================
# PAGE SECTION: DETAILED RECOMMENDATIONS
# ============================================================

def _render_detailed_recommendations(
    investment_name: str,
    active_df: pd.DataFrame,
) -> None:
    """
    Render detailed active recommendations for the investment.

    Only decision-facing evidence is displayed. Internal knowledge-base
    dictionaries, relationship IDs, investment codes and serialized
    Python structures are intentionally hidden from the dashboard.
    """

    st.divider()

    st.subheader(
        "Current Investment Recommendations"
    )

    if active_df.empty:

        st.info(
            f"No active {investment_name} recommendations are "
            "identified under the current evidence snapshot."
        )

        return

    ranked = active_df.sort_values(
        by=[
            "_recommendation_rank",
            "confidence_pct",
            "_severity_rank",
            "adm1_name",
        ],
        ascending=[
            True,
            False,
            False,
            True,
        ],
        na_position="last",
    ).reset_index(
        drop=True
    )

    for index, row in ranked.iterrows():

        unit_name = _safe_text(
            row.get("adm1_name")
        )

        recommendation = _safe_text(
            row.get("recommendation_label")
        )

        confidence_value = row.get(
            "confidence_pct"
        )

        if pd.notna(confidence_value):

            confidence = _safe_numeric(
                confidence_value
            )

            confidence_display = (
                f"{confidence:.0f}%"
            )

        else:

            confidence_display = "—"

        severity = _normalise_severity(
            row.get(
                "highest_constraint_severity"
            )
        )

        severity_display = (
            SEVERITY_DISPLAY.get(
                severity,
                _humanize_code(severity),
            )
        )

        expander_title = (
            f"{index + 1}. "
            f"{unit_name} | "
            f"{recommendation} | "
            f"Confidence {confidence_display}"
        )

        with st.expander(
            expander_title,
            expanded=(index == 0),
        ):

            # ------------------------------------------------
            # Decision summary
            # ------------------------------------------------

            col1, col2, col3 = st.columns(
                3
            )

            with col1:

                st.caption(
                    "Recommendation"
                )

                st.markdown(
                    f"### {recommendation}"
                )

            with col2:

                st.caption(
                    "Confidence"
                )

                st.markdown(
                    f"### {confidence_display}"
                )

            with col3:

                st.caption(
                    "Constraint Severity"
                )

                st.markdown(
                    f"### {severity_display}"
                )

            # ------------------------------------------------
            # Decision narrative
            # ------------------------------------------------

            narrative = _safe_text(
                row.get(
                    "recommendation_narrative"
                ),
                default="",
            )

            if narrative:

                st.markdown(
                    "#### Decision Narrative"
                )

                st.write(
                    narrative
                )

            # ------------------------------------------------
            # Why
            # ------------------------------------------------

            reasons = _clean_string_list(
                row.get(
                    "recommendation_reasons"
                )
            )

            if reasons:

                st.markdown(
                    "#### Why"
                )

                for reason in reasons:

                    clean_reason = _safe_text(
                        reason,
                        default="",
                    )

                    if clean_reason:

                        st.markdown(
                            f"- {clean_reason}"
                        )

            # ------------------------------------------------
            # Supporting evidence
            #
            # IMPORTANT:
            # Never print supporting_relationships directly.
            # It may contain knowledge-base dictionaries.
            # ------------------------------------------------

            combined_support = (
                _extract_supporting_evidence(
                    row
                )
            )

            if combined_support:

                st.markdown(
                    "#### Supporting Evidence"
                )

                for evidence in combined_support:

                    st.markdown(
                        f"- {evidence}"
                    )

            # ------------------------------------------------
            # Implementation constraints
            #
            # Native Streamlit rendering is used deliberately.
            # This prevents HTML source from appearing in the UI.
            # ------------------------------------------------

            constraints = _extract_constraints(
                row.get(
                    "constraints"
                )
            )

            if constraints:

                st.markdown(
                    "#### Implementation Constraints"
                )

                for constraint in constraints:

                    _render_native_constraint(
                        constraint
                    )

            # ------------------------------------------------
            # Evidence still needed
            # ------------------------------------------------

            missing_labels = (
                _clean_missing_evidence_labels(
                    row
                )
            )

            if missing_labels:

                st.markdown(
                    "#### Evidence Still Needed"
                )

                for evidence_dimension in missing_labels:

                    st.markdown(
                        f"- {evidence_dimension}"
                    )

            # ------------------------------------------------
            # Recommended next action
            # ------------------------------------------------

            next_action = _safe_text(
                row.get(
                    "next_action"
                ),
                default="",
            )

            if next_action:

                st.markdown(
                    "#### Recommended Next Action"
                )

                st.info(
                    next_action
                )


# ============================================================
# PAGE SECTION: NO CURRENT SIGNAL
# ============================================================

def _render_no_current_signal_units(
    investment_name: str,
    investment_df: pd.DataFrame,
) -> None:
    """
    Render units where the selected investment has no current signal.
    """

    no_signal = investment_df[
        investment_df[
            "recommendation_label"
        ]
        == "No Current Signal"
    ].copy()

    if no_signal.empty:
        return

    st.divider()

    with st.expander(
        f"Analysis units with No Current Signal "
        f"({len(no_signal)})",
        expanded=False,
    ):

        no_signal = no_signal.sort_values(
            "adm1_name"
        )

        for index, row in no_signal.iterrows():

            unit_name = _safe_text(
                row.get(
                    "adm1_name"
                )
            )

            narrative = _safe_text(
                row.get(
                    "recommendation_narrative"
                ),
                default=(
                    f"Current evidence does not support prioritizing "
                    f"{investment_name} in this analysis unit at this time."
                ),
            )

            st.markdown(
                f"**{unit_name}**"
            )

            st.write(
                narrative
            )

            missing_labels = (
                _clean_missing_evidence_labels(
                    row
                )
            )

            if missing_labels:

                st.caption(
                    "Evidence still needed: "
                    + ", ".join(
                        missing_labels
                    )
                )

            st.divider()


# ============================================================
# MAIN PAGE RENDERER
# ============================================================

def render_investment_page() -> None:
    """
    Render the AgriIntel Investment Explorer.
    """

    recommendations = (
        get_recommendations_dataframe()
    )

    if recommendations is None:

        st.error(
            "Recommendation data are unavailable."
        )

        return

    if recommendations.empty:

        st.warning(
            "Recommendation data are currently empty."
        )

        return

    df = _prepare_recommendations(
        recommendations
    )

    # --------------------------------------------------------
    # Load prepared geographic data
    #
    # This is the same geographic product used successfully
    # by the National Investment Intelligence page.
    # --------------------------------------------------------

    map_data = None
    map_error = None

    try:

        map_data = get_unit_map_data()

    except Exception as exc:

        map_error = exc

    investment_names = sorted(
        [
            name
            for name in (
                df[
                    "investment_name"
                ]
                .dropna()
                .unique()
                .tolist()
            )
            if str(name).strip()
        ]
    )

    if not investment_names:

        st.error(
            "No investment families are available in the "
            "recommendation dataset."
        )

        return

    # --------------------------------------------------------
    # Default investment
    #
    # Prefer the investment family with the greatest number
    # of active signals. This gives the explorer a meaningful
    # initial view without hard-coding a specific investment.
    # --------------------------------------------------------

    active_counts = (
        df[
            df["_active_signal"]
        ]
        .groupby(
            "investment_name"
        )
        .size()
        .sort_values(
            ascending=False
        )
    )

    if not active_counts.empty:

        default_investment = (
            active_counts.index[0]
        )

        try:
            default_index = (
                investment_names.index(
                    default_investment
                )
            )

        except ValueError:
            default_index = 0

    else:

        default_index = 0

    # --------------------------------------------------------
    # Page heading
    # --------------------------------------------------------

    st.title(
        "Investment Explorer"
    )

    st.caption(
        "Explore a single agricultural investment family across "
        "all administrative analysis units and inspect where the "
        "current evidence supports attention, where constraints "
        "matter, and where additional evidence is still required."
    )

    # --------------------------------------------------------
    # Investment selector
    # --------------------------------------------------------

    selected_investment = st.selectbox(
        "Investment Family",
        options=investment_names,
        index=default_index,
        help=(
            "Select an investment family to inspect its current "
            "national decision picture."
        ),
    )

    investment_df = df[
        df[
            "investment_name"
        ]
        == selected_investment
    ].copy()

    active_df = investment_df[
        investment_df[
            "_active_signal"
        ]
    ].copy()

    # --------------------------------------------------------
    # Snapshot
    # --------------------------------------------------------

    snapshot_values = (
        investment_df[
            "snapshot_date"
        ]
        .dropna()
    )

    snapshot_date = (
        snapshot_values.iloc[0]
        if not snapshot_values.empty
        else None
    )

    st.markdown(
        f"## {selected_investment}"
    )

    st.caption(
        f"Evidence snapshot: "
        f"{_format_snapshot_date(snapshot_date)}"
    )

    st.divider()

    # --------------------------------------------------------
    # KPI summary
    # --------------------------------------------------------

    _render_kpis(
        investment_df=investment_df,
        active_df=active_df,
    )

    st.divider()

    # --------------------------------------------------------
    # Interpretation
    # --------------------------------------------------------

    _render_interpretation(
        investment_name=selected_investment,
        investment_df=investment_df,
        active_df=active_df,
    )

    st.divider()

    # --------------------------------------------------------
    # Geographic investment intelligence
    # --------------------------------------------------------

    if map_error is None:

        _render_geographic_intelligence(
            map_data=map_data,
            recommendations=df,
            investment_name=selected_investment,
        )

    else:

        st.subheader(
            "Geographic Investment Intelligence"
        )

        st.warning(
            "Geographic decision data could not be loaded."
        )

        with st.expander(
            "Map diagnostic information",
            expanded=False,
        ):

            st.exception(
                map_error
            )

    st.divider()


    # --------------------------------------------------------
    # Decision picture + distribution
    # --------------------------------------------------------

    col1, col2 = st.columns(
        [1.15, 1],
        gap="large",
    )

    with col1:

        _render_decision_distribution(
            investment_df
        )

    with col2:

        st.subheader(
            "Active Signal Summary"
        )

        if active_df.empty:

            st.info(
                "No active investment signals are currently identified."
            )

        else:

            active_summary = (
                active_df[
                    [
                        "adm1_name",
                        "recommendation_label",
                        "confidence_pct",
                    ]
                ]
                .copy()
            )

            active_summary = (
                active_summary
                .sort_values(
                    by=[
                        "confidence_pct",
                        "adm1_name",
                    ],
                    ascending=[
                        False,
                        True,
                    ],
                )
            )

            active_summary[
                "confidence_pct"
            ] = (
                active_summary[
                    "confidence_pct"
                ]
                .apply(
                    lambda x:
                        f"{x:.0f}%"
                        if pd.notna(x)
                        else "—"
                )
            )

            active_summary = (
                active_summary
                .rename(
                    columns={
                        "adm1_name": "Analysis Unit",
                        "recommendation_label": "Recommendation",
                        "confidence_pct": "Confidence",
                    }
                )
            )

            st.dataframe(
                active_summary,
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    # --------------------------------------------------------
    # All unit assessments
    # --------------------------------------------------------

    _render_unit_decision_table(
        investment_df
    )

    # --------------------------------------------------------
    # Constraints + evidence gaps
    # --------------------------------------------------------

    _render_constraints_and_gaps(
        active_df
    )

    # --------------------------------------------------------
    # Detailed recommendations
    # --------------------------------------------------------

    _render_detailed_recommendations(
        investment_name=selected_investment,
        active_df=active_df,
    )

    # --------------------------------------------------------
    # No current signal units
    # --------------------------------------------------------

    _render_no_current_signal_units(
        investment_name=selected_investment,
        investment_df=investment_df,
    )

    # --------------------------------------------------------
    # Footer note
    # --------------------------------------------------------

    st.caption(
        "AgriIntel recommendations are evidence-informed decision "
        "signals rather than automatic investment approvals. "
        "Detailed feasibility assessment, stakeholder validation, "
        "project design and safeguards appraisal remain necessary "
        "before investment decisions are finalized."
    )