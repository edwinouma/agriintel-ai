"""
AgriIntel AI
============

Evidence & Explainability workspace.

Purpose
-------
This view allows decision-makers to interrogate an AgriIntel
assessment and understand:

1. What AgriIntel concluded.
2. Why the assessment was reached.
3. Which evidence supports the assessment.
4. Which implementation constraints affect the assessment.
5. How strong the evidentiary support is.
6. Which evidence dimensions remain incomplete.
7. Which knowledge relationships contributed to the reasoning.
8. What action should be taken next.

Important
---------
This module is a presentation/orchestration layer.

It MUST NOT:

- calculate opportunities;
- classify constraints;
- calculate confidence;
- generate recommendations;
- modify reasoning outputs;
- reproduce decision rules.

Those responsibilities remain in the AgriIntel reasoning and
knowledge layers.

The page consumes finalized analytical outputs through
``app.services.data_service`` and delegates reusable evidence
presentation to ``app.components.evidence``.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import streamlit as st


# ============================================================
# APPLICATION IMPORTS
# ============================================================

from app.services.data_service import (
    get_recommendations_dataframe,
)

from app.components.evidence import (
    clean_string_list,
    extract_constraints,
    extract_missing_evidence,
    extract_supporting_evidence,
    normalise_severity,
    render_constraints,
    render_evidence_panel,
    render_knowledge_relationships,
    render_missing_evidence,
    render_supporting_evidence,
)


# ============================================================
# DISPLAY CONSTANTS
# ============================================================

RECOMMENDATION_ORDER = {
    "Prioritize": 0,
    "Conditional Priority": 1,
    "Investigate Further": 2,
    "Monitor": 3,
    "No Current Signal": 4,
}


SEVERITY_ORDER = {
    "critical": 5,
    "severe": 4,
    "high": 3,
    "moderate": 2,
    "medium": 2,
    "low": 1,
    "none": 0,
    "unknown": -1,
}


SEVERITY_DISPLAY = {
    "critical": "Critical",
    "severe": "Severe",
    "high": "High",
    "moderate": "Moderate",
    "medium": "Moderate",
    "low": "Low",
    "none": "No Material Constraint",
    "unknown": "Unknown",
}


CONFIDENCE_CLASS_DISPLAY = {
    "very_low_confidence": "Very Low",
    "low_confidence": "Low",
    "moderate_confidence": "Moderate",
    "medium_confidence": "Moderate",
    "high_confidence": "High",
    "very_high_confidence": "Very High",
}

OPPORTUNITY_STATUS_DISPLAY = {
    "strong_opportunity": "Strong Opportunity",
    "plausible_opportunity": "Plausible Opportunity",
    "plausible_opportunity_incomplete_evidence":
        "Plausible Opportunity — Incomplete Evidence",
    "emerging_opportunity": "Emerging Opportunity",
    "emerging_opportunity_incomplete_evidence":
        "Emerging Opportunity — Incomplete Evidence",
    "insufficient_evidence": "Insufficient Evidence",
    "no_current_opportunity": "No Current Opportunity",
}


# ============================================================
# GENERIC HELPERS
# ============================================================

def _is_missing(value: Any) -> bool:
    """
    Safely determine whether a scalar value is missing.
    """

    if value is None:
        return True

    try:

        result = pd.isna(value)

        if isinstance(
            result,
            bool,
        ):
            return result

    except (
        TypeError,
        ValueError,
    ):
        pass

    return False


def _safe_text(
    value: Any,
    default: str = "",
) -> str:
    """
    Convert a scalar value into safe display text.
    """

    if _is_missing(
        value
    ):
        return default

    text = str(
        value
    ).strip()

    return (
        text
        if text
        else default
    )


def _safe_numeric(
    value: Any,
    default: float = 0.0,
) -> float:
    """
    Convert a scalar value into a numeric value.
    """

    try:

        numeric = float(
            value
        )

        if pd.isna(
            numeric
        ):
            return default

        return numeric

    except (
        TypeError,
        ValueError,
    ):

        return default


def _humanize_code(
    value: Any,
) -> str:
    """
    Convert a machine-readable code into readable text.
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

    return (
        text[0].upper()
        + text[1:]
    )


def _format_percentage(
    value: Any,
) -> str:
    """
    Format a numeric percentage.
    """

    if _is_missing(
        value
    ):
        return "—"

    numeric = _safe_numeric(
        value,
        default=0.0,
    )

    return f"{numeric:.0f}%"


def _format_confidence_class(
    value: Any,
) -> str:
    """
    Format confidence-class codes.
    """

    code = (
        _safe_text(
            value,
            default="",
        )
        .lower()
        .strip()
    )

    if not code:
        return "—"

    return CONFIDENCE_CLASS_DISPLAY.get(
        code,
        _humanize_code(
            code
        ),
    )


def _format_severity(
    value: Any,
) -> str:
    """
    Format constraint severity.
    """

    severity = normalise_severity(
        value
    )

    return SEVERITY_DISPLAY.get(
        severity,
        _humanize_code(
            severity
        ),
    )


# ============================================================
# DATA PREPARATION
# ============================================================

def _prepare_recommendations(
    recommendations: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare recommendation outputs for explainability rendering.

    This function performs presentation-only normalization.
    """

    if recommendations is None:

        return pd.DataFrame()

    df = recommendations.copy()

    if df.empty:

        return df

    if "adm1_name" not in df.columns:

        df["adm1_name"] = "Unknown Unit"

    if "investment_name" not in df.columns:

        if "investment_id" in df.columns:

            df["investment_name"] = (
                df["investment_id"]
                .astype(str)
                .str.replace(
                    "_",
                    " ",
                    regex=False,
                )
                .str.title()
            )

        else:

            df["investment_name"] = (
                "Unknown Investment"
            )

    if "recommendation_label" not in df.columns:

        df["recommendation_label"] = (
            "No Current Signal"
        )

    if "confidence_pct" not in df.columns:

        df["confidence_pct"] = pd.NA

    if "confidence_class" not in df.columns:

        df["confidence_class"] = ""

    if "highest_constraint_severity" not in df.columns:

        df[
            "highest_constraint_severity"
        ] = "unknown"

    df["adm1_name"] = (
        df["adm1_name"]
        .fillna(
            "Unknown Unit"
        )
        .astype(str)
        .str.strip()
    )

    df["investment_name"] = (
        df["investment_name"]
        .fillna(
            "Unknown Investment"
        )
        .astype(str)
        .str.strip()
    )

    df["recommendation_label"] = (
        df["recommendation_label"]
        .fillna(
            "No Current Signal"
        )
        .astype(str)
        .str.strip()
    )

    df["confidence_pct"] = (
        pd.to_numeric(
            df["confidence_pct"],
            errors="coerce",
        )
    )

    df["_recommendation_rank"] = (
        df["recommendation_label"]
        .map(
            RECOMMENDATION_ORDER
        )
        .fillna(
            99
        )
    )

    df["_severity_rank"] = (
        df[
            "highest_constraint_severity"
        ]
        .fillna(
            "unknown"
        )
        .astype(str)
        .str.lower()
        .map(
            SEVERITY_ORDER
        )
        .fillna(
            -1
        )
    )

    return df


def _get_unique_options(
    df: pd.DataFrame,
    column: str,
) -> list[str]:
    """
    Return sorted unique non-empty values from a column.
    """

    if (
        df.empty
        or column not in df.columns
    ):

        return []

    values = (
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = values[
        values != ""
    ]

    return sorted(
        values.unique().tolist()
    )


def _get_selected_record(
    df: pd.DataFrame,
    unit_name: str,
    investment_name: str,
) -> Optional[pd.Series]:
    """
    Return the selected unit × investment assessment.
    """

    if df.empty:

        return None

    selected = df[
        (
            df["adm1_name"]
            == unit_name
        )
        &
        (
            df["investment_name"]
            == investment_name
        )
    ].copy()

    if selected.empty:

        return None

    selected = selected.sort_values(
        by=[
            "_recommendation_rank",
            "confidence_pct",
            "_severity_rank",
        ],
        ascending=[
            True,
            False,
            False,
        ],
        na_position="last",
    )

    return selected.iloc[0]


# ============================================================
# PAGE HEADER
# ============================================================

def _render_page_header() -> None:
    """
    Render the Evidence & Explainability page header.
    """

    st.title(
        "Evidence & Explainability"
    )

    st.caption(
        "Interrogate AgriIntel assessments, inspect the evidence "
        "behind recommendations, understand implementation "
        "constraints, and identify remaining uncertainty."
    )

    st.info(
        "This workspace explains existing AgriIntel assessments. "
        "It does not independently generate or modify investment "
        "recommendations."
    )


# ============================================================
# ASSESSMENT SELECTOR
# ============================================================

def _render_assessment_selector(
    df: pd.DataFrame,
) -> tuple[
    Optional[str],
    Optional[str],
]:
    """
    Render analysis-unit and investment-family selectors.
    """

    st.subheader(
        "Assessment Selection"
    )

    unit_options = (
        _get_unique_options(
            df,
            "adm1_name",
        )
    )

    investment_options = (
        _get_unique_options(
            df,
            "investment_name",
        )
    )

    if not unit_options:

        st.warning(
            "No analysis units are available."
        )

        return None, None

    if not investment_options:

        st.warning(
            "No investment families are available."
        )

        return None, None

    col1, col2 = st.columns(
        2
    )

    with col1:

        selected_unit = st.selectbox(
            "Analysis Unit",
            options=unit_options,
            index=0,
            key="explainability_unit",
        )

    with col2:

        available_for_unit = (
            df.loc[
                df["adm1_name"]
                == selected_unit,
                "investment_name",
            ]
            .dropna()
            .astype(str)
            .str.strip()
        )

        available_for_unit = sorted(
            available_for_unit[
                available_for_unit
                != ""
            ]
            .unique()
            .tolist()
        )

        if not available_for_unit:

            available_for_unit = (
                investment_options
            )

        selected_investment = (
            st.selectbox(
                "Investment Family",
                options=available_for_unit,
                index=0,
                key=(
                    "explainability_"
                    "investment"
                ),
            )
        )

    return (
        selected_unit,
        selected_investment,
    )


# ============================================================
# ASSESSMENT SUMMARY
# ============================================================

def _render_assessment_summary(
    record: pd.Series,
) -> None:
    """
    Render the principal decision outputs.

    Short decision metrics are shown in a compact first row.
    The opportunity signal is rendered separately because its
    descriptive label may be too long for a standard metric card.
    """

    st.divider()

    st.subheader(
        "Assessment Summary"
    )

    recommendation = _safe_text(
        record.get(
            "recommendation_label"
        ),
        default="No Current Signal",
    )

    opportunity_status = _safe_text(
        record.get(
            "opportunity_status"
        ),
        default="—",
    )

    confidence_pct = (
        _format_percentage(
            record.get(
                "confidence_pct"
            )
        )
    )

    confidence_class = (
        _format_confidence_class(
            record.get(
                "confidence_class"
            )
        )
    )

    severity = (
        _format_severity(
            record.get(
                "highest_constraint_severity"
            )
        )
    )

    # --------------------------------------------------------
    # Primary decision metrics
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(
        3
    )

    with col1:

        st.metric(
            "Recommendation",
            recommendation,
        )

    with col2:

        st.metric(
            "Confidence",
            confidence_pct,
        )

        if confidence_class != "—":

            st.caption(
                confidence_class
            )

    with col3:

        st.metric(
            "Constraint Severity",
            severity,
        )

    # --------------------------------------------------------
    # Opportunity signal
    # --------------------------------------------------------

    opportunity_code = (
        opportunity_status
        .strip()
        .lower()
    )

    opportunity_display = (
        OPPORTUNITY_STATUS_DISPLAY.get(
            opportunity_code,
            _humanize_code(
                opportunity_status
            ),
        )
        if opportunity_status != "—"
        else "—"
    )

    st.markdown(
        """
        <div style="
            margin-top: 1rem;
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 12px;
            padding: 1rem 1.1rem;
        ">
            <div style="
                font-size: 0.82rem;
                font-weight: 600;
                opacity: 0.85;
                margin-bottom: 0.35rem;
            ">
                Opportunity Signal
            </div>
            <div style="
                font-size: 1.55rem;
                font-weight: 500;
                line-height: 1.3;
                white-space: normal;
                overflow-wrap: anywhere;
            ">
                {opportunity_display}
            </div>
        </div>
        """.format(
            opportunity_display=opportunity_display
        ),
        unsafe_allow_html=True,
    )

# ============================================================
# DECISION INTERPRETATION
# ============================================================

def _render_decision_interpretation(
    record: pd.Series,
) -> None:
    """
    Render the recommendation narrative and principal reasons.
    """

    st.divider()

    st.subheader(
        "Why AgriIntel Reached This Assessment"
    )

    narrative = _safe_text(
        record.get(
            "recommendation_narrative"
        ),
        default="",
    )

    if narrative:

        st.write(
            narrative
        )

    else:

        st.caption(
            "No recommendation narrative is available "
            "for this assessment."
        )

    reasons = clean_string_list(
        record.get(
            "recommendation_reasons"
        )
    )

    if reasons:

        st.markdown(
            "#### Decision Factors"
        )

        for reason in reasons:

            st.markdown(
                f"- {reason}"
            )

# ============================================================
# EVIDENCE OVERVIEW
# ============================================================

def _render_evidence_overview(
    record: pd.Series,
) -> None:
    """
    Render compact evidence coverage indicators.
    """

    st.divider()

    st.subheader(
        "Evidence Overview"
    )

    supporting = (
        extract_supporting_evidence(
            record
        )
    )

    constraints = (
        extract_constraints(
            record.get(
                "constraints"
            )
        )
    )

    missing = (
        extract_missing_evidence(
            record
        )
    )

    col1, col2, col3 = st.columns(
        3
    )

    with col1:

        st.metric(
            "Supporting Evidence",
            len(
                supporting
            ),
        )

        st.caption(
            "Readable evidence statements "
            "supporting the assessment."
        )

    with col2:

        st.metric(
            "Implementation Constraints",
            len(
                constraints
            ),
        )

        st.caption(
            "Observed conditions that may "
            "affect implementation."
        )

    with col3:

        st.metric(
            "Evidence Gaps",
            len(
                missing
            ),
        )

        st.caption(
            "Evidence dimensions still "
            "needed or incomplete."
        )


# ============================================================
# EXPLAINABILITY TABS
# ============================================================

def _render_explainability_tabs(
    record: pd.Series,
) -> None:
    """
    Render detailed evidence and reasoning tabs.
    """

    st.divider()

    st.subheader(
        "Detailed Evidence & Reasoning"
    )

    (
        tab_evidence,
        tab_constraints,
        tab_gaps,
        tab_relationships,
        tab_trace,
    ) = st.tabs(
        [
            "Supporting Evidence",
            "Implementation Constraints",
            "Evidence Gaps",
            "Knowledge Relationships",
            "Reasoning Trace",
        ]
    )

    # --------------------------------------------------------
    # Supporting Evidence
    # --------------------------------------------------------

    with tab_evidence:

        st.caption(
            "Evidence statements contributing to "
            "the selected assessment."
        )

        render_supporting_evidence(
            record,
            title="Supporting Evidence",
        )

    # --------------------------------------------------------
    # Constraints
    # --------------------------------------------------------

    with tab_constraints:

        st.caption(
            "Implementation conditions that may "
            "limit, qualify or sequence investment."
        )

        render_constraints(
            record.get(
                "constraints"
            ),
            title="Implementation Constraints",
        )

    # --------------------------------------------------------
    # Evidence Gaps
    # --------------------------------------------------------

    with tab_gaps:

        st.caption(
            "Evidence dimensions that remain "
            "unavailable, incomplete or insufficient."
        )

        render_missing_evidence(
            record,
            title="Evidence Still Needed",
        )

    # --------------------------------------------------------
    # Knowledge Relationships
    # --------------------------------------------------------

    with tab_relationships:

        st.caption(
            "Knowledge-base relationships used to connect "
            "observed evidence with investment implications."
        )

        relationships = record.get(
            "supporting_relationships"
        )

        render_knowledge_relationships(
            relationships,
            title="Knowledge Relationships",
            show_description=True,
        )

    # --------------------------------------------------------
    # Reasoning Trace
    # --------------------------------------------------------

    with tab_trace:

        st.caption(
            "Compact decision-facing trace of the "
            "selected AgriIntel assessment."
        )

        render_evidence_panel(
            record,
            show_reasoning=True,
            show_supporting_evidence=True,
            show_constraints=True,
            show_missing_evidence=True,
            show_relationships=False,
        )


# ============================================================
# NEXT ACTION
# ============================================================

def _render_next_action(
    record: pd.Series,
) -> None:
    """
    Render the recommended next action.
    """

    next_action = _safe_text(
        record.get(
            "next_action"
        ),
        default="",
    )

    if not next_action:

        return

    st.divider()

    st.subheader(
        "Recommended Next Action"
    )

    st.info(
        next_action
    )


# ============================================================
# COMPARISON CONTEXT
# ============================================================

def _render_comparison_context(
    df: pd.DataFrame,
    selected_unit: str,
    selected_investment: str,
) -> None:
    """
    Provide national context for the selected assessment.

    This section does not generate a new assessment. It simply
    places the selected unit × investment record alongside the
    existing national recommendation distribution for the same
    investment family.
    """

    st.divider()

    st.subheader(
        "National Comparison Context"
    )

    subset = df[
        df["investment_name"]
        == selected_investment
    ].copy()

    if subset.empty:

        st.caption(
            "No national comparison data are available "
            "for this investment family."
        )

        return

    counts = (
        subset[
            "recommendation_label"
        ]
        .fillna(
            "No Current Signal"
        )
        .value_counts()
    )

    total_units = int(
        subset["adm1_name"]
        .nunique()
    )

    active_units = int(
        subset.loc[
            subset[
                "recommendation_label"
            ]
            != "No Current Signal",
            "adm1_name",
        ]
        .nunique()
    )

    conditional_units = int(
        subset.loc[
            subset[
                "recommendation_label"
            ]
            == "Conditional Priority",
            "adm1_name",
        ]
        .nunique()
    )

    investigate_units = int(
        subset.loc[
            subset[
                "recommendation_label"
            ]
            == "Investigate Further",
            "adm1_name",
        ]
        .nunique()
    )

    col1, col2, col3, col4 = (
        st.columns(
            4
        )
    )

    with col1:

        st.metric(
            "Units Assessed",
            total_units,
        )

    with col2:

        st.metric(
            "Active Signals",
            active_units,
        )

    with col3:

        st.metric(
            "Conditional Priority",
            conditional_units,
        )

    with col4:

        st.metric(
            "Investigate Further",
            investigate_units,
        )

    distribution = (
        counts
        .rename_axis(
            "Recommendation"
        )
        .reset_index(
            name="Units"
        )
    )

    distribution[
        "_rank"
    ] = (
        distribution[
            "Recommendation"
        ]
        .map(
            RECOMMENDATION_ORDER
        )
        .fillna(
            99
        )
    )

    distribution = (
        distribution
        .sort_values(
            "_rank"
        )
        .drop(
            columns=[
                "_rank"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    st.markdown(
        f"#### {selected_investment}"
    )

    st.caption(
        f"National recommendation distribution. "
        f"The currently selected analysis unit is "
        f"{selected_unit}."
    )

    st.dataframe(
        distribution,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# TECHNICAL RECORD
# ============================================================

def _render_technical_record(
    record: pd.Series,
) -> None:
    """
    Render a deliberately optional technical record.

    This is intended for analysts and prototype validation,
    not for the default decision-maker experience.
    """

    with st.expander(
        "Technical Assessment Record",
        expanded=False,
    ):

        st.caption(
            "Analyst-facing view of selected finalized "
            "assessment fields. Internal serialized knowledge "
            "structures are intentionally excluded."
        )

        excluded = {
            "constraints",
            "supporting_relationships",
            "supporting_evidence",
            "recommendation_reasons",
            "missing_evidence",
            "missing_evidence_labels",
            "_recommendation_rank",
            "_severity_rank",
        }

        rows = []

        for field, value in record.items():

            if field in excluded:
                continue

            if field.startswith(
                "_"
            ):
                continue

            if _is_missing(
                value
            ):
                display_value = "—"

            else:

                display_value = str(
                    value
                )

            rows.append(
                {
                    "Field": (
                        _humanize_code(
                            field
                        )
                    ),
                    "Value": (
                        display_value
                    ),
                }
            )

        if rows:

            technical_df = pd.DataFrame(
                rows
            )

            st.dataframe(
                technical_df,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.caption(
                "No technical fields are available."
            )


# ============================================================
# MAIN PAGE
# ============================================================

def render_explainability_page() -> None:
    """
    Render the AgriIntel Evidence & Explainability workspace.
    """

    _render_page_header()

    # --------------------------------------------------------
    # Load finalized recommendation outputs
    # --------------------------------------------------------

    try:

        recommendations = (
            get_recommendations_dataframe()
        )

    except Exception as exc:

        st.error(
            "AgriIntel recommendation outputs could not be loaded."
        )

        with st.expander(
            "Technical details"
        ):

            st.exception(
                exc
            )

        return

    # --------------------------------------------------------
    # Prepare data
    # --------------------------------------------------------

    df = _prepare_recommendations(
        recommendations
    )

    if df.empty:

        st.warning(
            "No AgriIntel recommendation records are available "
            "for explainability."
        )

        return

    # --------------------------------------------------------
    # Assessment selection
    # --------------------------------------------------------

    (
        selected_unit,
        selected_investment,
    ) = _render_assessment_selector(
        df
    )

    if (
        selected_unit is None
        or selected_investment is None
    ):

        return

    # --------------------------------------------------------
    # Selected assessment
    # --------------------------------------------------------

    record = _get_selected_record(
        df=df,
        unit_name=selected_unit,
        investment_name=selected_investment,
    )

    if record is None:

        st.warning(
            "No assessment is available for the selected "
            "analysis unit and investment family."
        )

        return

    # --------------------------------------------------------
    # Context banner
    # --------------------------------------------------------

    st.caption(
        f"Explaining assessment for "
        f"**{selected_unit}** • "
        f"**{selected_investment}**"
    )

    # --------------------------------------------------------
    # Decision outputs
    # --------------------------------------------------------

    _render_assessment_summary(
        record
    )

    # --------------------------------------------------------
    # Interpretation
    # --------------------------------------------------------

    _render_decision_interpretation(
        record
    )

    # --------------------------------------------------------
    # Evidence overview
    # --------------------------------------------------------

    _render_evidence_overview(
        record
    )

    # --------------------------------------------------------
    # Detailed explainability
    # --------------------------------------------------------

    _render_explainability_tabs(
        record
    )

    # --------------------------------------------------------
    # Next action
    # --------------------------------------------------------

    _render_next_action(
        record
    )

    # --------------------------------------------------------
    # National comparison
    # --------------------------------------------------------

    _render_comparison_context(
        df=df,
        selected_unit=selected_unit,
        selected_investment=selected_investment,
    )

    # --------------------------------------------------------
    # Optional analyst-facing record
    # --------------------------------------------------------

    st.divider()

    _render_technical_record(
        record
    )


# ============================================================
# MODULE EXPORTS
# ============================================================

__all__ = [
    "render_explainability_page",
]