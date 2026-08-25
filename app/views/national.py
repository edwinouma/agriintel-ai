"""
AgriIntel AI
============

National Investment Intelligence page.

Purpose
-------
This page provides a national-level decision view of the
AgriIntel investment intelligence outputs.

The page is intentionally focused on decision intelligence,
not raw analytical detail.

Responsibilities
----------------
1. Summarize national investment signals.
2. Show the geographic distribution of investment attention.
3. Show the recommendation distribution.
4. Identify investment families receiving current attention.
5. Identify administrative units with emerging investment signals.
6. Summarize confidence and implementation constraints.
7. Present leading current recommendations.
8. Surface major evidence gaps.

Business logic and reasoning MUST NOT be implemented here.
This page consumes outputs already produced by the AgriIntel
reasoning pipeline.

The page should remain lightweight. Reusable presentation logic
belongs in app/components and data access belongs in
app/services/data_service.py.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd
import streamlit as st

from app.services.data_service import (
    get_recommendations_dataframe,
    get_unit_map_data,
)

from app.components.maps import (
    create_national_investment_attention_map,
    get_national_map_measure_options,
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
    "critical": 4,
    "high": 3,
    "moderate": 2,
    "low": 1,
    "none": 0,
}


# ============================================================
# GENERIC HELPERS
# ============================================================

def _safe_list(value: Any) -> list:
    """
    Convert a potentially missing or non-list value into a list.
    """

    if isinstance(value, list):
        return value

    if value is None:
        return []

    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    return [value]


def _safe_text(
    value: Any,
    default: str = "Not available",
) -> str:
    """
    Return display-safe text.
    """

    if value is None:
        return default

    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    return text if text else default


def _format_pct(value: Any) -> str:
    """
    Format a numeric value as a percentage.
    """

    try:

        if value is None or pd.isna(value):
            return "—"

        numeric = float(value)

        if numeric <= 1:
            numeric *= 100

        return f"{numeric:.0f}%"

    except (TypeError, ValueError):
        return "—"


def _humanize(value: Any) -> str:
    """
    Convert machine-readable labels into display labels.
    """

    text = _safe_text(
        value,
        default="",
    )

    if not text:
        return "Not available"

    return (
        text
        .replace("_", " ")
        .strip()
        .title()
    )


def _get_unit_column(
    df: pd.DataFrame,
) -> str:
    """
    Identify the administrative-unit column.

    The current Kenya prototype uses adm1_name, but the dashboard
    terminology remains generic so future countries can use other
    administrative structures without changing page logic.
    """

    candidates = [
        "adm1_name",
        "unit_name",
        "admin_name",
        "analysis_unit",
    ]

    for column in candidates:

        if column in df.columns:
            return column

    raise KeyError(
        "No administrative-unit column found "
        "in recommendation data."
    )


def _get_snapshot_date(
    df: pd.DataFrame,
) -> str:
    """
    Return the most recent snapshot date available.
    """

    if "snapshot_date" not in df.columns:
        return "Not available"

    dates = pd.to_datetime(
        df["snapshot_date"],
        errors="coerce",
    ).dropna()

    if dates.empty:
        return "Not available"

    return dates.max().strftime(
        "%d %B %Y"
    )


# ============================================================
# DATA PREPARATION
# ============================================================

def _prepare_recommendations(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    str,
]:
    """
    Prepare recommendation data for national dashboard use.

    Returns
    -------
    tuple
        full_df
        active_df
        unit_column
    """

    if df is None or df.empty:

        return (
            pd.DataFrame(),
            pd.DataFrame(),
            "",
        )

    data = df.copy()

    unit_col = _get_unit_column(
        data
    )

    if (
        "recommendation_label"
        not in data.columns
    ):
        raise KeyError(
            "Recommendation data must contain "
            "'recommendation_label'."
        )

    if "confidence_pct" not in data.columns:
        data["confidence_pct"] = pd.NA

    if (
        "recommendation_order"
        not in data.columns
    ):

        data["recommendation_order"] = (
            data["recommendation_label"]
            .map(RECOMMENDATION_ORDER)
            .fillna(99)
        )

    data["confidence_pct"] = (
        pd.to_numeric(
            data["confidence_pct"],
            errors="coerce",
        )
    )

    # Support either 0-1 or 0-100 confidence storage.
    valid_confidence = (
        data["confidence_pct"]
        .dropna()
    )

    if (
        not valid_confidence.empty
        and valid_confidence.max() <= 1
    ):
        data["confidence_pct"] *= 100

    data["recommendation_order"] = (
        pd.to_numeric(
            data["recommendation_order"],
            errors="coerce",
        )
        .fillna(99)
    )

    active = data[
        data["recommendation_label"]
        .isin(
            ACTIVE_RECOMMENDATIONS
        )
    ].copy()

    return (
        data,
        active,
        unit_col,
    )


# ============================================================
# PAGE HEADER
# ============================================================

def _render_page_header(
    df: pd.DataFrame,
) -> None:
    """
    Render the national intelligence page heading.
    """

    snapshot_date = (
        _get_snapshot_date(df)
    )

    st.markdown(
        "## National Investment Intelligence"
    )

    st.caption(
        "Evidence-informed agricultural investment signals across "
        "the current national analysis. AgriIntel distinguishes "
        "opportunity signals, confidence, implementation constraints "
        "and remaining evidence gaps rather than collapsing them into "
        "a single suitability score."
    )

    st.markdown(
        f"**Evidence snapshot:** {snapshot_date}"
    )


# ============================================================
# KPI CARDS
# ============================================================

def _render_kpi_cards(
    df: pd.DataFrame,
    active_df: pd.DataFrame,
    unit_col: str,
) -> None:
    """
    Render national decision KPI cards.
    """

    units_assessed = int(
        df[unit_col].nunique()
    )

    if "investment_id" in df.columns:

        investment_families = int(
            df["investment_id"]
            .nunique()
        )

    else:

        investment_families = int(
            df["investment_name"]
            .nunique()
        )

    active_signals = len(
        active_df
    )

    conditional_priorities = int(
        (
            df["recommendation_label"]
            == "Conditional Priority"
        ).sum()
    )

    col1, col2, col3, col4 = (
        st.columns(4)
    )

    with col1:

        st.metric(
            "Analysis Units",
            f"{units_assessed:,}",
            help=(
                "Administrative analysis units represented "
                "in the current national assessment."
            ),
        )

    with col2:

        st.metric(
            "Active Signals",
            f"{active_signals:,}",
            help=(
                "Unit × investment combinations currently classified "
                "as Prioritize, Conditional Priority, Investigate "
                "Further or Monitor."
            ),
        )

    with col3:

        st.metric(
            "Conditional Priorities",
            f"{conditional_priorities:,}",
            help=(
                "Investment opportunities supported by current "
                "evidence but requiring explicit attention to "
                "constraints or qualifications."
            ),
        )

    with col4:

        st.metric(
            "Investment Families",
            f"{investment_families:,}",
            help=(
                "Investment families evaluated by the current "
                "AgriIntel investment ontology."
            ),
        )


# ============================================================
# NATIONAL GEOGRAPHIC DECISION MAP
# ============================================================

def _render_national_map(
    map_data,
) -> None:
    """
    Render the national geographic investment-intelligence map.

    The map consumes the prepared geospatial decision dataset
    from data_service.py. No aggregation or reasoning is
    performed here.
    """

    st.markdown(
        "### Geographic Investment Intelligence"
    )

    st.caption(
        "Explore where current investment signals are concentrated "
        "and how the national decision picture changes across "
        "different decision measures."
    )

    if (
        map_data is None
        or len(map_data) == 0
    ):

        st.info(
            "National geographic decision data are "
            "currently unavailable."
        )

        return

    # --------------------------------------------------------
    # Map measure selector
    # --------------------------------------------------------

    measure_options = (
        get_national_map_measure_options()
    )

    map_measure = st.selectbox(
        "Map measure",
        options=measure_options,
        index=0,
        help=(
            "Choose the decision measure used to shade "
            "administrative units on the map."
        ),
    )

    # --------------------------------------------------------
    # Map
    # --------------------------------------------------------

    try:

        fig = (
            create_national_investment_attention_map(
                map_data=map_data,
                measure=map_measure,
                height=620,
            )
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
            "The national map could not be rendered."
        )

        with st.expander(
            "Map diagnostics",
            expanded=False,
        ):
            st.exception(exc)

        return

    # --------------------------------------------------------
    # Interpretation note
    # --------------------------------------------------------

    if map_measure == "Active Signals":

        st.caption(
            "Darker shading indicates a larger number of active "
            "investment-family signals in the analysis unit. "
            "Active signals include Conditional Priority, "
            "Investigate Further and Monitor classifications, "
            "as well as Prioritize where present."
        )

    elif map_measure == "Conditional Priorities":

        st.caption(
            "The map shows where evidence-supported investment "
            "opportunities are currently qualified by material "
            "implementation conditions or constraints."
        )

    elif map_measure == "Investigate Further":

        st.caption(
            "The map highlights analysis units where potentially "
            "relevant investment opportunities require additional "
            "investigation before stronger recommendations can "
            "be made."
        )

    elif map_measure == "Monitor":

        st.caption(
            "The map highlights emerging investment signals that "
            "are not currently strong enough for prioritization "
            "but warrant continued monitoring."
        )

    elif map_measure == "Mean Confidence":

        st.caption(
            "Confidence represents the strength and completeness "
            "of evidence supporting the current assessments. "
            "It does not represent implementation feasibility "
            "or investment suitability."
        )


# ============================================================
# RECOMMENDATION DISTRIBUTION
# ============================================================

def _render_recommendation_distribution(
    df: pd.DataFrame,
) -> None:
    """
    Render the national recommendation distribution.
    """

    st.markdown(
        "### National Decision Picture"
    )

    counts = (
        df["recommendation_label"]
        .value_counts()
        .reindex(
            [
                "Prioritize",
                "Conditional Priority",
                "Investigate Further",
                "Monitor",
                "No Current Signal",
            ],
            fill_value=0,
        )
        .rename_axis(
            "Recommendation"
        )
        .reset_index(
            name="Records"
        )
    )

    st.bar_chart(
        counts,
        x="Recommendation",
        y="Records",
        horizontal=True,
        use_container_width=True,
    )

    st.caption(
        "Each record represents one administrative unit × "
        "investment-family assessment."
    )


# ============================================================
# INVESTMENT FAMILY SIGNALS
# ============================================================

def _build_investment_family_summary(
    df: pd.DataFrame,
    active_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a national summary by investment family.
    """

    if (
        "investment_name"
        not in df.columns
    ):
        return pd.DataFrame()

    rows = []

    for investment_name in sorted(
        df["investment_name"]
        .dropna()
        .unique()
    ):

        family_all = df[
            df["investment_name"]
            == investment_name
        ]

        family_active = active_df[
            active_df["investment_name"]
            == investment_name
        ]

        if family_active.empty:

            mean_confidence = None

        else:

            mean_confidence = (
                family_active[
                    "confidence_pct"
                ].mean()
            )

        rows.append(
            {
                "Investment Family":
                    investment_name,

                "Active Signals":
                    len(family_active),

                "Conditional Priority":
                    int(
                        (
                            family_all[
                                "recommendation_label"
                            ]
                            == "Conditional Priority"
                        ).sum()
                    ),

                "Investigate Further":
                    int(
                        (
                            family_all[
                                "recommendation_label"
                            ]
                            == "Investigate Further"
                        ).sum()
                    ),

                "Monitor":
                    int(
                        (
                            family_all[
                                "recommendation_label"
                            ]
                            == "Monitor"
                        ).sum()
                    ),

                "Mean Confidence":
                    mean_confidence,
            }
        )

    result = pd.DataFrame(
        rows
    )

    if result.empty:
        return result

    result = (
        result
        .sort_values(
            by=[
                "Active Signals",
                "Conditional Priority",
                "Mean Confidence",
            ],
            ascending=[
                False,
                False,
                False,
            ],
            na_position="last",
        )
        .reset_index(
            drop=True
        )
    )

    return result


def _render_investment_family_signals(
    df: pd.DataFrame,
    active_df: pd.DataFrame,
) -> None:
    """
    Render national investment-family intelligence.
    """

    st.markdown(
        "### Investment Families Receiving Attention"
    )

    summary = (
        _build_investment_family_summary(
            df,
            active_df,
        )
    )

    if summary.empty:

        st.info(
            "No investment-family summary is "
            "currently available."
        )

        return

    chart_data = summary[
        [
            "Investment Family",
            "Active Signals",
        ]
    ].copy()

    st.bar_chart(
        chart_data,
        x="Investment Family",
        y="Active Signals",
        horizontal=True,
        use_container_width=True,
    )

    display = summary.copy()

    display["Mean Confidence"] = (
        display["Mean Confidence"]
        .apply(_format_pct)
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# UNIT SIGNALS
# ============================================================

def _build_unit_summary(
    active_df: pd.DataFrame,
    unit_col: str,
) -> pd.DataFrame:
    """
    Summarize active investment signals by administrative unit.
    """

    if active_df.empty:
        return pd.DataFrame()

    rows = []

    for unit_name, group in (
        active_df.groupby(
            unit_col
        )
    ):

        confidence = (
            pd.to_numeric(
                group["confidence_pct"],
                errors="coerce",
            )
        )

        rows.append(
            {
                "Analysis Unit":
                    unit_name,

                "Active Signals":
                    len(group),

                "Conditional Priority":
                    int(
                        (
                            group[
                                "recommendation_label"
                            ]
                            == "Conditional Priority"
                        ).sum()
                    ),

                "Investigate Further":
                    int(
                        (
                            group[
                                "recommendation_label"
                            ]
                            == "Investigate Further"
                        ).sum()
                    ),

                "Monitor":
                    int(
                        (
                            group[
                                "recommendation_label"
                            ]
                            == "Monitor"
                        ).sum()
                    ),

                "Mean Confidence":
                    confidence.mean(),

                "Maximum Confidence":
                    confidence.max(),
            }
        )

    result = pd.DataFrame(
        rows
    )

    return (
        result
        .sort_values(
            by=[
                "Conditional Priority",
                "Active Signals",
                "Maximum Confidence",
            ],
            ascending=[
                False,
                False,
                False,
            ],
            na_position="last",
        )
        .reset_index(
            drop=True
        )
    )


def _render_unit_signals(
    active_df: pd.DataFrame,
    unit_col: str,
) -> None:
    """
    Render geographic concentration of current signals.
    """

    st.markdown(
        "### Where Investment Attention Is Emerging"
    )

    if active_df.empty:

        st.info(
            "No active investment signals are "
            "currently available."
        )

        return

    summary = _build_unit_summary(
        active_df,
        unit_col,
    )

    display = summary.copy()

    display["Mean Confidence"] = (
        display["Mean Confidence"]
        .apply(_format_pct)
    )

    display["Maximum Confidence"] = (
        display["Maximum Confidence"]
        .apply(_format_pct)
    )

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "This table shows the geographic concentration of current "
        "investment signals. Detailed reasoning for each analysis "
        "unit belongs in the Unit Decision Profile."
    )


# ============================================================
# CONSTRAINT INTELLIGENCE
# ============================================================

def _extract_constraint_records(
    active_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Flatten constraint objects from active recommendation records.
    """

    if (
        active_df.empty
        or "constraints"
        not in active_df.columns
    ):
        return pd.DataFrame()

    rows = []

    for _, record in (
        active_df.iterrows()
    ):

        constraints = _safe_list(
            record.get(
                "constraints"
            )
        )

        for constraint in constraints:

            if not isinstance(
                constraint,
                dict,
            ):
                continue

            title = (
                constraint.get(
                    "constraint_title"
                )
                or constraint.get(
                    "title"
                )
                or constraint.get(
                    "constraint_name"
                )
            )

            severity = (
                constraint.get(
                    "severity"
                )
                or "none"
            )

            if not title:
                continue

            rows.append(
                {
                    "Constraint":
                        title,

                    "Severity":
                        severity,

                    "Investment Family":
                        record.get(
                            "investment_name"
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


def _render_constraints(
    active_df: pd.DataFrame,
) -> None:
    """
    Render national implementation constraint intelligence.
    """

    st.markdown(
        "### Implementation Constraints"
    )

    constraints = (
        _extract_constraint_records(
            active_df
        )
    )

    if constraints.empty:

        st.info(
            "No explicit implementation constraints are attached "
            "to the current active recommendations."
        )

        return

    constraint_summary = (
        constraints
        .groupby(
            "Constraint"
        )
        .agg(
            Occurrences=(
                "Constraint",
                "size",
            ),

            Highest_Severity=(
                "Severity",
                lambda values: max(
                    values,
                    key=lambda value:
                    SEVERITY_ORDER.get(
                        str(value).lower(),
                        -1,
                    ),
                ),
            ),
        )
        .reset_index()
        .rename(
            columns={
                "Highest_Severity":
                    "Highest Severity",
            }
        )
        .sort_values(
            by="Occurrences",
            ascending=False,
        )
    )

    constraint_summary[
        "Highest Severity"
    ] = (
        constraint_summary[
            "Highest Severity"
        ]
        .apply(_humanize)
    )

    st.dataframe(
        constraint_summary,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# EVIDENCE GAPS
# ============================================================

def _build_evidence_gap_summary(
    active_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Count missing evidence dimensions among active recommendations.
    """

    if active_df.empty:
        return pd.DataFrame()

    counter = Counter()

    for _, row in (
        active_df.iterrows()
    ):

        labels = _safe_list(
            row.get(
                "missing_evidence_labels"
            )
        )

        if not labels:

            labels = [
                _humanize(value)
                for value in _safe_list(
                    row.get(
                        "missing_evidence"
                    )
                )
            ]

        for label in set(
            labels
        ):

            if label:
                counter[
                    str(label)
                ] += 1

    if not counter:
        return pd.DataFrame()

    result = pd.DataFrame(
        [
            {
                "Evidence Dimension":
                    label,

                "Active Assessments Missing Evidence":
                    count,
            }

            for label, count
            in counter.items()
        ]
    )

    return (
        result
        .sort_values(
            by=(
                "Active Assessments "
                "Missing Evidence"
            ),
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


def _render_evidence_gaps(
    active_df: pd.DataFrame,
) -> None:
    """
    Render evidence gaps affecting current recommendations.
    """

    st.markdown(
        "### Evidence Still Needed"
    )

    summary = (
        _build_evidence_gap_summary(
            active_df
        )
    )

    if summary.empty:

        st.success(
            "No material evidence gaps are recorded for the "
            "current active recommendations."
        )

        return

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Evidence gaps are not treated as negative evidence. "
        "They indicate where additional information would improve "
        "decision confidence or enable stronger prioritization."
    )


# ============================================================
# LEADING RECOMMENDATIONS
# ============================================================

def _get_leading_recommendations(
    active_df: pd.DataFrame,
    unit_col: str,
    limit: int = 15,
) -> pd.DataFrame:
    """
    Return leading active recommendations.

    Ranking uses the recommendation hierarchy first and confidence
    second. This is a display ordering only; it is not a new
    suitability score.
    """

    if active_df.empty:
        return pd.DataFrame()

    ranked = (
        active_df.copy()
    )

    ranked["_display_order"] = (
        ranked[
            "recommendation_label"
        ]
        .map(
            RECOMMENDATION_ORDER
        )
        .fillna(99)
    )

    if (
        "highest_constraint_severity"
        in ranked.columns
    ):

        ranked["_constraint_order"] = (
            ranked[
                "highest_constraint_severity"
            ]
            .astype(str)
            .str.lower()
            .map(
                SEVERITY_ORDER
            )
            .fillna(0)
        )

    else:

        ranked[
            "_constraint_order"
        ] = 0

    ranked = (
        ranked
        .sort_values(
            by=[
                "_display_order",
                "confidence_pct",
                "_constraint_order",
                unit_col,
                "investment_name",
            ],
            ascending=[
                True,
                False,
                True,
                True,
                True,
            ],
        )
    )

    return ranked.head(
        limit
    )


def _render_leading_recommendations(
    active_df: pd.DataFrame,
    unit_col: str,
) -> None:
    """
    Render leading current national recommendations.
    """

    st.markdown(
        "### Leading Current Recommendations"
    )

    ranked = (
        _get_leading_recommendations(
            active_df,
            unit_col,
            limit=15,
        )
    )

    if ranked.empty:

        st.info(
            "No active recommendations are "
            "currently available."
        )

        return

    for position, (_, row) in enumerate(
        ranked.iterrows(),
        start=1,
    ):

        unit_name = _safe_text(
            row.get(
                unit_col
            )
        )

        investment_name = _safe_text(
            row.get(
                "investment_name"
            )
        )

        recommendation = _safe_text(
            row.get(
                "recommendation_label"
            )
        )

        confidence = _format_pct(
            row.get(
                "confidence_pct"
            )
        )

        constraint_severity = (
            _humanize(
                row.get(
                    "highest_constraint_severity"
                )
            )
        )

        next_action = _safe_text(
            row.get(
                "next_action"
            )
        )

        with st.expander(
            (
                f"{position}. {unit_name} — "
                f"{investment_name} | "
                f"{recommendation}"
            ),
            expanded=False,
        ):

            col1, col2, col3 = (
                st.columns(3)
            )

            with col1:

                st.metric(
                    "Recommendation",
                    recommendation,
                )

            with col2:

                st.metric(
                    "Confidence",
                    confidence,
                )

            with col3:

                st.metric(
                    "Constraint Severity",
                    constraint_severity,
                )

            narrative = _safe_text(
                row.get(
                    "recommendation_narrative"
                ),
                default="",
            )

            if narrative:

                st.markdown(
                    "**Decision interpretation**"
                )

                st.write(
                    narrative
                )

            supporting_evidence = (
                _safe_list(
                    row.get(
                        "supporting_evidence"
                    )
                )
            )

            if supporting_evidence:

                st.markdown(
                    "**Supporting evidence**"
                )

                for evidence in (
                    supporting_evidence
                ):

                    st.markdown(
                        f"- {_safe_text(evidence)}"
                    )

            constraints = _safe_list(
                row.get(
                    "constraints"
                )
            )

            if constraints:

                st.markdown(
                    "**Observed constraints**"
                )

                for constraint in constraints:

                    if isinstance(
                        constraint,
                        dict,
                    ):

                        title = (
                            constraint.get(
                                "constraint_title"
                            )
                            or constraint.get(
                                "title"
                            )
                            or "Observed constraint"
                        )

                        severity = _humanize(
                            constraint.get(
                                "severity"
                            )
                        )

                        st.markdown(
                            f"- **{title}** "
                            f"({severity})"
                        )

                    else:

                        st.markdown(
                            f"- "
                            f"{_safe_text(constraint)}"
                        )

            missing_labels = _safe_list(
                row.get(
                    "missing_evidence_labels"
                )
            )

            if missing_labels:

                st.markdown(
                    "**Evidence still needed**"
                )

                for label in missing_labels:

                    st.markdown(
                        f"- {_safe_text(label)}"
                    )

            st.markdown(
                "**Recommended next action**"
            )

            st.write(
                next_action
            )


# ============================================================
# NATIONAL INTERPRETATION
# ============================================================

def _render_national_interpretation(
    df: pd.DataFrame,
    active_df: pd.DataFrame,
    unit_col: str,
) -> None:
    """
    Render a compact national interpretation derived directly
    from recommendation outputs.
    """

    st.markdown(
        "### National Interpretation"
    )

    if active_df.empty:

        st.info(
            "Current evidence does not identify active investment "
            "signals under the present assessment."
        )

        return

    active_units = (
        active_df[
            unit_col
        ].nunique()
    )

    total_units = (
        df[
            unit_col
        ].nunique()
    )

    active_families = (
        active_df[
            "investment_name"
        ].nunique()
    )

    conditional = int(
        (
            active_df[
                "recommendation_label"
            ]
            == "Conditional Priority"
        ).sum()
    )

    investigate = int(
        (
            active_df[
                "recommendation_label"
            ]
            == "Investigate Further"
        ).sum()
    )

    monitor = int(
        (
            active_df[
                "recommendation_label"
            ]
            == "Monitor"
        ).sum()
    )

    prioritize = int(
        (
            active_df[
                "recommendation_label"
            ]
            == "Prioritize"
        ).sum()
    )

    mean_confidence = (
        active_df[
            "confidence_pct"
        ].mean()
    )

    family_summary = (
        active_df[
            "investment_name"
        ]
        .value_counts()
    )

    leading_family = (
        family_summary.index[0]
        if not family_summary.empty
        else None
    )

    text = (
        f"Current evidence identifies "
        f"**{len(active_df)} active investment signals** "
        f"across **{active_units} of {total_units} "
        f"analysis units** and "
        f"**{active_families} investment families**. "
    )

    if prioritize > 0:

        text += (
            f"These include **{prioritize} Prioritize "
            f"recommendations**, "
        )

    else:

        text += "These include "

    text += (
        f"**{conditional} Conditional Priorities**, "
        f"**{investigate} recommendations requiring "
        f"further investigation**, and "
        f"**{monitor} Monitor signals**."
    )

    st.markdown(
        text
    )

    if leading_family:

        leading_count = int(
            family_summary.iloc[0]
        )

        st.markdown(
            f"The most frequently signalled investment family is "
            f"**{leading_family}**, appearing in "
            f"**{leading_count} active unit-level assessments**."
        )

    if pd.notna(
        mean_confidence
    ):

        st.markdown(
            f"Mean evidentiary confidence across active signals is "
            f"**{mean_confidence:.0f}%**. Confidence should be "
            f"interpreted separately from implementation feasibility: "
            f"a well-supported opportunity may still face material "
            f"constraints."
        )

    st.caption(
        "National summaries describe the current evidence snapshot. "
        "They are not substitutes for detailed unit-level appraisal, "
        "feasibility assessment or stakeholder validation."
    )


# ============================================================
# MAIN PAGE RENDERER
# ============================================================

def render_national_page() -> None:
    """
    Render the AgriIntel National Investment Intelligence page.
    """

    # --------------------------------------------------------
    # Load recommendation data
    # --------------------------------------------------------

    try:

        recommendations = (
            get_recommendations_dataframe()
        )

    except Exception as exc:

        st.error(
            "AgriIntel could not load the national "
            "recommendation dataset."
        )

        st.exception(
            exc
        )

        return

    # --------------------------------------------------------
    # Validate recommendation availability
    # --------------------------------------------------------

    if (
        recommendations is None
        or recommendations.empty
    ):

        st.warning(
            "No recommendation records are "
            "currently available."
        )

        return

    # --------------------------------------------------------
    # Prepare recommendation data
    # --------------------------------------------------------

    try:

        df, active_df, unit_col = (
            _prepare_recommendations(
                recommendations
            )
        )

    except Exception as exc:

        st.error(
            "The recommendation dataset could not be prepared "
            "for the National Intelligence page."
        )

        st.exception(
            exc
        )

        return

    # --------------------------------------------------------
    # Load prepared national geospatial data
    # --------------------------------------------------------

    map_data = None
    map_error = None

    try:

        map_data = (
            get_unit_map_data()
        )

    except Exception as exc:

        map_error = exc

    # --------------------------------------------------------
    # Page heading
    # --------------------------------------------------------

    _render_page_header(
        df
    )

    st.divider()

    # --------------------------------------------------------
    # National KPIs
    # --------------------------------------------------------

    _render_kpi_cards(
        df,
        active_df,
        unit_col,
    )

    st.divider()

    # --------------------------------------------------------
    # National interpretation
    # --------------------------------------------------------

    _render_national_interpretation(
        df,
        active_df,
        unit_col,
    )

    st.divider()

    # --------------------------------------------------------
    # Geographic investment intelligence
    # --------------------------------------------------------

    if map_error is None:

        _render_national_map(
            map_data
        )

    else:

        st.markdown(
            "### Geographic Investment Intelligence"
        )

        st.warning(
            "National geographic decision data could not "
            "be loaded."
        )

        with st.expander(
            "Map diagnostics",
            expanded=False,
        ):

            st.exception(
                map_error
            )

    st.divider()

    # --------------------------------------------------------
    # Decision distribution + investment-family signals
    # --------------------------------------------------------

    left, right = st.columns(
        [1, 1],
        gap="large",
    )

    with left:

        _render_recommendation_distribution(
            df
        )

    with right:

        _render_investment_family_signals(
            df,
            active_df,
        )

    st.divider()

    # --------------------------------------------------------
    # Geographic concentration table
    # --------------------------------------------------------

    _render_unit_signals(
        active_df,
        unit_col,
    )

    st.divider()

    # --------------------------------------------------------
    # Constraints + evidence gaps
    # --------------------------------------------------------

    left, right = st.columns(
        [1, 1],
        gap="large",
    )

    with left:

        _render_constraints(
            active_df
        )

    with right:

        _render_evidence_gaps(
            active_df
        )

    st.divider()

    # --------------------------------------------------------
    # Leading recommendations
    # --------------------------------------------------------

    _render_leading_recommendations(
        active_df,
        unit_col,
    )

    # --------------------------------------------------------
    # Final methodological note
    # --------------------------------------------------------

    st.divider()

    st.caption(
        "AgriIntel recommendations are evidence-informed decision "
        "signals rather than automatic investment approvals. "
        "Geographic concentration, evidentiary confidence and "
        "implementation constraints are intentionally presented "
        "separately. Detailed feasibility assessment, stakeholder "
        "validation, project design and safeguards appraisal remain "
        "necessary before investment decisions are finalized."
    )