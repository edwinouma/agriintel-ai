"""
AgriIntel AI
============

Reusable chart components for the AgriIntel dashboard.

Responsibilities
----------------
1. Render recommendation-distribution charts.
2. Render investment-family opportunity charts.
3. Render confidence charts.
4. Render constraint-severity charts.
5. Render evidence-gap charts.
6. Render administrative-unit comparison charts.

Important
---------
This module is presentation-only.

It MUST NOT:

- load application datasets;
- access JSON or Excel files directly;
- determine investment opportunities;
- calculate confidence scores;
- evaluate constraints;
- determine recommendations;
- contain country-specific reasoning logic.

Data access belongs under ``app/services``.
Analytical reasoning belongs under ``src/reasoning``.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# CONSTANTS
# ============================================================

RECOMMENDATION_ORDER = [
    "Prioritize",
    "Conditional Priority",
    "Investigate Further",
    "Monitor",
    "No Current Signal",
]

CONSTRAINT_ORDER = [
    "high",
    "moderate",
    "low",
    "none",
]

CONFIDENCE_ORDER = [
    "high_confidence",
    "moderate_confidence",
    "low_confidence",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def _empty_chart_message(
    message: str = "No data available for this visualization.",
) -> None:
    """
    Render a standard empty-chart message.
    """

    st.info(message)


def _validate_dataframe(
    df: pd.DataFrame | None,
    required_columns: Iterable[str],
) -> bool:
    """
    Check whether a dataframe contains the required columns.
    """

    if df is None:
        return False

    if df.empty:
        return False

    required_columns = list(required_columns)

    return all(
        column in df.columns
        for column in required_columns
    )


def _humanize_code(
    value: object,
) -> str:
    """
    Convert machine-readable labels into display labels.

    Example
    -------
    moderate_confidence -> Moderate Confidence
    """

    if value is None:
        return "Unknown"

    text = str(value).strip()

    if not text:
        return "Unknown"

    return (
        text
        .replace("_", " ")
        .strip()
        .title()
    )


def _clean_text_series(
    series: pd.Series,
) -> pd.Series:
    """
    Standardize textual chart fields.
    """

    return (
        series
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )


def _apply_chart_layout(
    fig: go.Figure,
    *,
    height: int = 420,
    show_legend: bool = False,
) -> go.Figure:
    """
    Apply shared AgriIntel chart styling.

    We deliberately avoid hard-coded colors so that Plotly
    and the active Streamlit theme can manage visual styling.
    """

    fig.update_layout(
        height=height,
        margin=dict(
            l=10,
            r=10,
            t=30,
            b=10,
        ),
        showlegend=show_legend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            size=12,
        ),
    )

    return fig


def _render_plotly(
    fig: go.Figure,
) -> None:
    """
    Render a Plotly figure using the available Streamlit width.
    """

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "responsive": True,
        },
    )


# ============================================================
# RECOMMENDATION DISTRIBUTION
# ============================================================

def render_recommendation_distribution(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    include_no_signal: bool = True,
    horizontal: bool = True,
) -> None:
    """
    Render the distribution of recommendation classes.

    Expected columns
    ----------------
    recommendation_label
    """

    required = [
        "recommendation_label",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Recommendation data are not available."
        )
        return

    data = df.copy()

    data["recommendation_label"] = (
        _clean_text_series(
            data["recommendation_label"]
        )
    )

    if not include_no_signal:

        data = data[
            data["recommendation_label"]
            != "No Current Signal"
        ].copy()

    if data.empty:
        _empty_chart_message(
            "No active recommendation signals are available."
        )
        return

    counts = (
        data["recommendation_label"]
        .value_counts()
        .rename_axis("recommendation")
        .reset_index(name="count")
    )

    order_map = {
        label: index
        for index, label
        in enumerate(
            RECOMMENDATION_ORDER
        )
    }

    counts["sort_order"] = (
        counts["recommendation"]
        .map(order_map)
        .fillna(999)
    )

    counts = (
        counts
        .sort_values(
            [
                "sort_order",
                "count",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .drop(
            columns="sort_order"
        )
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    if horizontal:

        fig = px.bar(
            counts,
            x="count",
            y="recommendation",
            orientation="h",
            text="count",
            labels={
                "count": "Assessments",
                "recommendation": "",
            },
        )

        fig.update_yaxes(
            autorange="reversed"
        )

    else:

        fig = px.bar(
            counts,
            x="recommendation",
            y="count",
            text="count",
            labels={
                "count": "Assessments",
                "recommendation": "",
            },
        )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )

    fig = _apply_chart_layout(
        fig,
        height=390,
    )

    _render_plotly(fig)


# ============================================================
# ACTIVE RECOMMENDATIONS BY INVESTMENT FAMILY
# ============================================================

def render_active_recommendations_by_investment(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    top_n: int | None = None,
) -> None:
    """
    Render active recommendation counts by investment family.

    No Current Signal records are excluded.

    Expected columns
    ----------------
    investment_name
    recommendation_label
    """

    required = [
        "investment_name",
        "recommendation_label",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Investment recommendation data are not available."
        )
        return

    data = df.copy()

    data["investment_name"] = (
        _clean_text_series(
            data["investment_name"]
        )
    )

    data["recommendation_label"] = (
        _clean_text_series(
            data["recommendation_label"]
        )
    )

    active = data[
        data["recommendation_label"]
        != "No Current Signal"
    ].copy()

    if active.empty:
        _empty_chart_message(
            "No active investment recommendations are currently available."
        )
        return

    counts = (
        active
        .groupby(
            "investment_name",
            as_index=False,
        )
        .size()
        .rename(
            columns={
                "size": "count",
            }
        )
        .sort_values(
            "count",
            ascending=False,
        )
    )

    if top_n is not None:

        counts = counts.head(
            top_n
        )

    counts = counts.sort_values(
        "count",
        ascending=True,
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        counts,
        x="count",
        y="investment_name",
        orientation="h",
        text="count",
        labels={
            "count": "Active recommendations",
            "investment_name": "",
        },
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )

    fig = _apply_chart_layout(
        fig,
        height=max(
            380,
            42 * len(counts) + 100,
        ),
    )

    _render_plotly(fig)


# ============================================================
# RECOMMENDATION MIX BY INVESTMENT FAMILY
# ============================================================

def render_recommendation_mix_by_investment(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    include_no_signal: bool = False,
) -> None:
    """
    Render recommendation composition by investment family.

    Expected columns
    ----------------
    investment_name
    recommendation_label
    """

    required = [
        "investment_name",
        "recommendation_label",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Recommendation mix data are not available."
        )
        return

    data = df.copy()

    data["investment_name"] = (
        _clean_text_series(
            data["investment_name"]
        )
    )

    data["recommendation_label"] = (
        _clean_text_series(
            data["recommendation_label"]
        )
    )

    if not include_no_signal:

        data = data[
            data["recommendation_label"]
            != "No Current Signal"
        ].copy()

    if data.empty:
        _empty_chart_message(
            "No active recommendation mix is available."
        )
        return

    grouped = (
        data
        .groupby(
            [
                "investment_name",
                "recommendation_label",
            ],
            as_index=False,
        )
        .size()
        .rename(
            columns={
                "size": "count",
            }
        )
    )

    investment_totals = (
        grouped
        .groupby(
            "investment_name"
        )["count"]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    investment_order = (
        investment_totals
        .index
        .tolist()
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        grouped,
        x="count",
        y="investment_name",
        color="recommendation_label",
        orientation="h",
        category_orders={
            "investment_name": (
                investment_order[::-1]
            ),
            "recommendation_label": (
                RECOMMENDATION_ORDER
            ),
        },
        labels={
            "count": "Recommendations",
            "investment_name": "",
            "recommendation_label": (
                "Recommendation"
            ),
        },
    )

    fig.update_layout(
        barmode="stack"
    )

    fig = _apply_chart_layout(
        fig,
        height=max(
            420,
            42 * len(
                investment_order
            ) + 120,
        ),
        show_legend=True,
    )

    _render_plotly(fig)


# ============================================================
# CONFIDENCE DISTRIBUTION
# ============================================================

def render_confidence_distribution(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    active_only: bool = True,
) -> None:
    """
    Render confidence-class distribution.

    Expected columns
    ----------------
    confidence_class
    recommendation_label
    """

    required = [
        "confidence_class",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Confidence data are not available."
        )
        return

    data = df.copy()

    if (
        active_only
        and "recommendation_label"
        in data.columns
    ):

        data = data[
            data["recommendation_label"]
            != "No Current Signal"
        ].copy()

    if data.empty:
        _empty_chart_message(
            "No confidence records are available for the selected assessments."
        )
        return

    data["confidence_class"] = (
        _clean_text_series(
            data["confidence_class"]
        )
    )

    counts = (
        data["confidence_class"]
        .value_counts()
        .rename_axis(
            "confidence_class"
        )
        .reset_index(
            name="count"
        )
    )

    order_map = {
        label: index
        for index, label
        in enumerate(
            CONFIDENCE_ORDER
        )
    }

    counts["sort_order"] = (
        counts["confidence_class"]
        .map(order_map)
        .fillna(999)
    )

    counts = (
        counts
        .sort_values(
            "sort_order"
        )
        .drop(
            columns="sort_order"
        )
    )

    counts["confidence_label"] = (
        counts["confidence_class"]
        .map(
            _humanize_code
        )
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        counts,
        x="confidence_label",
        y="count",
        text="count",
        labels={
            "confidence_label": "",
            "count": "Assessments",
        },
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )

    fig = _apply_chart_layout(
        fig,
        height=380,
    )

    _render_plotly(fig)


# ============================================================
# CONFIDENCE SCORE DISTRIBUTION
# ============================================================

def render_confidence_score_distribution(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    active_only: bool = True,
) -> None:
    """
    Render the distribution of confidence scores.

    Expected columns
    ----------------
    confidence_pct
    """

    required = [
        "confidence_pct",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Confidence-score data are not available."
        )
        return

    data = df.copy()

    if (
        active_only
        and "recommendation_label"
        in data.columns
    ):

        data = data[
            data["recommendation_label"]
            != "No Current Signal"
        ].copy()

    data["confidence_pct"] = (
        pd.to_numeric(
            data["confidence_pct"],
            errors="coerce",
        )
    )

    data = data.dropna(
        subset=[
            "confidence_pct",
        ]
    )

    if data.empty:
        _empty_chart_message(
            "No confidence scores are available."
        )
        return

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.histogram(
        data,
        x="confidence_pct",
        nbins=10,
        labels={
            "confidence_pct": (
                "Confidence (%)"
            ),
            "count": "Assessments",
        },
    )

    fig.update_layout(
        bargap=0.08
    )

    fig = _apply_chart_layout(
        fig,
        height=380,
    )

    _render_plotly(fig)


# ============================================================
# CONSTRAINT SEVERITY
# ============================================================

def render_constraint_severity_distribution(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    active_only: bool = True,
    include_none: bool = True,
) -> None:
    """
    Render highest observed constraint severity.

    Expected columns
    ----------------
    highest_constraint_severity
    """

    required = [
        "highest_constraint_severity",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Constraint data are not available."
        )
        return

    data = df.copy()

    if (
        active_only
        and "recommendation_label"
        in data.columns
    ):

        data = data[
            data["recommendation_label"]
            != "No Current Signal"
        ].copy()

    data[
        "highest_constraint_severity"
    ] = (
        _clean_text_series(
            data[
                "highest_constraint_severity"
            ]
        )
        .str.lower()
    )

    if not include_none:

        data = data[
            data[
                "highest_constraint_severity"
            ]
            != "none"
        ].copy()

    if data.empty:
        _empty_chart_message(
            "No observed constraints are available for the selected assessments."
        )
        return

    counts = (
        data[
            "highest_constraint_severity"
        ]
        .value_counts()
        .rename_axis(
            "severity"
        )
        .reset_index(
            name="count"
        )
    )

    order_map = {
        label: index
        for index, label
        in enumerate(
            CONSTRAINT_ORDER
        )
    }

    counts["sort_order"] = (
        counts["severity"]
        .map(order_map)
        .fillna(999)
    )

    counts = (
        counts
        .sort_values(
            "sort_order"
        )
        .drop(
            columns="sort_order"
        )
    )

    counts["severity_label"] = (
        counts["severity"]
        .map(
            _humanize_code
        )
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        counts,
        x="severity_label",
        y="count",
        text="count",
        labels={
            "severity_label": "",
            "count": "Assessments",
        },
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )

    fig = _apply_chart_layout(
        fig,
        height=380,
    )

    _render_plotly(fig)


# ============================================================
# EVIDENCE GAPS
# ============================================================

def render_evidence_gap_distribution(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    active_only: bool = True,
    top_n: int | None = 10,
) -> None:
    """
    Render the most frequent missing evidence dimensions.

    Expected columns
    ----------------
    missing_evidence_labels

    ``missing_evidence_labels`` is expected to contain
    lists such as:

    [
        "Agricultural Production System",
        "Value Chain and Commercial Activity"
    ]
    """

    required = [
        "missing_evidence_labels",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Evidence-gap data are not available."
        )
        return

    data = df.copy()

    if (
        active_only
        and "recommendation_label"
        in data.columns
    ):

        data = data[
            data["recommendation_label"]
            != "No Current Signal"
        ].copy()

    if data.empty:
        _empty_chart_message(
            "No active assessments are available for evidence-gap analysis."
        )
        return

    records = []

    for value in data[
        "missing_evidence_labels"
    ]:

        if value is None:
            continue

        if isinstance(
            value,
            (
                list,
                tuple,
                set,
            ),
        ):

            items = value

        elif isinstance(
            value,
            str,
        ):

            items = [
                value
            ]

        else:

            continue

        for item in items:

            text = str(
                item
            ).strip()

            if text:
                records.append(
                    text
                )

    if not records:

        _empty_chart_message(
            "No missing evidence dimensions were identified."
        )
        return

    counts = (
        pd.Series(
            records,
            name="evidence_dimension",
        )
        .value_counts()
        .rename_axis(
            "evidence_dimension"
        )
        .reset_index(
            name="count"
        )
    )

    if top_n is not None:

        counts = counts.head(
            top_n
        )

    counts = counts.sort_values(
        "count",
        ascending=True,
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        counts,
        x="count",
        y="evidence_dimension",
        orientation="h",
        text="count",
        labels={
            "count": (
                "Affected assessments"
            ),
            "evidence_dimension": "",
        },
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )

    fig = _apply_chart_layout(
        fig,
        height=max(
            380,
            42 * len(counts) + 100,
        ),
    )

    _render_plotly(fig)


# ============================================================
# UNIT ACTIVE-SIGNAL DISTRIBUTION
# ============================================================

def render_unit_active_signal_distribution(
    df: pd.DataFrame,
    *,
    unit_column: str = "adm1_name",
    title: str | None = None,
    top_n: int | None = 15,
) -> None:
    """
    Render administrative units ranked by number of active
    investment recommendation signals.

    Expected columns
    ----------------
    adm1_name
    recommendation_label

    The unit column is configurable so that this component
    remains reusable outside county-based prototypes.
    """

    required = [
        unit_column,
        "recommendation_label",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Administrative-unit recommendation data are not available."
        )
        return

    data = df.copy()

    data[
        unit_column
    ] = (
        _clean_text_series(
            data[
                unit_column
            ]
        )
    )

    data[
        "recommendation_label"
    ] = (
        _clean_text_series(
            data[
                "recommendation_label"
            ]
        )
    )

    active = data[
        data["recommendation_label"]
        != "No Current Signal"
    ].copy()

    if active.empty:
        _empty_chart_message(
            "No administrative units currently have active recommendation signals."
        )
        return

    counts = (
        active
        .groupby(
            unit_column,
            as_index=False,
        )
        .size()
        .rename(
            columns={
                "size": "count",
            }
        )
        .sort_values(
            "count",
            ascending=False,
        )
    )

    if top_n is not None:

        counts = counts.head(
            top_n
        )

    counts = counts.sort_values(
        "count",
        ascending=True,
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        counts,
        x="count",
        y=unit_column,
        orientation="h",
        text="count",
        labels={
            "count": (
                "Active recommendations"
            ),
            unit_column: "",
        },
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
    )

    fig = _apply_chart_layout(
        fig,
        height=max(
            420,
            36 * len(counts) + 100,
        ),
    )

    _render_plotly(fig)


# ============================================================
# UNIT CONFIDENCE COMPARISON
# ============================================================

def render_unit_confidence_comparison(
    df: pd.DataFrame,
    *,
    unit_column: str = "adm1_name",
    title: str | None = None,
    top_n: int | None = 15,
    active_only: bool = True,
) -> None:
    """
    Compare mean confidence across administrative units.

    Expected columns
    ----------------
    adm1_name
    confidence_pct
    """

    required = [
        unit_column,
        "confidence_pct",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Administrative-unit confidence data are not available."
        )
        return

    data = df.copy()

    if (
        active_only
        and "recommendation_label"
        in data.columns
    ):

        data = data[
            data["recommendation_label"]
            != "No Current Signal"
        ].copy()

    data[
        "confidence_pct"
    ] = pd.to_numeric(
        data[
            "confidence_pct"
        ],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            unit_column,
            "confidence_pct",
        ]
    )

    if data.empty:
        _empty_chart_message(
            "No confidence data are available for administrative-unit comparison."
        )
        return

    summary = (
        data
        .groupby(
            unit_column,
            as_index=False,
        )
        .agg(
            mean_confidence=(
                "confidence_pct",
                "mean",
            ),
            assessments=(
                "investment_id",
                "count",
            )
            if "investment_id"
            in data.columns
            else (
                "confidence_pct",
                "count",
            ),
        )
        .sort_values(
            "mean_confidence",
            ascending=False,
        )
    )

    if top_n is not None:

        summary = summary.head(
            top_n
        )

    summary = summary.sort_values(
        "mean_confidence",
        ascending=True,
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        summary,
        x="mean_confidence",
        y=unit_column,
        orientation="h",
        text="mean_confidence",
        hover_data={
            "assessments": True,
            "mean_confidence": (
                ":.1f"
            ),
        },
        labels={
            "mean_confidence": (
                "Mean confidence (%)"
            ),
            unit_column: "",
            "assessments": (
                "Assessments"
            ),
        },
    )

    fig.update_traces(
        texttemplate="%{text:.0f}%",
        textposition="outside",
        cliponaxis=False,
    )

    fig.update_xaxes(
        range=[
            0,
            100,
        ]
    )

    fig = _apply_chart_layout(
        fig,
        height=max(
            420,
            36 * len(summary) + 100,
        ),
    )

    _render_plotly(fig)


# ============================================================
# INVESTMENT CONFIDENCE COMPARISON
# ============================================================

def render_investment_confidence_comparison(
    df: pd.DataFrame,
    *,
    title: str | None = None,
    active_only: bool = True,
) -> None:
    """
    Compare mean confidence across investment families.

    Expected columns
    ----------------
    investment_name
    confidence_pct
    """

    required = [
        "investment_name",
        "confidence_pct",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Investment confidence data are not available."
        )
        return

    data = df.copy()

    if (
        active_only
        and "recommendation_label"
        in data.columns
    ):

        data = data[
            data["recommendation_label"]
            != "No Current Signal"
        ].copy()

    data[
        "confidence_pct"
    ] = pd.to_numeric(
        data[
            "confidence_pct"
        ],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            "investment_name",
            "confidence_pct",
        ]
    )

    if data.empty:
        _empty_chart_message(
            "No investment confidence data are available."
        )
        return

    summary = (
        data
        .groupby(
            "investment_name",
            as_index=False,
        )
        .agg(
            mean_confidence=(
                "confidence_pct",
                "mean",
            ),
            assessments=(
                "confidence_pct",
                "count",
            ),
        )
        .sort_values(
            "mean_confidence",
            ascending=True,
        )
    )

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        summary,
        x="mean_confidence",
        y="investment_name",
        orientation="h",
        text="mean_confidence",
        hover_data={
            "assessments": True,
            "mean_confidence": (
                ":.1f"
            ),
        },
        labels={
            "mean_confidence": (
                "Mean confidence (%)"
            ),
            "investment_name": "",
            "assessments": (
                "Assessments"
            ),
        },
    )

    fig.update_traces(
        texttemplate="%{text:.0f}%",
        textposition="outside",
        cliponaxis=False,
    )

    fig.update_xaxes(
        range=[
            0,
            100,
        ]
    )

    fig = _apply_chart_layout(
        fig,
        height=max(
            420,
            42 * len(summary) + 100,
        ),
    )

    _render_plotly(fig)


# ============================================================
# TOP RECOMMENDATION TABLE-CHART
# ============================================================

def render_top_recommendations_chart(
    df: pd.DataFrame,
    *,
    unit_column: str = "adm1_name",
    title: str | None = None,
    top_n: int = 15,
) -> None:
    """
    Render top current recommendations ranked using the
    existing recommendation order and confidence.

    This function does NOT create a new suitability score.

    Ranking uses only:

    1. existing recommendation_order;
    2. existing confidence_pct.

    Expected columns
    ----------------
    adm1_name
    investment_name
    recommendation_label
    recommendation_order
    confidence_pct
    """

    required = [
        unit_column,
        "investment_name",
        "recommendation_label",
        "recommendation_order",
        "confidence_pct",
    ]

    if not _validate_dataframe(
        df,
        required,
    ):
        _empty_chart_message(
            "Top recommendation data are not available."
        )
        return

    data = df.copy()

    data = data[
        data["recommendation_label"]
        != "No Current Signal"
    ].copy()

    if data.empty:
        _empty_chart_message(
            "No active recommendations are currently available."
        )
        return

    data[
        "recommendation_order"
    ] = pd.to_numeric(
        data[
            "recommendation_order"
        ],
        errors="coerce",
    )

    data[
        "confidence_pct"
    ] = pd.to_numeric(
        data[
            "confidence_pct"
        ],
        errors="coerce",
    )

    data = data.dropna(
        subset=[
            "recommendation_order",
            "confidence_pct",
        ]
    )

    data = (
        data
        .sort_values(
            [
                "recommendation_order",
                "confidence_pct",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .head(
            top_n
        )
        .copy()
    )

    data["display_label"] = (
        data[unit_column].astype(str)
        + " — "
        + data["investment_name"].astype(str)
    )

    data = data.iloc[::-1]

    if title:
        st.markdown(
            f"#### {title}"
        )

    fig = px.bar(
        data,
        x="confidence_pct",
        y="display_label",
        orientation="h",
        text="confidence_pct",
        hover_data={
            "recommendation_label": True,
            "confidence_pct": (
                ":.1f"
            ),
            unit_column: False,
            "investment_name": False,
            "display_label": False,
        },
        labels={
            "confidence_pct": (
                "Confidence (%)"
            ),
            "display_label": "",
            "recommendation_label": (
                "Recommendation"
            ),
        },
    )

    fig.update_traces(
        texttemplate="%{text:.0f}%",
        textposition="outside",
        cliponaxis=False,
    )

    fig.update_xaxes(
        range=[
            0,
            100,
        ]
    )

    fig = _apply_chart_layout(
        fig,
        height=max(
            460,
            38 * len(data) + 110,
        ),
    )

    _render_plotly(fig)