"""
AgriIntel AI
============

Reusable dashboard card components.

This module contains presentation-only components used across
the AgriIntel application.

Responsibilities
----------------
1. Render KPI cards.
2. Render recommendation cards.
3. Render confidence cards.
4. Render constraint cards.
5. Render evidence-gap cards.
6. Render compact information cards.

Important
---------
This module MUST NOT:

- load application datasets;
- calculate investment opportunities;
- calculate confidence;
- evaluate constraints;
- determine recommendations;
- contain country-specific business logic.

All analytical reasoning belongs under ``src/reasoning``.
Data access belongs under ``app/services``.
"""

from __future__ import annotations

from html import escape
from typing import Any, Iterable

import streamlit as st


# ============================================================
# FORMATTING HELPERS
# ============================================================

def _safe_text(
    value: Any,
    default: str = "—",
) -> str:
    """
    Convert a value to safe display text.
    """

    if value is None:
        return default

    text = str(value).strip()

    if not text:
        return default

    return text


def _humanize_code(
    value: Any,
) -> str:
    """
    Convert a machine-readable code into a display label.

    Example
    -------
    conditional_priority -> Conditional Priority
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


def _format_percent(
    value: Any,
    decimals: int = 0,
) -> str:
    """
    Format a numeric value as a percentage.

    The function expects percentage-point values.

    Example
    -------
    62 -> 62%
    62.4 -> 62%
    """

    try:
        numeric = float(value)

    except (TypeError, ValueError):
        return "—"

    return f"{numeric:.{decimals}f}%"


def _normalise_items(
    values: Iterable[Any] | None,
) -> list[str]:
    """
    Convert an iterable into clean display strings.
    """

    if values is None:
        return []

    if isinstance(values, str):
        values = [values]

    output = []

    for value in values:

        text = _safe_text(
            value,
            default="",
        )

        if text:
            output.append(text)

    return output


# ============================================================
# KPI CARD
# ============================================================

def render_kpi_card(
    label: str,
    value: Any,
    *,
    help_text: str | None = None,
    delta: Any | None = None,
) -> None:
    """
    Render a standard AgriIntel KPI metric.

    Parameters
    ----------
    label:
        KPI title.

    value:
        KPI value.

    help_text:
        Optional explanation shown by Streamlit.

    delta:
        Optional metric delta.
    """

    st.metric(
        label=label,
        value=_safe_text(value),
        delta=delta,
        help=help_text,
    )

# ============================================================
# METRIC CARD — BACKWARD-COMPATIBILITY ALIAS
# ============================================================

def render_metric_card(
    label: str,
    value: Any,
    *,
    help_text: str | None = None,
    delta: Any | None = None,
) -> None:
    """
    Backward-compatible alias for render_kpi_card.

    Some application pages use the older component name
    ``render_metric_card``. Both names intentionally render
    the same standard AgriIntel KPI metric.
    """

    render_kpi_card(
        label=label,
        value=value,
        help_text=help_text,
        delta=delta,
    )

# ============================================================
# KPI ROW
# ============================================================

def render_kpi_row(
    metrics: list[dict[str, Any]],
) -> None:
    """
    Render a responsive row of KPI cards.

    Each metric dictionary may contain:

    {
        "label": "...",
        "value": "...",
        "help": "...",
        "delta": ...
    }

    Example
    -------
    render_kpi_row(
        [
            {
                "label": "Units Assessed",
                "value": 47,
            },
            {
                "label": "Active Signals",
                "value": 43,
            },
        ]
    )
    """

    if not metrics:
        return

    columns = st.columns(
        len(metrics)
    )

    for column, metric in zip(
        columns,
        metrics,
    ):

        with column:

            render_kpi_card(
                label=metric.get(
                    "label",
                    "Metric",
                ),
                value=metric.get(
                    "value",
                    "—",
                ),
                help_text=metric.get(
                    "help"
                ),
                delta=metric.get(
                    "delta"
                ),
            )


# ============================================================
# INFORMATION CARD
# ============================================================

def render_info_card(
    title: str,
    value: str | None = None,
    *,
    description: str | None = None,
) -> None:
    """
    Render a compact information card.
    """

    title_html = escape(
        _safe_text(title)
    )

    value_html = escape(
        _safe_text(
            value,
            default="",
        )
    )

    description_html = escape(
        _safe_text(
            description,
            default="",
        )
    )

    value_block = ""

    if value_html:

        value_block = f"""
        <div style="
            font-size:1.35rem;
            font-weight:700;
            margin-top:0.25rem;
        ">
            {value_html}
        </div>
        """

    description_block = ""

    if description_html:

        description_block = f"""
        <div style="
            margin-top:0.45rem;
            opacity:0.72;
            font-size:0.88rem;
            line-height:1.4;
        ">
            {description_html}
        </div>
        """

    st.markdown(
        f"""
        <div style="
            border:1px solid rgba(128,128,128,0.20);
            border-radius:12px;
            padding:1rem 1.1rem;
            margin-bottom:0.75rem;
        ">

            <div style="
                font-size:0.82rem;
                font-weight:600;
                opacity:0.75;
            ">
                {title_html}
            </div>

            {value_block}

            {description_block}

        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# RECOMMENDATION CARD
# ============================================================

def render_recommendation_card(
    *,
    unit_name: str,
    investment_name: str,
    recommendation_label: str,
    confidence_pct: float | None = None,
    constraint_severity: str | None = None,
    next_action: str | None = None,
    rank: int | None = None,
) -> None:
    """
    Render a compact investment recommendation card.

    This function displays an existing recommendation.
    It does not determine the recommendation.
    """

    rank_text = ""

    if rank is not None:
        rank_text = f"#{rank} · "

    unit_text = escape(
        _safe_text(unit_name)
    )

    investment_text = escape(
        _safe_text(investment_name)
    )

    recommendation_text = escape(
        _safe_text(
            recommendation_label
        )
    )

    confidence_text = (
        _format_percent(
            confidence_pct,
            decimals=0,
        )
        if confidence_pct is not None
        else "—"
    )

    constraint_text = _humanize_code(
        constraint_severity or "none"
    )

    next_action_text = escape(
        _safe_text(
            next_action,
            default="",
        )
    )

    action_block = ""

    if next_action_text:

        action_block = f"""
        <div style="
            margin-top:0.75rem;
            padding-top:0.65rem;
            border-top:
                1px solid rgba(128,128,128,0.15);
            font-size:0.88rem;
            line-height:1.45;
        ">
            <strong>Next action:</strong>
            {next_action_text}
        </div>
        """

    st.markdown(
        f"""
        <div style="
            border:1px solid rgba(128,128,128,0.20);
            border-radius:14px;
            padding:1rem 1.1rem;
            margin-bottom:0.85rem;
        ">

            <div style="
                font-size:0.78rem;
                opacity:0.68;
                margin-bottom:0.2rem;
            ">
                {rank_text}{unit_text}
            </div>

            <div style="
                font-size:1.02rem;
                font-weight:700;
                line-height:1.35;
            ">
                {investment_text}
            </div>

            <div style="
                margin-top:0.55rem;
                font-weight:600;
            ">
                {recommendation_text}
            </div>

            <div style="
                display:flex;
                gap:1.5rem;
                margin-top:0.6rem;
                font-size:0.84rem;
                opacity:0.78;
            ">

                <div>
                    <strong>Confidence</strong><br>
                    {confidence_text}
                </div>

                <div>
                    <strong>Constraint</strong><br>
                    {constraint_text}
                </div>

            </div>

            {action_block}

        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# CONFIDENCE CARD
# ============================================================

def render_confidence_card(
    confidence_class: str,
    confidence_pct: float | None,
    *,
    evidence_completeness_pct: float | None = None,
    interpretation: str | None = None,
) -> None:
    """
    Render evidentiary confidence information.
    """

    confidence_label = (
        _humanize_code(
            confidence_class
        )
    )

    confidence_value = (
        _format_percent(
            confidence_pct,
            decimals=0,
        )
        if confidence_pct is not None
        else "—"
    )

    description_parts = []

    if evidence_completeness_pct is not None:

        description_parts.append(
            "Evidence completeness: "
            + _format_percent(
                evidence_completeness_pct,
                decimals=0,
            )
        )

    if interpretation:

        description_parts.append(
            _safe_text(
                interpretation
            )
        )

    render_info_card(
        title=confidence_label,
        value=confidence_value,
        description=(
            " · ".join(
                description_parts
            )
            if description_parts
            else None
        ),
    )


# ============================================================
# CONSTRAINT CARD
# ============================================================

def render_constraint_card(
    *,
    title: str,
    severity: str,
    evidence: str | None = None,
    interpretation: str | None = None,
) -> None:
    """
    Render one observed implementation constraint.
    """

    severity_label = (
        _humanize_code(
            severity
        )
    )

    evidence_text = (
        _safe_text(
            evidence,
            default="",
        )
    )

    interpretation_text = (
        _safe_text(
            interpretation,
            default="",
        )
    )

    description_parts = []

    if evidence_text:

        description_parts.append(
            f"Evidence: {evidence_text}"
        )

    if interpretation_text:

        description_parts.append(
            interpretation_text
        )

    render_info_card(
        title=_safe_text(title),
        value=f"{severity_label} severity",
        description=(
            " ".join(
                description_parts
            )
            if description_parts
            else None
        ),
    )


# ============================================================
# EVIDENCE GAP CARD
# ============================================================

def render_evidence_gap_card(
    evidence_dimension: str,
    affected_assessments: int | None = None,
    *,
    description: str | None = None,
) -> None:
    """
    Render an evidence-gap summary card.
    """

    if affected_assessments is None:

        value = "Evidence needed"

    else:

        value = (
            f"{affected_assessments:,} "
            "affected assessment"
        )

        if affected_assessments != 1:
            value += "s"

    render_info_card(
        title=evidence_dimension,
        value=value,
        description=description,
    )


# ============================================================
# STATUS CARD
# ============================================================

def render_status_card(
    *,
    title: str,
    status: str,
    description: str | None = None,
) -> None:
    """
    Render a generic analytical status card.

    Useful for:

    - opportunity status;
    - evidence state;
    - recommendation status;
    - constraint status.
    """

    render_info_card(
        title=title,
        value=_humanize_code(
            status
        ),
        description=description,
    )


# ============================================================
# LIST CARD
# ============================================================

def render_list_card(
    *,
    title: str,
    items: Iterable[Any] | None,
    empty_message: str = "None identified",
) -> None:
    """
    Render a compact list inside a bordered card.

    Useful for:

    - supporting evidence;
    - constraints;
    - missing evidence;
    - recommendation reasons.
    """

    clean_items = (
        _normalise_items(
            items
        )
    )

    title_html = escape(
        _safe_text(title)
    )

    if clean_items:

        item_html = "".join(
            f"""
            <li style="
                margin-bottom:0.35rem;
                line-height:1.4;
            ">
                {escape(item)}
            </li>
            """
            for item in clean_items
        )

        content = f"""
        <ul style="
            margin-top:0.6rem;
            margin-bottom:0;
            padding-left:1.2rem;
        ">
            {item_html}
        </ul>
        """

    else:

        content = f"""
        <div style="
            margin-top:0.55rem;
            opacity:0.65;
            font-size:0.88rem;
        ">
            {escape(empty_message)}
        </div>
        """

    st.markdown(
        f"""
        <div style="
            border:1px solid rgba(128,128,128,0.20);
            border-radius:12px;
            padding:1rem 1.1rem;
            margin-bottom:0.75rem;
        ">

            <div style="
                font-size:0.88rem;
                font-weight:700;
            ">
                {title_html}
            </div>

            {content}

        </div>
        """,
        unsafe_allow_html=True,
    )