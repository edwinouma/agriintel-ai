"""
AgriIntel AI
============

Data & Evidence Review workspace.

This page is deliberately upstream of investment reasoning.

It exposes four layers:
1. Data Coverage & Readiness.
2. Current Indicator Conditions.
3. Recent Change & Historical Context.
4. From Evidence to Investment Intelligence.

No opportunity, constraint, confidence or recommendation logic
is recreated in this module.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.components.maps import (
    create_evidence_state_map,
)

from app.services.data_service import (
    DEFAULT_COUNTRY,
    DEFAULT_UNIT_FIELD,
    get_evidence_coverage_summary,
    get_evidence_map_data,
    get_evidence_review_summary,
    get_evidence_snapshot_date,
    get_evidence_unit_names,
    get_indicator_field_availability,
    get_national_indicator_review,
    get_unit_evidence,
    get_unit_indicator_review,
    get_unit_interpreted_evidence,
)


# ============================================================
# DISPLAY CONFIGURATION
# ============================================================

DIMENSION_LABELS = {
    "climate_water": "Climate & Water",
    "vegetation_productivity": "Vegetation Productivity",
    "soil_land": "Soil & Land",
    "market_access": "Market Access",
    "transport_connectivity": "Transport Connectivity",
    "security": "Security",
    "population_demand": "Population & Demand",
    "production_system": "Agricultural Production System",
    "water_resources": "Water Resources",
    "value_chain": "Value Chain & Commercial Activity",
    "energy": "Energy Access",
    "institutions_services": "Institutions & Agricultural Services",
    "environmental_safeguards": "Environmental Safeguards",
}


# ============================================================
# PAGE-SPECIFIC STYLING
# ============================================================

def _apply_data_review_styles() -> None:
    """
    Apply styling used only by the Data & Evidence Review workspace.

    Important:
    Long descriptive analytical states are deliberately NOT rendered
    through st.metric because metric values are too large for long text.
    """

    st.markdown(
        """
        <style>

        /* ----------------------------------------------------
           General Data Review layout
        ---------------------------------------------------- */

        .agri-review-note {
            font-size: 0.90rem;
            line-height: 1.55;
            opacity: 0.82;
        }

        /* ----------------------------------------------------
           Small evidence labels
        ---------------------------------------------------- */

        .agri-small-label {
            font-size: 0.74rem;
            font-weight: 600;
            opacity: 0.68;
            margin-bottom: 0.30rem;
        }

        /* ----------------------------------------------------
           Current indicator value
        ---------------------------------------------------- */

        .agri-current-value {
            font-size: 1.35rem;
            font-weight: 600;
            line-height: 1.25;
            overflow-wrap: anywhere;
        }

        /* ----------------------------------------------------
           Descriptive analytical text
        ---------------------------------------------------- */

        .agri-descriptive-value {
            font-size: 0.98rem;
            font-weight: 600;
            line-height: 1.45;
            white-space: normal;
            overflow-wrap: anywhere;
            word-break: normal;
        }

        /* ----------------------------------------------------
           Flow cards
        ---------------------------------------------------- */

        .agri-flow-title {
            font-size: 0.95rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }

        .agri-flow-text {
            font-size: 0.82rem;
            line-height: 1.45;
            opacity: 0.76;
        }

        /* ----------------------------------------------------
           Dataframes
        ---------------------------------------------------- */

        div[data-testid="stDataFrame"] {
            width: 100%;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# BASIC HELPERS
# ============================================================

def _pretty_label(value: Any) -> str:
    """
    Convert internal snake-case / machine labels into readable text.
    """

    if value is None:
        return "Not Available"

    try:
        if pd.isna(value):
            return "Not Available"
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return "Not Available"

    return (
        text
        .replace("_", " ")
        .replace("-", " ")
        .strip()
        .title()
    )


def _dimension_label(value: Any) -> str:
    """
    Return user-facing evidence-dimension label.
    """

    text = "" if value is None else str(value)

    return DIMENSION_LABELS.get(
        text,
        _pretty_label(text),
    )


def _is_missing(value: Any) -> bool:
    """
    Generic missing-value test that works for numeric and text values.
    """

    if value is None:
        return True

    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass

    if isinstance(value, str):
        return value.strip().lower() in {
            "",
            "missing",
            "not available",
            "nan",
            "none",
        }

    return False


def _format_number(
    value: Any,
    decimals: int = 2,
) -> str:
    """
    Format numerical evidence values for display.
    """

    if _is_missing(value):
        return "Not Available"

    if isinstance(value, (int, float)) and not isinstance(value, bool):

        value = float(value)

        if abs(value) >= 1_000_000:
            return f"{value / 1_000_000:,.2f}M"

        if abs(value) >= 1000:
            return f"{value:,.0f}"

        return f"{value:,.{decimals}f}"

    return str(value)


def _format_date(value: Any) -> str:
    """
    Format evidence dates consistently.
    """

    if _is_missing(value):
        return "Not Available"

    parsed = pd.to_datetime(
        value,
        errors="coerce",
    )

    if pd.isna(parsed):
        return str(value)

    return parsed.strftime("%Y-%m-%d")


def _format_current_value(row: pd.Series) -> str:
    """
    Format current indicator value and attach unit where available.
    """

    value = row.get("current_value")
    unit = row.get("unit")

    text = _format_number(value)

    if text == "Not Available":
        return text

    if not _is_missing(unit):
        return f"{text} {unit}"

    return text


def _format_context_value(
    label: str,
    value: Any,
) -> str:
    """
    Format recent-change / historical-context values according
    to the type of analytical measure.
    """

    if _is_missing(value):
        return "Not Available"

    label_lower = label.lower()

    if isinstance(value, (int, float)) and not isinstance(value, bool):

        number = float(value)

        if "%" in label or "percent" in label_lower:
            return f"{number:,.1f}%"

        if (
            "anomaly" in label_lower
            or "z-score" in label_lower
            or "zscore" in label_lower
        ) and abs(number) < 20:
            return f"{number:,.2f}"

        if "km" in label_lower:
            return f"{number:,.2f} km"

        if (
            "months" in label_lower
            or "events" in label_lower
            or "fatalities" in label_lower
        ):
            return f"{number:,.0f}"

        return _format_number(number)

    return _pretty_label(value)


def _dominant_value(series: pd.Series) -> str:
    """
    Return most common non-missing descriptive state.
    """

    clean = (
        series
        .dropna()
        .astype(str)
        .str.strip()
    )

    clean = clean[
        ~clean.str.lower().isin(
            [
                "",
                "missing",
                "not available",
                "nan",
                "none",
            ]
        )
    ]

    if clean.empty:
        return "Not Available"

    return _pretty_label(
        clean.value_counts().index[0]
    )


def _latest_date(series: pd.Series) -> str:
    """
    Return latest valid date in a series.
    """

    parsed = pd.to_datetime(
        series,
        errors="coerce",
    )

    if not parsed.notna().any():
        return "Not Available"

    return parsed.max().strftime("%Y-%m-%d")


def _median_value(series: pd.Series) -> str:
    """
    Return median where the indicator is numerical.
    """

    numeric = pd.to_numeric(
        series,
        errors="coerce",
    )

    if not numeric.notna().any():
        return "Varies by unit"

    return _format_number(
        numeric.median()
    )


def _render_text_field(
    label: str,
    value: Any,
    large: bool = False,
) -> None:
    """
    Render descriptive values safely using native Streamlit containers.

    This intentionally avoids large st.metric text and avoids large
    multiline HTML blocks.
    """

    text = (
        "Not Available"
        if _is_missing(value)
        else str(value)
    )

    with st.container(border=True):

        st.caption(label)

        if large:
            st.markdown(
                f"### {text}"
            )
        else:
            st.markdown(
                f"**{text}**"
            )


# ============================================================
# PAGE HEADER
# ============================================================

def _render_page_header() -> None:

    st.markdown(
        "## Data & Evidence Review"
    )

    st.markdown(
        """
        This workspace opens the **technical evidence layer behind
        AgriIntel**. It shows what data are available, what the
        indicators currently show, how recent observations compare
        with recent and historical conditions, and only then how
        those observations move into investment intelligence.
        """
    )

    st.info(
        "Everything shown in the first three sections is evidence. "
        "It is not an investment recommendation. Investment meaning "
        "is added later by AgriIntel's investment-specific reasoning."
    )


# ============================================================
# 1. DATA COVERAGE & READINESS
# ============================================================

def _render_data_coverage_readiness(
    country: str,
) -> None:

    st.markdown(
        "### 1. Data Coverage & Readiness"
    )

    st.caption(
        "What evidence exists, how completely it covers the current "
        "analysis units, what is still missing, and the date of the "
        "current evidence snapshot."
    )

    summary = get_evidence_review_summary(
        country=country
    )

    snapshot_date = get_evidence_snapshot_date(
        country=country
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Analysis Units",
        summary["analysis_units"],
        help="Administrative units represented in the evidence product.",
    )

    col2.metric(
        "Evidence Dimensions",
        summary["evidence_dimensions"],
        help="Dimensions represented by the AgriIntel evidence framework.",
    )

    col3.metric(
        "Integrated",
        summary["dimensions_with_evidence"],
        help="Dimensions with direct evidence in the current prototype.",
    )

    col4.metric(
        "Evidence Gaps",
        summary["dimensions_without_evidence"],
        help="Dimensions retained in the framework but not yet populated.",
    )

    col5.metric(
        "Snapshot Date",
        _format_date(snapshot_date),
        help="Latest identifiable date in the current evidence products.",
    )

    coverage = get_evidence_coverage_summary(
        country=country
    ).copy()

    if coverage.empty:

        st.warning(
            "No evidence coverage summary is available."
        )

        return

    coverage["Evidence Dimension"] = coverage[
        "evidence_dimension"
    ].map(_dimension_label)

    coverage["Status"] = coverage[
        "units_with_evidence"
    ].map(
        lambda value: (
            "Currently Integrated"
            if int(value) > 0
            else "Evidence Gap"
        )
    )

    coverage["Coverage"] = coverage[
        "coverage_pct"
    ].map(
        lambda value: f"{float(value):.0f}%"
    )

    display = coverage[
        [
            "Evidence Dimension",
            "Status",
            "units_with_evidence",
            "units_missing_evidence",
            "Coverage",
        ]
    ].rename(
        columns={
            "units_with_evidence":
                "Units With Evidence",

            "units_missing_evidence":
                "Units Without Evidence",
        }
    )

    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
        height=500,
    )

    field_availability = get_indicator_field_availability(
        country=country
    )

    if not field_availability.empty:

        with st.expander(
            "Technical readiness: indicator fields actually available"
        ):

            technical = field_availability.copy()

            technical = technical.rename(
                columns={
                    "indicator":
                        "Indicator",

                    "dimension":
                        "Evidence Dimension",

                    "current_value_available":
                        "Current Value",

                    "current_condition_available":
                        "Current Condition",

                    "interpreted_state_available":
                        "Interpreted State",

                    "historical_context_fields":
                        "Recent / Historical Fields",

                    "source":
                        "Source",
                }
            )

            for column in [
                "Current Value",
                "Current Condition",
                "Interpreted State",
            ]:

                technical[column] = technical[
                    column
                ].map(
                    lambda x:
                        "✓" if bool(x) else "—"
                )

            st.dataframe(
                technical[
                    [
                        "Indicator",
                        "Evidence Dimension",
                        "Source",
                        "Current Value",
                        "Current Condition",
                        "Interpreted State",
                        "Recent / Historical Fields",
                    ]
                ],
                hide_index=True,
                use_container_width=True,
                height=340,
                column_config={
                    "Indicator":
                        st.column_config.TextColumn(
                            "Indicator",
                            width="medium",
                        ),

                    "Evidence Dimension":
                        st.column_config.TextColumn(
                            "Evidence Dimension",
                            width="medium",
                        ),

                    "Source":
                        st.column_config.TextColumn(
                            "Source",
                            width="medium",
                        ),

                    "Current Value":
                        st.column_config.TextColumn(
                            "Current Value",
                            width="small",
                        ),

                    "Current Condition":
                        st.column_config.TextColumn(
                            "Current Condition",
                            width="small",
                        ),

                    "Interpreted State":
                        st.column_config.TextColumn(
                            "Interpreted State",
                            width="small",
                        ),

                    "Recent / Historical Fields":
                        st.column_config.TextColumn(
                            "Recent / Historical Fields",
                            width="large",
                        ),
                },
            )

            st.caption(
                "The final column identifies the recent-change and "
                "historical-context variables that are actually present "
                "for each indicator. Horizontal scrolling may be used "
                "where the field list is long."
            )

    st.caption(
        "AgriIntel keeps missing dimensions visible. Missing evidence "
        "is not interpreted as a favourable or unfavourable condition."
    )


# ============================================================
# NATIONAL INDICATOR SUMMARY
# ============================================================

def _build_national_indicator_summary(
    review: pd.DataFrame,
) -> pd.DataFrame:

    if review.empty:
        return pd.DataFrame()

    records = []

    for indicator, group in review.groupby(
        "indicator",
        sort=False,
    ):

        source = (
            group["source"]
            .dropna()
            .astype(str)
            .iloc[0]
            if group["source"].notna().any()
            else "Not Available"
        )

        dimension = (
            group["dimension_label"]
            .dropna()
            .astype(str)
            .iloc[0]
            if group["dimension_label"].notna().any()
            else "Not Available"
        )

        current_available = int(
            group["current_value"].map(
                lambda value:
                    not _is_missing(value)
            ).sum()
        )

        state_available = int(
            group["interpreted_state"].map(
                lambda value:
                    not _is_missing(value)
            ).sum()
        )

        records.append(
            {
                "Indicator":
                    indicator,

                "Evidence Dimension":
                    dimension,

                "Source":
                    source,

                "Units With Current Value":
                    current_available,

                "Latest Observation":
                    _latest_date(
                        group["observation_date"]
                    ),

                "National Median / Typical Value":
                    _median_value(
                        group["current_value"]
                    ),

                "Dominant Current Condition":
                    _dominant_value(
                        group["current_condition"]
                    ),

                "Dominant Interpreted State":
                    _dominant_value(
                        group["interpreted_state"]
                    ),

                "Units With Interpreted State":
                    state_available,
            }
        )

    return pd.DataFrame(records)


# ============================================================
# NATIONAL EVIDENCE MAP
# ============================================================

def _render_national_evidence_map(
    dimension_id: str,
    dimension_label: str,
    country: str,
) -> None:
    """
    Render the interpreted evidence state across analysis units.

    IMPORTANT
    ---------
    This function deliberately does not implement its own Plotly
    geographic rendering.

    It obtains the prepared evidence GeoDataFrame from the data
    service and passes it to the common AgriIntel MapLibre renderer
    used by the other geographic decision views.

    The map therefore visualizes an already-derived evidence state.
    It does not calculate an investment score, recommendation,
    opportunity or constraint.
    """

    # --------------------------------------------------------
    # Load prepared evidence geography
    # --------------------------------------------------------

    try:

        map_data = get_evidence_map_data(
            evidence_dimension=dimension_id,
            country=country,
        ).copy()

    except Exception as error:

        st.warning(
            f"Evidence map could not be loaded: {error}"
        )

        return

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if map_data.empty:

        st.info(
            "No geospatial evidence is available for this dimension."
        )

        return

    required = {
        DEFAULT_UNIT_FIELD,
        "state",
        "geometry",
    }

    missing_columns = required.difference(
        map_data.columns
    )

    if missing_columns:

        st.warning(
            "Map data are missing required fields: "
            + ", ".join(
                sorted(
                    missing_columns
                )
            )
        )

        return

    # --------------------------------------------------------
    # Remove records without geometry
    # --------------------------------------------------------

    map_data = map_data[
        map_data["geometry"].notna()
    ].copy()

    if map_data.empty:

        st.info(
            "No valid geometries are available for this map."
        )

        return

    # --------------------------------------------------------
    # Validate one geographic record per analysis unit
    # --------------------------------------------------------

    duplicate_units = (
        map_data[
            DEFAULT_UNIT_FIELD
        ]
        .astype(str)
        .str.strip()
        .duplicated(
            keep=False
        )
    )

    if duplicate_units.any():

        duplicate_names = (
            map_data.loc[
                duplicate_units,
                DEFAULT_UNIT_FIELD,
            ]
            .astype(str)
            .drop_duplicates()
            .tolist()
        )

        st.warning(
            "The evidence map contains more than one record for "
            "some analysis units. A dimension-level map requires "
            "one interpreted state per analysis unit."
        )

        with st.expander(
            "Map data diagnostics",
            expanded=False,
        ):

            st.write(
                "Duplicate analysis units:"
            )

            st.write(
                duplicate_names
            )

        return

    # --------------------------------------------------------
    # Preserve the Evidence Interpreter output.
    #
    # The common map component expects an interpreted-state
    # field. We therefore expose the existing state under that
    # presentation-layer name rather than recalculating it.
    # --------------------------------------------------------

    map_data["interpreted_state"] = (
        map_data["state"]
    )

    # --------------------------------------------------------
    # Add dimension metadata for hover / explainability
    # --------------------------------------------------------

    if "evidence_dimension" not in map_data.columns:

        map_data[
            "evidence_dimension"
        ] = dimension_id

    if "dimension_name" not in map_data.columns:

        map_data[
            "dimension_name"
        ] = dimension_label

    # --------------------------------------------------------
    # Render through the shared MapLibre geographic engine
    # --------------------------------------------------------

    try:

        fig = create_evidence_state_map(
            map_data=map_data,
            state_column="interpreted_state",
            unit_column=DEFAULT_UNIT_FIELD,
            dimension_column="dimension_name",
            height=620,
        )

    except Exception as error:

        st.warning(
            "The evidence-state map could not be rendered."
        )

        with st.expander(
            "Map diagnostics",
            expanded=False,
        ):

            st.exception(
                error
            )

        return

    # --------------------------------------------------------
    # Display map
    # --------------------------------------------------------

    st.markdown(
        f"**{dimension_label} — "
        "Current Interpreted Evidence State**"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "scrollZoom": True,
        },
    )

    st.caption(
        "The map shows the interpreted state of the selected evidence "
        "dimension across Kenya's analysis units. It does not represent "
        "an investment recommendation or a newly calculated score."
    )


# ============================================================
# CURRENT CONDITIONS — NATIONAL
# ============================================================

def _render_current_indicator_conditions_national(
    country: str,
) -> None:

    st.markdown(
        "### 2. Current Indicator Conditions"
    )

    st.markdown(
        """
        This is the **current technical picture**. It exposes the
        latest observed indicator values and separates three distinct
        pieces of information:

        - the **observed indicator value**;
        - the **analytical condition** derived from that indicator; and
        - the broader **interpreted evidence state** used by the
          Evidence Interpreter.

        These remain evidence descriptions rather than investment
        recommendations.
        """
    )

    review = get_national_indicator_review(
        country=country
    )

    if review.empty:

        st.warning(
            "No indicator-review data are available."
        )

        return

    summary = _build_national_indicator_summary(
        review
    )

    st.markdown(
        "#### National Indicator Snapshot"
    )

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
        height=360,
        column_config={
            "Indicator":
                st.column_config.TextColumn(
                    "Indicator",
                    width="medium",
                ),

            "Evidence Dimension":
                st.column_config.TextColumn(
                    "Evidence Dimension",
                    width="medium",
                ),

            "Source":
                st.column_config.TextColumn(
                    "Source",
                    width="medium",
                ),

            "Dominant Current Condition":
                st.column_config.TextColumn(
                    "Dominant Current Condition",
                    width="large",
                ),

            "Dominant Interpreted State":
                st.column_config.TextColumn(
                    "Dominant Interpreted State",
                    width="large",
                ),
        },
    )

    indicators = (
        review["indicator"]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    selected_indicator = st.selectbox(
        "Inspect one current indicator across analysis units",
        options=indicators,
        key="data_review_national_current_indicator",
    )

    selected = review[
        review["indicator"].eq(
            selected_indicator
        )
    ].copy()

    st.markdown(
        f"#### {selected_indicator}"
    )

    if selected.empty:
        return

    source = (
        selected["source"]
        .dropna()
        .astype(str)
        .iloc[0]
        if selected["source"].notna().any()
        else "Not Available"
    )

    dimension = (
        selected["dimension_label"]
        .dropna()
        .astype(str)
        .iloc[0]
        if selected["dimension_label"].notna().any()
        else "Not Available"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        _render_text_field(
            "Evidence Dimension",
            dimension,
        )

    with col2:
        _render_text_field(
            "Source",
            source,
        )

    with col3:
        _render_text_field(
            "Units With Current Value",
            int(
                selected["current_value"].map(
                    lambda value:
                        not _is_missing(value)
                ).sum()
            ),
        )

    with col4:
        _render_text_field(
            "Latest Observation",
            _latest_date(
                selected["observation_date"]
            ),
        )

    display = selected.copy()

    display["Current Value"] = display.apply(
        _format_current_value,
        axis=1,
    )

    display["Current Condition"] = display[
        "current_condition"
    ].map(_pretty_label)

    display["Interpreted State"] = display[
        "interpreted_state"
    ].map(_pretty_label)

    display["Observation Date"] = display[
        "observation_date"
    ].map(_format_date)

    display = display.rename(
        columns={
            DEFAULT_UNIT_FIELD:
                "Analysis Unit",
        }
    )

    st.dataframe(
        display[
            [
                "Analysis Unit",
                "Observation Date",
                "Current Value",
                "Current Condition",
                "Interpreted State",
            ]
        ],
        hide_index=True,
        use_container_width=True,
        height=500,
        column_config={
            "Analysis Unit":
                st.column_config.TextColumn(
                    "Analysis Unit",
                    width="medium",
                ),

            "Observation Date":
                st.column_config.TextColumn(
                    "Observation Date",
                    width="small",
                ),

            "Current Value":
                st.column_config.TextColumn(
                    "Current Value",
                    width="medium",
                ),

            "Current Condition":
                st.column_config.TextColumn(
                    "Current Condition",
                    width="large",
                ),

            "Interpreted State":
                st.column_config.TextColumn(
                    "Interpreted State",
                    width="large",
                ),
        },
    )

    dimension_id = selected[
        "evidence_dimension"
    ].iloc[0]

    st.markdown(
        "#### Spatial Pattern"
    )

    _render_national_evidence_map(
        dimension_id=dimension_id,
        dimension_label=dimension,
        country=country,
    )


# ============================================================
# RECENT CHANGE & HISTORICAL CONTEXT — NATIONAL
# ============================================================

def _render_recent_historical_national(
    country: str,
) -> None:

    st.markdown(
        "### 3. Recent Change & Historical Context"
    )

    st.markdown(
        """
        A current observation is more informative when it is compared
        with what preceded it and with the historical distribution of
        the same indicator.

        AgriIntel therefore exposes available **3-month and 6-month
        measures, anomalies, z-scores, baseline departures,
        persistence and year-on-year change**. Only analytical fields
        that already exist in the evidence products are displayed.
        Missing historical measures are not manufactured by the
        dashboard.
        """
    )

    review = get_national_indicator_review(
        country=country
    )

    if review.empty:

        st.warning(
            "No technical historical-context data are available."
        )

        return

    has_context = review[
        "historical_context"
    ].map(
        lambda value:
            isinstance(value, dict)
            and len(value) > 0
    )

    context_review = review[
        has_context
    ].copy()

    if context_review.empty:

        st.info(
            "The current evidence product contains no additional "
            "recent-change or historical-context fields."
        )

        return

    indicators = (
        context_review["indicator"]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    selected_indicator = st.selectbox(
        "Select an indicator for recent and historical context",
        options=indicators,
        key="data_review_national_context_indicator",
    )

    selected = context_review[
        context_review["indicator"].eq(
            selected_indicator
        )
    ].copy()

    all_context_labels = []

    for context in selected[
        "historical_context"
    ]:

        if not isinstance(context, dict):
            continue

        for label in context.keys():

            if label not in all_context_labels:
                all_context_labels.append(label)

    records = []

    for _, row in selected.iterrows():

        record = {
            "Analysis Unit":
                row[DEFAULT_UNIT_FIELD],

            "Current Value":
                _format_current_value(row),

            "Current Condition":
                _pretty_label(
                    row["current_condition"]
                ),

            "Interpreted State":
                _pretty_label(
                    row["interpreted_state"]
                ),
        }

        context = row[
            "historical_context"
        ]

        for label in all_context_labels:

            value = (
                context.get(label)
                if isinstance(context, dict)
                else None
            )

            record[label] = _format_context_value(
                label,
                value,
            )

        records.append(record)

    context_df = pd.DataFrame(
        records
    )

    st.dataframe(
        context_df,
        hide_index=True,
        use_container_width=True,
        height=540,
        column_config={
            "Analysis Unit":
                st.column_config.TextColumn(
                    "Analysis Unit",
                    width="medium",
                ),

            "Current Value":
                st.column_config.TextColumn(
                    "Current Value",
                    width="medium",
                ),

            "Current Condition":
                st.column_config.TextColumn(
                    "Current Condition",
                    width="large",
                ),

            "Interpreted State":
                st.column_config.TextColumn(
                    "Interpreted State",
                    width="large",
                ),
        },
    )

    st.caption(
        "Historical measures must be interpreted in the context of "
        "their individual indicator. An anomaly or persistence measure "
        "describes evidence behaviour; it is not itself an investment "
        "recommendation."
    )


# ============================================================
# UNIT VIEW — CURRENT CONDITIONS
# ============================================================

def _render_unit_current_conditions(
    unit_name: str,
    country: str,
) -> pd.DataFrame:

    st.markdown(
        "### 2. Current Indicator Conditions"
    )

    st.markdown(
        f"""
        This is the latest technical evidence picture for
        **{unit_name}**.

        For every available indicator, AgriIntel separates the
        **raw/current observation**, the **analytical condition**
        associated with that observation, and the **interpreted
        evidence state**. Keeping these three layers separate makes
        the evidence trail transparent before investment reasoning
        begins.
        """
    )

    review = get_unit_indicator_review(
        unit_name=unit_name,
        country=country,
    )

    if review.empty:

        st.warning(
            f"No indicator-review data are available for {unit_name}."
        )

        return review

    # --------------------------------------------------------
    # Compact technical table
    # --------------------------------------------------------

    display = review.copy()

    display["Latest Observed Value"] = display.apply(
        _format_current_value,
        axis=1,
    )

    display["Observation Date"] = display[
        "observation_date"
    ].map(_format_date)

    display["Current Condition"] = display[
        "current_condition"
    ].map(_pretty_label)

    display["Interpreted Current State"] = display[
        "interpreted_state"
    ].map(_pretty_label)

    display = display.rename(
        columns={
            "indicator":
                "Indicator",

            "dimension_label":
                "Evidence Dimension",

            "source":
                "Source",
        }
    )

    st.markdown(
        "#### Current Evidence Snapshot"
    )

    st.dataframe(
        display[
            [
                "Indicator",
                "Evidence Dimension",
                "Source",
                "Observation Date",
                "Latest Observed Value",
                "Current Condition",
                "Interpreted Current State",
            ]
        ],
        hide_index=True,
        use_container_width=True,
        height=340,
        column_config={
            "Indicator":
                st.column_config.TextColumn(
                    "Indicator",
                    width="medium",
                ),

            "Evidence Dimension":
                st.column_config.TextColumn(
                    "Evidence Dimension",
                    width="medium",
                ),

            "Source":
                st.column_config.TextColumn(
                    "Source",
                    width="medium",
                ),

            "Observation Date":
                st.column_config.TextColumn(
                    "Observation Date",
                    width="small",
                ),

            "Latest Observed Value":
                st.column_config.TextColumn(
                    "Latest Observed Value",
                    width="medium",
                ),

            "Current Condition":
                st.column_config.TextColumn(
                    "Current Condition",
                    width="large",
                ),

            "Interpreted Current State":
                st.column_config.TextColumn(
                    "Interpreted Current State",
                    width="large",
                ),
        },
    )

    # --------------------------------------------------------
    # Indicator-by-indicator review
    # --------------------------------------------------------

    st.markdown(
        "#### Indicator-by-Indicator Review"
    )

    st.caption(
        "Each indicator is shown as an observation → condition → "
        "interpretation sequence. The full descriptive state is shown "
        "without truncation."
    )

    for _, row in review.iterrows():

        indicator = (
            "Not Available"
            if _is_missing(row.get("indicator"))
            else str(row.get("indicator"))
        )

        dimension = (
            "Not Available"
            if _is_missing(row.get("dimension_label"))
            else str(row.get("dimension_label"))
        )

        source = (
            "Not Available"
            if _is_missing(row.get("source"))
            else str(row.get("source"))
        )

        current_value = _format_current_value(
            row
        )

        current_condition = _pretty_label(
            row.get("current_condition")
        )

        interpreted_state = _pretty_label(
            row.get("interpreted_state")
        )

        observation = _format_date(
            row.get("observation_date")
        )

        with st.container(border=True):

            st.markdown(
                f"**{indicator}**"
            )

            st.caption(
                f"{dimension} • Source: {source}"
            )

            col1, col2, col3 = st.columns(
                [1, 1, 1.25]
            )

            with col1:
                _render_text_field(
                    "Latest Observed Value",
                    current_value,
                    large=True,
                )

            with col2:
                _render_text_field(
                    "Current Condition",
                    current_condition,
                )

            with col3:
                _render_text_field(
                    "Interpreted State",
                    interpreted_state,
                )

            if observation != "Not Available":

                st.caption(
                    f"Observation date: {observation}"
                )

    return review


# ============================================================
# UNIT VIEW — RECENT / HISTORICAL
# ============================================================

def _render_unit_recent_historical(
    review: pd.DataFrame,
    unit_name: str,
) -> None:

    st.markdown(
        "### 3. Recent Change & Historical Context"
    )

    st.markdown(
        f"""
        The latest value alone does not tell us whether a condition
        in **{unit_name}** is temporary, persistent or historically
        unusual.

        This layer therefore exposes the available recent-change and
        historical measures behind each indicator. Depending on the
        indicator, these may include **3-month or 6-month behaviour,
        anomalies, z-scores, baseline departures, persistence,
        year-on-year change or recent event accumulation**.

        AgriIntel displays only measures that already exist in the
        analytical evidence product.
        """
    )

    if review.empty:

        st.info(
            "No recent-change or historical-context data are available."
        )

        return

    any_context = False

    for _, row in review.iterrows():

        context = row.get(
            "historical_context"
        )

        if not isinstance(context, dict) or not context:
            continue

        any_context = True

        indicator = (
            "Not Available"
            if _is_missing(row.get("indicator"))
            else str(row.get("indicator"))
        )

        current_value = _format_current_value(
            row
        )

        current_condition = _pretty_label(
            row.get("current_condition")
        )

        interpreted_state = _pretty_label(
            row.get("interpreted_state")
        )

        observation = _format_date(
            row.get("observation_date")
        )

        with st.container(border=True):

            st.markdown(
                f"#### {indicator}"
            )

            summary_col1, summary_col2, summary_col3 = st.columns(
                [1, 1, 1.35]
            )

            with summary_col1:
                _render_text_field(
                    "Current Observation",
                    current_value,
                )

            with summary_col2:
                _render_text_field(
                    "Current Condition",
                    current_condition,
                )

            with summary_col3:
                _render_text_field(
                    "Interpreted State",
                    interpreted_state,
                )

            if observation != "Not Available":

                st.caption(
                    f"Latest observation used: {observation}"
                )

            context_records = []

            for label, value in context.items():

                context_records.append(
                    {
                        "Recent / Historical Measure":
                            label,

                        "Observed Analytical Value":
                            _format_context_value(
                                label,
                                value,
                            ),
                    }
                )

            context_df = pd.DataFrame(
                context_records
            )

            st.dataframe(
                context_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Recent / Historical Measure":
                        st.column_config.TextColumn(
                            "Recent / Historical Measure",
                            width="large",
                        ),

                    "Observed Analytical Value":
                        st.column_config.TextColumn(
                            "Observed Analytical Value",
                            width="large",
                        ),
                },
            )

            st.caption(
                "These measures provide temporal and historical context "
                "for the current indicator. They remain evidence inputs "
                "rather than investment scores."
            )

    if not any_context:

        st.info(
            "No additional 3-month, 6-month, anomaly, z-score, "
            "persistence or year-on-year fields are available for "
            "this unit in the current evidence products."
        )


# ============================================================
# UNIT EVIDENCE GAPS
# ============================================================

def _render_unit_evidence_gaps(
    unit_name: str,
    country: str,
) -> None:

    unit_evidence = get_unit_evidence(
        unit_name=unit_name,
        country=country,
    )

    if (
        unit_evidence.empty
        or "state" not in unit_evidence.columns
    ):
        return

    missing = unit_evidence[
        unit_evidence["state"].map(
            _is_missing
        )
    ].copy()

    if missing.empty:
        return

    st.markdown(
        "#### Evidence Gaps for This Unit"
    )

    labels = (
        missing["evidence_dimension"]
        .map(_dimension_label)
        .tolist()
    )

    st.warning(
        "Direct evidence is not yet integrated for: "
        + ", ".join(labels)
        + ". These gaps remain explicit and are not interpreted "
          "as positive or negative evidence."
    )


# ============================================================
# TECHNICAL RECORD
# ============================================================

def _render_unit_technical_record(
    unit_name: str,
    country: str,
) -> None:

    wide = get_unit_interpreted_evidence(
        unit_name=unit_name,
        country=country,
    )

    if wide.empty:

        st.info(
            "No detailed interpreted record is available."
        )

        return

    row = wide.iloc[0]

    records = []

    for column in wide.columns:

        if column == DEFAULT_UNIT_FIELD:
            continue

        value = row[column]

        if _is_missing(value):
            continue

        records.append(
            {
                "Evidence Field":
                    _pretty_label(column),

                "Value":
                    _format_number(value),
            }
        )

    if records:

        st.dataframe(
            pd.DataFrame(records),
            hide_index=True,
            use_container_width=True,
            height=520,
            column_config={
                "Evidence Field":
                    st.column_config.TextColumn(
                        "Evidence Field",
                        width="large",
                    ),

                "Value":
                    st.column_config.TextColumn(
                        "Value",
                        width="large",
                    ),
            },
        )


# ============================================================
# NATIONAL TAB
# ============================================================

def _render_national_tab(
    country: str,
) -> None:

    st.markdown(
        "## National Technical Evidence Review"
    )

    st.caption(
        "Country-wide evidence readiness, current indicator conditions "
        "and recent/historical context before investment reasoning."
    )

    _render_data_coverage_readiness(
        country
    )

    st.divider()

    _render_current_indicator_conditions_national(
        country
    )

    st.divider()

    _render_recent_historical_national(
        country
    )


# ============================================================
# UNIT TAB
# ============================================================

def _render_unit_tab(
    country: str,
) -> None:

    st.markdown(
        "## Unit Technical Evidence Review"
    )

    units = get_evidence_unit_names(
        country=country
    )

    if not units:

        st.warning(
            "No analysis units are available."
        )

        return

    default_index = (
        units.index("West Pokot")
        if "West Pokot" in units
        else 0
    )

    selected_unit = st.selectbox(
        "Select analysis unit",
        options=units,
        index=default_index,
        key="data_review_unit",
    )

    unit_evidence = get_unit_evidence(
        unit_name=selected_unit,
        country=country,
    )

    integrated = 0
    gaps = 0

    if (
        not unit_evidence.empty
        and "state" in unit_evidence.columns
    ):

        integrated = int(
            (
                ~unit_evidence[
                    "state"
                ].map(_is_missing)
            ).sum()
        )

        gaps = int(
            unit_evidence[
                "state"
            ].map(_is_missing).sum()
        )

    snapshot_date = get_evidence_snapshot_date(
        country=country
    )

    # --------------------------------------------------------
    # 1. DATA COVERAGE
    # --------------------------------------------------------

    st.markdown(
        "### 1. Data Coverage & Readiness"
    )

    st.caption(
        f"Evidence availability for {selected_unit} before any "
        "investment-specific interpretation is applied."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Evidence Dimensions",
        len(unit_evidence),
    )

    col2.metric(
        "Dimensions With Evidence",
        integrated,
    )

    col3.metric(
        "Evidence Gaps",
        gaps,
    )

    col4.metric(
        "Snapshot Date",
        _format_date(snapshot_date),
    )

    _render_unit_evidence_gaps(
        unit_name=selected_unit,
        country=country,
    )

    st.divider()

    # --------------------------------------------------------
    # 2. CURRENT CONDITIONS
    # --------------------------------------------------------

    review = _render_unit_current_conditions(
        unit_name=selected_unit,
        country=country,
    )

    st.divider()

    # --------------------------------------------------------
    # 3. RECENT / HISTORICAL
    # --------------------------------------------------------

    _render_unit_recent_historical(
        review=review,
        unit_name=selected_unit,
    )

    # --------------------------------------------------------
    # TECHNICAL AUDIT RECORD
    # --------------------------------------------------------

    with st.expander(
        "View complete interpreted technical record"
    ):

        st.caption(
            "This is the detailed Evidence Interpreter output for "
            "technical audit. It is not a separate investment score."
        )

        _render_unit_technical_record(
            unit_name=selected_unit,
            country=country,
        )


# ============================================================
# 4. FROM EVIDENCE TO INVESTMENT INTELLIGENCE
# ============================================================

def _render_evidence_to_investment_bridge() -> None:

    st.divider()

    st.markdown(
        "### 4. From Evidence to Investment Intelligence"
    )

    st.markdown(
        """
        The technical review ends at the evidence layer. AgriIntel
        does **not** combine rainfall, vegetation, soil moisture,
        roads, markets, population and security into one universal
        agricultural investment score.

        Instead, evidence moves through a transparent sequence in
        which observed conditions are first interpreted technically
        and are then evaluated against the requirements of individual
        agricultural investment families.
        """
    )

    stage1, stage2, stage3 = st.columns(3)

    with stage1:

        with st.container(border=True):

            st.caption(
                "STAGE 1"
            )

            st.markdown(
                "**Source Evidence**"
            )

            st.write(
                "Rainfall, vegetation, soil moisture, soils, "
                "markets, roads, population, security and other "
                "available evidence."
            )

    with stage2:

        with st.container(border=True):

            st.caption(
                "STAGE 2"
            )

            st.markdown(
                "**Evidence Interpreter**"
            )

            st.write(
                "Converts observations into current conditions, "
                "anomalies, persistence, relative position and "
                "understandable evidence states."
            )

    with stage3:

        with st.container(border=True):

            st.caption(
                "STAGE 3"
            )

            st.markdown(
                "**Investment-Specific Reasoning**"
            )

            st.write(
                "Evaluates what the same evidence means for each "
                "agricultural investment family rather than assigning "
                "every indicator one universal investment meaning."
            )

    st.markdown(
        "#### ↓"
    )

    stage4, stage5 = st.columns(2)

    with stage4:

        with st.container(border=True):

            st.caption(
                "STAGE 4"
            )

            st.markdown(
                "**Decision Components**"
            )

            st.write(
                "Evidence is organized into opportunity signals, "
                "implementation constraints, evidentiary confidence "
                "and the resulting recommendation."
            )

    with stage5:

        with st.container(border=True):

            st.caption(
                "STAGE 5"
            )

            st.markdown(
                "**Decision Views**"
            )

            st.write(
                "The resulting intelligence is exposed through "
                "National Intelligence, Unit Decision Profile, "
                "Investment Explorer and Evidence & Explainability."
            )

    st.info(
        "Source observations → analytical evidence → Evidence "
        "Interpreter → investment-specific reasoning → opportunity / "
        "constraint / confidence → decision views"
    )

    st.markdown(
        """
        **Why this separation matters:** the same observed condition
        can have different implications for different investments.
        For example, weak transport connectivity may strengthen the
        relevance of market-access infrastructure while simultaneously
        acting as an implementation constraint for another investment.
        AgriIntel therefore preserves the distinction between
        **what the evidence says** and **what that evidence means for
        a specific investment decision**.
        """
    )

    st.markdown(
        "#### The Four Decision Views"
    )

    view1, view2, view3, view4 = st.columns(4)

    with view1:

        with st.container(border=True):

            st.markdown(
                "**National Intelligence**"
            )

            st.caption(
                "Where is investment attention emerging across "
                "the country?"
            )

    with view2:

        with st.container(border=True):

            st.markdown(
                "**Unit Decision Profile**"
            )

            st.caption(
                "Which investment questions deserve attention "
                "within one analysis unit?"
            )

    with view3:

        with st.container(border=True):

            st.markdown(
                "**Investment Explorer**"
            )

            st.caption(
                "How does one investment family compare across "
                "analysis units?"
            )

    with view4:

        with st.container(border=True):

            st.markdown(
                "**Evidence & Explainability**"
            )

            st.caption(
                "Why did AgriIntel reach a particular "
                "unit–investment assessment?"
            )

    st.success(
        "The Data & Evidence Review workspace is therefore the "
        "technical audit trail upstream of the four decision views."
    )


# ============================================================
# PAGE RENDERER
# ============================================================

def render_data_review_page() -> None:

    country = DEFAULT_COUNTRY

    _apply_data_review_styles()

    _render_page_header()

    national_tab, unit_tab = st.tabs(
        [
            "National Evidence",
            "Unit Evidence",
        ]
    )

    with national_tab:

        _render_national_tab(
            country
        )

    with unit_tab:

        _render_unit_tab(
            country
        )

    _render_evidence_to_investment_bridge()


# ============================================================
# DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    render_data_review_page()