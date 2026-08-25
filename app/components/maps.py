"""
AgriIntel AI
============

Reusable geographic visualization components.

This module contains presentation-layer map utilities used by
the AgriIntel dashboard.

Responsibilities
----------------
1. Render national analysis-unit investment-intelligence maps.
2. Render investment-family geographic distributions.
3. Render confidence maps.
4. Render analysis-unit locator maps.
5. Provide lightweight map-display helpers.

Design principles
-----------------
- No reasoning logic belongs here.
- No investment recommendations are generated here.
- No evidence interpretation is performed here.
- No raw data are loaded here.
- No analytical aggregation should be recreated here when a
  prepared application data product already exists.
- Administrative geography is treated generically as an
  "analysis unit".
- Country-specific terminology such as County, Region,
  Province or District should be supplied elsewhere.

The current Kenya prototype uses ADM1 administrative units.

Expected national map input
---------------------------
The national map functions are designed to consume the validated
GeoDataFrame returned by:

    app.services.data_service.get_unit_map_data()

That dataset already contains one record per analysis unit with
geometry and national decision-summary attributes.
"""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd
import plotly.graph_objects as go


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_UNIT_COLUMN = "adm1_name"

NO_SIGNAL_LABEL = "No Current Signal"

ACTIVE_RECOMMENDATIONS = {
    "Prioritize",
    "Conditional Priority",
    "Investigate Further",
    "Monitor",
}

RECOMMENDATION_ORDER = [
    "Prioritize",
    "Conditional Priority",
    "Investigate Further",
    "Monitor",
    "No Current Signal",
]

RECOMMENDATION_PRIORITY = {
    "Prioritize": 1,
    "Conditional Priority": 2,
    "Investigate Further": 3,
    "Monitor": 4,
    "No Current Signal": 5,
}

CONSTRAINT_PRIORITY = {
    "critical": 4,
    "high": 3,
    "moderate": 2,
    "low": 1,
    "none": 0,
}


# ============================================================
# MAP MEASURE CONFIGURATION
# ============================================================

NATIONAL_MAP_MEASURES = {
    "Active Signals": {
        "column": "active_signals",
        "title": "Active Investment Signals",
        "colorbar": "Active Signals",
        "format": "integer",
    },
    "Conditional Priorities": {
        "column": "conditional_priorities",
        "title": "Conditional Investment Priorities",
        "colorbar": "Conditional Priorities",
        "format": "integer",
    },
    "Investigate Further": {
        "column": "investigate_further",
        "title": "Recommendations Requiring Further Investigation",
        "colorbar": "Investigate Further",
        "format": "integer",
    },
    "Monitor": {
        "column": "monitor_signals",
        "title": "Investment Signals Requiring Monitoring",
        "colorbar": "Monitor",
        "format": "integer",
    },
    "Mean Confidence": {
        "column": "mean_confidence_pct",
        "title": "Mean Evidentiary Confidence",
        "colorbar": "Confidence",
        "format": "percent",
    },
}


# ============================================================
# MAP COLOUR CONFIGURATION
# ============================================================

CONTINUOUS_COLORSCALE = [
    [0.00, "#e8f4fb"],
    [0.20, "#c6e3f5"],
    [0.40, "#8fc8e8"],
    [0.60, "#55a9d7"],
    [0.80, "#2586bd"],
    [1.00, "#0b5f97"],
]

RECOMMENDATION_COLORS = {
    "Prioritize": "#7f0000",
    "Conditional Priority": "#d95f0e",
    "Investigate Further": "#f0ad4e",
    "Monitor": "#5dade2",
    "No Current Signal": "#d9dde3",
    "No Assessment": "#8c8c8c",
}

UNIT_SELECTION_COLORS = {
    0: "#d9dde3",
    1: "#d95f0e",
}


# ============================================================
# BASIC HELPERS
# ============================================================

def _empty_figure(
    message: str = "No geographic data available.",
    height: int = 520,
) -> go.Figure:
    """
    Return a clean empty Plotly figure with a message.
    """

    fig = go.Figure()

    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=14),
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    fig.update_layout(
        height=height,
        margin=dict(
            l=0,
            r=0,
            t=20,
            b=0,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return fig


def _normalise_unit_name(value: object) -> str:
    """
    Normalise an administrative-unit name for matching.

    The displayed name itself is not changed.
    """

    if value is None:
        return ""

    text = str(value).strip().lower()

    replacements = {
        "’": "'",
        "‘": "'",
        "`": "'",
        "–": "-",
        "—": "-",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = " ".join(text.split())

    return text


def _first_existing_column(
    columns: Iterable[str],
    candidates: Iterable[str],
) -> Optional[str]:
    """
    Return the first candidate column that exists.
    """

    available = set(columns)

    for candidate in candidates:
        if candidate in available:
            return candidate

    return None


def _format_confidence(value: object) -> str:
    """
    Format a confidence value for map hover text.
    """

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "Not available"

    if pd.isna(numeric):
        return "Not available"

    if numeric <= 1:
        numeric *= 100

    return f"{numeric:.0f}%"


def _get_confidence_column(
    df: pd.DataFrame,
) -> Optional[str]:
    """
    Detect the confidence column used by the application.
    """

    return _first_existing_column(
        df.columns,
        [
            "confidence_pct",
            "mean_confidence_pct",
            "maximum_confidence_pct",
            "confidence_score",
        ],
    )


def _get_recommendation_column(
    df: pd.DataFrame,
) -> Optional[str]:
    """
    Detect the human-readable recommendation column.
    """

    return _first_existing_column(
        df.columns,
        [
            "recommendation_label",
            "leading_recommendation",
            "recommendation",
        ],
    )


def _standardise_recommendation(
    value: object,
) -> str:
    """
    Convert recommendation codes or labels to the standard
    display labels used by the application.
    """

    if value is None:
        return NO_SIGNAL_LABEL

    text = str(value).strip()

    mapping = {
        "prioritize": "Prioritize",
        "conditional_priority": "Conditional Priority",
        "investigate_further": "Investigate Further",
        "monitor": "Monitor",
        "no_current_signal": "No Current Signal",
    }

    return mapping.get(
        text.lower(),
        text,
    )


def _ensure_percentage(
    series: pd.Series,
) -> pd.Series:
    """
    Convert a numeric confidence series to percentage scale.

    Values already expressed on a 0-100 scale are preserved.
    Values expressed on a 0-1 scale are multiplied by 100.
    """

    values = pd.to_numeric(
        series,
        errors="coerce",
    )

    valid = values.dropna()

    if (
        not valid.empty
        and valid.max() <= 1
    ):
        values = values * 100

    return values


def _validate_geodataframe(
    gdf,
    unit_column: str = DEFAULT_UNIT_COLUMN,
) -> None:
    """
    Validate the minimum structure required for mapping.
    """

    if gdf is None:
        raise ValueError(
            "Geospatial map data were not provided."
        )

    if len(gdf) == 0:
        raise ValueError(
            "Geospatial map data are empty."
        )

    if "geometry" not in gdf.columns:
        raise ValueError(
            "Map data do not contain a geometry column."
        )

    if unit_column not in gdf.columns:
        raise ValueError(
            f"Map data do not contain '{unit_column}'."
        )


# ============================================================
# GEOJSON + MAPLIBRE HELPERS
# ============================================================

def _prepare_geojson_frame(
    gdf,
):
    """
    Prepare a GeoDataFrame for Plotly MapLibre choropleth
    rendering.

    The geometry is standardised to EPSG:4326 before conversion
    to GeoJSON.

    A stable feature identifier is created explicitly so every
    analytical record maps to exactly one GeoJSON feature.
    """

    frame = gdf.copy().reset_index(drop=True)

    if hasattr(frame, "crs"):

        if frame.crs is None:
            raise ValueError(
                "Geospatial data do not have a defined CRS."
            )

        try:
            epsg = frame.crs.to_epsg()
        except Exception:
            epsg = None

        if epsg != 4326:
            frame = frame.to_crs(
                epsg=4326
            )

    frame["_map_feature_id"] = (
        frame.index.astype(str)
    )

    geojson = frame.__geo_interface__

    features = geojson.get(
        "features",
        []
    )

    for index, feature in enumerate(features):
        feature["id"] = str(index)

    return frame, geojson


def _calculate_map_center(
    gdf,
) -> dict:
    """
    Calculate a safe longitude/latitude centre from total bounds.

    Using bounds rather than geometry centroids avoids warnings
    associated with calculating centroids directly in EPSG:4326.
    """

    minx, miny, maxx, maxy = (
        gdf.total_bounds
    )

    return {
        "lon": float(
            (minx + maxx) / 2
        ),
        "lat": float(
            (miny + maxy) / 2
        ),
    }


def _calculate_map_zoom(
    gdf,
) -> float:
    """
    Estimate a suitable MapLibre zoom from geographic extent.

    This keeps the function generic enough for countries other
    than Kenya while producing a sensible national view for the
    current prototype.
    """

    minx, miny, maxx, maxy = (
        gdf.total_bounds
    )

    lon_span = max(
        float(maxx - minx),
        0.01,
    )

    lat_span = max(
        float(maxy - miny),
        0.01,
    )

    span = max(
        lon_span,
        lat_span,
    )

    if span >= 40:
        return 2.2

    if span >= 20:
        return 3.0

    if span >= 10:
        return 3.7

    if span >= 5:
        return 4.5

    if span >= 2:
        return 5.5

    if span >= 1:
        return 6.5

    return 7.5


def _apply_maplibre_view(
    fig: go.Figure,
    gdf,
    height: int,
    zoom_adjust: float = 0.0,
) -> go.Figure:
    """
    Apply the common MapLibre layout used by AgriIntel maps.

    The map uses the lightweight Carto dark basemap so it
    integrates with the Streamlit dark interface without
    requiring an external access token.
    """

    center = _calculate_map_center(
        gdf
    )

    zoom = _calculate_map_zoom(
        gdf
    )

    # Positive values tighten the view around the supplied geography.
    zoom = max(
        0.0,
        zoom + float(zoom_adjust),
    )

    fig.update_layout(
        map=dict(
            style="carto-darkmatter",
            center=center,
            zoom=zoom,
        ),
        height=height,
        margin=dict(
            l=0,
            r=0,
            t=0,
            b=0,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return fig


def _build_discrete_colorscale(
    categories: list[str],
    colour_mapping: dict,
) -> list:
    """
    Build a stepped Plotly colorscale for integer-coded
    categorical map values.
    """

    if not categories:
        return [
            [0.0, "#d9dde3"],
            [1.0, "#d9dde3"],
        ]

    if len(categories) == 1:
        colour = colour_mapping.get(
            categories[0],
            "#d9dde3",
        )

        return [
            [0.0, colour],
            [1.0, colour],
        ]

    scale = []

    count = len(categories)

    for index, category in enumerate(
        categories
    ):
        colour = colour_mapping.get(
            category,
            "#d9dde3",
        )

        lower = index / count
        upper = (index + 1) / count

        scale.append(
            [lower, colour]
        )

        scale.append(
            [upper, colour]
        )

    scale[-1][0] = 1.0

    return scale


def _create_maplibre_choropleth(
    gdf,
    geojson: dict,
    z_column: str,
    customdata_columns: list[str],
    hovertemplate: str,
    height: int,
    colorscale=None,
    showscale: bool = True,
    colorbar_title: Optional[str] = None,
    ticksuffix: Optional[str] = None,
    zmin=None,
    zmax=None,
    zoom_adjust: float = 0.0,
) -> go.Figure:
    """
    Create the common MapLibre choropleth trace.

    This helper replaces the previous geo-subplot rendering
    route that used px.choropleth()/update_geos(). Using
    Choroplethmap ensures the administrative polygons are
    rendered in a true map viewport rather than a geographic
    subplot that was producing the large blue rectangle.
    """

    customdata = None

    if customdata_columns:
        customdata = (
            gdf[
                customdata_columns
            ]
            .astype(object)
            .to_numpy()
        )

    colorbar = None

    if showscale:
        colorbar = dict(
            title=dict(
                text=(
                    colorbar_title
                    or ""
                )
            ),
            thickness=14,
            len=0.72,
            outlinewidth=0,
        )

        if ticksuffix:
            colorbar[
                "ticksuffix"
            ] = ticksuffix

    trace_kwargs = dict(
        geojson=geojson,
        locations=gdf[
            "_map_feature_id"
        ],
        featureidkey="id",
        z=gdf[z_column],
        customdata=customdata,
        hovertemplate=hovertemplate,
        marker=dict(
            line=dict(
                width=0.8,
                color=(
                    "rgba(255,255,255,0.65)"
                ),
            )
        ),
        showscale=showscale,
    )

    if colorscale is not None:
        trace_kwargs[
            "colorscale"
        ] = colorscale

    if colorbar is not None:
        trace_kwargs[
            "colorbar"
        ] = colorbar

    if zmin is not None:
        trace_kwargs["zmin"] = zmin

    if zmax is not None:
        trace_kwargs["zmax"] = zmax

    fig = go.Figure(
        go.Choroplethmap(
            **trace_kwargs
        )
    )

    fig = _apply_maplibre_view(
        fig=fig,
        gdf=gdf,
        height=height,
        zoom_adjust=zoom_adjust,
    )

    return fig


def _add_categorical_map_legend(
    fig: go.Figure,
    categories: list[str],
    colour_mapping: dict,
    title: str = "Recommendation Status",
) -> go.Figure:
    """Add labelled categorical colour swatches to a MapLibre map."""

    for category in categories:
        fig.add_trace(
            go.Scattermap(
                lon=[None],
                lat=[None],
                mode="markers",
                marker=dict(
                    size=12,
                    color=colour_mapping.get(category, "#d9dde3"),
                ),
                name=category,
                hoverinfo="skip",
                showlegend=True,
            )
        )

    fig.update_layout(
        legend=dict(
            title=dict(text=title),
            orientation="v",
            x=0.01,
            xanchor="left",
            y=0.99,
            yanchor="top",
            bgcolor="rgba(15,18,24,0.82)",
            bordercolor="rgba(255,255,255,0.18)",
            borderwidth=1,
            font=dict(size=11),
        )
    )

    return fig


# ============================================================
# BOUNDARY PREPARATION
# ============================================================

def prepare_boundaries(
    boundaries,
    boundary_unit_column: Optional[str] = None,
    output_unit_column: str = DEFAULT_UNIT_COLUMN,
):
    """
    Prepare administrative boundaries for dashboard mapping.

    National mapping should normally use the already prepared
    GeoDataFrame returned by get_unit_map_data().
    """

    if boundaries is None:
        raise ValueError(
            "Administrative boundaries were not provided."
        )

    if len(boundaries) == 0:
        raise ValueError(
            "Administrative boundary dataset is empty."
        )

    gdf = boundaries.copy()

    if "geometry" not in gdf.columns:
        raise ValueError(
            "Boundary dataset does not contain a geometry column."
        )

    if boundary_unit_column is None:
        boundary_unit_column = _first_existing_column(
            gdf.columns,
            [
                output_unit_column,
                "ADM1_EN",
                "ADM1_NAME",
                "adm1_en",
                "adm1_name",
                "NAME_1",
                "name_1",
                "county",
                "County",
                "name",
                "Name",
            ],
        )

    if boundary_unit_column is None:
        raise ValueError(
            "Could not identify the administrative-unit name "
            "column in the boundary dataset."
        )

    if boundary_unit_column != output_unit_column:
        gdf[output_unit_column] = (
            gdf[boundary_unit_column]
            .astype(str)
        )

    gdf[output_unit_column] = (
        gdf[output_unit_column]
        .astype(str)
        .str.strip()
    )

    gdf["_unit_match_key"] = (
        gdf[output_unit_column]
        .map(_normalise_unit_name)
    )

    gdf = gdf[
        gdf["geometry"].notna()
    ].copy()

    if gdf.empty:
        raise ValueError(
            "No valid administrative geometries remain "
            "after preparation."
        )

    if hasattr(gdf, "crs"):

        if gdf.crs is None:
            raise ValueError(
                "Administrative boundaries do not have "
                "a defined CRS."
            )

        try:
            epsg = gdf.crs.to_epsg()
        except Exception:
            epsg = None

        if epsg != 4326:
            gdf = gdf.to_crs(
                epsg=4326
            )

    return gdf


def join_unit_data_to_boundaries(
    boundaries,
    unit_data: pd.DataFrame,
    unit_column: str = DEFAULT_UNIT_COLUMN,
    boundary_unit_column: Optional[str] = None,
):
    """
    Join unit-level AgriIntel outputs to administrative geometry.

    The analytical input must contain exactly one record per
    analysis unit.
    """

    if unit_data is None or unit_data.empty:
        raise ValueError(
            "Unit-level analytical data are empty."
        )

    if unit_column not in unit_data.columns:
        raise ValueError(
            f"Unit data do not contain '{unit_column}'."
        )

    gdf = prepare_boundaries(
        boundaries=boundaries,
        boundary_unit_column=boundary_unit_column,
        output_unit_column=unit_column,
    )

    data = unit_data.copy()

    data[unit_column] = (
        data[unit_column]
        .astype(str)
        .str.strip()
    )

    data["_unit_match_key"] = (
        data[unit_column]
        .map(_normalise_unit_name)
    )

    if data["_unit_match_key"].duplicated().any():

        duplicates = (
            data.loc[
                data["_unit_match_key"].duplicated(
                    keep=False
                ),
                unit_column,
            ]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            "Unit-level map data must contain one row per "
            f"analysis unit. Duplicates found: {duplicates}"
        )

    data_for_join = data.drop(
        columns=[unit_column],
        errors="ignore",
    )

    joined = gdf.merge(
        data_for_join,
        on="_unit_match_key",
        how="left",
        validate="one_to_one",
    )

    return joined


# ============================================================
# NATIONAL MAP MEASURE HELPERS
# ============================================================

def get_national_map_measure_options() -> list[str]:
    """
    Return the supported national map measure labels.
    """

    return list(
        NATIONAL_MAP_MEASURES.keys()
    )


def get_national_map_measure_column(
    measure: str,
) -> str:
    """
    Return the analytical column associated with a national
    map measure.
    """

    if measure not in NATIONAL_MAP_MEASURES:
        raise ValueError(
            f"Unknown national map measure: {measure}"
        )

    return NATIONAL_MAP_MEASURES[
        measure
    ]["column"]


# ============================================================
# NATIONAL INVESTMENT ATTENTION MAP
# ============================================================

def create_national_investment_attention_map(
    map_data,
    measure: str = "Active Signals",
    unit_column: str = DEFAULT_UNIT_COLUMN,
    height: int = 620,
) -> go.Figure:
    """
    Create the primary national investment-intelligence map.

    The map visualizes already-derived AgriIntel decision
    outputs. It does not create a new prioritization score.
    """

    if map_data is None or len(map_data) == 0:
        return _empty_figure(
            "No national geographic decision data available.",
            height=height,
        )

    try:
        _validate_geodataframe(
            map_data,
            unit_column=unit_column,
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    if measure not in NATIONAL_MAP_MEASURES:
        return _empty_figure(
            f"Unknown national map measure: {measure}",
            height=height,
        )

    config = NATIONAL_MAP_MEASURES[
        measure
    ]

    measure_column = config[
        "column"
    ]

    gdf = map_data.copy()

    aliases = {
        "active_signals": [
            "active_signal_count",
        ],
        "conditional_priorities": [
            "conditional_priority",
            "conditional_priority_count",
        ],
        "investigate_further": [
            "investigate_further_count",
        ],
        "monitor_signals": [
            "monitor",
            "monitor_count",
        ],
        "mean_confidence_pct": [
            "mean_confidence",
            "mean_confidence_score",
        ],
    }

    if measure_column not in gdf.columns:

        alternative = _first_existing_column(
            gdf.columns,
            aliases.get(
                measure_column,
                [],
            ),
        )

        if alternative is not None:
            gdf[measure_column] = (
                gdf[alternative]
            )

    if measure_column not in gdf.columns:
        return _empty_figure(
            f"Map field '{measure_column}' is unavailable.",
            height=height,
        )

    gdf["_map_value"] = pd.to_numeric(
        gdf[measure_column],
        errors="coerce",
    ).fillna(0)

    if config["format"] == "percent":
        gdf["_map_value"] = (
            _ensure_percentage(
                gdf["_map_value"]
            )
        )

    count_fields = {
        "active_signals": [
            "active_signal_count",
        ],
        "conditional_priorities": [
            "conditional_priority",
            "conditional_priority_count",
        ],
        "investigate_further": [
            "investigate_further_count",
        ],
        "monitor_signals": [
            "monitor",
            "monitor_count",
        ],
    }

    for target, alternatives in count_fields.items():

        if target not in gdf.columns:

            source = _first_existing_column(
                gdf.columns,
                alternatives,
            )

            if source is not None:
                gdf[target] = (
                    gdf[source]
                )

        if target not in gdf.columns:
            gdf[target] = 0

        gdf[target] = (
            pd.to_numeric(
                gdf[target],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

    confidence_column = (
        _first_existing_column(
            gdf.columns,
            [
                "mean_confidence_pct",
                "mean_confidence",
                "mean_confidence_score",
            ],
        )
    )

    if confidence_column is not None:

        gdf["_mean_confidence"] = (
            _ensure_percentage(
                gdf[confidence_column]
            )
        )

        gdf["mean_confidence_display"] = (
            gdf["_mean_confidence"]
            .map(_format_confidence)
        )

    else:

        gdf["mean_confidence_display"] = (
            "Not available"
        )

    maximum_confidence_column = (
        _first_existing_column(
            gdf.columns,
            [
                "maximum_confidence_pct",
                "max_confidence_pct",
                "maximum_confidence",
                "max_confidence",
            ],
        )
    )

    if maximum_confidence_column is not None:

        gdf["_maximum_confidence"] = (
            _ensure_percentage(
                gdf[
                    maximum_confidence_column
                ]
            )
        )

        gdf["maximum_confidence_display"] = (
            gdf["_maximum_confidence"]
            .map(_format_confidence)
        )

    else:

        gdf["maximum_confidence_display"] = (
            "Not available"
        )

    try:
        gdf, geojson = (
            _prepare_geojson_frame(
                gdf
            )
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    custom_columns = [
        unit_column,
        "active_signals",
        "conditional_priorities",
        "investigate_further",
        "monitor_signals",
        "mean_confidence_display",
        "maximum_confidence_display",
    ]

    hovertemplate = (
        "<b>%{customdata[0]}</b>"
        "<br>Active Signals: %{customdata[1]}"
        "<br>Conditional Priorities: %{customdata[2]}"
        "<br>Investigate Further: %{customdata[3]}"
        "<br>Monitor: %{customdata[4]}"
        "<br>Mean Confidence: %{customdata[5]}"
        "<br>Maximum Confidence: %{customdata[6]}"
        "<extra></extra>"
    )

    valid_values = (
        gdf["_map_value"]
        .dropna()
    )

    zmin = 0

    if valid_values.empty:
        zmax = 1
    else:
        zmax = float(
            valid_values.max()
        )

        if zmax <= 0:
            zmax = 1

    ticksuffix = (
        "%"
        if config["format"] == "percent"
        else None
    )

    fig = _create_maplibre_choropleth(
        gdf=gdf,
        geojson=geojson,
        z_column="_map_value",
        customdata_columns=custom_columns,
        hovertemplate=hovertemplate,
        height=height,
        colorscale=CONTINUOUS_COLORSCALE,
        showscale=True,
        colorbar_title=config[
            "colorbar"
        ],
        ticksuffix=ticksuffix,
        zmin=zmin,
        zmax=zmax,
    )

    return fig


# ============================================================
# NATIONAL LEADING-RECOMMENDATION MAP
# ============================================================

def create_national_recommendation_map(
    map_data,
    unit_column: str = DEFAULT_UNIT_COLUMN,
    height: int = 620,
) -> go.Figure:
    """
    Create a categorical national map showing the strongest
    current recommendation in each analysis unit.
    """

    if map_data is None or len(map_data) == 0:
        return _empty_figure(
            "No national recommendation map data available.",
            height=height,
        )

    try:
        _validate_geodataframe(
            map_data,
            unit_column=unit_column,
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    gdf = map_data.copy()

    recommendation_column = (
        _first_existing_column(
            gdf.columns,
            [
                "leading_recommendation",
                "recommendation_label",
                "recommendation",
            ],
        )
    )

    if recommendation_column is None:
        return _empty_figure(
            "Leading recommendation field is unavailable.",
            height=height,
        )

    gdf["map_recommendation"] = (
        gdf[recommendation_column]
        .map(_standardise_recommendation)
        .fillna("No Assessment")
    )

    category_order = [
        "Prioritize",
        "Conditional Priority",
        "Investigate Further",
        "Monitor",
        "No Current Signal",
        "No Assessment",
    ]

    category_codes = {
        category: index
        for index, category
        in enumerate(category_order)
    }

    gdf["_recommendation_code"] = (
        gdf["map_recommendation"]
        .map(category_codes)
        .fillna(
            len(category_order) - 1
        )
        .astype(int)
    )

    leading_investment_column = (
        _first_existing_column(
            gdf.columns,
            [
                "leading_investment",
                "investment_name",
            ],
        )
    )

    if leading_investment_column is not None:

        gdf["leading_investment_display"] = (
            gdf[leading_investment_column]
            .fillna(
                "No assessment available"
            )
        )

    else:

        gdf["leading_investment_display"] = (
            "No assessment available"
        )

    confidence_column = (
        _first_existing_column(
            gdf.columns,
            [
                "leading_confidence_pct",
                "maximum_confidence_pct",
                "mean_confidence_pct",
            ],
        )
    )

    if confidence_column is not None:

        gdf[
            "leading_confidence_display"
        ] = (
            _ensure_percentage(
                gdf[confidence_column]
            )
            .map(_format_confidence)
        )

    else:

        gdf[
            "leading_confidence_display"
        ] = "Not available"

    for column in [
        "active_signals",
        "conditional_priorities",
        "investigate_further",
        "monitor_signals",
    ]:

        if column not in gdf.columns:
            gdf[column] = 0

        gdf[column] = (
            pd.to_numeric(
                gdf[column],
                errors="coerce",
            )
            .fillna(0)
            .astype(int)
        )

    try:
        gdf, geojson = (
            _prepare_geojson_frame(
                gdf
            )
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    colorscale = (
        _build_discrete_colorscale(
            category_order,
            RECOMMENDATION_COLORS,
        )
    )

    custom_columns = [
        unit_column,
        "map_recommendation",
        "leading_investment_display",
        "leading_confidence_display",
        "active_signals",
        "conditional_priorities",
        "investigate_further",
        "monitor_signals",
    ]

    hovertemplate = (
        "<b>%{customdata[0]}</b>"
        "<br>Leading Recommendation: %{customdata[1]}"
        "<br>Leading Investment: %{customdata[2]}"
        "<br>Confidence: %{customdata[3]}"
        "<br>Active Signals: %{customdata[4]}"
        "<br>Conditional Priorities: %{customdata[5]}"
        "<br>Investigate Further: %{customdata[6]}"
        "<br>Monitor: %{customdata[7]}"
        "<extra></extra>"
    )

    fig = _create_maplibre_choropleth(
        gdf=gdf,
        geojson=geojson,
        z_column="_recommendation_code",
        customdata_columns=custom_columns,
        hovertemplate=hovertemplate,
        height=height,
        colorscale=colorscale,
        showscale=False,
        zmin=0,
        zmax=max(
            len(category_order) - 1,
            1,
        ),
    )

    return fig


# ============================================================
# INVESTMENT-FAMILY MAP DATA
# ============================================================

def build_investment_map_data(
    recommendations: pd.DataFrame,
    investment_id: Optional[str] = None,
    investment_name: Optional[str] = None,
    unit_column: str = DEFAULT_UNIT_COLUMN,
) -> pd.DataFrame:
    """
    Build one analysis-unit record for a selected investment
    family.

    This performs filtering only. No recommendation logic is
    applied.
    """

    if (
        recommendations is None
        or recommendations.empty
    ):
        return pd.DataFrame()

    if (
        investment_id is None
        and investment_name is None
    ):
        raise ValueError(
            "Either investment_id or investment_name "
            "must be supplied."
        )

    df = recommendations.copy()

    if investment_id is not None:

        if "investment_id" not in df.columns:
            raise ValueError(
                "Recommendation data do not contain "
                "'investment_id'."
            )

        df = df[
            df["investment_id"]
            == investment_id
        ].copy()

    elif investment_name is not None:

        if "investment_name" not in df.columns:
            raise ValueError(
                "Recommendation data do not contain "
                "'investment_name'."
            )

        df = df[
            df["investment_name"]
            == investment_name
        ].copy()

    if df.empty:
        return df

    if unit_column not in df.columns:
        raise ValueError(
            f"Recommendation data do not contain "
            f"'{unit_column}'."
        )

    if df[unit_column].duplicated().any():

        duplicates = (
            df.loc[
                df[unit_column].duplicated(
                    keep=False
                ),
                unit_column,
            ]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            "Investment-family map data contain "
            "duplicate analysis units: "
            f"{duplicates}"
        )

    return df


# ============================================================
# INVESTMENT-FAMILY RECOMMENDATION MAP
# ============================================================

def create_investment_recommendation_map(
    map_data,
    recommendations: pd.DataFrame,
    investment_id: Optional[str] = None,
    investment_name: Optional[str] = None,
    unit_column: str = DEFAULT_UNIT_COLUMN,
    height: int = 620,
) -> go.Figure:
    """
    Map recommendation status for one investment family across
    all analysis units.

    Geography is supplied through the already prepared
    GeoDataFrame returned by:

        app.services.data_service.get_unit_map_data()

    This deliberately follows the same geographic rendering path
    used by the working National Investment Intelligence map.

    No recommendation logic is performed here.
    """

    # --------------------------------------------------------
    # Validate prepared geographic data
    # --------------------------------------------------------

    if map_data is None or len(map_data) == 0:
        return _empty_figure(
            "No geographic data are available.",
            height=height,
        )

    try:
        _validate_geodataframe(
            map_data,
            unit_column=unit_column,
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    # --------------------------------------------------------
    # Filter recommendation records to selected investment
    # --------------------------------------------------------

    try:
        df = build_investment_map_data(
            recommendations=recommendations,
            investment_id=investment_id,
            investment_name=investment_name,
            unit_column=unit_column,
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    if df.empty:
        return _empty_figure(
            "No recommendation records are available for the "
            "selected investment.",
            height=height,
        )

    # --------------------------------------------------------
    # Identify recommendation column
    # --------------------------------------------------------

    recommendation_column = _get_recommendation_column(
        df
    )

    if recommendation_column is None:
        return _empty_figure(
            "Recommendation field is unavailable.",
            height=height,
        )

    # --------------------------------------------------------
    # Prepare recommendation display
    # --------------------------------------------------------

    df = df.copy()

    df["map_recommendation"] = (
        df[recommendation_column]
        .map(_standardise_recommendation)
        .fillna(NO_SIGNAL_LABEL)
    )

    # --------------------------------------------------------
    # Prepare confidence
    # --------------------------------------------------------

    confidence_column = _get_confidence_column(
        df
    )

    if confidence_column is not None:

        df["_confidence_pct"] = _ensure_percentage(
            df[confidence_column]
        )

        df["confidence_display"] = (
            df["_confidence_pct"]
            .map(_format_confidence)
        )

    else:

        df["confidence_display"] = "Not available"

    # --------------------------------------------------------
    # Prepare optional decision fields
    # --------------------------------------------------------

    if "highest_constraint_severity" not in df.columns:
        df["highest_constraint_severity"] = "Not available"

    df["highest_constraint_severity"] = (
        df["highest_constraint_severity"]
        .fillna("Not available")
        .astype(str)
    )

    if "opportunity_status" not in df.columns:
        df["opportunity_status"] = "Not available"

    df["opportunity_status"] = (
        df["opportunity_status"]
        .fillna("Not available")
        .astype(str)
    )

    # --------------------------------------------------------
    # Prepare matching keys
    #
    # IMPORTANT:
    # map_data already contains geometry. We do NOT load or
    # reconstruct boundaries here.
    # --------------------------------------------------------

    geography = map_data.copy()

    geography[unit_column] = (
        geography[unit_column]
        .astype(str)
        .str.strip()
    )

    geography["_investment_map_key"] = (
        geography[unit_column]
        .map(_normalise_unit_name)
    )

    df[unit_column] = (
        df[unit_column]
        .astype(str)
        .str.strip()
    )

    df["_investment_map_key"] = (
        df[unit_column]
        .map(_normalise_unit_name)
    )

    # --------------------------------------------------------
    # Validate selected investment records
    # --------------------------------------------------------

    if df["_investment_map_key"].duplicated().any():

        duplicates = (
            df.loc[
                df["_investment_map_key"].duplicated(
                    keep=False
                ),
                unit_column,
            ]
            .drop_duplicates()
            .tolist()
        )

        return _empty_figure(
            "Selected investment contains duplicate analysis "
            f"units: {duplicates}",
            height=height,
        )

    # --------------------------------------------------------
    # Keep only investment-specific fields required for map
    #
    # This prevents collisions with similarly named columns
    # already present in get_unit_map_data().
    # --------------------------------------------------------

    investment_fields = [
        "_investment_map_key",
        "map_recommendation",
        "confidence_display",
        "highest_constraint_severity",
        "opportunity_status",
    ]

    investment_attributes = df[
        investment_fields
    ].copy()

    # --------------------------------------------------------
    # Join selected investment onto working national geography
    # --------------------------------------------------------

    gdf = geography.merge(
        investment_attributes,
        on="_investment_map_key",
        how="left",
        validate="one_to_one",
    )

    # --------------------------------------------------------
    # Every geographic unit remains visible
    # --------------------------------------------------------

    gdf["map_recommendation"] = (
        gdf["map_recommendation"]
        .fillna("No Assessment")
    )

    gdf["confidence_display"] = (
        gdf["confidence_display"]
        .fillna("Not available")
    )

    gdf["highest_constraint_severity"] = (
        gdf["highest_constraint_severity"]
        .fillna("Not available")
    )

    gdf["opportunity_status"] = (
        gdf["opportunity_status"]
        .fillna("Not available")
    )

    # --------------------------------------------------------
    # Recommendation category coding
    # --------------------------------------------------------

    category_order = [
        "Prioritize",
        "Conditional Priority",
        "Investigate Further",
        "Monitor",
        "No Current Signal",
        "No Assessment",
    ]

    category_codes = {
        category: index
        for index, category in enumerate(category_order)
    }

    gdf["_recommendation_code"] = (
        gdf["map_recommendation"]
        .map(category_codes)
        .fillna(
            category_codes["No Assessment"]
        )
        .astype(int)
    )

    # --------------------------------------------------------
    # Prepare GeoJSON using same working path as National map
    # --------------------------------------------------------

    try:
        gdf, geojson = _prepare_geojson_frame(
            gdf
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    # --------------------------------------------------------
    # Categorical colours
    # --------------------------------------------------------

    colorscale = _build_discrete_colorscale(
        category_order,
        RECOMMENDATION_COLORS,
    )

    # --------------------------------------------------------
    # Hover content
    # --------------------------------------------------------

    custom_columns = [
        unit_column,
        "map_recommendation",
        "confidence_display",
        "highest_constraint_severity",
        "opportunity_status",
    ]

    hovertemplate = (
        "<b>%{customdata[0]}</b>"
        "<br>Recommendation: %{customdata[1]}"
        "<br>Confidence: %{customdata[2]}"
        "<br>Constraint Severity: %{customdata[3]}"
        "<br>Opportunity Status: %{customdata[4]}"
        "<extra></extra>"
    )

    # --------------------------------------------------------
    # Render through the same MapLibre choropleth helper
    # already proven on the National page
    # --------------------------------------------------------

    fig = _create_maplibre_choropleth(
        gdf=gdf,
        geojson=geojson,
        z_column="_recommendation_code",
        customdata_columns=custom_columns,
        hovertemplate=hovertemplate,
        height=height,
        colorscale=colorscale,
        showscale=False,
        zmin=0,
        zmax=max(
            len(category_order) - 1,
            1,
        ),
        zoom_adjust=0.65,
    )

    legend_categories = [
        category
        for category in category_order
        if (
            category != "No Assessment"
            or (
                gdf["map_recommendation"]
                == "No Assessment"
            ).any()
        )
    ]

    fig = _add_categorical_map_legend(
        fig=fig,
        categories=legend_categories,
        colour_mapping=RECOMMENDATION_COLORS,
        title="Recommendation Status",
    )

    return fig


# ============================================================
# INVESTMENT CONFIDENCE MAP
# ============================================================

def create_investment_confidence_map(
    map_data,
    recommendations: pd.DataFrame,
    investment_id: Optional[str] = None,
    investment_name: Optional[str] = None,
    unit_column: str = DEFAULT_UNIT_COLUMN,
    active_only: bool = False,
    height: int = 620,
) -> go.Figure:
    """
    Map evidentiary confidence for one investment family.

    Geography is supplied through the same prepared GeoDataFrame
    used by the working National map.

    Confidence remains analytically separate from recommendation
    status and implementation constraints.
    """

    # --------------------------------------------------------
    # Validate geography
    # --------------------------------------------------------

    if map_data is None or len(map_data) == 0:
        return _empty_figure(
            "No geographic data are available.",
            height=height,
        )

    try:
        _validate_geodataframe(
            map_data,
            unit_column=unit_column,
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    # --------------------------------------------------------
    # Selected investment records
    # --------------------------------------------------------

    try:
        df = build_investment_map_data(
            recommendations=recommendations,
            investment_id=investment_id,
            investment_name=investment_name,
            unit_column=unit_column,
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    if df.empty:
        return _empty_figure(
            "No records are available for the selected investment.",
            height=height,
        )

    df = df.copy()

    # --------------------------------------------------------
    # Recommendation display
    # --------------------------------------------------------

    recommendation_column = _get_recommendation_column(
        df
    )

    if recommendation_column is not None:

        df["recommendation_display"] = (
            df[recommendation_column]
            .map(_standardise_recommendation)
        )

    else:

        df["recommendation_display"] = "Not available"

    # --------------------------------------------------------
    # Optionally restrict analytical confidence values to
    # active recommendations.
    #
    # Geography will still remain visible after the join.
    # --------------------------------------------------------

    if active_only and recommendation_column is not None:

        active_mask = (
            df["recommendation_display"]
            .isin(ACTIVE_RECOMMENDATIONS)
        )

        df.loc[
            ~active_mask,
            "recommendation_display",
        ] = NO_SIGNAL_LABEL

    else:

        active_mask = pd.Series(
            True,
            index=df.index,
        )

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    confidence_column = _get_confidence_column(
        df
    )

    if confidence_column is None:
        return _empty_figure(
            "Confidence data are unavailable.",
            height=height,
        )

    df["map_confidence"] = _ensure_percentage(
        df[confidence_column]
    )

    if active_only:
        df.loc[
            ~active_mask,
            "map_confidence",
        ] = pd.NA

    df["confidence_display"] = (
        df["map_confidence"]
        .map(_format_confidence)
    )

    # --------------------------------------------------------
    # Constraint display
    # --------------------------------------------------------

    if "highest_constraint_severity" not in df.columns:
        df["highest_constraint_severity"] = "Not available"

    df["highest_constraint_severity"] = (
        df["highest_constraint_severity"]
        .fillna("Not available")
        .astype(str)
    )

    # --------------------------------------------------------
    # Matching keys
    # --------------------------------------------------------

    geography = map_data.copy()

    geography[unit_column] = (
        geography[unit_column]
        .astype(str)
        .str.strip()
    )

    geography["_investment_map_key"] = (
        geography[unit_column]
        .map(_normalise_unit_name)
    )

    df[unit_column] = (
        df[unit_column]
        .astype(str)
        .str.strip()
    )

    df["_investment_map_key"] = (
        df[unit_column]
        .map(_normalise_unit_name)
    )

    if df["_investment_map_key"].duplicated().any():

        duplicates = (
            df.loc[
                df["_investment_map_key"].duplicated(
                    keep=False
                ),
                unit_column,
            ]
            .drop_duplicates()
            .tolist()
        )

        return _empty_figure(
            "Selected investment contains duplicate analysis "
            f"units: {duplicates}",
            height=height,
        )

    # --------------------------------------------------------
    # Selected investment attributes only
    # --------------------------------------------------------

    investment_attributes = df[
        [
            "_investment_map_key",
            "map_confidence",
            "confidence_display",
            "recommendation_display",
            "highest_constraint_severity",
        ]
    ].copy()

    # --------------------------------------------------------
    # Join onto prepared national geography
    # --------------------------------------------------------

    gdf = geography.merge(
        investment_attributes,
        on="_investment_map_key",
        how="left",
        validate="one_to_one",
    )

    gdf["map_confidence"] = pd.to_numeric(
        gdf["map_confidence"],
        errors="coerce",
    )

    gdf["confidence_display"] = (
        gdf["confidence_display"]
        .fillna("Not available")
    )

    gdf["recommendation_display"] = (
        gdf["recommendation_display"]
        .fillna("No Assessment")
    )

    gdf["highest_constraint_severity"] = (
        gdf["highest_constraint_severity"]
        .fillna("Not available")
    )

    # --------------------------------------------------------
    # Prepare GeoJSON
    # --------------------------------------------------------

    try:
        gdf, geojson = _prepare_geojson_frame(
            gdf
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    custom_columns = [
        unit_column,
        "confidence_display",
        "recommendation_display",
        "highest_constraint_severity",
    ]

    hovertemplate = (
        "<b>%{customdata[0]}</b>"
        "<br>Confidence: %{customdata[1]}"
        "<br>Recommendation: %{customdata[2]}"
        "<br>Constraint Severity: %{customdata[3]}"
        "<extra></extra>"
    )

    fig = _create_maplibre_choropleth(
        gdf=gdf,
        geojson=geojson,
        z_column="map_confidence",
        customdata_columns=custom_columns,
        hovertemplate=hovertemplate,
        height=height,
        colorscale=CONTINUOUS_COLORSCALE,
        showscale=True,
        colorbar_title="Confidence",
        ticksuffix="%",
        zmin=0,
        zmax=100,
        zoom_adjust=0.65,
    )

    return fig


# ============================================================
# UNIT HIGHLIGHT MAP
# ============================================================

def create_unit_location_map(
    boundaries,
    selected_unit: str,
    unit_column: str = DEFAULT_UNIT_COLUMN,
    boundary_unit_column: Optional[str] = None,
    height: int = 420,
) -> go.Figure:
    """
    Create a locator map highlighting one analysis unit.

    Intended for the Unit Decision Profile.
    """

    if not selected_unit:
        return _empty_figure(
            "No analysis unit selected.",
            height=height,
        )

    try:
        gdf = prepare_boundaries(
            boundaries=boundaries,
            boundary_unit_column=(
                boundary_unit_column
            ),
            output_unit_column=(
                unit_column
            ),
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    selected_key = (
        _normalise_unit_name(
            selected_unit
        )
    )

    gdf["selected_unit"] = (
        gdf["_unit_match_key"]
        == selected_key
    )

    if not gdf["selected_unit"].any():
        return _empty_figure(
            f"Geometry not found for {selected_unit}.",
            height=height,
        )

    gdf["_selection_code"] = (
        gdf["selected_unit"]
        .astype(int)
    )

    try:
        gdf, geojson = (
            _prepare_geojson_frame(
                gdf
            )
        )
    except ValueError as exc:
        return _empty_figure(
            str(exc),
            height=height,
        )

    selection_categories = [
        "Other Unit",
        "Selected Unit",
    ]

    selection_colours = {
        "Other Unit": (
            UNIT_SELECTION_COLORS[0]
        ),
        "Selected Unit": (
            UNIT_SELECTION_COLORS[1]
        ),
    }

    colorscale = (
        _build_discrete_colorscale(
            selection_categories,
            selection_colours,
        )
    )

    custom_columns = [
        unit_column,
    ]

    hovertemplate = (
        "<b>%{customdata[0]}</b>"
        "<extra></extra>"
    )

    fig = _create_maplibre_choropleth(
        gdf=gdf,
        geojson=geojson,
        z_column="_selection_code",
        customdata_columns=custom_columns,
        hovertemplate=hovertemplate,
        height=height,
        colorscale=colorscale,
        showscale=False,
        zmin=0,
        zmax=1,
    )

    # --------------------------------------------------------
    # Zoom specifically to selected unit while preserving
    # surrounding national context.
    # --------------------------------------------------------

    selected_gdf = gdf[
        gdf["selected_unit"]
    ].copy()

    if not selected_gdf.empty:

        selected_center = (
            _calculate_map_center(
                selected_gdf
            )
        )

        selected_zoom = (
            _calculate_map_zoom(
                selected_gdf
            )
        )

        # Avoid zooming excessively into very small units.
        selected_zoom = min(
            selected_zoom,
            7.5,
        )

        fig.update_layout(
            map=dict(
                style="carto-darkmatter",
                center=selected_center,
                zoom=selected_zoom,
            )
        )

    return fig

# ============================================================
# EVIDENCE-STATE MAP
# ============================================================

EVIDENCE_STATE_COLORS = {
    # Neutral / unavailable
    "No Evidence": "#6b7280",
    "Not Available": "#6b7280",
    "No Assessment": "#6b7280",

    # Broadly favourable / normal
    "Near Normal": "#2ca25f",
    "Normal": "#2ca25f",
    "No Clear Water Stress": "#2ca25f",
    "No Clear Vegetation Stress": "#2ca25f",
    "No Clear Security Concern": "#2ca25f",

    # Watch / emerging
    "Emerging or Isolated Water Stress": "#f0ad4e",
    "Emerging or Isolated Vegetation Stress": "#f0ad4e",
    "Emerging Security Concern": "#f0ad4e",

    # Persistent / material concern
    "Persistent Single Signal Water Stress": "#d95f0e",
    "Persistent Water Stress": "#d95f0e",
    "Persistent Vegetation Stress": "#d95f0e",
    "Persistent Security Concern": "#d95f0e",

    # Strong concern
    "Multiple Signals Water Stress": "#a50f15",
    "Multiple Signals Vegetation Stress": "#a50f15",
    "Severe Security Concern": "#a50f15",
}


def _normalise_evidence_state(
    value: object,
) -> str:
    """
    Convert an evidence-state value into safe display text.

    Evidence states are intentionally preserved as descriptive
    analytical interpretations. This function does not create
    or modify evidence classifications.
    """

    if value is None:
        return "No Evidence"

    try:
        if pd.isna(value):
            return "No Evidence"
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return "No Evidence"

    return text


def _evidence_state_colour(
    state: str,
) -> str:
    """
    Return a display colour for an interpreted evidence state.

    Exact known states are used first. A lightweight text-based
    fallback is used only for presentation so newly introduced
    descriptive states can still be displayed without changing
    analytical classifications.
    """

    if state in EVIDENCE_STATE_COLORS:
        return EVIDENCE_STATE_COLORS[state]

    text = str(state).strip().lower()

    # --------------------------------------------------------
    # Missing / unavailable
    # --------------------------------------------------------

    if (
        "no evidence" in text
        or "not available" in text
        or "no assessment" in text
        or "unavailable" in text
    ):
        return "#6b7280"

    # --------------------------------------------------------
    # Strong / multiple / severe concern
    # --------------------------------------------------------

    if (
        "severe" in text
        or "critical" in text
        or "multiple signal" in text
        or "strong concern" in text
    ):
        return "#a50f15"

    # --------------------------------------------------------
    # Persistent concern
    # --------------------------------------------------------

    if (
        "persistent" in text
        or "high stress" in text
        or "material concern" in text
    ):
        return "#d95f0e"

    # --------------------------------------------------------
    # Emerging / isolated / watch
    # --------------------------------------------------------

    if (
        "emerging" in text
        or "isolated" in text
        or "watch" in text
        or "moderate concern" in text
    ):
        return "#f0ad4e"

    # --------------------------------------------------------
    # Normal / favourable / no clear concern
    # --------------------------------------------------------

    if (
        "near normal" in text
        or text == "normal"
        or "no clear" in text
        or "favourable" in text
        or "favorable" in text
        or "adequate" in text
    ):
        return "#2ca25f"

    # --------------------------------------------------------
    # Default descriptive evidence state
    # --------------------------------------------------------

    return "#5dade2"


def create_evidence_state_map(
    map_data,
    state_column: str = "interpreted_state",
    unit_column: str = DEFAULT_UNIT_COLUMN,
    dimension_column: Optional[str] = None,
    indicator_column: Optional[str] = None,
    current_value_column: Optional[str] = None,
    current_condition_column: Optional[str] = None,
    observation_date_column: Optional[str] = None,
    source_column: Optional[str] = None,
    height: int = 620,
) -> go.Figure:
    """
    Create a categorical evidence-state map across analysis units.

    Purpose
    -------
    This map visualizes evidence interpretations that have already
    been produced by the AgriIntel evidence pipeline.

    It does NOT:
    - calculate a new evidence score,
    - calculate an investment score,
    - create recommendations,
    - aggregate evidence into suitability.

    Expected input
    --------------
    A prepared GeoDataFrame containing one record per analysis
    unit, geometry, and an interpreted evidence-state field.

    The function deliberately uses the same MapLibre / GeoJSON
    rendering path as the working National Intelligence and
    Investment Explorer maps.
    """

    # --------------------------------------------------------
    # Validate geographic input
    # --------------------------------------------------------

    if map_data is None or len(map_data) == 0:

        return _empty_figure(
            "No geographic evidence data are available.",
            height=height,
        )

    try:

        _validate_geodataframe(
            map_data,
            unit_column=unit_column,
        )

    except ValueError as exc:

        return _empty_figure(
            str(exc),
            height=height,
        )

    gdf = map_data.copy()

    # --------------------------------------------------------
    # Detect evidence-state column if requested field differs
    # --------------------------------------------------------

    if state_column not in gdf.columns:

        alternative = _first_existing_column(
            gdf.columns,
            [
                "interpreted_state",
                "evidence_state",
                "current_state",
                "state",
                "interpretation",
            ],
        )

        if alternative is None:

            return _empty_figure(
                "Interpreted evidence-state field is unavailable.",
                height=height,
            )

        state_column = alternative

    # --------------------------------------------------------
    # Standardise display state
    # --------------------------------------------------------

    gdf["_evidence_state_display"] = (
        gdf[state_column]
        .map(_normalise_evidence_state)
    )

    # --------------------------------------------------------
    # Preserve category order as encountered in data
    # --------------------------------------------------------

    categories = list(
        dict.fromkeys(
            gdf["_evidence_state_display"]
            .astype(str)
            .tolist()
        )
    )

    if not categories:

        return _empty_figure(
            "No interpreted evidence states are available.",
            height=height,
        )

    # --------------------------------------------------------
    # Create categorical codes
    # --------------------------------------------------------

    category_codes = {
        category: index
        for index, category
        in enumerate(categories)
    }

    gdf["_evidence_state_code"] = (
        gdf["_evidence_state_display"]
        .map(category_codes)
        .astype(int)
    )

    # --------------------------------------------------------
    # Build colours from actual evidence states
    # --------------------------------------------------------

    colour_mapping = {
        category: _evidence_state_colour(category)
        for category in categories
    }

    colorscale = _build_discrete_colorscale(
        categories,
        colour_mapping,
    )

    # --------------------------------------------------------
    # Detect optional hover fields
    # --------------------------------------------------------

    if dimension_column is None:

        dimension_column = _first_existing_column(
            gdf.columns,
            [
                "evidence_dimension",
                "dimension",
                "dimension_name",
            ],
        )

    if indicator_column is None:

        indicator_column = _first_existing_column(
            gdf.columns,
            [
                "indicator_name",
                "indicator",
                "evidence_indicator",
            ],
        )

    if current_value_column is None:

        current_value_column = _first_existing_column(
            gdf.columns,
            [
                "current_value",
                "latest_value",
                "value",
            ],
        )

    if current_condition_column is None:

        current_condition_column = _first_existing_column(
            gdf.columns,
            [
                "current_condition",
                "condition",
                "condition_label",
            ],
        )

    if observation_date_column is None:

        observation_date_column = _first_existing_column(
            gdf.columns,
            [
                "observation_date",
                "latest_date",
                "date",
                "snapshot_date",
            ],
        )

    if source_column is None:

        source_column = _first_existing_column(
            gdf.columns,
            [
                "source",
                "data_source",
                "source_name",
            ],
        )

    # --------------------------------------------------------
    # Create display-safe optional fields
    # --------------------------------------------------------

    def _display_series(
        column: Optional[str],
        default: str = "Not available",
    ) -> pd.Series:

        if (
            column is None
            or column not in gdf.columns
        ):

            return pd.Series(
                [default] * len(gdf),
                index=gdf.index,
            )

        values = gdf[column].copy()

        return (
            values
            .where(
                values.notna(),
                default,
            )
            .astype(str)
        )

    gdf["_map_dimension"] = (
        _display_series(
            dimension_column
        )
    )

    gdf["_map_indicator"] = (
        _display_series(
            indicator_column
        )
    )

    gdf["_map_current_value"] = (
        _display_series(
            current_value_column
        )
    )

    gdf["_map_current_condition"] = (
        _display_series(
            current_condition_column
        )
    )

    gdf["_map_observation_date"] = (
        _display_series(
            observation_date_column
        )
    )

    gdf["_map_source"] = (
        _display_series(
            source_column
        )
    )

    # --------------------------------------------------------
    # Prepare GeoJSON
    #
    # IMPORTANT:
    # This is the same path used by the working national and
    # investment maps.
    # --------------------------------------------------------

    try:

        gdf, geojson = _prepare_geojson_frame(
            gdf
        )

    except ValueError as exc:

        return _empty_figure(
            str(exc),
            height=height,
        )

    # --------------------------------------------------------
    # Hover content
    # --------------------------------------------------------

    custom_columns = [
        unit_column,
        "_evidence_state_display",
        "_map_dimension",
        "_map_indicator",
        "_map_current_value",
        "_map_current_condition",
        "_map_observation_date",
        "_map_source",
    ]

    hovertemplate = (
        "<b>%{customdata[0]}</b>"
        "<br>Evidence State: %{customdata[1]}"
        "<br>Dimension: %{customdata[2]}"
        "<br>Indicator: %{customdata[3]}"
        "<br>Current Value: %{customdata[4]}"
        "<br>Current Condition: %{customdata[5]}"
        "<br>Observation Date: %{customdata[6]}"
        "<br>Source: %{customdata[7]}"
        "<extra></extra>"
    )

    # --------------------------------------------------------
    # Render with shared MapLibre choropleth engine
    # --------------------------------------------------------

    fig = _create_maplibre_choropleth(
        gdf=gdf,
        geojson=geojson,
        z_column="_evidence_state_code",
        customdata_columns=custom_columns,
        hovertemplate=hovertemplate,
        height=height,
        colorscale=colorscale,
        showscale=False,
        zmin=0,
        zmax=max(
            len(categories) - 1,
            1,
        ),
        zoom_adjust=0.65,
    )

    # --------------------------------------------------------
    # Add readable categorical legend
    # --------------------------------------------------------

    fig = _add_categorical_map_legend(
        fig=fig,
        categories=categories,
        colour_mapping=colour_mapping,
        title="Evidence State",
    )

    return fig

# ============================================================
# MAP VALIDATION
# ============================================================

def validate_map_coverage(
    boundaries,
    recommendations: pd.DataFrame,
    unit_column: str = DEFAULT_UNIT_COLUMN,
    boundary_unit_column: Optional[str] = None,
) -> dict:
    """
    Compare analysis-unit names between analytical data and
    geographic boundaries.

    Returns
    -------
    dict
        Coverage diagnostics suitable for debugging or
        application validation.
    """

    if (
        recommendations is None
        or recommendations.empty
    ):
        return {
            "boundary_units": 0,
            "data_units": 0,
            "matched_units": 0,
            "missing_geometry": [],
            "geometry_without_data": [],
        }

    gdf = prepare_boundaries(
        boundaries=boundaries,
        boundary_unit_column=(
            boundary_unit_column
        ),
        output_unit_column=(
            unit_column
        ),
    )

    if unit_column not in recommendations.columns:
        raise ValueError(
            f"Recommendation data do not contain "
            f"'{unit_column}'."
        )

    data_units = (
        recommendations[
            [unit_column]
        ]
        .drop_duplicates()
        .copy()
    )

    data_units["_unit_match_key"] = (
        data_units[unit_column]
        .map(_normalise_unit_name)
    )

    boundary_keys = set(
        gdf["_unit_match_key"]
    )

    data_keys = set(
        data_units["_unit_match_key"]
    )

    missing_geometry_keys = (
        data_keys - boundary_keys
    )

    geometry_without_data_keys = (
        boundary_keys - data_keys
    )

    missing_geometry = (
        data_units[
            data_units[
                "_unit_match_key"
            ].isin(
                missing_geometry_keys
            )
        ][unit_column]
        .tolist()
    )

    geometry_without_data = (
        gdf[
            gdf[
                "_unit_match_key"
            ].isin(
                geometry_without_data_keys
            )
        ][unit_column]
        .tolist()
    )

    return {
        "boundary_units":
            len(boundary_keys),
        "data_units":
            len(data_keys),
        "matched_units":
            len(
                boundary_keys.intersection(
                    data_keys
                )
            ),
        "missing_geometry":
            sorted(
                missing_geometry
            ),
        "geometry_without_data":
            sorted(
                geometry_without_data
            ),
    }