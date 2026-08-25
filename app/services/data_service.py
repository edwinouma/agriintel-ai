"""
AgriIntel AI
============

Application data service.

This module provides the interface between the Streamlit
application and AgriIntel analytical outputs.

Responsibilities
----------------
1. Resolve project data paths.
2. Load AgriIntel processed outputs.
3. Load administrative boundary data.
4. Normalize JSON structures into tabular records.
5. Cache application datasets.
6. Expose technical evidence-review data.
7. Expose national, administrative-unit and investment views.
8. Expose geospatial analysis-unit views for dashboard maps.
9. Validate the minimum application data structure.
10. Keep file-system access out of dashboard page modules.

Important
---------
This module MUST NOT implement investment reasoning.

Opportunity detection, constraint assessment, confidence
estimation and recommendation logic belong under:

    src/reasoning/

The application service only exposes those outputs to the UI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json

import geopandas as gpd
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

SERVICE_DIR = Path(__file__).resolve().parent
APP_DIR = SERVICE_DIR.parent
PROJECT_ROOT = APP_DIR.parent

CONFIG_DIR = PROJECT_ROOT / "config"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURE_DIR = DATA_DIR / "features"

BOUNDARY_DIR = RAW_DIR / "boundaries"


# ============================================================
# DEFAULT APPLICATION CONTEXT
# ============================================================

DEFAULT_COUNTRY = "kenya"
DEFAULT_ISO3 = "KEN"

DEFAULT_UNIT_FIELD = "adm1_name"
DEFAULT_UNIT_LABEL = "Unit"
DEFAULT_UNIT_LABEL_PLURAL = "Units"


# ============================================================
# COUNTRY BOUNDARY CONFIGURATION
# ============================================================

BOUNDARY_PATHS: dict[str, Path] = {
    "kenya": BOUNDARY_DIR / "ken_adm1_raw.geojson",
}


BOUNDARY_UNIT_FIELDS: dict[str, tuple[str, ...]] = {
    "kenya": (
        "adm1_name",
        "ADM1_EN",
        "ADM1_NAME",
        "shapeName",
        "name",
        "NAME_1",
        "admin1Name",
    ),
}


# ============================================================
# PROCESSED OUTPUT PATHS
# ============================================================

EVIDENCE_DIR = PROCESSED_DIR / "evidence"
OPPORTUNITY_DIR = PROCESSED_DIR / "opportunities"
CONSTRAINT_DIR = PROCESSED_DIR / "constraints"
CONFIDENCE_DIR = PROCESSED_DIR / "confidence"
RECOMMENDATION_DIR = PROCESSED_DIR / "recommendations"
DECISION_SUMMARY_DIR = PROCESSED_DIR / "decision_summaries"


# ============================================================
# COUNTRY FILE RESOLUTION
# ============================================================

def _country_slug(country: str) -> str:
    """
    Convert a country name into the filename convention used
    by AgriIntel processed outputs.
    """

    return (
        str(country)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


def get_output_paths(
    country: str = DEFAULT_COUNTRY,
) -> dict[str, Path]:
    """
    Return processed-output paths for a country.
    """

    slug = _country_slug(country)

    return {
        "evidence_features":
            FEATURE_DIR
            / f"{slug}_county_current_evidence.xlsx",

        "evidence_profiles":
            EVIDENCE_DIR
            / f"{slug}_current_evidence_profiles.json",

        "evidence_interpreted":
            EVIDENCE_DIR
            / f"{slug}_current_evidence_interpreted.xlsx",

        "evidence_long":
            EVIDENCE_DIR
            / f"{slug}_current_evidence_long.xlsx",

        "opportunities":
            OPPORTUNITY_DIR
            / f"{slug}_investment_opportunities.json",

        "opportunities_excel":
            OPPORTUNITY_DIR
            / f"{slug}_investment_opportunities.xlsx",

        "constraints":
            CONSTRAINT_DIR
            / f"{slug}_investment_constraints.json",

        "constraints_excel":
            CONSTRAINT_DIR
            / f"{slug}_investment_constraints.xlsx",

        "confidence":
            CONFIDENCE_DIR
            / f"{slug}_investment_confidence.json",

        "confidence_excel":
            CONFIDENCE_DIR
            / f"{slug}_investment_confidence.xlsx",

        "recommendations":
            RECOMMENDATION_DIR
            / f"{slug}_investment_recommendations.json",

        "recommendations_excel":
            RECOMMENDATION_DIR
            / f"{slug}_investment_recommendations.xlsx",

        "decision_summary":
            DECISION_SUMMARY_DIR
            / f"{slug}_decision_summary.json",

        "county_decision_summary":
            DECISION_SUMMARY_DIR
            / f"{slug}_county_decision_summary.xlsx",

        "decision_summary_excel":
            DECISION_SUMMARY_DIR
            / f"{slug}_decision_summary.xlsx",
    }


# ============================================================
# BOUNDARY FILE RESOLUTION
# ============================================================

def get_boundary_path(
    country: str = DEFAULT_COUNTRY,
) -> Path:
    """
    Return the configured administrative-unit boundary file
    for a country.
    """

    slug = _country_slug(country)

    path = BOUNDARY_PATHS.get(slug)

    if path is None:
        raise KeyError(
            "No administrative boundary file has been "
            f"configured for country '{country}'."
        )

    return path


# ============================================================
# BASIC FILE LOADERS
# ============================================================

@st.cache_data(show_spinner=False)
def _load_json_file(path_string: str) -> Any:
    """
    Load a JSON file with Streamlit caching.
    """

    path = Path(path_string)

    if not path.exists():
        raise FileNotFoundError(
            f"AgriIntel data file not found:\n{path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


@st.cache_data(show_spinner=False)
def _load_excel_file(
    path_string: str,
    sheet_name: str | int = 0,
) -> pd.DataFrame:
    """
    Load an Excel worksheet with Streamlit caching.
    """

    path = Path(path_string)

    if not path.exists():
        raise FileNotFoundError(
            f"AgriIntel data file not found:\n{path}"
        )

    return pd.read_excel(
        path,
        sheet_name=sheet_name,
    )


@st.cache_data(show_spinner=False)
def _load_boundary_file(
    path_string: str,
) -> gpd.GeoDataFrame:
    """
    Load an administrative boundary file with Streamlit
    caching.
    """

    path = Path(path_string)

    if not path.exists():
        raise FileNotFoundError(
            f"AgriIntel boundary file not found:\n{path}"
        )

    gdf = gpd.read_file(path)

    if gdf.empty:
        raise ValueError(
            f"Boundary file contains no features:\n{path}"
        )

    if "geometry" not in gdf.columns:
        raise ValueError(
            f"Boundary file contains no geometry:\n{path}"
        )

    return gdf


# ============================================================
# JSON RECORD EXTRACTION
# ============================================================

def _extract_records(
    payload: Any,
    candidate_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    """
    Extract a list of records from an AgriIntel JSON payload.
    """

    if isinstance(payload, list):
        return [
            record
            for record in payload
            if isinstance(record, dict)
        ]

    if not isinstance(payload, dict):
        return []

    for key in candidate_keys:

        value = payload.get(key)

        if isinstance(value, list):
            return [
                record
                for record in value
                if isinstance(record, dict)
            ]

    return []


# ============================================================
# BOUNDARY FIELD DETECTION
# ============================================================

def _detect_boundary_unit_field(
    gdf: gpd.GeoDataFrame,
    country: str = DEFAULT_COUNTRY,
) -> str:
    """
    Detect the administrative-unit name field in a country's
    boundary dataset.
    """

    slug = _country_slug(country)

    candidate_fields = BOUNDARY_UNIT_FIELDS.get(
        slug,
        (),
    )

    for field in candidate_fields:

        if field in gdf.columns:
            return field

    raise KeyError(
        "Could not identify the administrative-unit name "
        f"field in the boundary dataset for '{country}'. "
        f"Available fields: {list(gdf.columns)}"
    )


# ============================================================
# ADMINISTRATIVE BOUNDARIES
# ============================================================

def get_boundaries(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> gpd.GeoDataFrame:
    """
    Return standardized administrative-unit boundaries.
    """

    path = get_boundary_path(country)

    gdf = _load_boundary_file(
        str(path)
    ).copy()

    source_unit_field = _detect_boundary_unit_field(
        gdf=gdf,
        country=country,
    )

    if source_unit_field != unit_field:

        if unit_field in gdf.columns:
            gdf = gdf.drop(
                columns=[unit_field]
            )

        gdf = gdf.rename(
            columns={
                source_unit_field: unit_field
            }
        )

    gdf[unit_field] = (
        gdf[unit_field]
        .astype(str)
        .str.strip()
    )

    gdf = gdf[
        gdf[unit_field].ne("")
    ].copy()

    gdf = gdf[
        gdf.geometry.notna()
    ].copy()

    gdf = gdf[
        ~gdf.geometry.is_empty
    ].copy()

    return gdf.reset_index(drop=True)


def get_boundary_unit_names(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> list[str]:
    """
    Return administrative-unit names represented by the
    boundary dataset.
    """

    gdf = get_boundaries(
        country=country,
        unit_field=unit_field,
    )

    return sorted(
        gdf[unit_field]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda values: values.ne("")]
        .unique()
        .tolist()
    )


# ============================================================
# EVIDENCE PROFILE DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_evidence_profiles(
    country: str = DEFAULT_COUNTRY,
) -> list[dict[str, Any]]:
    """
    Load interpreted administrative-unit evidence profiles.
    """

    path = get_output_paths(
        country
    )["evidence_profiles"]

    payload = _load_json_file(
        str(path)
    )

    records = _extract_records(
        payload,
        (
            "profiles",
            "evidence_profiles",
            "county_profiles",
            "records",
            "data",
        ),
    )

    if not records and isinstance(
        payload,
        list,
    ):
        records = payload

    return records


def get_evidence_dataframe(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return evidence profiles as a DataFrame.
    """

    return pd.DataFrame(
        load_evidence_profiles(
            country
        )
    )


# ============================================================
# TECHNICAL EVIDENCE REVIEW DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_interpreted_evidence(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Load the wide interpreted evidence dataset.

    The dataset contains the detailed evidence fields created
    by the AgriIntel Evidence Interpreter.

    It is intended for technical evidence review and must not
    be used by the application layer to recreate investment
    reasoning.
    """

    path = get_output_paths(
        country
    )["evidence_interpreted"]

    return _load_excel_file(
        str(path)
    )


@st.cache_data(show_spinner=False)
def load_long_evidence(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Load the long-form interpreted evidence dataset.

    The dataset contains one administrative-unit record for
    each evidence dimension represented by the Evidence
    Interpreter.
    """

    path = get_output_paths(
        country
    )["evidence_long"]

    return _load_excel_file(
        str(path)
    )


def get_interpreted_evidence_dataframe(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return a copy of the wide interpreted evidence dataset.
    """

    return load_interpreted_evidence(
        country
    ).copy()


def get_long_evidence_dataframe(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return a copy of the long-form interpreted evidence
    dataset.
    """

    return load_long_evidence(
        country
    ).copy()


def get_evidence_dimensions(
    country: str = DEFAULT_COUNTRY,
) -> list[str]:
    """
    Return evidence dimensions represented in the current
    long-form evidence product.
    """

    df = get_long_evidence_dataframe(
        country
    )

    if df.empty:
        return []

    if "evidence_dimension" not in df.columns:
        raise KeyError(
            "Field 'evidence_dimension' was not found "
            "in long-form evidence data."
        )

    return (
        df["evidence_dimension"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[
            lambda values:
            values.ne("")
        ]
        .drop_duplicates()
        .tolist()
    )


def get_evidence_unit_names(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> list[str]:
    """
    Return administrative-unit names represented in the
    evidence dataset.

    This helper is deliberately independent of investment
    recommendation outputs.
    """

    df = get_long_evidence_dataframe(
        country
    )

    if df.empty:
        return []

    if unit_field not in df.columns:
        raise KeyError(
            f"Administrative-unit field '{unit_field}' "
            "was not found in long-form evidence data."
        )

    return sorted(
        df[unit_field]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[
            lambda values:
            values.ne("")
        ]
        .unique()
        .tolist()
    )


def get_unit_evidence(
    unit_name: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Return long-form interpreted evidence for one
    administrative unit.
    """

    df = get_long_evidence_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if unit_field not in df.columns:
        raise KeyError(
            f"Administrative-unit field '{unit_field}' "
            "was not found in long-form evidence data."
        )

    return (
        df[
            df[unit_field]
            .astype(str)
            .eq(str(unit_name))
        ]
        .copy()
        .reset_index(drop=True)
    )


def get_unit_interpreted_evidence(
    unit_name: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Return the detailed wide evidence record for one
    administrative unit.
    """

    df = get_interpreted_evidence_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if unit_field not in df.columns:
        raise KeyError(
            f"Administrative-unit field '{unit_field}' "
            "was not found in interpreted evidence data."
        )

    return (
        df[
            df[unit_field]
            .astype(str)
            .eq(str(unit_name))
        ]
        .copy()
        .reset_index(drop=True)
    )


def get_evidence_coverage_summary(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Summarize evidence availability by evidence dimension.

    A state explicitly classified as ``missing`` is treated
    as an evidence gap.

    This is an evidence-coverage summary only. It does not
    create a suitability score or investment recommendation.
    """

    df = get_long_evidence_dataframe(
        country
    )

    empty_result = pd.DataFrame(
        columns=[
            "evidence_dimension",
            "unit_count",
            "units_with_evidence",
            "units_missing_evidence",
            "coverage_pct",
        ]
    )

    if df.empty:
        return empty_result

    required = {
        unit_field,
        "evidence_dimension",
        "state",
    }

    missing = required.difference(
        df.columns
    )

    if missing:
        raise KeyError(
            "Long-form evidence data are missing required "
            f"fields: {sorted(missing)}"
        )

    working = df.copy()

    working["is_missing"] = (
        working["state"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("missing")
    )

    records = []

    for dimension, group in working.groupby(
        "evidence_dimension",
        dropna=False,
        sort=False,
    ):

        unit_count = int(
            group[unit_field]
            .nunique()
        )

        missing_units = int(
            group.loc[
                group["is_missing"],
                unit_field,
            ]
            .nunique()
        )

        available_units = (
            unit_count
            - missing_units
        )

        coverage_pct = (
            100.0
            * available_units
            / unit_count
            if unit_count
            else 0.0
        )

        records.append(
            {
                "evidence_dimension":
                    dimension,

                "unit_count":
                    unit_count,

                "units_with_evidence":
                    available_units,

                "units_missing_evidence":
                    missing_units,

                "coverage_pct":
                    coverage_pct,
            }
        )

    return pd.DataFrame(
        records
    )


def get_evidence_state_distribution(
    evidence_dimension: str,
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return the national distribution of interpreted states
    for one evidence dimension.
    """

    df = get_long_evidence_dataframe(
        country
    )

    empty_result = pd.DataFrame(
        columns=[
            "state",
            "count",
        ]
    )

    if df.empty:
        return empty_result

    required = {
        "evidence_dimension",
        "state",
    }

    missing = required.difference(
        df.columns
    )

    if missing:
        raise KeyError(
            "Long-form evidence data are missing required "
            f"fields: {sorted(missing)}"
        )

    subset = df[
        df["evidence_dimension"]
        .astype(str)
        .eq(str(evidence_dimension))
    ].copy()

    if subset.empty:
        return empty_result

    return (
        subset
        .groupby(
            "state",
            dropna=False,
        )
        .size()
        .reset_index(
            name="count"
        )
        .sort_values(
            "count",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


def get_evidence_dimension_data(
    evidence_dimension: str,
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return all administrative-unit evidence records for one
    evidence dimension.
    """

    df = get_long_evidence_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if "evidence_dimension" not in df.columns:
        raise KeyError(
            "Field 'evidence_dimension' was not found "
            "in long-form evidence data."
        )

    return (
        df[
            df["evidence_dimension"]
            .astype(str)
            .eq(str(evidence_dimension))
        ]
        .copy()
        .reset_index(drop=True)
    )


def get_evidence_map_data(
    evidence_dimension: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> gpd.GeoDataFrame:
    """
    Join one evidence dimension to administrative boundaries.

    This supports technical evidence maps and does not perform
    any investment reasoning.
    """

    boundaries = get_boundaries(
        country=country,
        unit_field=unit_field,
    ).copy()

    evidence = get_evidence_dimension_data(
        evidence_dimension=
            evidence_dimension,
        country=country,
    )

    if evidence.empty:

        boundaries[
            "evidence_dimension"
        ] = evidence_dimension

        boundaries[
            "state"
        ] = pd.NA

        return boundaries

    if unit_field not in evidence.columns:
        raise KeyError(
            f"Administrative-unit field '{unit_field}' "
            "was not found in evidence data."
        )

    duplicate_count = int(
        evidence.duplicated(
            subset=[unit_field]
        ).sum()
    )

    if duplicate_count:
        raise ValueError(
            "Evidence dimension contains more than one "
            "record per administrative unit. "
            f"Dimension: {evidence_dimension}; "
            f"duplicate records: {duplicate_count}"
        )

    return boundaries.merge(
        evidence,
        on=unit_field,
        how="left",
        validate="one_to_one",
    )


def get_evidence_review_summary(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> dict[str, Any]:
    """
    Return headline statistics for the Data & Evidence Review
    workspace.
    """

    df = get_long_evidence_dataframe(
        country
    )

    coverage = get_evidence_coverage_summary(
        country=country,
        unit_field=unit_field,
    )

    unit_count = (
        int(
            df[unit_field]
            .nunique()
        )
        if (
            not df.empty
            and unit_field in df.columns
        )
        else 0
    )

    dimension_count = (
        int(
            df["evidence_dimension"]
            .nunique()
        )
        if (
            not df.empty
            and "evidence_dimension"
            in df.columns
        )
        else 0
    )

    if coverage.empty:

        dimensions_with_evidence = 0
        dimensions_without_evidence = 0

    else:

        dimensions_with_evidence = int(
            (
                coverage[
                    "units_with_evidence"
                ] > 0
            ).sum()
        )

        dimensions_without_evidence = int(
            (
                coverage[
                    "units_with_evidence"
                ] == 0
            ).sum()
        )

    return {
        "analysis_units":
            unit_count,

        "evidence_dimensions":
            dimension_count,

        "dimensions_with_evidence":
            dimensions_with_evidence,

        "dimensions_without_evidence":
            dimensions_without_evidence,

        "evidence_records":
            len(df),
    }


# ============================================================
# INDICATOR REVIEW METADATA
# ============================================================

INDICATOR_REVIEW_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "indicator_id": "rainfall",
        "indicator_label": "Rainfall",
        "dimension": "climate_water",
        "dimension_label": "Climate & Water",
        "source": "CHIRPS",
        "current_fields": (
            "rainfall_mm",
            "climate_water__rainfall__raw_value",
            "climate_water__rainfall__value",
        ),
        "unit_fields": (
            "climate_water__rainfall__unit",
        ),
        "observation_date_fields": (
            "climate_water__rainfall__observation_date",
            "rainfall_date",
            "date",
        ),
        "condition_fields": (
            "climate_water__rainfall__condition",
        ),
        "state_fields": (
            "climate_water__state",
        ),
        "context_fields": (
            ("Historical anomaly", "rainfall_zscore"),
            ("3-month anomaly", "rainfall_3m_zscore"),
            ("6-month anomaly", "rainfall_6m_zscore"),
            ("Anomaly vs baseline", "climate_water__rainfall__anomaly_pct"),
            ("Months below baseline", "climate_water__rainfall__below_baseline_months"),
            ("Persistence", "climate_water__rainfall__persistence_condition"),
        ),
    },
    {
        "indicator_id": "vegetation",
        "indicator_label": "Vegetation (NDVI)",
        "dimension": "vegetation_productivity",
        "dimension_label": "Vegetation Productivity",
        "source": "MODIS",
        "current_fields": (
            "ndvi",
            "vegetation_productivity__current__raw_value",
            "vegetation_productivity__current__value",
        ),
        "unit_fields": (),
        "observation_date_fields": (
            "vegetation_productivity__current__observation_date",
            "ndvi_date",
            "date",
        ),
        "condition_fields": (
            "vegetation_productivity__current__condition",
        ),
        "state_fields": (
            "vegetation_productivity__state",
        ),
        "context_fields": (
            ("Historical anomaly", "ndvi_zscore"),
            ("3-month anomaly", "ndvi_3m_zscore"),
            ("6-month anomaly", "ndvi_6m_zscore"),
            ("Anomaly vs baseline", "vegetation_productivity__current__anomaly_pct"),
            ("Months below baseline", "vegetation_productivity__current__below_baseline_months"),
            ("Persistence", "vegetation_productivity__current__persistence_condition"),
        ),
    },
    {
        "indicator_id": "soil_moisture",
        "indicator_label": "Soil Moisture",
        "dimension": "climate_water",
        "dimension_label": "Climate & Water",
        "source": "GLDAS",
        "current_fields": (
            "soil_moisture",
            "climate_water__soil_moisture__raw_value",
            "climate_water__soil_moisture__value",
        ),
        "unit_fields": (
            "climate_water__soil_moisture__unit",
        ),
        "observation_date_fields": (
            "climate_water__soil_moisture__observation_date",
            "soil_moisture_date",
            "date",
        ),
        "condition_fields": (
            "climate_water__soil_moisture__condition",
        ),
        "state_fields": (
            "climate_water__state",
        ),
        "context_fields": (
            ("Historical anomaly", "soil_moisture_zscore"),
            ("3-month anomaly", "soil_moisture_3m_zscore"),
            ("6-month anomaly", "soil_moisture_6m_zscore"),
            ("Anomaly vs baseline", "climate_water__soil_moisture__anomaly_pct"),
            ("Months below baseline", "climate_water__soil_moisture__below_baseline_months"),
            ("Persistence", "climate_water__soil_moisture__persistence_condition"),
        ),
    },
    {
        "indicator_id": "soil_land",
        "indicator_label": "Soil & Land",
        "dimension": "soil_land",
        "dimension_label": "Soil & Land",
        "source": "SoilGrids / integrated soil evidence",
        "current_fields": (
            "soil_ph",
            "soil_land__variables__soil_ph",
        ),
        "unit_fields": (),
        "observation_date_fields": (),
        "condition_fields": (),
        "state_fields": (
            "soil_land__state",
        ),
        "context_fields": (
            ("Clay", "soil_land__variables__soil_clay"),
            ("Organic carbon", "soil_land__variables__soil_organic_carbon"),
            ("Sand", "soil_land__variables__soil_sand"),
            ("Sand–clay difference", "soil_land__variables__soil_sand_clay_difference"),
        ),
    },
    {
        "indicator_id": "market_access",
        "indicator_label": "Market Access",
        "dimension": "market_access",
        "dimension_label": "Market Access",
        "source": "OpenStreetMap",
        "current_fields": (
            "marketplace_density",
            "market_access__marketplace_density__value",
        ),
        "unit_fields": (),
        "observation_date_fields": (),
        "condition_fields": (
            "market_access__marketplace_density__condition",
        ),
        "state_fields": (
            "market_access__state",
        ),
        "context_fields": (
            ("Marketplace density percentile", "market_access__marketplace_density__percentile"),
            ("Nearest marketplace (km)", "market_access__nearest_marketplace__value_km"),
            ("Nearest marketplace percentile", "market_access__nearest_marketplace__percentile"),
            ("Service-hub density", "market_access__service_hub_density__value"),
            ("Service-hub density percentile", "market_access__service_hub_density__percentile"),
            ("Nearest service hub (km)", "market_access__nearest_service_hub__value_km"),
        ),
    },
    {
        "indicator_id": "roads",
        "indicator_label": "Road Connectivity",
        "dimension": "transport_connectivity",
        "dimension_label": "Transport Connectivity",
        "source": "OpenStreetMap / Geofabrik",
        "current_fields": (
            "road_density",
            "transport_connectivity__road_density__value",
        ),
        "unit_fields": (),
        "observation_date_fields": (),
        "condition_fields": (
            "transport_connectivity__road_density__condition",
        ),
        "state_fields": (
            "transport_connectivity__state",
        ),
        "context_fields": (
            ("Road-density percentile", "transport_connectivity__road_density__percentile"),
            ("Major-road density", "transport_connectivity__major_road_density__value"),
            ("Major-road density percentile", "transport_connectivity__major_road_density__percentile"),
        ),
    },
    {
        "indicator_id": "population",
        "indicator_label": "Population & Demand",
        "dimension": "population_demand",
        "dimension_label": "Population & Demand",
        "source": "WorldPop",
        "current_fields": (
            "population",
            "population_demand__population__value",
        ),
        "unit_fields": (),
        "observation_date_fields": (),
        "condition_fields": (
            "population_demand__population__relative_position",
        ),
        "state_fields": (
            "population_demand__state",
        ),
        "context_fields": (
            ("Population percentile", "population_demand__population__percentile"),
            ("Population density", "population_demand__population_density__value"),
            ("Population-density percentile", "population_demand__population_density__percentile"),
            ("Population-density position", "population_demand__population_density__relative_position"),
        ),
    },
    {
        "indicator_id": "security",
        "indicator_label": "Security",
        "dimension": "security",
        "dimension_label": "Security",
        "source": "ACLED",
        "current_fields": (
            "conflict_events",
            "security__event_count",
        ),
        "unit_fields": (),
        "observation_date_fields": (
            "security__observation_date",
            "conflict_date",
            "date",
        ),
        "condition_fields": (
            "security__trend",
        ),
        "state_fields": (
            "security__state",
        ),
        "context_fields": (
            ("Events — 3 months", "security__events_3m"),
            ("Events — 6 months", "security__events_6m"),
            ("Events — 12 months", "security__events_12m"),
            ("Year-on-year change", "security__yoy_change"),
            ("Year-on-year change (%)", "security__yoy_change_pct"),
            ("Events per 100k", "security__events_per_100k"),
            ("12-month events per 100k", "security__events_12m_per_100k"),
            ("Fatalities", "security__fatalities"),
            ("Historical anomaly", "security__historical_anomaly__value"),
            ("Historical anomaly condition", "security__historical_anomaly__condition"),
        ),
    },
)


def _first_existing_value(
    row: pd.Series,
    candidates: tuple[str, ...] | list[str],
) -> Any:
    """
    Return the first non-missing value among candidate fields.
    """

    for field in candidates:

        if field not in row.index:
            continue

        value = row[field]

        if value is None:
            continue

        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass

        if isinstance(value, str) and not value.strip():
            continue

        return value

    return None


def _first_existing_field(
    columns: pd.Index | list[str],
    candidates: tuple[str, ...] | list[str],
) -> str | None:
    """
    Return the first candidate field that exists.
    """

    available = set(columns)

    for field in candidates:

        if field in available:
            return field

    return None


@st.cache_data(show_spinner=False)
def load_evidence_features(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Load the upstream current-evidence feature snapshot where
    available.

    This product contains technical analytical fields such as
    z-scores and multi-month anomalies used by the Evidence
    Interpreter. It is optional at application runtime because
    older prototype builds may only contain interpreted outputs.
    """

    path = get_output_paths(
        country
    )["evidence_features"]

    if not path.exists():
        return pd.DataFrame()

    return _load_excel_file(
        str(path)
    )


def get_evidence_features_dataframe(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return a copy of the upstream evidence feature snapshot.
    """

    return load_evidence_features(
        country
    ).copy()


def get_combined_evidence_review_dataframe(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Return one technical evidence-review record per analysis
    unit by combining upstream feature fields with interpreted
    evidence fields.

    The merge is presentation-only. No new reasoning, score or
    investment classification is created here.
    """

    interpreted = get_interpreted_evidence_dataframe(
        country
    ).copy()

    features = get_evidence_features_dataframe(
        country
    ).copy()

    if interpreted.empty:
        return features

    if features.empty:
        return interpreted

    if unit_field not in interpreted.columns:
        raise KeyError(
            f"Administrative-unit field '{unit_field}' was not "
            "found in interpreted evidence data."
        )

    if unit_field not in features.columns:
        return interpreted

    # Avoid duplicate metadata and interpreted fields. Upstream
    # feature fields are retained only when they add information.
    duplicate_columns = [
        column
        for column in features.columns
        if (
            column in interpreted.columns
            and column != unit_field
        )
    ]

    features = features.drop(
        columns=duplicate_columns,
        errors="ignore",
    )

    return interpreted.merge(
        features,
        on=unit_field,
        how="left",
        validate="one_to_one",
    )


def get_evidence_snapshot_date(
    country: str = DEFAULT_COUNTRY,
) -> Any:
    """
    Return the latest evidence snapshot date that can be
    identified from the current evidence products.
    """

    df = get_combined_evidence_review_dataframe(
        country
    )

    if df.empty:
        return None

    candidates = [
        "snapshot_date",
        "observation_date",
        "date",
        "period",
    ]

    date_fields = [
        field
        for field in candidates
        if field in df.columns
    ]

    date_fields.extend(
        [
            field
            for field in df.columns
            if (
                field.endswith("__observation_date")
                and field not in date_fields
            )
        ]
    )

    dates = []

    for field in date_fields:

        parsed = pd.to_datetime(
            df[field],
            errors="coerce",
        )

        if parsed.notna().any():
            dates.append(
                parsed.max()
            )

    if not dates:
        return None

    return max(dates)


def get_indicator_review_catalog(
    country: str = DEFAULT_COUNTRY,
) -> list[dict[str, Any]]:
    """
    Return indicator metadata for indicators that have at least
    one field represented in the current technical evidence
    products.
    """

    df = get_combined_evidence_review_dataframe(
        country
    )

    if df.empty:
        return []

    available = set(df.columns)
    result = []

    for item in INDICATOR_REVIEW_CATALOG:

        fields = (
            list(item["current_fields"])
            + list(item["condition_fields"])
            + list(item["state_fields"])
            + [
                field
                for _, field
                in item["context_fields"]
            ]
        )

        if any(
            field in available
            for field in fields
        ):
            result.append(
                dict(item)
            )

    return result


def get_unit_indicator_review(
    unit_name: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Build the technical indicator review for one analysis unit.

    Each row represents one indicator and exposes only fields
    that already exist in the analytical evidence products.
    """

    df = get_combined_evidence_review_dataframe(
        country=country,
        unit_field=unit_field,
    )

    if df.empty or unit_field not in df.columns:
        return pd.DataFrame()

    subset = df[
        df[unit_field]
        .astype(str)
        .eq(str(unit_name))
    ]

    if subset.empty:
        return pd.DataFrame()

    row = subset.iloc[0]
    records = []

    for item in get_indicator_review_catalog(
        country
    ):

        current_value = _first_existing_value(
            row,
            item["current_fields"],
        )

        unit = _first_existing_value(
            row,
            item["unit_fields"],
        )

        observation_date = _first_existing_value(
            row,
            item["observation_date_fields"],
        )

        current_condition = _first_existing_value(
            row,
            item["condition_fields"],
        )

        interpreted_state = _first_existing_value(
            row,
            item["state_fields"],
        )

        context = {}

        for label, field in item["context_fields"]:

            if field not in row.index:
                continue

            value = row[field]

            if value is None:
                continue

            try:
                if pd.isna(value):
                    continue
            except (TypeError, ValueError):
                pass

            if isinstance(value, str) and not value.strip():
                continue

            context[label] = value

        records.append(
            {
                unit_field:
                    unit_name,
                "indicator_id":
                    item["indicator_id"],
                "indicator":
                    item["indicator_label"],
                "evidence_dimension":
                    item["dimension"],
                "dimension_label":
                    item["dimension_label"],
                "source":
                    item["source"],
                "observation_date":
                    observation_date,
                "current_value":
                    current_value,
                "unit":
                    unit,
                "current_condition":
                    current_condition,
                "interpreted_state":
                    interpreted_state,
                "historical_context":
                    context,
            }
        )

    return pd.DataFrame(
        records
    )


def get_national_indicator_review(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Build a national indicator review table with one row per
    analysis unit × indicator.

    This is a technical review product only. It does not
    aggregate indicators into an investment score.
    """

    units = get_evidence_unit_names(
        country=country,
        unit_field=unit_field,
    )

    frames = []

    for unit_name in units:

        frame = get_unit_indicator_review(
            unit_name=unit_name,
            country=country,
            unit_field=unit_field,
        )

        if not frame.empty:
            frames.append(
                frame
            )

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
    )


def get_indicator_field_availability(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Describe which current-condition and historical-context
    fields are actually available for each configured indicator.
    """

    df = get_combined_evidence_review_dataframe(
        country
    )

    if df.empty:
        return pd.DataFrame()

    records = []

    for item in INDICATOR_REVIEW_CATALOG:

        current_field = _first_existing_field(
            df.columns,
            item["current_fields"],
        )

        condition_field = _first_existing_field(
            df.columns,
            item["condition_fields"],
        )

        state_field = _first_existing_field(
            df.columns,
            item["state_fields"],
        )

        context_fields = [
            label
            for label, field
            in item["context_fields"]
            if field in df.columns
        ]

        records.append(
            {
                "indicator":
                    item["indicator_label"],
                "dimension":
                    item["dimension_label"],
                "current_value_available":
                    current_field is not None,
                "current_condition_available":
                    condition_field is not None,
                "interpreted_state_available":
                    state_field is not None,
                "historical_context_fields":
                    ", ".join(context_fields),
                "historical_context_field_count":
                    len(context_fields),
                "source":
                    item["source"],
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# OPPORTUNITY DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_opportunities(
    country: str = DEFAULT_COUNTRY,
) -> list[dict[str, Any]]:
    """
    Load administrative-unit × investment opportunity records.
    """

    path = get_output_paths(
        country
    )["opportunities"]

    payload = _load_json_file(
        str(path)
    )

    return _extract_records(
        payload,
        (
            "opportunities",
            "opportunity_profiles",
            "records",
            "data",
        ),
    )


def get_opportunities_dataframe(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return opportunity records as a DataFrame.
    """

    return pd.DataFrame(
        load_opportunities(
            country
        )
    )


# ============================================================
# CONSTRAINT DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_constraints(
    country: str = DEFAULT_COUNTRY,
) -> list[dict[str, Any]]:
    """
    Load administrative-unit × investment constraint records.
    """

    path = get_output_paths(
        country
    )["constraints"]

    payload = _load_json_file(
        str(path)
    )

    return _extract_records(
        payload,
        (
            "constraints",
            "constraint_profiles",
            "profiles",
            "records",
            "data",
        ),
    )


def get_constraints_dataframe(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return constraint records as a DataFrame.
    """

    return pd.DataFrame(
        load_constraints(
            country
        )
    )


# ============================================================
# CONFIDENCE DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_confidence(
    country: str = DEFAULT_COUNTRY,
) -> list[dict[str, Any]]:
    """
    Load administrative-unit × investment confidence records.
    """

    path = get_output_paths(
        country
    )["confidence"]

    payload = _load_json_file(
        str(path)
    )

    return _extract_records(
        payload,
        (
            "confidence",
            "confidence_profiles",
            "profiles",
            "records",
            "data",
        ),
    )


def get_confidence_dataframe(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return confidence records as a DataFrame.
    """

    return pd.DataFrame(
        load_confidence(
            country
        )
    )


# ============================================================
# RECOMMENDATION DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_recommendations(
    country: str = DEFAULT_COUNTRY,
) -> list[dict[str, Any]]:
    """
    Load administrative-unit × investment recommendation
    records.
    """

    path = get_output_paths(
        country
    )["recommendations"]

    payload = _load_json_file(
        str(path)
    )

    return _extract_records(
        payload,
        (
            "recommendations",
            "recommendation_profiles",
            "records",
            "data",
        ),
    )


def get_recommendations_dataframe(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return recommendation records as a DataFrame.
    """

    return pd.DataFrame(
        load_recommendations(
            country
        )
    )


# ============================================================
# DECISION SUMMARY DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_decision_summary(
    country: str = DEFAULT_COUNTRY,
) -> dict[str, Any]:
    """
    Load the final decision-summary product.
    """

    path = get_output_paths(
        country
    )["decision_summary"]

    payload = _load_json_file(
        str(path)
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise ValueError(
            "Decision summary JSON must contain "
            "a top-level object."
        )

    return payload


# ============================================================
# UNIT HELPERS
# ============================================================

def get_unit_names(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> list[str]:
    """
    Return available administrative-unit names represented
    in recommendation outputs.
    """

    df = get_recommendations_dataframe(
        country
    )

    if df.empty:
        return []

    if unit_field not in df.columns:
        raise KeyError(
            f"Administrative-unit field '{unit_field}' "
            "was not found in recommendation data."
        )

    units = (
        df[unit_field]
        .dropna()
        .astype(str)
        .str.strip()
    )

    units = units[
        units.ne("")
    ]

    return sorted(
        units.unique().tolist()
    )


def get_unit_recommendations(
    unit_name: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Return all investment recommendations for one
    administrative unit.
    """

    df = get_recommendations_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if unit_field not in df.columns:
        raise KeyError(
            f"Administrative-unit field '{unit_field}' "
            "was not found in recommendation data."
        )

    return (
        df[
            df[unit_field]
            .astype(str)
            .eq(str(unit_name))
        ]
        .copy()
        .reset_index(drop=True)
    )


def get_unit_opportunities(
    unit_name: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Return opportunity assessments for one unit.
    """

    df = get_opportunities_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if unit_field not in df.columns:
        return pd.DataFrame()

    return (
        df[
            df[unit_field]
            .astype(str)
            .eq(str(unit_name))
        ]
        .copy()
        .reset_index(drop=True)
    )


def get_unit_constraints(
    unit_name: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Return constraint assessments for one unit.
    """

    df = get_constraints_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if unit_field not in df.columns:
        return pd.DataFrame()

    return (
        df[
            df[unit_field]
            .astype(str)
            .eq(str(unit_name))
        ]
        .copy()
        .reset_index(drop=True)
    )


def get_unit_confidence(
    unit_name: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Return confidence assessments for one unit.
    """

    df = get_confidence_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if unit_field not in df.columns:
        return pd.DataFrame()

    return (
        df[
            df[unit_field]
            .astype(str)
            .eq(str(unit_name))
        ]
        .copy()
        .reset_index(drop=True)
    )


# ============================================================
# INVESTMENT HELPERS
# ============================================================

def get_investment_families(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return investment families represented in recommendation
    outputs.
    """

    df = get_recommendations_dataframe(
        country
    )

    if df.empty:
        return pd.DataFrame(
            columns=[
                "investment_id",
                "investment_name",
            ]
        )

    required = [
        "investment_id",
        "investment_name",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise KeyError(
            "Recommendation data are missing required "
            f"investment fields: {missing}"
        )

    return (
        df[required]
        .drop_duplicates()
        .sort_values(
            "investment_name"
        )
        .reset_index(
            drop=True
        )
    )


def get_investment_recommendations(
    investment_id: str,
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return recommendations for one investment family across
    all administrative units.
    """

    df = get_recommendations_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if "investment_id" not in df.columns:
        raise KeyError(
            "Field 'investment_id' was not found "
            "in recommendation data."
        )

    return (
        df[
            df["investment_id"]
            .astype(str)
            .eq(str(investment_id))
        ]
        .copy()
        .reset_index(drop=True)
    )


# ============================================================
# ACTIVE RECOMMENDATIONS
# ============================================================

def get_active_recommendations(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return recommendations containing a current investment
    signal.
    """

    df = get_recommendations_dataframe(
        country
    )

    if df.empty:
        return df.copy()

    if "recommendation" not in df.columns:
        raise KeyError(
            "Field 'recommendation' was not found "
            "in recommendation data."
        )

    active = df[
        ~df["recommendation"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("no_current_signal")
    ].copy()

    return active.reset_index(
        drop=True
    )


# ============================================================
# NATIONAL SUMMARY HELPERS
# ============================================================

def get_recommendation_distribution(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return national recommendation counts.
    """

    df = get_recommendations_dataframe(
        country
    )

    if df.empty:
        return pd.DataFrame(
            columns=[
                "recommendation",
                "recommendation_label",
                "count",
            ]
        )

    if "recommendation" not in df.columns:
        raise KeyError(
            "Field 'recommendation' was not found "
            "in recommendation data."
        )

    group_columns = [
        "recommendation",
    ]

    if "recommendation_label" in df.columns:
        group_columns.append(
            "recommendation_label"
        )

    result = (
        df
        .groupby(
            group_columns,
            dropna=False,
        )
        .size()
        .reset_index(
            name="count"
        )
    )

    if "recommendation_label" not in result.columns:

        result["recommendation_label"] = (
            result["recommendation"]
            .astype(str)
            .str.replace(
                "_",
                " ",
                regex=False,
            )
            .str.title()
        )

    if "recommendation_order" in df.columns:

        order_lookup = (
            df[
                [
                    "recommendation",
                    "recommendation_order",
                ]
            ]
            .drop_duplicates(
                subset=[
                    "recommendation"
                ]
            )
        )

        result = result.merge(
            order_lookup,
            on="recommendation",
            how="left",
        )

        result[
            "recommendation_order"
        ] = pd.to_numeric(
            result[
                "recommendation_order"
            ],
            errors="coerce",
        )

        result = (
            result
            .sort_values(
                [
                    "recommendation_order",
                    "recommendation_label",
                ],
                na_position="last",
            )
            .drop(
                columns=[
                    "recommendation_order",
                ]
            )
        )

    else:

        result = result.sort_values(
            "recommendation_label"
        )

    return result.reset_index(
        drop=True
    )


def get_top_recommendations(
    country: str = DEFAULT_COUNTRY,
    limit: int = 15,
) -> pd.DataFrame:
    """
    Return leading current investment recommendations.

    No additional suitability or ranking score is created.
    """

    df = get_active_recommendations(
        country
    )

    if df.empty:
        return df.copy()

    result = df.copy()

    sort_columns = []
    ascending = []

    if "recommendation_order" in result.columns:

        result[
            "recommendation_order"
        ] = pd.to_numeric(
            result[
                "recommendation_order"
            ],
            errors="coerce",
        )

        sort_columns.append(
            "recommendation_order"
        )

        ascending.append(
            True
        )

    if "confidence_score" in result.columns:

        result[
            "confidence_score"
        ] = pd.to_numeric(
            result[
                "confidence_score"
            ],
            errors="coerce",
        )

        sort_columns.append(
            "confidence_score"
        )

        ascending.append(
            False
        )

    elif "confidence_pct" in result.columns:

        result[
            "confidence_pct"
        ] = pd.to_numeric(
            result[
                "confidence_pct"
            ],
            errors="coerce",
        )

        sort_columns.append(
            "confidence_pct"
        )

        ascending.append(
            False
        )

    if sort_columns:

        result = result.sort_values(
            sort_columns,
            ascending=ascending,
            na_position="last",
        )

    return (
        result
        .head(limit)
        .reset_index(drop=True)
    )


# ============================================================
# GEOSPATIAL DECISION DATA
# ============================================================

def get_unit_signal_summary(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> pd.DataFrame:
    """
    Build a unit-level summary of current investment signals.

    This is a presentation aggregation only.
    """

    df = get_recommendations_dataframe(
        country
    )

    if df.empty:
        return pd.DataFrame()

    if unit_field not in df.columns:
        raise KeyError(
            f"Administrative-unit field '{unit_field}' "
            "was not found in recommendation data."
        )

    working = df.copy()

    working["is_active"] = (
        ~working["recommendation"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("no_current_signal")
    )

    working[
        "is_conditional_priority"
    ] = (
        working["recommendation"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("conditional_priority")
    )

    working[
        "is_investigate_further"
    ] = (
        working["recommendation"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("investigate_further")
    )

    working["is_monitor"] = (
        working["recommendation"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("monitor")
    )

    if "confidence_pct" in working.columns:

        working[
            "confidence_pct"
        ] = pd.to_numeric(
            working[
                "confidence_pct"
            ],
            errors="coerce",
        )

    else:

        working[
            "confidence_pct"
        ] = pd.NA

    records = []

    for unit_name, group in working.groupby(
        unit_field,
        dropna=False,
    ):

        active = group[
            group["is_active"]
        ]

        records.append(
            {
                unit_field:
                    unit_name,

                "active_signals":
                    int(
                        group[
                            "is_active"
                        ].sum()
                    ),

                "conditional_priorities":
                    int(
                        group[
                            "is_conditional_priority"
                        ].sum()
                    ),

                "investigate_further":
                    int(
                        group[
                            "is_investigate_further"
                        ].sum()
                    ),

                "monitor":
                    int(
                        group[
                            "is_monitor"
                        ].sum()
                    ),

                "mean_confidence":
                    (
                        float(
                            active[
                                "confidence_pct"
                            ].mean()
                        )
                        if not active.empty
                        else None
                    ),

                "maximum_confidence":
                    (
                        float(
                            active[
                                "confidence_pct"
                            ].max()
                        )
                        if not active.empty
                        else None
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


def get_unit_map_data(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> gpd.GeoDataFrame:
    """
    Return administrative boundaries joined to the current
    unit-level investment signal summary.
    """

    boundaries = get_boundaries(
        country=country,
        unit_field=unit_field,
    ).copy()

    summary = get_unit_signal_summary(
        country=country,
        unit_field=unit_field,
    )

    if summary.empty:

        boundaries[
            "active_signals"
        ] = 0

        boundaries[
            "conditional_priorities"
        ] = 0

        boundaries[
            "investigate_further"
        ] = 0

        boundaries[
            "monitor"
        ] = 0

        boundaries[
            "mean_confidence"
        ] = pd.NA

        boundaries[
            "maximum_confidence"
        ] = pd.NA

        return boundaries

    map_data = boundaries.merge(
        summary,
        on=unit_field,
        how="left",
        validate="one_to_one",
    )

    count_fields = [
        "active_signals",
        "conditional_priorities",
        "investigate_further",
        "monitor",
    ]

    for field in count_fields:

        if field in map_data.columns:

            map_data[field] = (
                pd.to_numeric(
                    map_data[field],
                    errors="coerce",
                )
                .fillna(0)
                .astype(int)
            )

    return map_data


# ============================================================
# COMPLETE UNIT DECISION VIEW
# ============================================================

def get_unit_decision_data(
    unit_name: str,
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
) -> dict[str, Any]:
    """
    Build the complete application-facing data package for
    one administrative unit.
    """

    return {
        "unit_name":
            unit_name,

        "recommendations":
            get_unit_recommendations(
                unit_name=unit_name,
                country=country,
                unit_field=unit_field,
            ),

        "opportunities":
            get_unit_opportunities(
                unit_name=unit_name,
                country=country,
                unit_field=unit_field,
            ),

        "constraints":
            get_unit_constraints(
                unit_name=unit_name,
                country=country,
                unit_field=unit_field,
            ),

        "confidence":
            get_unit_confidence(
                unit_name=unit_name,
                country=country,
                unit_field=unit_field,
            ),
    }


# ============================================================
# DATA AVAILABILITY
# ============================================================

def get_data_availability(
    country: str = DEFAULT_COUNTRY,
) -> pd.DataFrame:
    """
    Return application data-product availability.
    """

    paths = get_output_paths(
        country
    )

    records = []

    for product, path in paths.items():

        records.append(
            {
                "product":
                    product,

                "path":
                    str(path),

                "available":
                    path.exists(),
            }
        )

    try:

        boundary_path = get_boundary_path(
            country
        )

        records.append(
            {
                "product":
                    "boundaries",

                "path":
                    str(boundary_path),

                "available":
                    boundary_path.exists(),
            }
        )

    except KeyError:

        records.append(
            {
                "product":
                    "boundaries",

                "path":
                    "",

                "available":
                    False,
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# BOUNDARY VALIDATION
# ============================================================

def validate_boundaries(
    country: str = DEFAULT_COUNTRY,
    unit_field: str = DEFAULT_UNIT_FIELD,
    expected_units: int | None = None,
) -> dict[str, Any]:
    """
    Validate administrative boundaries against analytical
    administrative-unit names.
    """

    gdf = get_boundaries(
        country=country,
        unit_field=unit_field,
    )

    boundary_units = set(
        get_boundary_unit_names(
            country=country,
            unit_field=unit_field,
        )
    )

    analytical_units = set(
        get_unit_names(
            country=country,
            unit_field=unit_field,
        )
    )

    duplicate_units = int(
        gdf.duplicated(
            subset=[
                unit_field
            ]
        ).sum()
    )

    invalid_geometry_count = int(
        (
            ~gdf.geometry.is_valid
        ).sum()
    )

    missing_in_boundaries = sorted(
        analytical_units
        - boundary_units
    )

    missing_in_analysis = sorted(
        boundary_units
        - analytical_units
    )

    return {
        "boundary_features":
            len(gdf),

        "boundary_unit_count":
            len(boundary_units),

        "analytical_unit_count":
            len(analytical_units),

        "duplicate_boundary_units":
            duplicate_units,

        "invalid_geometries":
            invalid_geometry_count,

        "missing_in_boundaries":
            missing_in_boundaries,

        "missing_in_analysis":
            missing_in_analysis,

        "all_analysis_units_matched":
            len(
                missing_in_boundaries
            ) == 0,

        "all_boundary_units_matched":
            len(
                missing_in_analysis
            ) == 0,

        "expected_units_match":
            (
                None
                if expected_units is None
                else len(
                    boundary_units
                ) == expected_units
            ),

        "crs":
            (
                str(
                    gdf.crs
                )
                if gdf.crs is not None
                else None
            ),
    }


# ============================================================
# APPLICATION VALIDATION
# ============================================================

def validate_application_data(
    country: str = DEFAULT_COUNTRY,
    expected_units: int | None = None,
    expected_investments: int | None = None,
) -> dict[str, Any]:
    """
    Validate core datasets required by the application.
    """

    recommendations = (
        get_recommendations_dataframe(
            country
        )
    )

    units = get_unit_names(
        country
    )

    investments = get_investment_families(
        country
    )

    availability = get_data_availability(
        country
    )

    required_products = [
        "evidence_profiles",
        "evidence_interpreted",
        "evidence_long",
        "opportunities",
        "constraints",
        "confidence",
        "recommendations",
        "decision_summary",
        "boundaries",
    ]

    required_available = {}

    for product in required_products:

        row = availability[
            availability[
                "product"
            ].eq(
                product
            )
        ]

        required_available[
            product
        ] = bool(
            not row.empty
            and row.iloc[0][
                "available"
            ]
        )

    duplicate_count = 0

    if {
        DEFAULT_UNIT_FIELD,
        "investment_id",
    }.issubset(
        recommendations.columns
    ):

        duplicate_count = int(
            recommendations.duplicated(
                subset=[
                    DEFAULT_UNIT_FIELD,
                    "investment_id",
                ]
            ).sum()
        )

    active_count = len(
        get_active_recommendations(
            country
        )
    )

    boundary_validation = None

    if required_available.get(
        "boundaries",
        False,
    ):

        boundary_validation = (
            validate_boundaries(
                country=country,
                expected_units=
                    expected_units,
            )
        )

    validation = {
        "country":
            country,

        "recommendation_records":
            len(
                recommendations
            ),

        "active_recommendation_records":
            active_count,

        "unit_count":
            len(
                units
            ),

        "investment_family_count":
            len(
                investments
            ),

        "duplicate_unit_investment_records":
            duplicate_count,

        "required_products":
            required_available,

        "all_required_products_available":
            all(
                required_available.values()
            ),

        "expected_units_match":
            (
                None
                if expected_units is None
                else len(
                    units
                ) == expected_units
            ),

        "expected_investments_match":
            (
                None
                if expected_investments is None
                else len(
                    investments
                ) == expected_investments
            ),

        "boundary_validation":
            boundary_validation,
    }

    return validation


# ============================================================
# CACHE CONTROL
# ============================================================

def clear_data_cache() -> None:
    """
    Clear Streamlit's cached AgriIntel application data.
    """

    st.cache_data.clear()


# ============================================================
# DIRECT EXECUTION TEST
# ============================================================

def _run_validation() -> None:
    """
    Run a lightweight service-layer validation outside the
    Streamlit dashboard.
    """

    country = DEFAULT_COUNTRY

    print()
    print("=" * 60)
    print("AGRIINTEL APPLICATION DATA SERVICE")
    print("=" * 60)

    print(
        f"Project root: {PROJECT_ROOT}"
    )

    print(
        f"Country: {country.title()}"
    )

    print()

    availability = get_data_availability(
        country
    )

    print("DATA PRODUCT AVAILABILITY")
    print("-" * 60)

    for _, row in availability.iterrows():

        marker = (
            "✓"
            if row["available"]
            else "⚠"
        )

        print(
            f"{marker} "
            f"{row['product']:<30} "
            f"{row['available']}"
        )

    print()

    validation = validate_application_data(
        country=country,
        expected_units=47,
        expected_investments=10,
    )

    print("APPLICATION DATA VALIDATION")
    print("-" * 60)

    print(
        "Recommendation records: "
        f"{validation['recommendation_records']}"
    )

    print(
        "Active recommendation records: "
        f"{validation['active_recommendation_records']}"
    )

    print(
        "Administrative units: "
        f"{validation['unit_count']}"
    )

    print(
        "Investment families: "
        f"{validation['investment_family_count']}"
    )

    print(
        "Duplicate unit × investment records: "
        f"{validation['duplicate_unit_investment_records']}"
    )

    print()

    if validation[
        "all_required_products_available"
    ]:

        print(
            "✓ All required application data "
            "products available"
        )

    else:

        print(
            "⚠ One or more required application "
            "data products are missing"
        )

    if validation[
        "expected_units_match"
    ]:

        print(
            "✓ Expected administrative-unit "
            "coverage confirmed"
        )

    if validation[
        "expected_investments_match"
    ]:

        print(
            "✓ Expected investment-family "
            "coverage confirmed"
        )

    print()

    print("EVIDENCE REVIEW")
    print("-" * 60)

    try:

        evidence_summary = (
            get_evidence_review_summary(
                country
            )
        )

        print(
            "Evidence records: "
            f"{evidence_summary['evidence_records']}"
        )

        print(
            "Evidence analysis units: "
            f"{evidence_summary['analysis_units']}"
        )

        print(
            "Evidence dimensions: "
            f"{evidence_summary['evidence_dimensions']}"
        )

        print(
            "Dimensions with evidence: "
            f"{evidence_summary['dimensions_with_evidence']}"
        )

        print(
            "Dimensions without evidence: "
            f"{evidence_summary['dimensions_without_evidence']}"
        )

        print()

        coverage = (
            get_evidence_coverage_summary(
                country
            )
        )

        if not coverage.empty:

            for _, row in coverage.iterrows():

                print(
                    f"{str(row['evidence_dimension']):<35} "
                    f"{float(row['coverage_pct']):>6.1f}%"
                )

        print()

        print(
            "✓ Technical evidence-review "
            "dataset ready"
        )

    except Exception as error:

        print(
            "⚠ Technical evidence-review "
            "dataset could not be created."
        )

        print(
            f"Reason: {error}"
        )

    print()

    boundary_validation = validation.get(
        "boundary_validation"
    )

    print("BOUNDARY VALIDATION")
    print("-" * 60)

    if boundary_validation is None:

        print(
            "⚠ Boundary validation could not be run."
        )

    else:

        print(
            "Boundary features: "
            f"{boundary_validation['boundary_features']}"
        )

        print(
            "Boundary units: "
            f"{boundary_validation['boundary_unit_count']}"
        )

        print(
            "Analytical units: "
            f"{boundary_validation['analytical_unit_count']}"
        )

        print(
            "Duplicate boundary units: "
            f"{boundary_validation['duplicate_boundary_units']}"
        )

        print(
            "Invalid geometries: "
            f"{boundary_validation['invalid_geometries']}"
        )

        print(
            "CRS: "
            f"{boundary_validation['crs']}"
        )

        print()

        if boundary_validation[
            "expected_units_match"
        ]:

            print(
                "✓ Expected boundary-unit "
                "coverage confirmed"
            )

        if boundary_validation[
            "all_analysis_units_matched"
        ]:

            print(
                "✓ All analytical units matched "
                "to boundary geometries"
            )

        else:

            print(
                "⚠ Analytical units missing "
                "from boundaries:"
            )

            for unit in boundary_validation[
                "missing_in_boundaries"
            ]:

                print(
                    f"   • {unit}"
                )

        if boundary_validation[
            "all_boundary_units_matched"
        ]:

            print(
                "✓ All boundary units matched "
                "to analytical outputs"
            )

        else:

            print(
                "⚠ Boundary units missing "
                "from analytical outputs:"
            )

            for unit in boundary_validation[
                "missing_in_analysis"
            ]:

                print(
                    f"   • {unit}"
                )

    print()

    distribution = (
        get_recommendation_distribution(
            country
        )
    )

    print("RECOMMENDATION DISTRIBUTION")
    print("-" * 60)

    if distribution.empty:

        print(
            "No recommendation records available."
        )

    else:

        for _, row in distribution.iterrows():

            print(
                f"{row['recommendation_label']:<30} "
                f"{int(row['count']):>5}"
            )

    print()

    active = get_active_recommendations(
        country
    )

    print(
        f"Active recommendations: {len(active)}"
    )

    units = get_unit_names(
        country
    )

    if units:

        print()
        print(
            "Example administrative units:"
        )

        for unit in units[:10]:

            print(
                f"   • {unit}"
            )

    print()

    try:

        map_data = get_unit_map_data(
            country
        )

        print("MAP DATA")
        print("-" * 60)

        print(
            "Mapped units: "
            f"{len(map_data)}"
        )

        print(
            "Units with active signals: "
            f"{int((map_data['active_signals'] > 0).sum())}"
        )

        print(
            "Total active signals mapped: "
            f"{int(map_data['active_signals'].sum())}"
        )

        print(
            "Total conditional priorities mapped: "
            f"{int(map_data['conditional_priorities'].sum())}"
        )

        print(
            "✓ Geospatial decision dataset ready"
        )

    except Exception as error:

        print("MAP DATA")
        print("-" * 60)

        print(
            "⚠ Geospatial decision dataset "
            "could not be created."
        )

        print(
            f"Reason: {error}"
        )

    print()
    print("=" * 60)

    print(
        "✅ APPLICATION DATA SERVICE READY"
    )

    print("=" * 60)
    print()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    _run_validation()