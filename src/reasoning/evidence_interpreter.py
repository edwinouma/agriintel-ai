# ==========================================================
# AGRIINTEL AI
# EVIDENCE INTERPRETER
# ==========================================================
#
# File:
#   src/reasoning/evidence_interpreter.py
#
# Purpose:
#   Translate quantitative AgriIntel features into
#   interpretable, machine-readable evidence states.
#
# Pipeline:
#
#   engineered county features
#            ↓
#   evidence_interpreter.py
#            ↓
#   county evidence profiles
#            ↓
#   knowledge_base.py
#            ↓
#   reasoning / opportunity engine
#
# IMPORTANT:
#
#   This module DOES NOT:
#
#       - recommend investments,
#       - rank investment opportunities,
#       - calculate an overall suitability score,
#       - infer causality,
#       - replace missing evidence with assumptions.
#
# Interpretation strategies:
#
#   TEMPORAL / DYNAMIC
#       rainfall
#       NDVI
#       soil moisture
#       conflict
#
#       → interpreted primarily against historical context
#       → latest valid source-specific observation is used
#       → each source retains its own observation date
#
#   STRUCTURAL / SPATIAL
#       roads
#       markets
#       population
#
#       → interpreted relative to the Kenya ADM1
#         cross-sectional distribution
#
#   SOIL
#       → raw evidence is retained.
#       → strong agronomic suitability statements are
#         deliberately deferred until production systems
#         and crop/livestock requirements are available.
#
# ==========================================================


from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json

import numpy as np
import pandas as pd


# ==========================================================
# PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

FEATURE_DIR = (
    PROJECT_ROOT
    / "data"
    / "features"
)

OUTPUT_DIR = (
    PROCESSED_DIR
    / "evidence"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# FILE CANDIDATES
# ==========================================================

CURRENT_FEATURE_CANDIDATES = [

    FEATURE_DIR / "kenya_county_current_evidence.xlsx",
    FEATURE_DIR / "kenya_county_current_evidence.csv",

    FEATURE_DIR / "kenya_current_evidence.xlsx",
    FEATURE_DIR / "kenya_current_evidence.csv",

    FEATURE_DIR / "current_evidence.xlsx",
    FEATURE_DIR / "current_evidence.csv",

    FEATURE_DIR / "kenya_agriintel_current_evidence.xlsx",
    FEATURE_DIR / "kenya_agriintel_current_evidence.csv",
]


HISTORICAL_FEATURE_CANDIDATES = [

    FEATURE_DIR / "kenya_county_month_features.xlsx",
    FEATURE_DIR / "kenya_county_month_features.csv",

    FEATURE_DIR / "kenya_agriintel_features.xlsx",
    FEATURE_DIR / "kenya_agriintel_features.csv",

    FEATURE_DIR / "agriintel_features.xlsx",
    FEATURE_DIR / "agriintel_features.csv",

    FEATURE_DIR / "kenya_features.xlsx",
    FEATURE_DIR / "kenya_features.csv",
]


# ==========================================================
# OUTPUT FILES
# ==========================================================

OUTPUT_WIDE_XLSX = (
    OUTPUT_DIR
    / "kenya_current_evidence_interpreted.xlsx"
)

OUTPUT_LONG_XLSX = (
    OUTPUT_DIR
    / "kenya_current_evidence_long.xlsx"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "kenya_current_evidence_profiles.json"
)


# ==========================================================
# INTERPRETATION CONFIGURATION
# ==========================================================
#
# These are evidence-description thresholds.
#
# They DO NOT define:
#
#   - agricultural suitability
#   - investment suitability
#   - causal impact
#
# ==========================================================

ZSCORE_MODERATE = 1.0
ZSCORE_STRONG = 1.5
ZSCORE_EXTREME = 2.0

LOW_PERCENTILE = 0.25
HIGH_PERCENTILE = 0.75

VERY_LOW_PERCENTILE = 0.10
VERY_HIGH_PERCENTILE = 0.90


# ==========================================================
# PERSISTENCE CONFIGURATION
# ==========================================================

PERSISTENT_MONTHS = 3
PROLONGED_MONTHS = 6


# ==========================================================
# BASIC HELPERS
# ==========================================================

def _first_existing_file(
    candidates: List[Path]
) -> Optional[Path]:

    for path in candidates:

        if path.exists():

            return path

    return None


def _load_table(
    path: Path
) -> pd.DataFrame:

    suffix = path.suffix.lower()

    if suffix == ".xlsx":

        return pd.read_excel(
            path
        )

    if suffix == ".csv":

        return pd.read_csv(
            path
        )

    raise ValueError(
        f"Unsupported file type: {path}"
    )


def _numeric(
    series: pd.Series
) -> pd.Series:

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def _safe_float(
    value
):

    if value is None:

        return None

    try:

        if pd.isna(value):

            return None

    except Exception:

        pass

    try:

        return float(value)

    except Exception:

        return None


def _safe_int(
    value
):

    value = _safe_float(
        value
    )

    if value is None:

        return None

    return int(
        round(value)
    )


def _safe_date(
    value
):

    if value is None:

        return None

    try:

        if pd.isna(value):

            return None

    except Exception:

        pass

    try:

        return str(
            pd.to_datetime(
                value
            ).date()
        )

    except Exception:

        return None


def _find_column(
    columns,
    exact: Optional[List[str]] = None,
    contains_all: Optional[List[str]] = None,
    contains_any: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None
) -> Optional[str]:

    columns = list(
        columns
    )

    lower_map = {
        str(col).lower(): col
        for col in columns
    }

    # ------------------------------------------------------
    # Exact names first
    # ------------------------------------------------------

    if exact:

        for candidate in exact:

            if candidate.lower() in lower_map:

                return lower_map[
                    candidate.lower()
                ]

    exclude = [
        x.lower()
        for x in (
            exclude or []
        )
    ]

    # ------------------------------------------------------
    # Controlled fuzzy matching
    # ------------------------------------------------------

    for col in columns:

        name = str(
            col
        ).lower()

        if any(
            token in name
            for token in exclude
        ):

            continue

        if contains_all:

            if not all(
                token.lower() in name
                for token in contains_all
            ):

                continue

        if contains_any:

            if not any(
                token.lower() in name
                for token in contains_any
            ):

                continue

        if contains_all or contains_any:

            return col

    return None


def _find_all_columns(
    columns,
    contains_all: Optional[List[str]] = None,
    contains_any: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None
) -> List[str]:

    results = []

    exclude = [
        x.lower()
        for x in (
            exclude or []
        )
    ]

    for col in columns:

        name = str(
            col
        ).lower()

        if any(
            token in name
            for token in exclude
        ):

            continue

        if contains_all:

            if not all(
                token.lower() in name
                for token in contains_all
            ):

                continue

        if contains_any:

            if not any(
                token.lower() in name
                for token in contains_any
            ):

                continue

        if contains_all or contains_any:

            results.append(
                col
            )

    return results


# ==========================================================
# Z-SCORE INTERPRETATION
# ==========================================================

def interpret_zscore(
    value: Optional[float],
    adverse_direction: str = "low"
) -> Dict:

    value = _safe_float(
        value
    )

    if value is None:

        return {
            "value": None,
            "condition": "no_data",
            "severity": "unknown",
            "adverse": None
        }

    abs_value = abs(
        value
    )

    if abs_value < ZSCORE_MODERATE:

        severity = "near_normal"

    elif abs_value < ZSCORE_STRONG:

        severity = "moderate"

    elif abs_value < ZSCORE_EXTREME:

        severity = "strong"

    else:

        severity = "extreme"

    if value <= -ZSCORE_EXTREME:

        condition = "extremely_below_normal"

    elif value <= -ZSCORE_STRONG:

        condition = "strongly_below_normal"

    elif value <= -ZSCORE_MODERATE:

        condition = "below_normal"

    elif value < ZSCORE_MODERATE:

        condition = "near_normal"

    elif value < ZSCORE_STRONG:

        condition = "above_normal"

    elif value < ZSCORE_EXTREME:

        condition = "strongly_above_normal"

    else:

        condition = "extremely_above_normal"

    if adverse_direction == "low":

        adverse = (
            value <= -ZSCORE_MODERATE
        )

    elif adverse_direction == "high":

        adverse = (
            value >= ZSCORE_MODERATE
        )

    else:

        raise ValueError(
            "adverse_direction must be "
            "'low' or 'high'"
        )

    return {
        "value": value,
        "condition": condition,
        "severity": severity,
        "adverse": bool(adverse)
    }


# ==========================================================
# PERSISTENCE INTERPRETATION
# ==========================================================

def interpret_persistence(
    months
) -> Dict:

    months = _safe_int(
        months
    )

    if months is None:

        return {
            "months": None,
            "condition": "no_data",
            "persistent": None
        }

    if months <= 0:

        condition = "none"
        persistent = False

    elif months < PERSISTENT_MONTHS:

        condition = "short"
        persistent = False

    elif months < PROLONGED_MONTHS:

        condition = "persistent"
        persistent = True

    else:

        condition = "prolonged"
        persistent = True

    return {
        "months": months,
        "condition": condition,
        "persistent": persistent
    }


# ==========================================================
# SPATIAL PERCENTILES
# ==========================================================

def add_spatial_percentiles(
    df: pd.DataFrame,
    columns: List[str]
) -> pd.DataFrame:

    df = df.copy()

    for col in columns:

        if col not in df.columns:

            continue

        values = _numeric(
            df[col]
        )

        df[
            f"{col}__spatial_percentile"
        ] = values.rank(
            pct=True,
            method="average"
        )

    return df


def interpret_percentile(
    percentile: Optional[float],
    adverse_direction: str
) -> Dict:

    percentile = _safe_float(
        percentile
    )

    if percentile is None:

        return {
            "percentile": None,
            "condition": "no_data",
            "adverse": None
        }

    if percentile <= VERY_LOW_PERCENTILE:

        relative_position = "very_low"

    elif percentile <= LOW_PERCENTILE:

        relative_position = "low"

    elif percentile < HIGH_PERCENTILE:

        relative_position = "middle"

    elif percentile < VERY_HIGH_PERCENTILE:

        relative_position = "high"

    else:

        relative_position = "very_high"

    if adverse_direction == "low":

        adverse = (
            percentile <= LOW_PERCENTILE
        )

    elif adverse_direction == "high":

        adverse = (
            percentile >= HIGH_PERCENTILE
        )

    else:

        raise ValueError(
            "adverse_direction must be "
            "'low' or 'high'"
        )

    return {
        "percentile": percentile,
        "condition": relative_position,
        "adverse": bool(adverse)
    }


# ==========================================================
# FEATURE DISCOVERY
# ==========================================================

def discover_feature_columns(
    df: pd.DataFrame
) -> Dict:

    columns = df.columns

    features = {}

    # ======================================================
    # RAINFALL
    # ======================================================

    features[
        "rainfall_observation_date"
    ] = _find_column(
        columns,
        exact=[
            "rainfall_observation_date"
        ]
    )

    features[
        "rainfall_value"
    ] = _find_column(
        columns,
        exact=[
            "latest_rainfall_mm",
            "latest_rainfall",
            "rainfall_mm",
            "rainfall_value"
        ],
        contains_all=[
            "rainfall"
        ],
        exclude=[
            "zscore",
            "anomaly",
            "baseline",
            "month",
            "date",
            "mean",
            "std",
            "lag"
        ]
    )

    features[
        "rainfall_zscore"
    ] = _find_column(
        columns,
        exact=[
            "latest_rainfall_zscore",
            "rainfall_zscore"
        ]
    )

    features[
        "rainfall_anomaly_pct"
    ] = _find_column(
        columns,
        exact=[
            "latest_rainfall_anomaly_pct",
            "rainfall_anomaly_pct"
        ]
    )

    features[
        "rainfall_below_baseline_months"
    ] = _find_column(
        columns,
        exact=[
            "latest_rainfall_below_baseline_months",
            "rainfall_below_baseline_months"
        ]
    )

    # ======================================================
    # NDVI
    # ======================================================

    features[
        "ndvi_observation_date"
    ] = _find_column(
        columns,
        exact=[
            "ndvi_observation_date"
        ]
    )

    features[
        "ndvi_value"
    ] = _find_column(
        columns,
        exact=[
            "latest_ndvi",
            "latest_ndvi_value",
            "ndvi",
            "ndvi_value"
        ],
        contains_all=[
            "ndvi"
        ],
        exclude=[
            "zscore",
            "anomaly",
            "baseline",
            "month",
            "date",
            "mean",
            "std",
            "lag"
        ]
    )

    features[
        "ndvi_zscore"
    ] = _find_column(
        columns,
        exact=[
            "latest_ndvi_zscore",
            "ndvi_zscore"
        ]
    )

    features[
        "ndvi_anomaly_pct"
    ] = _find_column(
        columns,
        exact=[
            "latest_ndvi_anomaly_pct",
            "ndvi_anomaly_pct"
        ]
    )

    features[
        "ndvi_below_baseline_months"
    ] = _find_column(
        columns,
        exact=[
            "latest_ndvi_below_baseline_months",
            "ndvi_below_baseline_months"
        ]
    )

    # ======================================================
    # SOIL MOISTURE
    # ======================================================

    features[
        "soil_moisture_observation_date"
    ] = _find_column(
        columns,
        exact=[
            "soil_moisture_observation_date"
        ]
    )

    features[
        "soil_moisture_value"
    ] = _find_column(
        columns,
        exact=[
            "latest_soil_moisture",
            "latest_soil_moisture_value",
            "soil_moisture",
            "soil_moisture_value"
        ]
    )

    features[
        "soil_moisture_zscore"
    ] = _find_column(
        columns,
        exact=[
            "latest_soil_moisture_zscore",
            "soil_moisture_zscore"
        ]
    )

    features[
        "soil_moisture_anomaly_pct"
    ] = _find_column(
        columns,
        exact=[
            "latest_soil_moisture_anomaly_pct",
            "soil_moisture_anomaly_pct"
        ]
    )

    features[
        "soil_moisture_below_baseline_months"
    ] = _find_column(
        columns,
        exact=[
            "latest_soil_moisture_below_baseline_months",
            "soil_moisture_below_baseline_months"
        ]
    )

    # ======================================================
    # ROADS
    # ======================================================

    features[
        "road_density"
    ] = _find_column(
        columns,
        exact=[
            "road_density_km_per_100km2"
        ],
        contains_all=[
            "road",
            "density"
        ],
        exclude=[
            "major",
            "percentile"
        ]
    )

    features[
        "major_road_density"
    ] = _find_column(
        columns,
        exact=[
            "major_road_density_km_per_100km2"
        ],
        contains_all=[
            "major",
            "road",
            "density"
        ],
        exclude=[
            "percentile"
        ]
    )

    # ======================================================
    # MARKETS
    # ======================================================

    features[
        "marketplace_count"
    ] = _find_column(
        columns,
        exact=[
            "marketplace_count"
        ]
    )

    features[
        "marketplace_density"
    ] = _find_column(
        columns,
        exact=[
            "marketplace_density_per_1000km2"
        ]
    )

    features[
        "nearest_marketplace_km"
    ] = _find_column(
        columns,
        exact=[
            "nearest_marketplace_km"
        ]
    )

    features[
        "service_hub_density"
    ] = _find_column(
        columns,
        exact=[
            "service_hub_density_per_1000km2"
        ]
    )

    features[
        "nearest_service_hub_km"
    ] = _find_column(
        columns,
        exact=[
            "nearest_service_hub_km"
        ]
    )

    # ======================================================
    # POPULATION
    # ======================================================

    features[
        "population"
    ] = _find_column(
        columns,
        exact=[
            "population"
        ],
        contains_all=[
            "population"
        ],
        exclude=[
            "density",
            "percentile",
            "per_100k"
        ]
    )

    features[
        "population_density"
    ] = _find_column(
        columns,
        exact=[
            "population_density"
        ]
    )

    # ======================================================
    # CONFLICT
    # ======================================================

    features[
        "conflict_observation_date"
    ] = _find_column(
        columns,
        exact=[
            "conflict_observation_date"
        ]
    )

    features[
        "conflict_events"
    ] = _find_column(
        columns,
        exact=[
            "conflict_events",
            "event_count",
            "conflict_event_count",
            "events"
        ]
    )

    features[
        "conflict_events_3m"
    ] = _find_column(
        columns,
        exact=[
            "conflict_events_3m",
            "conflict_events_3m_sum"
        ]
    )

    features[
        "conflict_events_6m"
    ] = _find_column(
        columns,
        exact=[
            "conflict_events_6m",
            "conflict_events_6m_sum"
        ]
    )

    features[
        "conflict_events_12m"
    ] = _find_column(
        columns,
        exact=[
            "conflict_events_12m",
            "conflict_events_12m_sum"
        ]
    )

    features[
        "conflict_events_yoy_change"
    ] = _find_column(
        columns,
        exact=[
            "conflict_events_yoy_change"
        ]
    )

    features[
        "conflict_events_yoy_change_pct"
    ] = _find_column(
        columns,
        exact=[
            "conflict_events_yoy_change_pct"
        ]
    )

    features[
        "conflict_events_per_100k"
    ] = _find_column(
        columns,
        exact=[
            "conflict_events_per_100k"
        ]
    )

    features[
        "conflict_events_12m_per_100k"
    ] = _find_column(
        columns,
        exact=[
            "conflict_events_12m_per_100k"
        ]
    )

    features[
        "conflict_fatalities"
    ] = _find_column(
        columns,
        exact=[
            "fatalities",
            "conflict_fatalities"
        ],
        contains_all=[
            "fatalit"
        ],
        exclude=[
            "zscore",
            "rolling",
            "lag",
            "mean"
        ]
    )

    features[
        "conflict_zscore"
    ] = _find_column(
        columns,
        exact=[
            "conflict_zscore",
            "event_count_zscore",
            "conflict_events_zscore"
        ]
    )

    # ======================================================
    # SOIL VARIABLES
    # ======================================================

    soil_candidates = []

    soil_keywords = [
        "ph",
        "clay",
        "sand",
        "silt",
        "organic_carbon",
        "soc",
        "nitrogen",
        "cec"
    ]

    for col in columns:

        name = str(
            col
        ).lower()

        if any(
            keyword in name
            for keyword in soil_keywords
        ):

            if (
                "soil_moisture" not in name
                and
                "zscore" not in name
                and
                "percentile" not in name
            ):

                soil_candidates.append(
                    col
                )

    features[
        "soil_variables"
    ] = list(
        dict.fromkeys(
            soil_candidates
        )
    )

    return features


# ==========================================================
# FEATURE AVAILABILITY DIAGNOSTIC
# ==========================================================

def print_feature_availability(
    df: pd.DataFrame,
    features: Dict
):

    print(
        "\nFEATURE AVAILABILITY"
    )

    print(
        "------------------------------------------"
    )

    for feature_name, col in features.items():

        if feature_name == "soil_variables":

            print(
                f"   ✓ {feature_name:<38} "
                f"{len(col)} column(s)"
            )

            continue

        if col is None:

            print(
                f"   ⚠ {feature_name:<38} "
                "NOT FOUND"
            )

            continue

        if col not in df.columns:

            print(
                f"   ⚠ {feature_name:<38} "
                "COLUMN MISSING"
            )

            continue

        non_missing = (
            df[col]
            .notna()
            .sum()
        )

        total = len(
            df
        )

        marker = (
            "✓"
            if non_missing > 0
            else "⚠"
        )

        print(
            f"   {marker} "
            f"{feature_name:<38} "
            f"{non_missing:>2}/{total:<2} "
            f"({col})"
        )


# ==========================================================
# CLIMATE / WATER INTERPRETATION
# ==========================================================

def interpret_climate_water(
    row: pd.Series,
    features: Dict
) -> Dict:

    # ------------------------------------------------------
    # Rainfall
    # ------------------------------------------------------

    rainfall_col = features.get(
        "rainfall_value"
    )

    rainfall_z_col = features.get(
        "rainfall_zscore"
    )

    rainfall_anomaly_col = features.get(
        "rainfall_anomaly_pct"
    )

    rainfall_persistence_col = features.get(
        "rainfall_below_baseline_months"
    )

    rainfall_date_col = features.get(
        "rainfall_observation_date"
    )

    rainfall = interpret_zscore(
        row.get(rainfall_z_col)
        if rainfall_z_col
        else None,
        adverse_direction="low"
    )

    rainfall_persistence = interpret_persistence(
        row.get(rainfall_persistence_col)
        if rainfall_persistence_col
        else None
    )

    rainfall_evidence = {

        **rainfall,

        "observation_date":
            _safe_date(
                row.get(
                    rainfall_date_col
                )
            )
            if rainfall_date_col
            else None,

        "raw_value":
            _safe_float(
                row.get(
                    rainfall_col
                )
            )
            if rainfall_col
            else None,

        "unit":
            "mm",

        "anomaly_pct":
            _safe_float(
                row.get(
                    rainfall_anomaly_col
                )
            )
            if rainfall_anomaly_col
            else None,

        "below_baseline_months":
            rainfall_persistence[
                "months"
            ],

        "persistence_condition":
            rainfall_persistence[
                "condition"
            ]
    }

    # ------------------------------------------------------
    # Soil moisture
    # ------------------------------------------------------

    soil_col = features.get(
        "soil_moisture_value"
    )

    soil_z_col = features.get(
        "soil_moisture_zscore"
    )

    soil_anomaly_col = features.get(
        "soil_moisture_anomaly_pct"
    )

    soil_persistence_col = features.get(
        "soil_moisture_below_baseline_months"
    )

    soil_date_col = features.get(
        "soil_moisture_observation_date"
    )

    soil_moisture = interpret_zscore(
        row.get(soil_z_col)
        if soil_z_col
        else None,
        adverse_direction="low"
    )

    soil_persistence = interpret_persistence(
        row.get(soil_persistence_col)
        if soil_persistence_col
        else None
    )

    soil_evidence = {

        **soil_moisture,

        "observation_date":
            _safe_date(
                row.get(
                    soil_date_col
                )
            )
            if soil_date_col
            else None,

        "raw_value":
            _safe_float(
                row.get(
                    soil_col
                )
            )
            if soil_col
            else None,

        "unit":
            "kg/m²",

        "anomaly_pct":
            _safe_float(
                row.get(
                    soil_anomaly_col
                )
            )
            if soil_anomaly_col
            else None,

        "below_baseline_months":
            soil_persistence[
                "months"
            ],

        "persistence_condition":
            soil_persistence[
                "condition"
            ]
    }

    # ------------------------------------------------------
    # Current anomaly signals
    # ------------------------------------------------------

    signals = [
        rainfall.get(
            "adverse"
        ),
        soil_moisture.get(
            "adverse"
        )
    ]

    valid_signals = [
        signal
        for signal in signals
        if signal is not None
    ]

    adverse_count = sum(
        signal is True
        for signal in valid_signals
    )

    # ------------------------------------------------------
    # Persistence signals
    # ------------------------------------------------------

    persistence_signals = [
        rainfall_persistence.get(
            "persistent"
        ),
        soil_persistence.get(
            "persistent"
        )
    ]

    valid_persistence = [
        signal
        for signal in persistence_signals
        if signal is not None
    ]

    persistent = any(
        signal is True
        for signal in valid_persistence
    )

    # ------------------------------------------------------
    # Overall state
    # ------------------------------------------------------

    if len(
        valid_signals
    ) == 0:

        state = "insufficient_evidence"

    elif adverse_count == 0:

        state = "no_clear_water_stress"

    elif (
        adverse_count >= 2
        and
        persistent
    ):

        state = "persistent_water_stress"

    elif adverse_count >= 2:

        state = "water_stress"

    elif (
        adverse_count == 1
        and
        persistent
    ):

        state = "persistent_single_signal_water_stress"

    else:

        state = "emerging_or_isolated_water_stress"

    # ------------------------------------------------------
    # Evidence agreement
    # ------------------------------------------------------

    if len(
        valid_signals
    ) < 2:

        agreement = "insufficient"

    elif adverse_count == 2:

        agreement = "strong"

    elif adverse_count == 1:

        agreement = "limited"

    else:

        agreement = "none"

    return {

        "state":
            state,

        "persistent":
            bool(
                persistent
            ),

        "evidence_agreement":
            agreement,

        "rainfall":
            rainfall_evidence,

        "soil_moisture":
            soil_evidence,

        "interpretation_basis":
            (
                "Latest valid county-specific rainfall and "
                "soil-moisture observations interpreted "
                "against their seasonal historical "
                "distributions. Persistence is represented "
                "by recent below-baseline months. Evidence "
                "sources retain their own observation dates."
            )
    }


# ==========================================================
# VEGETATION INTERPRETATION
# ==========================================================

def interpret_vegetation(
    row: pd.Series,
    features: Dict
) -> Dict:

    value_col = features.get(
        "ndvi_value"
    )

    zscore_col = features.get(
        "ndvi_zscore"
    )

    anomaly_col = features.get(
        "ndvi_anomaly_pct"
    )

    persistence_col = features.get(
        "ndvi_below_baseline_months"
    )

    observation_date_col = features.get(
        "ndvi_observation_date"
    )

    current = interpret_zscore(
        row.get(
            zscore_col
        )
        if zscore_col
        else None,
        adverse_direction="low"
    )

    persistence = interpret_persistence(
        row.get(
            persistence_col
        )
        if persistence_col
        else None
    )

    current_stress = (
        current.get(
            "adverse"
        ) is True
    )

    persistent = (
        persistence.get(
            "persistent"
        ) is True
    )

    if current.get(
        "adverse"
    ) is None:

        state = "insufficient_evidence"

    elif (
        current_stress
        and
        persistent
    ):

        state = "persistent_vegetation_stress"

    elif current_stress:

        state = "current_vegetation_stress"

    elif persistent:

        state = "recent_persistent_vegetation_stress"

    else:

        state = "no_clear_vegetation_stress"

    return {

        "state":
            state,

        "stress":
            bool(
                current_stress
                or
                persistent
            ),

        "persistent":
            bool(
                persistent
            ),

        "current": {

            **current,

            "observation_date":
                _safe_date(
                    row.get(
                        observation_date_col
                    )
                )
                if observation_date_col
                else None,

            "raw_value":
                _safe_float(
                    row.get(
                        value_col
                    )
                )
                if value_col
                else None,

            "anomaly_pct":
                _safe_float(
                    row.get(
                        anomaly_col
                    )
                )
                if anomaly_col
                else None,

            "below_baseline_months":
                persistence[
                    "months"
                ],

            "persistence_condition":
                persistence[
                    "condition"
                ]
        },

        "interpretation_basis":
            (
                "Latest valid county-specific NDVI "
                "observation interpreted against its "
                "seasonal historical distribution. "
                "Persistence is represented by recent "
                "below-baseline months. NDVI retains its "
                "own observation date."
            )
    }


# ==========================================================
# MARKET ACCESS INTERPRETATION
# ==========================================================

def interpret_market_access(
    row: pd.Series,
    features: Dict
) -> Dict:

    density_col = features.get(
        "marketplace_density"
    )

    distance_col = features.get(
        "nearest_marketplace_km"
    )

    hub_density_col = features.get(
        "service_hub_density"
    )

    hub_distance_col = features.get(
        "nearest_service_hub_km"
    )

    density = interpret_percentile(
        row.get(
            f"{density_col}__spatial_percentile"
        )
        if density_col
        else None,
        adverse_direction="low"
    )

    distance = interpret_percentile(
        row.get(
            f"{distance_col}__spatial_percentile"
        )
        if distance_col
        else None,
        adverse_direction="high"
    )

    hub_density = interpret_percentile(
        row.get(
            f"{hub_density_col}__spatial_percentile"
        )
        if hub_density_col
        else None,
        adverse_direction="low"
    )

    hub_distance = interpret_percentile(
        row.get(
            f"{hub_distance_col}__spatial_percentile"
        )
        if hub_distance_col
        else None,
        adverse_direction="high"
    )

    signals = [
        density.get(
            "adverse"
        ),
        distance.get(
            "adverse"
        ),
        hub_density.get(
            "adverse"
        ),
        hub_distance.get(
            "adverse"
        )
    ]

    valid = [
        x
        for x in signals
        if x is not None
    ]

    adverse_count = sum(
        x is True
        for x in valid
    )

    if not valid:

        state = "insufficient_evidence"

    elif adverse_count >= 3:

        state = "very_limited_market_access"

    elif adverse_count >= 2:

        state = "limited_market_access"

    elif adverse_count == 1:

        state = "some_market_access_constraint"

    else:

        state = "relatively_accessible"

    return {

        "state":
            state,

        "marketplace_density": {

            "value":
                _safe_float(
                    row.get(
                        density_col
                    )
                )
                if density_col
                else None,

            **density
        },

        "nearest_marketplace": {

            "value_km":
                _safe_float(
                    row.get(
                        distance_col
                    )
                )
                if distance_col
                else None,

            **distance
        },

        "service_hub_density": {

            "value":
                _safe_float(
                    row.get(
                        hub_density_col
                    )
                )
                if hub_density_col
                else None,

            **hub_density
        },

        "nearest_service_hub": {

            "value_km":
                _safe_float(
                    row.get(
                        hub_distance_col
                    )
                )
                if hub_distance_col
                else None,

            **hub_distance
        },

        "interpretation_basis":
            (
                "Relative empirical position among Kenya "
                "ADM1 counties."
            )
    }


# ==========================================================
# TRANSPORT INTERPRETATION
# ==========================================================

def interpret_transport(
    row: pd.Series,
    features: Dict
) -> Dict:

    road_col = features.get(
        "road_density"
    )

    major_col = features.get(
        "major_road_density"
    )

    road = interpret_percentile(
        row.get(
            f"{road_col}__spatial_percentile"
        )
        if road_col
        else None,
        adverse_direction="low"
    )

    major = interpret_percentile(
        row.get(
            f"{major_col}__spatial_percentile"
        )
        if major_col
        else None,
        adverse_direction="low"
    )

    signals = [
        road.get(
            "adverse"
        ),
        major.get(
            "adverse"
        )
    ]

    valid = [
        x
        for x in signals
        if x is not None
    ]

    adverse_count = sum(
        x is True
        for x in valid
    )

    if not valid:

        state = "insufficient_evidence"

    elif adverse_count == len(
        valid
    ):

        state = "low_connectivity"

    elif adverse_count >= 1:

        state = "some_connectivity_constraint"

    else:

        state = "relatively_high_connectivity"

    return {

        "state":
            state,

        "road_density": {

            "value":
                _safe_float(
                    row.get(
                        road_col
                    )
                )
                if road_col
                else None,

            **road
        },

        "major_road_density": {

            "value":
                _safe_float(
                    row.get(
                        major_col
                    )
                )
                if major_col
                else None,

            **major
        },

        "interpretation_basis":
            (
                "Relative empirical road-density position "
                "among Kenya ADM1 counties. This describes "
                "network availability, not road quality."
            )
    }


# ==========================================================
# POPULATION INTERPRETATION
# ==========================================================

def interpret_population(
    row: pd.Series,
    features: Dict
) -> Dict:

    population_col = features.get(
        "population"
    )

    density_col = features.get(
        "population_density"
    )

    population = interpret_percentile(
        row.get(
            f"{population_col}__spatial_percentile"
        )
        if population_col
        else None,
        adverse_direction="high"
    )

    density = interpret_percentile(
        row.get(
            f"{density_col}__spatial_percentile"
        )
        if density_col
        else None,
        adverse_direction="high"
    )

    high_population = (
        population.get(
            "percentile"
        ) is not None
        and
        population[
            "percentile"
        ] >= HIGH_PERCENTILE
    )

    high_density = (
        density.get(
            "percentile"
        ) is not None
        and
        density[
            "percentile"
        ] >= HIGH_PERCENTILE
    )

    if (
        population.get(
            "percentile"
        ) is None
        and
        density.get(
            "percentile"
        ) is None
    ):

        state = "insufficient_evidence"

    elif (
        high_population
        and
        high_density
    ):

        state = "high_population_concentration"

    elif (
        high_population
        or
        high_density
    ):

        state = "elevated_population_concentration"

    else:

        state = "lower_relative_population_concentration"

    return {

        "state":
            state,

        "population": {

            "value":
                _safe_float(
                    row.get(
                        population_col
                    )
                )
                if population_col
                else None,

            "percentile":
                population.get(
                    "percentile"
                ),

            "relative_position":
                population.get(
                    "condition"
                )
        },

        "population_density": {

            "value":
                _safe_float(
                    row.get(
                        density_col
                    )
                )
                if density_col
                else None,

            "percentile":
                density.get(
                    "percentile"
                ),

            "relative_position":
                density.get(
                    "condition"
                )
        },

        "interpretation_basis":
            (
                "Relative empirical population position "
                "among Kenya ADM1 counties. Population is "
                "not interpreted as equivalent to effective "
                "commercial demand."
            )
    }


# ==========================================================
# SECURITY INTERPRETATION
# ==========================================================

def interpret_security(
    row: pd.Series,
    features: Dict
) -> Dict:

    def get_value(
        feature_name
    ):

        col = features.get(
            feature_name
        )

        if not col:

            return None

        return _safe_float(
            row.get(
                col
            )
        )

    # ------------------------------------------------------
    # Values
    # ------------------------------------------------------

    events = get_value(
        "conflict_events"
    )

    events_3m = get_value(
        "conflict_events_3m"
    )

    events_6m = get_value(
        "conflict_events_6m"
    )

    events_12m = get_value(
        "conflict_events_12m"
    )

    yoy_change = get_value(
        "conflict_events_yoy_change"
    )

    yoy_change_pct = get_value(
        "conflict_events_yoy_change_pct"
    )

    events_per_100k = get_value(
        "conflict_events_per_100k"
    )

    events_12m_per_100k = get_value(
        "conflict_events_12m_per_100k"
    )

    fatalities = get_value(
        "conflict_fatalities"
    )

    # ------------------------------------------------------
    # Observation date
    # ------------------------------------------------------

    observation_date_col = features.get(
        "conflict_observation_date"
    )

    observation_date = (
        _safe_date(
            row.get(
                observation_date_col
            )
        )
        if observation_date_col
        else None
    )

    # ------------------------------------------------------
    # Optional standardized anomaly
    # ------------------------------------------------------

    zscore_col = features.get(
        "conflict_zscore"
    )

    anomaly = interpret_zscore(
        row.get(
            zscore_col
        )
        if zscore_col
        else None,
        adverse_direction="high"
    )

    # ------------------------------------------------------
    # Trend
    # ------------------------------------------------------

    if (
        yoy_change is not None
        and
        yoy_change > 0
    ):

        trend = "increasing"

    elif (
        yoy_change is not None
        and
        yoy_change < 0
    ):

        trend = "decreasing"

    elif yoy_change is not None:

        trend = "stable"

    else:

        trend = "unknown"

    # ------------------------------------------------------
    # State
    # ------------------------------------------------------

    if anomaly[
        "value"
    ] is not None:

        if anomaly[
            "value"
        ] >= ZSCORE_EXTREME:

            state = (
                "extremely_elevated_security_pressure"
            )

        elif anomaly[
            "value"
        ] >= ZSCORE_STRONG:

            state = (
                "strongly_elevated_security_pressure"
            )

        elif anomaly[
            "value"
        ] >= ZSCORE_MODERATE:

            state = (
                "elevated_security_pressure"
            )

        else:

            state = (
                "no_clear_historical_security_anomaly"
            )

        basis = (
            "County-specific historical standardized "
            "conflict anomaly, supplemented by recent "
            "activity and population-normalized exposure."
        )

    elif any(
        value is not None
        for value in [
            events,
            events_3m,
            events_6m,
            events_12m,
            events_per_100k,
            fatalities
        ]
    ):

        if (
            events is not None
            and
            events > 0
        ):

            state = (
                "current_security_activity_observed"
            )

        elif (
            events_3m is not None
            and
            events_3m > 0
        ):

            state = (
                "recent_security_activity_observed"
            )

        elif (
            events_12m is not None
            and
            events_12m > 0
        ):

            state = (
                "security_activity_observed_within_12m"
            )

        else:

            state = (
                "no_recent_security_activity_observed"
            )

        basis = (
            "Observed conflict activity, recent accumulation, "
            "year-on-year change and population-normalized "
            "exposure are retained as evidence. No arbitrary "
            "absolute conflict-severity threshold is imposed."
        )

    else:

        state = "insufficient_evidence"

        basis = (
            "No interpretable security evidence available."
        )

    return {

        "state":
            state,

        "observation_date":
            observation_date,

        "event_count":
            events,

        "events_3m":
            events_3m,

        "events_6m":
            events_6m,

        "events_12m":
            events_12m,

        "yoy_change":
            yoy_change,

        "yoy_change_pct":
            yoy_change_pct,

        "trend":
            trend,

        "events_per_100k":
            events_per_100k,

        "events_12m_per_100k":
            events_12m_per_100k,

        "fatalities":
            fatalities,

        "historical_anomaly":
            anomaly,

        "interpretation_basis":
            basis
    }


# ==========================================================
# SOIL / LAND INTERPRETATION
# ==========================================================

def interpret_soil_land(
    row: pd.Series,
    features: Dict
) -> Dict:

    soil_variables = features.get(
        "soil_variables",
        []
    )

    values = {}

    for col in soil_variables:

        value = _safe_float(
            row.get(
                col
            )
        )

        if value is not None:

            values[
                str(col)
            ] = value

    if values:

        state = "soil_evidence_available"

    else:

        state = "insufficient_evidence"

    return {

        "state":
            state,

        "variables":
            values,

        "interpretation_basis":
            (
                "Raw soil characteristics retained without "
                "crop-specific suitability classification. "
                "Production-system requirements are needed "
                "for agronomic interpretation."
            )
    }


# ==========================================================
# CROSS-DIMENSIONAL EVIDENCE
# ==========================================================

def interpret_cross_dimension_evidence(
    profile: Dict
) -> Dict:

    climate_state = profile[
        "climate_water"
    ][
        "state"
    ]

    vegetation_state = profile[
        "vegetation_productivity"
    ][
        "state"
    ]

    market_state = profile[
        "market_access"
    ][
        "state"
    ]

    transport_state = profile[
        "transport_connectivity"
    ][
        "state"
    ]

    climate_stress = climate_state in {

        "persistent_water_stress",

        "water_stress",

        "persistent_single_signal_water_stress",

        "emerging_or_isolated_water_stress"
    }

    vegetation_stress = vegetation_state in {

        "persistent_vegetation_stress",

        "current_vegetation_stress",

        "recent_persistent_vegetation_stress"
    }

    market_constraint = market_state in {

        "very_limited_market_access",

        "limited_market_access",

        "some_market_access_constraint"
    }

    transport_constraint = transport_state in {

        "low_connectivity",

        "some_connectivity_constraint"
    }

    environmental_agreement = (
        climate_stress
        and
        vegetation_stress
    )

    access_agreement = (
        market_constraint
        and
        transport_constraint
    )

    multi_dimensional_constraint = (
        environmental_agreement
        and
        access_agreement
    )

    return {

        "environmental_stress_agreement":
            environmental_agreement,

        "market_transport_constraint_agreement":
            access_agreement,

        "multiple_interacting_constraints":
            multi_dimensional_constraint,

        "interpretation":
            (
                "Multiple environmental and access "
                "constraints are simultaneously observed."
                if multi_dimensional_constraint
                else
                "No simultaneous environmental-and-access "
                "constraint pattern was established."
            )
    }


# ==========================================================
# BUILD ONE COUNTY PROFILE
# ==========================================================

def build_county_profile(
    row: pd.Series,
    features: Dict
) -> Dict:

    county = row.get(
        "adm1_name"
    )

    snapshot_value = row.get(
        "snapshot_date",
        row.get(
            "date"
        )
    )

    profile = {

        "country":
            row.get(
                "country",
                "Kenya"
            ),

        "iso3":
            row.get(
                "iso3",
                "KEN"
            ),

        "adm1_name":
            county,

        "snapshot_date":
            _safe_date(
                snapshot_value
            ),

        "climate_water":
            interpret_climate_water(
                row,
                features
            ),

        "vegetation_productivity":
            interpret_vegetation(
                row,
                features
            ),

        "soil_land":
            interpret_soil_land(
                row,
                features
            ),

        "market_access":
            interpret_market_access(
                row,
                features
            ),

        "transport_connectivity":
            interpret_transport(
                row,
                features
            ),

        "security":
            interpret_security(
                row,
                features
            ),

        "population_demand":
            interpret_population(
                row,
                features
            ),

        # --------------------------------------------------
        # Ontology dimensions not yet directly integrated
        # --------------------------------------------------

        "production_system": {

            "state":
                "missing",

            "interpretation_basis":
                (
                    "No direct agricultural production-"
                    "system dataset is currently integrated."
                )
        },

        "water_resources": {

            "state":
                "missing",

            "interpretation_basis":
                (
                    "No direct groundwater or surface-water "
                    "resource dataset is currently integrated."
                )
        },

        "value_chain": {

            "state":
                "missing",

            "interpretation_basis":
                (
                    "No direct commodity-flow or value-chain "
                    "dataset is currently integrated."
                )
        },

        "energy": {

            "state":
                "missing",

            "interpretation_basis":
                (
                    "No direct energy-access dataset is "
                    "currently integrated."
                )
        },

        "institutions_services": {

            "state":
                "missing",

            "interpretation_basis":
                (
                    "No direct institutional or agricultural-"
                    "service dataset is currently integrated."
                )
        },

        "environmental_safeguards": {

            "state":
                "missing",

            "interpretation_basis":
                (
                    "No dedicated environmental/social "
                    "safeguard layer is currently integrated."
                )
        }
    }

    profile[
        "cross_dimension"
    ] = interpret_cross_dimension_evidence(
        profile
    )

    return profile


# ==========================================================
# FLATTEN PROFILE
# ==========================================================

def flatten_dict(
    data: Dict,
    parent_key: str = "",
    separator: str = "__"
) -> Dict:

    items = {}

    for key, value in data.items():

        new_key = (
            f"{parent_key}{separator}{key}"
            if parent_key
            else key
        )

        if isinstance(
            value,
            dict
        ):

            items.update(
                flatten_dict(
                    value,
                    new_key,
                    separator
                )
            )

        elif isinstance(
            value,
            list
        ):

            items[
                new_key
            ] = json.dumps(
                value
            )

        else:

            items[
                new_key
            ] = value

    return items


# ==========================================================
# BUILD LONG EVIDENCE TABLE
# ==========================================================

def profiles_to_long(
    profiles: List[Dict]
) -> pd.DataFrame:

    records = []

    dimension_keys = [

        "climate_water",

        "vegetation_productivity",

        "soil_land",

        "market_access",

        "transport_connectivity",

        "security",

        "population_demand",

        "production_system",

        "water_resources",

        "value_chain",

        "energy",

        "institutions_services",

        "environmental_safeguards"
    ]

    for profile in profiles:

        for dimension in dimension_keys:

            evidence = profile[
                dimension
            ]

            records.append(
                {

                    "country":
                        profile[
                            "country"
                        ],

                    "iso3":
                        profile[
                            "iso3"
                        ],

                    "adm1_name":
                        profile[
                            "adm1_name"
                        ],

                    "snapshot_date":
                        profile[
                            "snapshot_date"
                        ],

                    "evidence_dimension":
                        dimension,

                    "state":
                        evidence.get(
                            "state"
                        ),

                    "interpretation_basis":
                        evidence.get(
                            "interpretation_basis"
                        ),

                    "evidence_json":
                        json.dumps(
                            evidence,
                            default=str
                        )
                }
            )

    return pd.DataFrame(
        records
    )


# ==========================================================
# VALIDATION
# ==========================================================

def validate_profiles(
    profiles: List[Dict]
):

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL EVIDENCE PROFILE VALIDATION"
    )

    print(
        "=========================================="
    )

    if not profiles:

        raise ValueError(
            "No county evidence profiles were created."
        )

    counties = [
        profile[
            "adm1_name"
        ]
        for profile in profiles
    ]

    print(
        f"Profiles: {len(profiles)}"
    )

    print(
        f"Unique ADM1 units: "
        f"{len(set(counties))}"
    )

    duplicates = (
        len(counties)
        -
        len(set(counties))
    )

    print(
        f"Duplicate ADM1 profiles: "
        f"{duplicates}"
    )

    expected_dimensions = {

        "climate_water",

        "vegetation_productivity",

        "soil_land",

        "market_access",

        "transport_connectivity",

        "security",

        "population_demand",

        "production_system",

        "water_resources",

        "value_chain",

        "energy",

        "institutions_services",

        "environmental_safeguards"
    }

    missing_dimension_profiles = 0

    for profile in profiles:

        if not expected_dimensions.issubset(
            profile.keys()
        ):

            missing_dimension_profiles += 1

    print(
        "Profiles missing ontology dimensions: "
        f"{missing_dimension_profiles}"
    )

    if duplicates > 0:

        raise ValueError(
            "Duplicate county profiles detected."
        )

    if missing_dimension_profiles > 0:

        raise ValueError(
            "Some profiles are missing evidence dimensions."
        )

    print(
        "\n✓ County profiles structurally valid"
    )

    if len(
        set(
            counties
        )
    ) == 47:

        print(
            "✓ All 47 Kenya ADM1 units represented"
        )

    else:

        print(
            "⚠ Expected 47 Kenya ADM1 units, "
            f"found {len(set(counties))}"
        )

    print(
        "=========================================="
    )


# ==========================================================
# PRINT STATE SUMMARY
# ==========================================================

def print_state_summary(
    profiles: List[Dict]
):

    print(
        "\nEVIDENCE STATE SUMMARY"
    )

    print(
        "------------------------------------------"
    )

    dimensions = [

        "climate_water",

        "vegetation_productivity",

        "market_access",

        "transport_connectivity",

        "security",

        "population_demand"
    ]

    for dimension in dimensions:

        states = pd.Series(
            [
                profile[
                    dimension
                ][
                    "state"
                ]
                for profile in profiles
            ]
        ).value_counts(
            dropna=False
        )

        print(
            f"\n{dimension}:"
        )

        for state, count in states.items():

            print(
                f"   {state:<48} "
                f"{count:>3}"
            )


# ==========================================================
# PRINT SAMPLE COUNTY
# ==========================================================

def print_sample_profile(
    profiles: List[Dict],
    county: str = "Turkana"
):

    matches = [
        profile
        for profile in profiles
        if str(
            profile[
                "adm1_name"
            ]
        ).lower()
        ==
        county.lower()
    ]

    if not matches:

        return

    profile = matches[
        0
    ]

    print(
        "\n=========================================="
    )

    print(
        f"SAMPLE EVIDENCE PROFILE — "
        f"{profile['adm1_name']}"
    )

    print(
        "=========================================="
    )

    print(
        f"Snapshot date: "
        f"{profile['snapshot_date']}"
    )

    for dimension in [

        "climate_water",

        "vegetation_productivity",

        "soil_land",

        "market_access",

        "transport_connectivity",

        "security",

        "population_demand"
    ]:

        evidence = profile[
            dimension
        ]

        print(
            f"{dimension:<30} "
            f"{evidence['state']}"
        )

    # ------------------------------------------------------
    # Dynamic observation dates
    # ------------------------------------------------------

    climate = profile[
        "climate_water"
    ]

    vegetation = profile[
        "vegetation_productivity"
    ]

    security = profile[
        "security"
    ]

    print(
        "\nDynamic evidence dates:"
    )

    print(
        "   Rainfall: "
        f"{climate['rainfall'].get('observation_date')}"
    )

    print(
        "   Soil moisture: "
        f"{climate['soil_moisture'].get('observation_date')}"
    )

    print(
        "   Vegetation: "
        f"{vegetation['current'].get('observation_date')}"
    )

    print(
        "   Conflict: "
        f"{security.get('observation_date')}"
    )

    cross = profile[
        "cross_dimension"
    ]

    print(
        "\nCross-dimensional evidence:"
    )

    print(
        "   Environmental agreement: "
        f"{cross['environmental_stress_agreement']}"
    )

    print(
        "   Market/transport agreement: "
        f"{cross['market_transport_constraint_agreement']}"
    )

    print(
        "   Multiple interacting constraints: "
        f"{cross['multiple_interacting_constraints']}"
    )


# ==========================================================
# SAVE OUTPUTS
# ==========================================================

def save_outputs(
    profiles: List[Dict]
):

    # ------------------------------------------------------
    # Wide flattened table
    # ------------------------------------------------------

    wide = pd.DataFrame(
        [
            flatten_dict(
                profile
            )
            for profile in profiles
        ]
    )

    wide.to_excel(
        OUTPUT_WIDE_XLSX,
        index=False
    )

    # ------------------------------------------------------
    # Long evidence table
    # ------------------------------------------------------

    long_df = profiles_to_long(
        profiles
    )

    long_df.to_excel(
        OUTPUT_LONG_XLSX,
        index=False
    )

    # ------------------------------------------------------
    # JSON profiles
    # ------------------------------------------------------

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            profiles,
            file,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    print(
        "\n💾 Evidence outputs saved:"
    )

    print(
        f"   {OUTPUT_WIDE_XLSX}"
    )

    print(
        f"   {OUTPUT_LONG_XLSX}"
    )

    print(
        f"   {OUTPUT_JSON}"
    )

    return (
        wide,
        long_df
    )


# ==========================================================
# MAIN INTERPRETER
# ==========================================================

def interpret_current_evidence(
    input_file: Optional[str] = None
) -> Tuple[
    List[Dict],
    pd.DataFrame,
    pd.DataFrame
]:

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL EVIDENCE INTERPRETER"
    )

    print(
        "=========================================="
    )

    # ------------------------------------------------------
    # Locate input
    # ------------------------------------------------------

    if input_file:

        feature_file = Path(
            input_file
        )

    else:

        feature_file = _first_existing_file(
            CURRENT_FEATURE_CANDIDATES
        )

    if (
        feature_file is None
        or
        not feature_file.exists()
    ):

        raise FileNotFoundError(
            "\nCould not find the current AgriIntel "
            "evidence/features dataset.\n\n"
            "Expected it under:\n"
            f"{FEATURE_DIR}\n\n"
            "If build_features.py uses a different "
            "filename, pass it directly to "
            "interpret_current_evidence(input_file=...)."
        )

    print(
        f"Input: {feature_file}"
    )

    # ------------------------------------------------------
    # Load
    # ------------------------------------------------------

    df = _load_table(
        feature_file
    )

    print(
        f"Records loaded: {len(df):,}"
    )

    print(
        f"Columns loaded: {len(df.columns):,}"
    )

    if "adm1_name" not in df.columns:

        raise ValueError(
            "Input dataset must contain 'adm1_name'."
        )

    # ------------------------------------------------------
    # Current snapshot protection
    # ------------------------------------------------------

    if df[
        "adm1_name"
    ].duplicated().any():

        date_col = None

        if "snapshot_date" in df.columns:

            date_col = "snapshot_date"

        elif "date" in df.columns:

            date_col = "date"

        if date_col is None:

            raise ValueError(
                "Multiple rows per county detected and no "
                "'snapshot_date' or 'date' column exists "
                "to select the latest county snapshot."
            )

        df[
            date_col
        ] = pd.to_datetime(
            df[
                date_col
            ],
            errors="coerce"
        )

        df = (
            df
            .sort_values(
                date_col
            )
            .groupby(
                "adm1_name",
                as_index=False
            )
            .tail(
                1
            )
            .reset_index(
                drop=True
            )
        )

        print(
            "   ℹ Multiple dates detected; latest "
            "county snapshot retained."
        )

    # ------------------------------------------------------
    # Discover feature columns
    # ------------------------------------------------------

    print(
        "\n🔎 Discovering evidence features..."
    )

    features = discover_feature_columns(
        df
    )

    for key, value in features.items():

        if key == "soil_variables":

            print(
                f"   {key:<38} "
                f"{len(value)} column(s)"
            )

        else:

            marker = (
                "✓"
                if value
                else "⚠"
            )

            print(
                f"   {marker} {key:<36} "
                f"{value}"
            )

    # ------------------------------------------------------
    # Availability diagnostic
    # ------------------------------------------------------

    print_feature_availability(
        df,
        features
    )

    # ------------------------------------------------------
    # Add spatial percentiles
    # ------------------------------------------------------

    spatial_columns = [

        features.get(
            "road_density"
        ),

        features.get(
            "major_road_density"
        ),

        features.get(
            "marketplace_density"
        ),

        features.get(
            "nearest_marketplace_km"
        ),

        features.get(
            "service_hub_density"
        ),

        features.get(
            "nearest_service_hub_km"
        ),

        features.get(
            "population"
        ),

        features.get(
            "population_density"
        )
    ]

    spatial_columns = [
        col
        for col in spatial_columns
        if col is not None
    ]

    df = add_spatial_percentiles(
        df,
        spatial_columns
    )

    print(
        "\n📊 Spatial context calculated:"
    )

    print(
        f"   {len(spatial_columns)} "
        "structural feature(s)"
    )

    # ------------------------------------------------------
    # Build profiles
    # ------------------------------------------------------

    print(
        "\n🧠 Interpreting county evidence..."
    )

    profiles = []

    for _, row in df.iterrows():

        profile = build_county_profile(
            row,
            features
        )

        profiles.append(
            profile
        )

    print(
        f"   ✓ Created {len(profiles)} "
        "county evidence profiles"
    )

    # ------------------------------------------------------
    # Validate
    # ------------------------------------------------------

    validate_profiles(
        profiles
    )

    # ------------------------------------------------------
    # Summary
    # ------------------------------------------------------

    print_state_summary(
        profiles
    )

    # ------------------------------------------------------
    # Sample
    # ------------------------------------------------------

    print_sample_profile(
        profiles,
        county="Turkana"
    )

    # ------------------------------------------------------
    # Save
    # ------------------------------------------------------

    wide, long_df = save_outputs(
        profiles
    )

    print(
        "\n=========================================="
    )

    print(
        "✅ EVIDENCE INTERPRETATION COMPLETE"
    )

    print(
        "=========================================="
    )

    return (
        profiles,
        wide,
        long_df
    )


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    profiles, wide, long_df = (
        interpret_current_evidence()
    )