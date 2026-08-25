# ==========================================================
# AGRIINTEL AI
# FEATURE ENGINEERING / EVIDENCE LAYER
# ==========================================================
#
# Purpose:
#   Transform the integrated Kenya county-month panel into
#   historically contextualized evidence features.
#
# Input:
#   data/integrated/kenya_county_month_panel.xlsx
#
# Outputs:
#   data/features/kenya_county_month_features.xlsx
#   data/features/kenya_county_month_features.csv
#   data/features/kenya_county_current_evidence.xlsx
#   data/features/kenya_county_current_evidence.csv
#
# Core principles:
#
#   1. Preserve raw measurements.
#   2. Compare dynamic variables with their own historical
#      county + calendar-month distributions.
#   3. Avoid arbitrary investment scores.
#   4. Keep evidence variables interpretable.
#   5. Distinguish current conditions from historical context.
#   6. Do not automatically impute missing observations.
#
# ==========================================================


from pathlib import Path
import warnings

import numpy as np
import pandas as pd


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "integrated"
    / "kenya_county_month_panel.xlsx"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "features"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


MONTHLY_OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_county_month_features.xlsx"
)

MONTHLY_OUTPUT_CSV = (
    OUTPUT_DIR
    / "kenya_county_month_features.csv"
)

CURRENT_OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_county_current_evidence.xlsx"
)

CURRENT_OUTPUT_CSV = (
    OUTPUT_DIR
    / "kenya_county_current_evidence.csv"
)


# ==========================================================
# CONFIGURATION
# ==========================================================

COUNTRY = "Kenya"

EXPECTED_ADM1_UNITS = 47

MIN_BASELINE_OBSERVATIONS = 10

BASELINE_START_YEAR = 2000

# None means:
# use all observations prior to the record being evaluated.
#
# This is preferable for prototype evidence engineering
# because it avoids using future observations to construct
# the historical baseline for an earlier record.

BASELINE_END_YEAR = None


# ==========================================================
# HELPERS
# ==========================================================

def safe_divide(
    numerator,
    denominator
):
    """
    Divide safely, replacing zero denominators with NaN.
    """

    denominator = denominator.replace(
        0,
        np.nan
    )

    return numerator / denominator


# ==========================================================
# LOAD INTEGRATED PANEL
# ==========================================================

def load_panel():

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL FEATURE ENGINEERING"
    )

    print(
        "=========================================="
    )

    print(
        f"Country: {COUNTRY}"
    )

    print(
        "Layer:   Historical evidence engineering"
    )

    print(
        "=========================================="
    )

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"\nIntegrated county panel not found:\n"
            f"{INPUT_FILE}\n\n"
            "Run src/integration/build_county_panel.py first."
        )

    print(
        "\n📂 Loading integrated county panel..."
    )

    print(
        f"   → {INPUT_FILE.name}"
    )

    df = pd.read_excel(
        INPUT_FILE
    )

    required_columns = [
        "adm1_name",
        "date"
    ]

    missing_required = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_required:

        raise ValueError(
            "Integrated panel is missing required columns: "
            f"{missing_required}"
        )

    df[
        "date"
    ] = pd.to_datetime(
        df[
            "date"
        ],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "adm1_name",
            "date"
        ]
    )

    df = (
        df
        .sort_values(
            [
                "adm1_name",
                "date"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    print(
        f"   ✓ Records: {len(df):,}"
    )

    print(
        f"   ✓ Counties: "
        f"{df['adm1_name'].nunique()}"
    )

    print(
        f"   ✓ Period: "
        f"{df['date'].min().strftime('%Y-%m')} "
        f"to "
        f"{df['date'].max().strftime('%Y-%m')}"
    )

    print(
        f"   ✓ Variables: {len(df.columns)}"
    )

    return df


# ==========================================================
# ADD TEMPORAL IDENTIFIERS
# ==========================================================

def add_temporal_identifiers(
    df
):

    print(
        "\n📅 Standardizing temporal identifiers..."
    )

    df = df.copy()

    df[
        "year"
    ] = df[
        "date"
    ].dt.year

    df[
        "month"
    ] = df[
        "date"
    ].dt.month

    df[
        "year_month"
    ] = (
        df[
            "date"
        ]
        .dt.to_period(
            "M"
        )
        .astype(str)
    )

    print(
        "   ✓ Temporal identifiers ready"
    )

    return df


# ==========================================================
# EXPANDING SEASONAL BASELINE
# ==========================================================

def add_expanding_seasonal_baseline(
    df,
    value_column,
    prefix
):
    """
    Construct a historical baseline for each:

        county × calendar month

    using ONLY observations preceding the current record.

    Example:

        Turkana January 2025 rainfall

    is compared with previous Turkana January observations,
    not with rainfall from other months or counties.

    This avoids:
        - mixing seasonality,
        - geographic threshold assumptions,
        - future-data leakage.

    Features produced:

        *_baseline_mean
        *_baseline_std
        *_baseline_median
        *_baseline_count
        *_anomaly
        *_anomaly_pct
        *_zscore

    """

    if value_column not in df.columns:

        print(
            f"   ⚠ {value_column} not found — skipped"
        )

        return df

    print(
        f"\n📊 Historical seasonal baseline: "
        f"{value_column}"
    )

    df = df.copy()

    df[
        value_column
    ] = pd.to_numeric(
        df[
            value_column
        ],
        errors="coerce"
    )

    baseline_mean = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    baseline_std = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    baseline_median = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    baseline_count = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    # ------------------------------------------------------
    # Process county × calendar-month groups
    # ------------------------------------------------------

    grouped = df.groupby(
        [
            "adm1_name",
            "month"
        ],
        sort=False
    )

    for _, group in grouped:

        group = group.sort_values(
            "date"
        )

        values = group[
            value_column
        ].copy()

        # --------------------------------------------------
        # Optional baseline start year
        # --------------------------------------------------

        eligible_values = values.where(
            group[
                "year"
            ] >= BASELINE_START_YEAR
        )

        if BASELINE_END_YEAR is not None:

            eligible_values = (
                eligible_values.where(
                    group[
                        "year"
                    ] <= BASELINE_END_YEAR
                )
            )

        # --------------------------------------------------
        # Shift first:
        # current observation must not form part of its own
        # historical baseline.
        # --------------------------------------------------

        historical = (
            eligible_values
            .shift(1)
        )

        expanding = historical.expanding(
            min_periods=1
        )

        baseline_mean.loc[
            group.index
        ] = expanding.mean()

        baseline_std.loc[
            group.index
        ] = expanding.std(
            ddof=1
        )

        baseline_median.loc[
            group.index
        ] = expanding.median()

        baseline_count.loc[
            group.index
        ] = expanding.count()

    # ------------------------------------------------------
    # Store baseline statistics
    # ------------------------------------------------------

    df[
        f"{prefix}_baseline_mean"
    ] = baseline_mean

    df[
        f"{prefix}_baseline_std"
    ] = baseline_std

    df[
        f"{prefix}_baseline_median"
    ] = baseline_median

    df[
        f"{prefix}_baseline_count"
    ] = baseline_count

    # ------------------------------------------------------
    # Require sufficient history
    # ------------------------------------------------------

    enough_history = (
        df[
            f"{prefix}_baseline_count"
        ]
        >= MIN_BASELINE_OBSERVATIONS
    )

    # ------------------------------------------------------
    # Absolute anomaly
    # ------------------------------------------------------

    df[
        f"{prefix}_anomaly"
    ] = np.where(
        enough_history,
        df[
            value_column
        ]
        -
        df[
            f"{prefix}_baseline_mean"
        ],
        np.nan
    )

    # ------------------------------------------------------
    # Percentage anomaly
    # ------------------------------------------------------

    df[
        f"{prefix}_anomaly_pct"
    ] = np.where(
        enough_history,
        safe_divide(
            df[
                f"{prefix}_anomaly"
            ],
            df[
                f"{prefix}_baseline_mean"
            ]
        )
        *
        100,
        np.nan
    )

    # ------------------------------------------------------
    # Standardized anomaly
    # ------------------------------------------------------

    valid_std = (
        df[
            f"{prefix}_baseline_std"
        ]
        .notna()
        &
        (
            df[
                f"{prefix}_baseline_std"
            ]
            >
            0
        )
    )

    df[
        f"{prefix}_zscore"
    ] = np.where(
        enough_history
        &
        valid_std,
        (
            df[
                value_column
            ]
            -
            df[
                f"{prefix}_baseline_mean"
            ]
        )
        /
        df[
            f"{prefix}_baseline_std"
        ],
        np.nan
    )

    available = (
        df[
            f"{prefix}_zscore"
        ]
        .notna()
        .sum()
    )

    print(
        f"   ✓ Contextualized observations: "
        f"{available:,}"
    )

    return df


# ==========================================================
# YEAR-ON-YEAR CHANGE
# ==========================================================

def add_year_on_year_change(
    df,
    value_column,
    prefix
):
    """
    Compare a variable with the same county and month
    one year earlier.
    """

    if value_column not in df.columns:

        return df

    print(
        f"   → YoY change: {value_column}"
    )

    df = df.copy()

    previous_year = (
        df
        .groupby(
            "adm1_name"
        )[
            value_column
        ]
        .shift(12)
    )

    df[
        f"{prefix}_yoy_change"
    ] = (
        df[
            value_column
        ]
        -
        previous_year
    )

    df[
        f"{prefix}_yoy_change_pct"
    ] = (
        safe_divide(
            df[
                f"{prefix}_yoy_change"
            ],
            previous_year
        )
        *
        100
    )

    return df


# ==========================================================
# ROLLING CHANGE
# ==========================================================

def add_recent_change(
    df,
    value_column,
    prefix
):
    """
    Describe recent movement without imposing thresholds.

    Produces:
        1-month change
        3-month change
        6-month change
    """

    if value_column not in df.columns:

        return df

    print(
        f"   → Recent change: {value_column}"
    )

    df = df.copy()

    grouped = (
        df
        .groupby(
            "adm1_name"
        )[
            value_column
        ]
    )

    for lag in [
        1,
        3,
        6
    ]:

        previous = grouped.shift(
            lag
        )

        df[
            f"{prefix}_change_{lag}m"
        ] = (
            df[
                value_column
            ]
            -
            previous
        )

        df[
            f"{prefix}_change_{lag}m_pct"
        ] = (
            safe_divide(
                df[
                    f"{prefix}_change_{lag}m"
                ],
                previous
            )
            *
            100
        )

    return df


# ==========================================================
# RAINFALL EVIDENCE
# ==========================================================

def build_rainfall_features(
    df
):

    print(
        "\n=========================================="
    )

    print(
        "RAINFALL EVIDENCE"
    )

    print(
        "=========================================="
    )

    if "rainfall_mm" not in df.columns:

        print(
            "⚠ rainfall_mm not available"
        )

        return df

    df = add_expanding_seasonal_baseline(
        df=df,
        value_column="rainfall_mm",
        prefix="rainfall"
    )

    df = add_year_on_year_change(
        df=df,
        value_column="rainfall_mm",
        prefix="rainfall"
    )

    df = add_recent_change(
        df=df,
        value_column="rainfall_mm",
        prefix="rainfall"
    )

    # ------------------------------------------------------
    # 3-month cumulative rainfall anomaly
    #
    # This captures recent accumulated water availability,
    # while respecting county seasonality.
    # ------------------------------------------------------

    if "rainfall_3m_mm" in df.columns:

        df = add_expanding_seasonal_baseline(
            df=df,
            value_column="rainfall_3m_mm",
            prefix="rainfall_3m"
        )

    # ------------------------------------------------------
    # 6-month cumulative rainfall anomaly
    # ------------------------------------------------------

    if "rainfall_6m_mm" in df.columns:

        df = add_expanding_seasonal_baseline(
            df=df,
            value_column="rainfall_6m_mm",
            prefix="rainfall_6m"
        )

    return df


# ==========================================================
# VEGETATION EVIDENCE
# ==========================================================

def build_vegetation_features(
    df
):

    print(
        "\n=========================================="
    )

    print(
        "VEGETATION EVIDENCE"
    )

    print(
        "=========================================="
    )

    if "ndvi" not in df.columns:

        print(
            "⚠ ndvi not available"
        )

        return df

    df = add_expanding_seasonal_baseline(
        df=df,
        value_column="ndvi",
        prefix="ndvi"
    )

    df = add_year_on_year_change(
        df=df,
        value_column="ndvi",
        prefix="ndvi"
    )

    df = add_recent_change(
        df=df,
        value_column="ndvi",
        prefix="ndvi"
    )

    if "ndvi_3m_mean" in df.columns:

        df = add_expanding_seasonal_baseline(
            df=df,
            value_column="ndvi_3m_mean",
            prefix="ndvi_3m"
        )

    return df


# ==========================================================
# SOIL MOISTURE EVIDENCE
# ==========================================================

def build_soil_moisture_features(
    df
):

    print(
        "\n=========================================="
    )

    print(
        "SOIL MOISTURE EVIDENCE"
    )

    print(
        "=========================================="
    )

    if "soil_moisture" not in df.columns:

        print(
            "⚠ soil_moisture not available"
        )

        return df

    df = add_expanding_seasonal_baseline(
        df=df,
        value_column="soil_moisture",
        prefix="soil_moisture"
    )

    df = add_year_on_year_change(
        df=df,
        value_column="soil_moisture",
        prefix="soil_moisture"
    )

    df = add_recent_change(
        df=df,
        value_column="soil_moisture",
        prefix="soil_moisture"
    )

    if "soil_moisture_3m_mean" in df.columns:

        df = add_expanding_seasonal_baseline(
            df=df,
            value_column="soil_moisture_3m_mean",
            prefix="soil_moisture_3m"
        )

    return df


# ==========================================================
# CLIMATE / VEGETATION PERSISTENCE
# ==========================================================

def add_environmental_persistence(
    df
):
    """
    Count consecutive months of below/above historical
    conditions.

    This is not a classification threshold.

    The sign of the historical anomaly itself determines
    whether the observation is below or above its own
    historical expectation.
    """

    print(
        "\n🌍 Building environmental persistence features..."
    )

    df = df.copy()

    variables = {

        "rainfall":
            "rainfall_anomaly",

        "ndvi":
            "ndvi_anomaly",

        "soil_moisture":
            "soil_moisture_anomaly"
    }

    for prefix, anomaly_column in variables.items():

        if anomaly_column not in df.columns:

            continue

        below_column = (
            f"{prefix}_below_baseline"
        )

        above_column = (
            f"{prefix}_above_baseline"
        )

        df[
            below_column
        ] = np.where(
            df[
                anomaly_column
            ].notna(),
            (
                df[
                    anomaly_column
                ]
                <
                0
            ).astype(int),
            np.nan
        )

        df[
            above_column
        ] = np.where(
            df[
                anomaly_column
            ].notna(),
            (
                df[
                    anomaly_column
                ]
                >
                0
            ).astype(int),
            np.nan
        )

        # --------------------------------------------------
        # Consecutive-run helper
        # --------------------------------------------------

        def consecutive_run(
            series
        ):

            output = []

            count = 0

            for value in series:

                if pd.isna(
                    value
                ):

                    count = 0

                    output.append(
                        np.nan
                    )

                elif value == 1:

                    count += 1

                    output.append(
                        count
                    )

                else:

                    count = 0

                    output.append(
                        0
                    )

            return pd.Series(
                output,
                index=series.index
            )

        df[
            f"{prefix}_below_baseline_months"
        ] = (
            df
            .groupby(
                "adm1_name",
                group_keys=False
            )[
                below_column
            ]
            .apply(
                consecutive_run
            )
        )

        df[
            f"{prefix}_above_baseline_months"
        ] = (
            df
            .groupby(
                "adm1_name",
                group_keys=False
            )[
                above_column
            ]
            .apply(
                consecutive_run
            )
        )

    print(
        "   ✓ Persistence features created"
    )

    return df


# ==========================================================
# CLIMATE VARIABILITY
# ==========================================================

def add_climate_variability(
    df
):
    """
    Historical rolling variability indicators.

    These are descriptive measures rather than risk classes.
    """

    print(
        "\n🌦 Building climate variability features..."
    )

    df = df.copy()

    if "rainfall_mm" in df.columns:

        grouped = (
            df
            .groupby(
                "adm1_name"
            )[
                "rainfall_mm"
            ]
        )

        df[
            "rainfall_12m_mean"
        ] = grouped.transform(
            lambda x:
                x.rolling(
                    12,
                    min_periods=6
                ).mean()
        )

        df[
            "rainfall_12m_std"
        ] = grouped.transform(
            lambda x:
                x.rolling(
                    12,
                    min_periods=6
                ).std()
        )

        df[
            "rainfall_12m_cv"
        ] = safe_divide(
            df[
                "rainfall_12m_std"
            ],
            df[
                "rainfall_12m_mean"
            ]
        )

    if "ndvi" in df.columns:

        grouped = (
            df
            .groupby(
                "adm1_name"
            )[
                "ndvi"
            ]
        )

        df[
            "ndvi_12m_mean"
        ] = grouped.transform(
            lambda x:
                x.rolling(
                    12,
                    min_periods=6
                ).mean()
        )

        df[
            "ndvi_12m_std"
        ] = grouped.transform(
            lambda x:
                x.rolling(
                    12,
                    min_periods=6
                ).std()
        )

        df[
            "ndvi_12m_cv"
        ] = safe_divide(
            df[
                "ndvi_12m_std"
            ],
            df[
                "ndvi_12m_mean"
            ]
        )

    print(
        "   ✓ Variability features created"
    )

    return df


# ==========================================================
# CONFLICT EVIDENCE
# ==========================================================

def build_conflict_features(
    df
):
    """
    Conflict evidence is treated differently from climate.

    Zero events are meaningful observations.

    We derive:
        - recent event totals
        - recent fatalities
        - YoY changes
        - violence composition
        - event rates relative to population
        - rolling intensity
    """

    print(
        "\n=========================================="
    )

    print(
        "CONFLICT / SECURITY EVIDENCE"
    )

    print(
        "=========================================="
    )

    df = df.copy()

    if "conflict_events" not in df.columns:

        print(
            "⚠ conflict_events not available"
        )

        return df

    conflict_numeric = [

        "conflict_events",

        "fatalities",

        "political_violence_events",

        "battles",

        "explosions_remote_violence",

        "violence_against_civilians",

        "protests",

        "riots",

        "strategic_developments"
    ]

    for column in conflict_numeric:

        if column in df.columns:

            df[
                column
            ] = pd.to_numeric(
                df[
                    column
                ],
                errors="coerce"
            )

    # ------------------------------------------------------
    # Rolling conflict windows
    # ------------------------------------------------------

    for column in [
        "conflict_events",
        "fatalities",
        "political_violence_events",
        "violence_against_civilians"
    ]:

        if column not in df.columns:

            continue

        grouped = (
            df
            .groupby(
                "adm1_name"
            )[
                column
            ]
        )

        for window in [
            3,
            6,
            12
        ]:

            df[
                f"{column}_{window}m_sum"
            ] = grouped.transform(
                lambda x:
                    x.rolling(
                        window,
                        min_periods=1
                    ).sum()
            )

    # ------------------------------------------------------
    # YoY conflict movement
    # ------------------------------------------------------

    df = add_year_on_year_change(
        df=df,
        value_column="conflict_events",
        prefix="conflict_events"
    )

    if "fatalities" in df.columns:

        df = add_year_on_year_change(
            df=df,
            value_column="fatalities",
            prefix="fatalities"
        )

    # ------------------------------------------------------
    # Conflict event rate per 100,000 population
    # ------------------------------------------------------

    if "population" in df.columns:

        df[
            "conflict_events_per_100k"
        ] = (
            safe_divide(
                df[
                    "conflict_events"
                ],
                df[
                    "population"
                ]
            )
            *
            100000
        )

        if "conflict_events_12m_sum" in df.columns:

            df[
                "conflict_events_12m_per_100k"
            ] = (
                safe_divide(
                    df[
                        "conflict_events_12m_sum"
                    ],
                    df[
                        "population"
                    ]
                )
                *
                100000
            )

        if "fatalities" in df.columns:

            df[
                "fatalities_per_100k"
            ] = (
                safe_divide(
                    df[
                        "fatalities"
                    ],
                    df[
                        "population"
                    ]
                )
                *
                100000
            )

    # ------------------------------------------------------
    # Violence composition
    # ------------------------------------------------------

    if (
        "violence_against_civilians"
        in df.columns
    ):

        df[
            "violence_against_civilians_share"
        ] = (
            safe_divide(
                df[
                    "violence_against_civilians"
                ],
                df[
                    "conflict_events"
                ]
            )
        )

    if (
        "political_violence_events"
        in df.columns
    ):

        df[
            "political_violence_share"
        ] = (
            safe_divide(
                df[
                    "political_violence_events"
                ],
                df[
                    "conflict_events"
                ]
            )
        )

    print(
        "   ✓ Conflict evidence created"
    )

    return df


# ==========================================================
# ACCESSIBILITY EVIDENCE
# ==========================================================

def build_accessibility_features(
    df
):
    """
    Preserve direct infrastructure and market-access evidence.

    No arbitrary weighting is used.

    A few interpretable ratios are derived where useful.
    """

    print(
        "\n=========================================="
    )

    print(
        "ACCESSIBILITY / CONNECTIVITY EVIDENCE"
    )

    print(
        "=========================================="
    )

    df = df.copy()

    # ------------------------------------------------------
    # Major-road share
    # ------------------------------------------------------

    if (
        "major_road_length_km" in df.columns
        and
        "total_road_length_km" in df.columns
    ):

        df[
            "major_road_share"
        ] = safe_divide(
            df[
                "major_road_length_km"
            ],
            df[
                "total_road_length_km"
            ]
        )

    # ------------------------------------------------------
    # Primary-road share
    # ------------------------------------------------------

    if (
        "primary_road_length_km" in df.columns
        and
        "total_road_length_km" in df.columns
    ):

        df[
            "primary_road_share"
        ] = safe_divide(
            df[
                "primary_road_length_km"
            ],
            df[
                "total_road_length_km"
            ]
        )

    # ------------------------------------------------------
    # Markets per 100,000 population
    # ------------------------------------------------------

    if (
        "marketplace_count" in df.columns
        and
        "population" in df.columns
    ):

        df[
            "marketplaces_per_100k_population"
        ] = (
            safe_divide(
                df[
                    "marketplace_count"
                ],
                df[
                    "population"
                ]
            )
            *
            100000
        )

    if (
        "service_hub_count" in df.columns
        and
        "population" in df.columns
    ):

        df[
            "service_hubs_per_100k_population"
        ] = (
            safe_divide(
                df[
                    "service_hub_count"
                ],
                df[
                    "population"
                ]
            )
            *
            100000
        )

    print(
        "   ✓ Accessibility evidence created"
    )

    return df


# ==========================================================
# SOIL / BIOPHYSICAL EVIDENCE
# ==========================================================

def build_soil_features(
    df
):
    """
    Retain soil characteristics as interpretable continuous
    evidence.

    We do NOT classify soils as good/bad here because
    suitability depends on crop and investment objective.
    """

    print(
        "\n=========================================="
    )

    print(
        "SOIL / BIOPHYSICAL EVIDENCE"
    )

    print(
        "=========================================="
    )

    df = df.copy()

    soil_columns = [
        column
        for column in df.columns
        if column.startswith(
            "soil_"
        )
        and
        column not in [
            "soil_moisture",
            "soil_moisture_3m_mean"
        ]
    ]

    print(
        f"   ✓ Soil variables available: "
        f"{len(soil_columns)}"
    )

    for column in soil_columns:

        print(
            f"      • {column}"
        )

    # ------------------------------------------------------
    # Texture balance descriptor
    #
    # This is simply the difference between sand and clay.
    # It is NOT interpreted here as good or bad.
    # ------------------------------------------------------

    if (
        "soil_sand" in df.columns
        and
        "soil_clay" in df.columns
    ):

        df[
            "soil_sand_clay_difference"
        ] = (
            df[
                "soil_sand"
            ]
            -
            df[
                "soil_clay"
            ]
        )

    return df


# ==========================================================
# POPULATION / EXPOSURE EVIDENCE
# ==========================================================

def build_exposure_features(
    df
):
    """
    Keep population exposure explicit rather than embedding
    it in a composite score.
    """

    print(
        "\n=========================================="
    )

    print(
        "POPULATION / EXPOSURE EVIDENCE"
    )

    print(
        "=========================================="
    )

    df = df.copy()

    if "population" in df.columns:

        df[
            "population_log"
        ] = np.log1p(
            df[
                "population"
            ]
        )

    if "population_density" in df.columns:

        df[
            "population_density_log"
        ] = np.log1p(
            df[
                "population_density"
            ]
        )

    print(
        "   ✓ Exposure evidence created"
    )

    return df


# ==========================================================
# CROSS-SIGNAL FEATURES
# ==========================================================

def build_cross_signal_features(
    df
):
    """
    Build interpretable relationships between environmental
    signals.

    These are not final risk classes.

    Examples:
        rainfall below baseline + NDVI below baseline
        rainfall below baseline + soil moisture below baseline

    This lets the future intelligence layer reason about
    corroborating evidence rather than relying on one signal.
    """

    print(
        "\n=========================================="
    )

    print(
        "CROSS-SIGNAL EVIDENCE"
    )

    print(
        "=========================================="
    )

    df = df.copy()

    # ------------------------------------------------------
    # Number of environmental signals below baseline
    # ------------------------------------------------------

    signal_columns = [
        column
        for column in [
            "rainfall_below_baseline",
            "ndvi_below_baseline",
            "soil_moisture_below_baseline"
        ]
        if column in df.columns
    ]

    if signal_columns:

        df[
            "environmental_signals_available"
        ] = (
            df[
                signal_columns
            ]
            .notna()
            .sum(
                axis=1
            )
        )

        df[
            "environmental_signals_below_baseline"
        ] = (
            df[
                signal_columns
            ]
            .fillna(0)
            .sum(
                axis=1
            )
        )

        df[
            "environmental_below_baseline_share"
        ] = (
            safe_divide(
                df[
                    "environmental_signals_below_baseline"
                ],
                df[
                    "environmental_signals_available"
                ]
            )
        )

    # ------------------------------------------------------
    # Standardized environmental evidence
    #
    # Mean z-score is only calculated where at least two
    # signals are available.
    # ------------------------------------------------------

    z_columns = [
        column
        for column in [
            "rainfall_zscore",
            "ndvi_zscore",
            "soil_moisture_zscore"
        ]
        if column in df.columns
    ]

    if z_columns:

        available_count = (
            df[
                z_columns
            ]
            .notna()
            .sum(
                axis=1
            )
        )

        mean_z = (
            df[
                z_columns
            ]
            .mean(
                axis=1,
                skipna=True
            )
        )

        df[
            "environmental_mean_zscore"
        ] = np.where(
            available_count >= 2,
            mean_z,
            np.nan
        )

    print(
        "   ✓ Cross-signal evidence created"
    )

    return df


# ==========================================================
# DATA AVAILABILITY FEATURES
# ==========================================================

def add_data_availability(
    df
):
    """
    Explicitly describe which major dynamic signals are
    available for each county-month.

    This will later help the intelligence engine avoid making
    strong recommendations from incomplete evidence.
    """

    print(
        "\n🔎 Adding evidence availability indicators..."
    )

    df = df.copy()

    major_signals = [
        column
        for column in [
            "rainfall_mm",
            "ndvi",
            "soil_moisture",
            "conflict_events"
        ]
        if column in df.columns
    ]

    for column in major_signals:

        df[
            f"has_{column}"
        ] = (
            df[
                column
            ]
            .notna()
            .astype(int)
        )

    availability_columns = [
        f"has_{column}"
        for column in major_signals
    ]

    if availability_columns:

        df[
            "dynamic_evidence_available_count"
        ] = (
            df[
                availability_columns
            ]
            .sum(
                axis=1
            )
        )

        df[
            "dynamic_evidence_completeness"
        ] = (
            df[
                "dynamic_evidence_available_count"
            ]
            /
            len(
                availability_columns
            )
        )

    print(
        "   ✓ Evidence availability captured"
    )

    return df


# ==========================================================
# BUILD CURRENT COUNTY EVIDENCE SNAPSHOT
# ==========================================================

def build_current_evidence_snapshot(
    df
):
    """
    Build one record per county using the latest available
    row in the integrated panel.

    IMPORTANT:
    Individual indicators may have different latest source
    dates. Therefore we preserve indicator-specific
    observation dates separately.
    """

    print(
        "\n=========================================="
    )

    print(
        "BUILDING CURRENT COUNTY EVIDENCE"
    )

    print(
        "=========================================="
    )

    # ------------------------------------------------------
    # Start with latest panel row per county
    # ------------------------------------------------------

    current = (
        df
        .sort_values(
            [
                "adm1_name",
                "date"
            ]
        )
        .groupby(
            "adm1_name",
            as_index=False
        )
        .tail(1)
        .copy()
    )

    current = current.rename(
        columns={
            "date":
                "snapshot_date"
        }
    )

    # ------------------------------------------------------
    # Attach latest valid observation dates for major
    # dynamic variables.
    # ------------------------------------------------------

    dynamic_variables = {

        "rainfall_mm":
            "rainfall_observation_date",

        "ndvi":
            "ndvi_observation_date",

        "soil_moisture":
            "soil_moisture_observation_date",

        "conflict_events":
            "conflict_observation_date"
    }

    for (
        variable,
        date_column
    ) in dynamic_variables.items():

        if variable not in df.columns:

            continue

        latest_dates = (
            df[
                df[
                    variable
                ].notna()
            ]
            .groupby(
                "adm1_name"
            )[
                "date"
            ]
            .max()
            .rename(
                date_column
            )
        )

        current = current.merge(
            latest_dates,
            on="adm1_name",
            how="left"
        )

    # ------------------------------------------------------
    # IMPORTANT:
    # Latest row can be August 2026 while rainfall or soil
    # moisture ends earlier. We therefore also create a
    # latest-valid value for each core environmental signal.
    # ------------------------------------------------------

    latest_value_variables = [

        "rainfall_mm",

        "rainfall_anomaly_pct",

        "rainfall_zscore",

        "rainfall_below_baseline_months",

        "ndvi",

        "ndvi_anomaly_pct",

        "ndvi_zscore",

        "ndvi_below_baseline_months",

        "soil_moisture",

        "soil_moisture_anomaly_pct",

        "soil_moisture_zscore",

        "soil_moisture_below_baseline_months"
    ]

    for variable in latest_value_variables:

        if variable not in df.columns:

            continue

        valid = (
            df[
                df[
                    variable
                ].notna()
            ][
                [
                    "adm1_name",
                    "date",
                    variable
                ]
            ]
            .sort_values(
                [
                    "adm1_name",
                    "date"
                ]
            )
            .groupby(
                "adm1_name",
                as_index=False
            )
            .tail(1)
        )

        valid = valid[
            [
                "adm1_name",
                variable
            ]
        ].rename(
            columns={
                variable:
                    f"latest_{variable}"
            }
        )

        current = current.merge(
            valid,
            on="adm1_name",
            how="left"
        )

    current = (
        current
        .sort_values(
            "adm1_name"
        )
        .reset_index(
            drop=True
        )
    )

    print(
        f"   ✓ Current evidence profiles: "
        f"{len(current)}"
    )

    return current


# ==========================================================
# VALIDATE FEATURES
# ==========================================================

def validate_features(
    df
):

    print(
        "\n=========================================="
    )

    print(
        "FEATURE DATASET VALIDATION"
    )

    print(
        "=========================================="
    )

    print(
        f"Records: {len(df):,}"
    )

    print(
        f"ADM1 units: "
        f"{df['adm1_name'].nunique()}"
    )

    print(
        f"Variables: "
        f"{len(df.columns)}"
    )

    print(
        f"Period: "
        f"{df['date'].min().strftime('%Y-%m')} "
        f"to "
        f"{df['date'].max().strftime('%Y-%m')}"
    )

    duplicates = (
        df
        .duplicated(
            subset=[
                "adm1_name",
                "date"
            ]
        )
        .sum()
    )

    print(
        f"Duplicate county-months: "
        f"{duplicates:,}"
    )

    if (
        df[
            "adm1_name"
        ]
        .nunique()
        ==
        EXPECTED_ADM1_UNITS
    ):

        print(
            "✓ All 47 counties represented"
        )

    else:

        print(
            "⚠ County count differs from 47"
        )

    # ------------------------------------------------------
    # Feature sanity checks
    # ------------------------------------------------------

    print(
        "\nSelected evidence ranges:"
    )

    variables = [

        "rainfall_anomaly_pct",

        "rainfall_zscore",

        "ndvi_anomaly_pct",

        "ndvi_zscore",

        "soil_moisture_anomaly_pct",

        "soil_moisture_zscore",

        "rainfall_12m_cv",

        "ndvi_12m_cv",

        "conflict_events_12m_sum",

        "conflict_events_12m_per_100k",

        "environmental_mean_zscore",

        "dynamic_evidence_completeness"
    ]

    for column in variables:

        if column not in df.columns:

            continue

        values = pd.to_numeric(
            df[
                column
            ],
            errors="coerce"
        )

        if values.notna().any():

            print(
                f"   {column:<40} "
                f"{values.min():>10.3f} "
                f"→ "
                f"{values.max():>10.3f}"
            )

    if duplicates == 0:

        print(
            "\n✓ Feature dataset passed "
            "basic structural checks."
        )

    else:

        print(
            "\n⚠ Duplicate county-months detected."
        )

    print(
        "=========================================="
    )


# ==========================================================
# SAVE OUTPUTS
# ==========================================================

def save_outputs(
    features,
    current
):

    print(
        "\n💾 Saving AgriIntel evidence datasets..."
    )

    features.to_csv(
        MONTHLY_OUTPUT_CSV,
        index=False
    )

    features.to_excel(
        MONTHLY_OUTPUT_XLSX,
        index=False
    )

    current.to_csv(
        CURRENT_OUTPUT_CSV,
        index=False
    )

    current.to_excel(
        CURRENT_OUTPUT_XLSX,
        index=False
    )

    print(
        f"   ✓ {MONTHLY_OUTPUT_CSV}"
    )

    print(
        f"   ✓ {MONTHLY_OUTPUT_XLSX}"
    )

    print(
        f"   ✓ {CURRENT_OUTPUT_CSV}"
    )

    print(
        f"   ✓ {CURRENT_OUTPUT_XLSX}"
    )


# ==========================================================
# MAIN FEATURE PIPELINE
# ==========================================================

def build_features():

    # ======================================================
    # 1. LOAD
    # ======================================================

    df = load_panel()

    # ======================================================
    # 2. TEMPORAL IDENTIFIERS
    # ======================================================

    df = add_temporal_identifiers(
        df
    )

    # ======================================================
    # 3. ENVIRONMENTAL EVIDENCE
    # ======================================================

    df = build_rainfall_features(
        df
    )

    df = build_vegetation_features(
        df
    )

    df = build_soil_moisture_features(
        df
    )

    # ======================================================
    # 4. ENVIRONMENTAL DYNAMICS
    # ======================================================

    df = add_environmental_persistence(
        df
    )

    df = add_climate_variability(
        df
    )

    # ======================================================
    # 5. SECURITY
    # ======================================================

    df = build_conflict_features(
        df
    )

    # ======================================================
    # 6. ACCESSIBILITY
    # ======================================================

    df = build_accessibility_features(
        df
    )

    # ======================================================
    # 7. BIOPHYSICAL CHARACTERISTICS
    # ======================================================

    df = build_soil_features(
        df
    )

    # ======================================================
    # 8. POPULATION / EXPOSURE
    # ======================================================

    df = build_exposure_features(
        df
    )

    # ======================================================
    # 9. CROSS-SIGNAL EVIDENCE
    # ======================================================

    df = build_cross_signal_features(
        df
    )

    # ======================================================
    # 10. DATA AVAILABILITY
    # ======================================================

    df = add_data_availability(
        df
    )

    # ======================================================
    # 11. VALIDATE
    # ======================================================

    validate_features(
        df
    )

    # ======================================================
    # 12. CURRENT COUNTY SNAPSHOT
    # ======================================================

    current = (
        build_current_evidence_snapshot(
            df
        )
    )

    # ======================================================
    # 13. SAVE
    # ======================================================

    save_outputs(
        features=df,
        current=current
    )

    # ======================================================
    # COMPLETE
    # ======================================================

    print(
        "\n=========================================="
    )

    print(
        "✅ AGRIINTEL FEATURE ENGINEERING COMPLETE"
    )

    print(
        "=========================================="
    )

    print(
        f"Monthly records: "
        f"{len(df):,}"
    )

    print(
        f"Counties: "
        f"{df['adm1_name'].nunique()}"
    )

    print(
        f"Evidence variables: "
        f"{len(df.columns)}"
    )

    print(
        f"Current profiles: "
        f"{len(current)}"
    )

    print(
        "\nOutputs:"
    )

    print(
        f"   {MONTHLY_OUTPUT_XLSX}"
    )

    print(
        f"   {CURRENT_OUTPUT_XLSX}"
    )

    print(
        "\n==========================================\n"
    )

    return df, current


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    features, current = (
        build_features()
    )

    print(
        "\nLatest county evidence sample:"
    )

    preview_columns = [
        column
        for column in [
            "adm1_name",
            "snapshot_date",
            "latest_rainfall_mm",
            "latest_rainfall_anomaly_pct",
            "latest_ndvi",
            "latest_ndvi_anomaly_pct",
            "latest_soil_moisture",
            "latest_soil_moisture_anomaly_pct",
            "conflict_events_12m_sum",
            "road_density_km_per_100km2",
            "nearest_marketplace_km",
            "population_density"
        ]
        if column in current.columns
    ]

    print(
        current[
            preview_columns
        ].head(20)
    )