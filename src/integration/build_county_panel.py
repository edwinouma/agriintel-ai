# ==========================================================
# AGRIINTEL AI
# COUNTY INTELLIGENCE PANEL BUILDER
# ==========================================================
#
# Purpose:
#   Integrate AgriIntel's processed data sources into a
#   standardized Kenya ADM1 analytical panel.
#
# Dynamic / monthly sources:
#   - CHIRPS rainfall
#   - MODIS NDVI
#   - GLDAS soil moisture
#   - ACLED conflict
#
# Static / reference sources:
#   - Soil properties
#   - WorldPop population
#   - OpenStreetMap roads
#   - OpenStreetMap markets / service hubs
#
# Output:
#
#   data/integrated/
#       kenya_county_month_panel.csv
#       kenya_county_month_panel.xlsx
#       kenya_county_static_features.csv
#       kenya_county_static_features.xlsx
#
# Design principle:
#
#   ADM1 × month
#        +
#   static county characteristics
#        =
#   AgriIntel county intelligence panel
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

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "integrated"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# OUTPUT FILES
# ==========================================================

MONTHLY_OUTPUT_CSV = (
    OUTPUT_DIR
    / "kenya_county_month_panel.csv"
)

MONTHLY_OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_county_month_panel.xlsx"
)

STATIC_OUTPUT_CSV = (
    OUTPUT_DIR
    / "kenya_county_static_features.csv"
)

STATIC_OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_county_static_features.xlsx"
)


# ==========================================================
# CONFIGURATION
# ==========================================================

COUNTRY = "Kenya"

ISO3 = "KEN"

EXPECTED_ADM1_UNITS = 47

START_YEAR = 2000

END_YEAR = 2026


# ==========================================================
# INPUT FILE CANDIDATES
# ==========================================================
#
# Some ingestion scripts may have slightly different output
# filenames. We therefore search a short list of expected
# candidates rather than hard-coding only one filename.
#
# ==========================================================


INPUT_FILES = {

    # ------------------------------------------------------
    # Rainfall
    # ------------------------------------------------------

    "rainfall": [

        PROCESSED_DIR
        / "rainfall"
        / "kenya_rainfall_monthly_adm1.xlsx",

        PROCESSED_DIR
        / "rainfall"
        / "kenya_chirps_monthly_adm1.xlsx",

        PROCESSED_DIR
        / "rainfall"
        / "kenya_rainfall_adm1.xlsx"
    ],

    # ------------------------------------------------------
    # Vegetation
    # ------------------------------------------------------

    "vegetation": [

        PROCESSED_DIR
        / "vegetation"
        / "kenya_vegetation_monthly_adm1.xlsx",

        PROCESSED_DIR
        / "vegetation"
        / "kenya_ndvi_monthly_adm1.xlsx",

        PROCESSED_DIR
        / "vegetation"
        / "kenya_modis_ndvi_monthly_adm1.xlsx"
    ],

    # ------------------------------------------------------
    # Soil moisture
    # ------------------------------------------------------

    "soil_moisture": [

        PROCESSED_DIR
        / "soil_moisture"
        / "kenya_soil_moisture_monthly_adm1.xlsx"
    ],

    # ------------------------------------------------------
    # Conflict
    # ------------------------------------------------------

    "conflict": [

        PROCESSED_DIR
        / "conflict"
        / "kenya_conflict_monthly_adm1.xlsx"
    ],

    # ------------------------------------------------------
    # Population
    # ------------------------------------------------------

    "population": [

        PROCESSED_DIR
        / "population"
        / "kenya_population_2025_adm1.xlsx"
    ],

    # ------------------------------------------------------
    # Roads
    # ------------------------------------------------------

    "roads": [

        PROCESSED_DIR
        / "roads"
        / "kenya_road_accessibility_adm1.xlsx",

        PROCESSED_DIR
        / "roads"
        / "kenya_road_network_adm1.xlsx",

        PROCESSED_DIR
        / "roads"
        / "kenya_roads_adm1.xlsx",

        PROCESSED_DIR
        / "roads"
        / "kenya_road_metrics_adm1.xlsx"
    ],

    # ------------------------------------------------------
    # Markets
    # ------------------------------------------------------

    "markets": [

        PROCESSED_DIR
        / "markets"
        / "kenya_market_access_adm1.xlsx",

        PROCESSED_DIR
        / "markets"
        / "kenya_markets_adm1.xlsx"
    ],

    # ------------------------------------------------------
    # Static soil properties
    # ------------------------------------------------------

    "soil": [

        PROCESSED_DIR
        / "soil"
        / "kenya_soil_properties_adm1.xlsx",

        PROCESSED_DIR
        / "soil"
        / "kenya_soil_adm1.xlsx"
    ]
}


# ==========================================================
# FIND INPUT FILE
# ==========================================================

def find_input_file(
    dataset_name
):
    """
    Find the first existing candidate file for a dataset.

    If none of the configured filenames exists, attempt to
    locate an Excel or CSV file in the corresponding
    processed-data directory.
    """

    candidates = INPUT_FILES.get(
        dataset_name,
        []
    )

    # ------------------------------------------------------
    # Try configured filenames
    # ------------------------------------------------------

    for path in candidates:

        if path.exists():

            return path

    # ------------------------------------------------------
    # Fallback: inspect dataset folder
    # ------------------------------------------------------

    dataset_dir = (
        PROCESSED_DIR
        / dataset_name
    )

    if dataset_dir.exists():

        excel_files = sorted(
            dataset_dir.glob(
                "*.xlsx"
            )
        )

        csv_files = sorted(
            dataset_dir.glob(
                "*.csv"
            )
        )

        possible_files = (
            excel_files
            +
            csv_files
        )

        # Avoid obviously unsuitable files
        possible_files = [
            file
            for file in possible_files
            if not file.name.startswith("~$")
        ]

        if len(possible_files) == 1:

            return possible_files[0]

        if len(possible_files) > 1:

            # Prefer filenames containing ADM1
            adm1_files = [
                file
                for file in possible_files
                if "adm1" in file.name.lower()
            ]

            if len(adm1_files) == 1:

                return adm1_files[0]

    return None


# ==========================================================
# READ TABLE
# ==========================================================

def read_table(
    path
):

    suffix = (
        path.suffix
        .lower()
    )

    if suffix == ".xlsx":

        return pd.read_excel(
            path
        )

    if suffix == ".csv":

        return pd.read_csv(
            path
        )

    raise ValueError(
        f"Unsupported input format: {path}"
    )


# ==========================================================
# STANDARDIZE COUNTY NAMES
# ==========================================================

def standardize_adm1_name(
    series
):
    """
    Perform conservative county-name standardization.

    We deliberately avoid aggressive fuzzy matching at this
    stage because ADM1 identifiers should remain auditable.
    """

    series = (
        series
        .astype(str)
        .str.strip()
        .str.replace(
            r"\s+",
            " ",
            regex=True
        )
    )

    replacements = {

        "Elgeyo Marakwet":
            "Elgeyo-Marakwet",

        "Elgeyo-Marakwet County":
            "Elgeyo-Marakwet",

        "Tharaka Nithi":
            "Tharaka",

        "Tharaka-Nithi":
            "Tharaka",

        "Tharaka-Nithi County":
            "Tharaka",

        "Taita-Taveta":
            "Taita Taveta",

        "Taita Taveta County":
            "Taita Taveta",

        "Muranga":
            "Murang'a",

        "Murang’a":
            "Murang'a",

        "Murang'a County":
            "Murang'a",

        "Trans-Nzoia":
            "Trans Nzoia",

        "Uasin-Gishu":
            "Uasin Gishu",

        "West-Pokot":
            "West Pokot"
    }

    return series.replace(
        replacements
    )


# ==========================================================
# FIND COLUMN
# ==========================================================

def find_column(
    df,
    candidates,
    required=False
):
    """
    Find a column using case-insensitive candidate matching.
    """

    column_lookup = {
        str(column).lower():
            column
        for column in df.columns
    }

    for candidate in candidates:

        candidate_lower = (
            candidate.lower()
        )

        if candidate_lower in column_lookup:

            return column_lookup[
                candidate_lower
            ]

    if required:

        raise ValueError(
            "Could not find any of the expected columns: "
            f"{candidates}\n"
            f"Available columns:\n"
            f"{df.columns.tolist()}"
        )

    return None


# ==========================================================
# STANDARDIZE DATE
# ==========================================================

def create_month_date(
    df
):
    """
    Create a standardized first-of-month date column.
    """

    df = df.copy()

    date_column = find_column(
        df,
        [
            "date",
            "month_date",
            "datetime"
        ]
    )

    # ------------------------------------------------------
    # Existing date
    # ------------------------------------------------------

    if date_column is not None:

        df[
            "date"
        ] = pd.to_datetime(
            df[
                date_column
            ],
            errors="coerce"
        )

    # ------------------------------------------------------
    # year_month
    # ------------------------------------------------------

    elif "year_month" in df.columns:

        df[
            "date"
        ] = pd.to_datetime(
            df[
                "year_month"
            ].astype(str),
            errors="coerce"
        )

    # ------------------------------------------------------
    # Separate year + month
    # ------------------------------------------------------

    elif (
        "year" in df.columns
        and
        "month" in df.columns
    ):

        df[
            "date"
        ] = pd.to_datetime(
            {
                "year":
                    pd.to_numeric(
                        df["year"],
                        errors="coerce"
                    ),

                "month":
                    pd.to_numeric(
                        df["month"],
                        errors="coerce"
                    ),

                "day":
                    1
            },
            errors="coerce"
        )

    else:

        raise ValueError(
            "Could not determine monthly date."
        )

    # Normalize every date to month start

    df[
        "date"
    ] = (
        df[
            "date"
        ]
        .dt.to_period(
            "M"
        )
        .dt.to_timestamp()
    )

    return df


# ==========================================================
# STANDARDIZE COUNTY COLUMN
# ==========================================================

def standardize_county_column(
    df
):

    df = df.copy()

    county_column = find_column(
        df,
        [
            "adm1_name",
            "county",
            "county_name",
            "admin1",
            "adm1"
        ],
        required=True
    )

    if county_column != "adm1_name":

        df = df.rename(
            columns={
                county_column:
                    "adm1_name"
            }
        )

    df[
        "adm1_name"
    ] = standardize_adm1_name(
        df[
            "adm1_name"
        ]
    )

    return df


# ==========================================================
# VALIDATE UNIQUE COUNTY-MONTH
# ==========================================================

def validate_monthly_keys(
    df,
    dataset_name
):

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

    if duplicates > 0:

        raise ValueError(
            f"\n{dataset_name} contains "
            f"{duplicates:,} duplicate "
            "ADM1-month records.\n"
            "These should be resolved before integration."
        )


# ==========================================================
# LOAD RAINFALL
# ==========================================================

def load_rainfall():

    print(
        "\n🌧 Loading rainfall..."
    )

    path = find_input_file(
        "rainfall"
    )

    if path is None:

        print(
            "   ⚠ Rainfall file not found"
        )

        return None

    print(
        f"   → {path.name}"
    )

    df = read_table(
        path
    )

    df = standardize_county_column(
        df
    )

    df = create_month_date(
        df
    )

    value_column = find_column(
        df,
        [
            "value",
            "rainfall",
            "rainfall_mm",
            "precipitation",
            "precipitation_mm"
        ],
        required=True
    )

    output = df[
        [
            "adm1_name",
            "date",
            value_column
        ]
    ].copy()

    output = output.rename(
        columns={
            value_column:
                "rainfall_mm"
        }
    )

    output[
        "rainfall_mm"
    ] = pd.to_numeric(
        output[
            "rainfall_mm"
        ],
        errors="coerce"
    )

    validate_monthly_keys(
        output,
        "Rainfall"
    )

    print(
        f"   ✓ {len(output):,} "
        f"county-month records"
    )

    print(
        f"   ✓ "
        f"{output['adm1_name'].nunique()} counties"
    )

    return output


# ==========================================================
# LOAD VEGETATION
# ==========================================================

def load_vegetation():

    print(
        "\n🌿 Loading vegetation..."
    )

    path = find_input_file(
        "vegetation"
    )

    if path is None:

        print(
            "   ⚠ Vegetation file not found"
        )

        return None

    print(
        f"   → {path.name}"
    )

    df = read_table(
        path
    )

    df = standardize_county_column(
        df
    )

    df = create_month_date(
        df
    )

    value_column = find_column(
        df,
        [
            "value",
            "ndvi",
            "mean_ndvi",
            "ndvi_mean"
        ],
        required=True
    )

    output = df[
        [
            "adm1_name",
            "date",
            value_column
        ]
    ].copy()

    output = output.rename(
        columns={
            value_column:
                "ndvi"
        }
    )

    output[
        "ndvi"
    ] = pd.to_numeric(
        output[
            "ndvi"
        ],
        errors="coerce"
    )

    validate_monthly_keys(
        output,
        "Vegetation"
    )

    print(
        f"   ✓ {len(output):,} "
        f"county-month records"
    )

    print(
        f"   ✓ "
        f"{output['adm1_name'].nunique()} counties"
    )

    return output


# ==========================================================
# LOAD SOIL MOISTURE
# ==========================================================

def load_soil_moisture():

    print(
        "\n💧 Loading soil moisture..."
    )

    path = find_input_file(
        "soil_moisture"
    )

    if path is None:

        print(
            "   ⚠ Soil-moisture file not found"
        )

        return None

    print(
        f"   → {path.name}"
    )

    df = read_table(
        path
    )

    df = standardize_county_column(
        df
    )

    df = create_month_date(
        df
    )

    value_column = find_column(
        df,
        [
            "value",
            "soil_moisture",
            "soil_moisture_kg_m2",
            "soilmoisture"
        ],
        required=True
    )

    output = df[
        [
            "adm1_name",
            "date",
            value_column
        ]
    ].copy()

    output = output.rename(
        columns={
            value_column:
                "soil_moisture"
        }
    )

    output[
        "soil_moisture"
    ] = pd.to_numeric(
        output[
            "soil_moisture"
        ],
        errors="coerce"
    )

    validate_monthly_keys(
        output,
        "Soil moisture"
    )

    print(
        f"   ✓ {len(output):,} "
        f"county-month records"
    )

    print(
        f"   ✓ "
        f"{output['adm1_name'].nunique()} counties"
    )

    return output


# ==========================================================
# LOAD CONFLICT
# ==========================================================

def load_conflict():

    print(
        "\n⚔ Loading conflict..."
    )

    path = find_input_file(
        "conflict"
    )

    if path is None:

        print(
            "   ⚠ Conflict file not found"
        )

        return None

    print(
        f"   → {path.name}"
    )

    df = read_table(
        path
    )

    df = standardize_county_column(
        df
    )

    df = create_month_date(
        df
    )

    conflict_columns = [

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

    available = [
        column
        for column in conflict_columns
        if column in df.columns
    ]

    if not available:

        raise ValueError(
            "Conflict dataset contains none of "
            "the expected indicator columns."
        )

    output = df[
        [
            "adm1_name",
            "date"
        ]
        +
        available
    ].copy()

    for column in available:

        output[
            column
        ] = pd.to_numeric(
            output[
                column
            ],
            errors="coerce"
        )

    validate_monthly_keys(
        output,
        "Conflict"
    )

    print(
        f"   ✓ {len(output):,} "
        f"county-month records"
    )

    print(
        f"   ✓ "
        f"{output['adm1_name'].nunique()} counties"
    )

    return output


# ==========================================================
# LOAD POPULATION
# ==========================================================

def load_population():

    print(
        "\n👥 Loading population..."
    )

    path = find_input_file(
        "population"
    )

    if path is None:

        print(
            "   ⚠ Population file not found"
        )

        return None

    print(
        f"   → {path.name}"
    )

    df = read_table(
        path
    )

    df = standardize_county_column(
        df
    )

    columns = [
        "adm1_name"
    ]

    candidate_columns = [
        "value",
        "population",
        "population_density",
        "area_km2",
        "pixel_count",
        "year"
    ]

    for column in candidate_columns:

        if column in df.columns:

            columns.append(
                column
            )

    output = df[
        columns
    ].copy()

    # ------------------------------------------------------
    # Population value
    # ------------------------------------------------------

    if "population" not in output.columns:

        if "value" in output.columns:

            output = output.rename(
                columns={
                    "value":
                        "population"
                }
            )

    elif "value" in output.columns:

        output = output.drop(
            columns=[
                "value"
            ]
        )

    # ------------------------------------------------------
    # Rename year to avoid confusion with monthly year
    # ------------------------------------------------------

    if "year" in output.columns:

        output = output.rename(
            columns={
                "year":
                    "population_year"
            }
        )

    if "population" in output.columns:

        output[
            "population"
        ] = pd.to_numeric(
            output[
                "population"
            ],
            errors="coerce"
        )

    if "population_density" in output.columns:

        output[
            "population_density"
        ] = pd.to_numeric(
            output[
                "population_density"
            ],
            errors="coerce"
        )

    output = (
        output
        .drop_duplicates(
            subset=[
                "adm1_name"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    print(
        f"   ✓ {len(output)} counties"
    )

    return output


# ==========================================================
# LOAD ROADS
# ==========================================================

def load_roads():

    print(
        "\n🛣 Loading roads..."
    )

    path = find_input_file(
        "roads"
    )

    if path is None:

        print(
            "   ⚠ Roads file not found"
        )

        return None

    print(
        f"   → {path.name}"
    )

    df = read_table(
        path
    )

    df = standardize_county_column(
        df
    )

    preferred_columns = [

        "total_road_length_km",

        "major_road_length_km",

        "primary_road_length_km",

        "secondary_road_length_km",

        "tertiary_road_length_km",

        "other_road_length_km",

        "road_density_km_per_100km2",

        "major_road_density_km_per_100km2",

        "area_km2"
    ]

    available = [
        column
        for column in preferred_columns
        if column in df.columns
    ]

    output = df[
        [
            "adm1_name"
        ]
        +
        available
    ].copy()

    # Prevent area collision with population/other sources

    if "area_km2" in output.columns:

        output = output.rename(
            columns={
                "area_km2":
                    "road_area_km2"
            }
        )

    output = (
        output
        .drop_duplicates(
            subset=[
                "adm1_name"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    print(
        f"   ✓ {len(output)} counties"
    )

    return output


# ==========================================================
# LOAD MARKETS
# ==========================================================

def load_markets():

    print(
        "\n🏪 Loading market access..."
    )

    path = find_input_file(
        "markets"
    )

    if path is None:

        print(
            "   ⚠ Market-access file not found"
        )

        return None

    print(
        f"   → {path.name}"
    )

    df = read_table(
        path
    )

    df = standardize_county_column(
        df
    )

    preferred_columns = [

        "marketplace_count",

        "service_hub_count",

        "marketplace_density_per_1000km2",

        "service_hub_density_per_1000km2",

        "nearest_marketplace_km",

        "nearest_service_hub_km",

        "area_km2"
    ]

    available = [
        column
        for column in preferred_columns
        if column in df.columns
    ]

    output = df[
        [
            "adm1_name"
        ]
        +
        available
    ].copy()

    if "area_km2" in output.columns:

        output = output.rename(
            columns={
                "area_km2":
                    "market_area_km2"
            }
        )

    output = (
        output
        .drop_duplicates(
            subset=[
                "adm1_name"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    print(
        f"   ✓ {len(output)} counties"
    )

    return output


# ==========================================================
# LOAD STATIC SOIL PROPERTIES
# ==========================================================

def load_soil():

    print(
        "\n🌱 Loading static soil properties..."
    )

    path = find_input_file(
        "soil"
    )

    if path is None:

        print(
            "   ⚠ Static soil-property file not found"
        )

        return None

    print(
        f"   → {path.name}"
    )

    df = read_table(
        path
    )

    df = standardize_county_column(
        df
    )

    # ------------------------------------------------------
    # Validate expected long-format structure
    # ------------------------------------------------------

    indicator_column = find_column(
        df,
        [
            "indicator",
            "variable",
            "property"
        ],
        required=True
    )

    value_column = find_column(
        df,
        [
            "value",
            "mean",
            "mean_value"
        ],
        required=True
    )

    print(
        f"   ✓ Raw records: {len(df):,}"
    )

    print(
        f"   ✓ Counties: "
        f"{df['adm1_name'].nunique()}"
    )

    print(
        f"   ✓ Soil indicators: "
        f"{df[indicator_column].nunique()}"
    )

    print(
        "   Indicators:"
    )

    for indicator in sorted(
        df[indicator_column]
        .dropna()
        .unique()
    ):

        print(
            f"      • {indicator}"
        )

    # ------------------------------------------------------
    # Ensure values numeric
    # ------------------------------------------------------

    df[
        value_column
    ] = pd.to_numeric(
        df[
            value_column
        ],
        errors="coerce"
    )

    # ------------------------------------------------------
    # Check county-indicator uniqueness
    # ------------------------------------------------------

    duplicates = (
        df
        .duplicated(
            subset=[
                "adm1_name",
                indicator_column
            ]
        )
        .sum()
    )

    if duplicates > 0:

        raise ValueError(
            "\nStatic soil dataset contains "
            f"{duplicates:,} duplicate "
            "county-indicator combinations.\n"
            "These must be resolved before integration."
        )

    # ------------------------------------------------------
    # Convert:
    #
    # adm1_name | indicator | value
    #
    # into:
    #
    # adm1_name | soil_clay | soil_organic_carbon | ...
    #
    # ------------------------------------------------------

    output = (
        df
        .pivot(
            index="adm1_name",
            columns=indicator_column,
            values=value_column
        )
        .reset_index()
    )

    # Remove pivot column name

    output.columns.name = None

    # ------------------------------------------------------
    # Standardize soil variable names
    # ------------------------------------------------------

    rename_map = {}

    for column in output.columns:

        if column == "adm1_name":

            continue

        clean_column = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        # Avoid accidentally producing soil_soil_x

        if not clean_column.startswith(
            "soil_"
        ):

            clean_column = (
                f"soil_{clean_column}"
            )

        rename_map[
            column
        ] = clean_column

    output = output.rename(
        columns=rename_map
    )

    # ------------------------------------------------------
    # Final validation
    # ------------------------------------------------------

    if (
        output[
            "adm1_name"
        ]
        .duplicated()
        .any()
    ):

        raise ValueError(
            "Soil pivot did not produce "
            "one row per county."
        )

    print(
        f"   ✓ Pivoted to "
        f"{len(output)} counties"
    )

    print(
        f"   ✓ Created "
        f"{len(output.columns) - 1} "
        "soil variables"
    )

    print(
        "   ✓ Static soil properties ready"
    )

    return output


# ==========================================================
# BUILD STATIC FEATURE TABLE
# ==========================================================

def build_static_features(
    population,
    roads,
    markets,
    soil
):
    """
    Combine static/reference county characteristics.
    """

    print(
        "\n=========================================="
    )

    print(
        "BUILDING STATIC COUNTY FEATURES"
    )

    print(
        "=========================================="
    )

    datasets = [
        dataset
        for dataset in [
            population,
            roads,
            markets,
            soil
        ]
        if dataset is not None
    ]

    if not datasets:

        print(
            "⚠ No static datasets available."
        )

        return None

    # ------------------------------------------------------
    # Build county universe from available static sources
    # ------------------------------------------------------

    counties = sorted(
        set().union(
            *[
                set(
                    dataset[
                        "adm1_name"
                    ]
                    .dropna()
                    .tolist()
                )
                for dataset in datasets
            ]
        )
    )

    static = pd.DataFrame(
        {
            "adm1_name":
                counties
        }
    )

    # ------------------------------------------------------
    # Merge one source at a time
    # ------------------------------------------------------

    for dataset in datasets:

        new_columns = [
            column
            for column in dataset.columns
            if column != "adm1_name"
        ]

        collisions = [
            column
            for column in new_columns
            if column in static.columns
        ]

        if collisions:

            raise ValueError(
                "Static feature column collision: "
                f"{collisions}"
            )

        static = static.merge(
            dataset,
            on="adm1_name",
            how="left",
            validate="one_to_one"
        )

    static.insert(
        0,
        "country",
        COUNTRY
    )

    static.insert(
        1,
        "iso3",
        ISO3
    )

    static = static.sort_values(
        "adm1_name"
    ).reset_index(
        drop=True
    )

    print(
        f"\n✓ Static feature table: "
        f"{len(static)} counties"
    )

    print(
        f"✓ Static variables: "
        f"{len(static.columns) - 3}"
    )

    return static


# ==========================================================
# BUILD MASTER MONTHLY GRID
# ==========================================================

def build_master_grid(
    dynamic_datasets
):
    """
    Build a complete ADM1 × month grid using the union of
    counties and observed monthly dates.

    The grid is restricted to the configured 2000-2026
    prototype period.
    """

    valid_datasets = [
        dataset
        for dataset in dynamic_datasets
        if dataset is not None
    ]

    if not valid_datasets:

        raise RuntimeError(
            "No dynamic datasets are available "
            "to build the monthly panel."
        )

    counties = sorted(
        set().union(
            *[
                set(
                    dataset[
                        "adm1_name"
                    ]
                    .dropna()
                    .tolist()
                )
                for dataset in valid_datasets
            ]
        )
    )

    all_dates = pd.concat(
        [
            dataset[
                "date"
            ]
            for dataset in valid_datasets
        ],
        ignore_index=True
    )

    all_dates = pd.to_datetime(
        all_dates,
        errors="coerce"
    ).dropna()

    configured_start = pd.Timestamp(
        year=START_YEAR,
        month=1,
        day=1
    )

    configured_end = pd.Timestamp(
        year=END_YEAR,
        month=12,
        day=1
    )

    observed_start = (
        all_dates.min()
        .to_period("M")
        .to_timestamp()
    )

    observed_end = (
        all_dates.max()
        .to_period("M")
        .to_timestamp()
    )

    start_date = max(
        configured_start,
        observed_start
    )

    end_date = min(
        configured_end,
        observed_end
    )

    months = pd.date_range(
        start=start_date,
        end=end_date,
        freq="MS"
    )

    index = pd.MultiIndex.from_product(
        [
            counties,
            months
        ],
        names=[
            "adm1_name",
            "date"
        ]
    )

    panel = (
        index
        .to_frame(
            index=False
        )
    )

    return panel


# ==========================================================
# MERGE DYNAMIC DATA
# ==========================================================

def merge_dynamic_dataset(
    panel,
    dataset,
    dataset_name
):
    """
    Merge one monthly dataset into the master panel.
    """

    if dataset is None:

        return panel

    value_columns = [
        column
        for column in dataset.columns
        if column not in [
            "adm1_name",
            "date"
        ]
    ]

    collisions = [
        column
        for column in value_columns
        if column in panel.columns
    ]

    if collisions:

        raise ValueError(
            f"{dataset_name} would overwrite "
            f"existing columns: {collisions}"
        )

    before = len(
        panel
    )

    panel = panel.merge(
        dataset,
        on=[
            "adm1_name",
            "date"
        ],
        how="left",
        validate="one_to_one"
    )

    if len(panel) != before:

        raise RuntimeError(
            f"{dataset_name} changed the "
            "number of master panel rows."
        )

    return panel


# ==========================================================
# BUILD MONTHLY PANEL
# ==========================================================

def build_monthly_panel(
    rainfall,
    vegetation,
    soil_moisture,
    conflict,
    static
):
    """
    Build the complete AgriIntel county-month panel.
    """

    print(
        "\n=========================================="
    )

    print(
        "BUILDING AGRIINTEL MONTHLY PANEL"
    )

    print(
        "=========================================="
    )

    dynamic_datasets = [
        rainfall,
        vegetation,
        soil_moisture,
        conflict
    ]

    panel = build_master_grid(
        dynamic_datasets
    )

    print(
        f"\n📅 Master grid: "
        f"{len(panel):,} county-months"
    )

    print(
        f"   Counties: "
        f"{panel['adm1_name'].nunique()}"
    )

    print(
        f"   Period: "
        f"{panel['date'].min().date()} "
        f"to "
        f"{panel['date'].max().date()}"
    )

    # ------------------------------------------------------
    # Rainfall
    # ------------------------------------------------------

    panel = merge_dynamic_dataset(
        panel,
        rainfall,
        "Rainfall"
    )

    # ------------------------------------------------------
    # Vegetation
    # ------------------------------------------------------

    panel = merge_dynamic_dataset(
        panel,
        vegetation,
        "Vegetation"
    )

    # ------------------------------------------------------
    # Soil moisture
    # ------------------------------------------------------

    panel = merge_dynamic_dataset(
        panel,
        soil_moisture,
        "Soil moisture"
    )

    # ------------------------------------------------------
    # Conflict
    # ------------------------------------------------------

    panel = merge_dynamic_dataset(
        panel,
        conflict,
        "Conflict"
    )

    # ------------------------------------------------------
    # Static county characteristics
    # ------------------------------------------------------

    if static is not None:

        static_for_merge = (
            static
            .drop(
                columns=[
                    "country",
                    "iso3"
                ],
                errors="ignore"
            )
        )

        before = len(
            panel
        )

        panel = panel.merge(
            static_for_merge,
            on="adm1_name",
            how="left",
            validate="many_to_one"
        )

        if len(panel) != before:

            raise RuntimeError(
                "Static-feature merge changed "
                "the monthly panel row count."
            )

    # ------------------------------------------------------
    # Metadata
    # ------------------------------------------------------

    panel.insert(
        0,
        "country",
        COUNTRY
    )

    panel.insert(
        1,
        "iso3",
        ISO3
    )

    panel[
        "year"
    ] = (
        panel[
            "date"
        ]
        .dt.year
    )

    panel[
        "month"
    ] = (
        panel[
            "date"
        ]
        .dt.month
    )

    panel[
        "year_month"
    ] = (
        panel[
            "date"
        ]
        .dt.to_period(
            "M"
        )
        .astype(str)
    )

    # ------------------------------------------------------
    # Put identifiers first
    # ------------------------------------------------------

    identifier_columns = [
        "country",
        "iso3",
        "adm1_name",
        "date",
        "year",
        "month",
        "year_month"
    ]

    other_columns = [
        column
        for column in panel.columns
        if column not in identifier_columns
    ]

    panel = panel[
        identifier_columns
        +
        other_columns
    ]

    panel = (
        panel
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

    return panel


# ==========================================================
# ADD BASIC DERIVED VARIABLES
# ==========================================================

def add_basic_features(
    panel
):
    """
    Add only simple, non-modelled derived features.

    More sophisticated anomalies, trends, suitability scores
    and investment intelligence belong in the feature-
    engineering layer, not the raw integration layer.
    """

    print(
        "\n🧠 Adding basic integration features..."
    )

    panel = panel.copy()

    # ------------------------------------------------------
    # Rainfall rolling totals
    # ------------------------------------------------------

    if "rainfall_mm" in panel.columns:

        panel[
            "rainfall_3m_mm"
        ] = (
            panel
            .groupby(
                "adm1_name"
            )[
                "rainfall_mm"
            ]
            .transform(
                lambda x:
                    x.rolling(
                        window=3,
                        min_periods=3
                    ).sum()
            )
        )

        panel[
            "rainfall_6m_mm"
        ] = (
            panel
            .groupby(
                "adm1_name"
            )[
                "rainfall_mm"
            ]
            .transform(
                lambda x:
                    x.rolling(
                        window=6,
                        min_periods=6
                    ).sum()
            )
        )

    # ------------------------------------------------------
    # NDVI 3-month mean
    # ------------------------------------------------------

    if "ndvi" in panel.columns:

        panel[
            "ndvi_3m_mean"
        ] = (
            panel
            .groupby(
                "adm1_name"
            )[
                "ndvi"
            ]
            .transform(
                lambda x:
                    x.rolling(
                        window=3,
                        min_periods=3
                    ).mean()
            )
        )

    # ------------------------------------------------------
    # Soil moisture 3-month mean
    # ------------------------------------------------------

    if "soil_moisture" in panel.columns:

        panel[
            "soil_moisture_3m_mean"
        ] = (
            panel
            .groupby(
                "adm1_name"
            )[
                "soil_moisture"
            ]
            .transform(
                lambda x:
                    x.rolling(
                        window=3,
                        min_periods=3
                    ).mean()
            )
        )

    # ------------------------------------------------------
    # Conflict rolling totals
    # ------------------------------------------------------

    if "conflict_events" in panel.columns:

        panel[
            "conflict_events_3m"
        ] = (
            panel
            .groupby(
                "adm1_name"
            )[
                "conflict_events"
            ]
            .transform(
                lambda x:
                    x.rolling(
                        window=3,
                        min_periods=1
                    ).sum()
            )
        )

        panel[
            "conflict_events_12m"
        ] = (
            panel
            .groupby(
                "adm1_name"
            )[
                "conflict_events"
            ]
            .transform(
                lambda x:
                    x.rolling(
                        window=12,
                        min_periods=1
                    ).sum()
            )
        )

    if "fatalities" in panel.columns:

        panel[
            "fatalities_12m"
        ] = (
            panel
            .groupby(
                "adm1_name"
            )[
                "fatalities"
            ]
            .transform(
                lambda x:
                    x.rolling(
                        window=12,
                        min_periods=1
                    ).sum()
            )
        )

    print(
        "   ✓ Basic features added"
    )

    return panel


# ==========================================================
# DATASET VALIDATION
# ==========================================================

def validate_panel(
    panel
):
    """
    Perform structural and completeness diagnostics.

    Missing values are reported rather than automatically
    imputed. Missingness may reflect different source
    coverage and should remain visible at this stage.
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL PANEL VALIDATION"
    )

    print(
        "=========================================="
    )

    print(
        f"Records: "
        f"{len(panel):,}"
    )

    print(
        f"ADM1 units: "
        f"{panel['adm1_name'].nunique()}"
    )

    print(
        f"Columns: "
        f"{len(panel.columns)}"
    )

    print(
        f"Period: "
        f"{panel['date'].min().date()} "
        f"to "
        f"{panel['date'].max().date()}"
    )

    # ------------------------------------------------------
    # Duplicate keys
    # ------------------------------------------------------

    duplicates = (
        panel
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

    # ------------------------------------------------------
    # County count
    # ------------------------------------------------------

    if (
        panel[
            "adm1_name"
        ]
        .nunique()
        != EXPECTED_ADM1_UNITS
    ):

        print(
            f"⚠ Expected "
            f"{EXPECTED_ADM1_UNITS} counties"
        )

    else:

        print(
            "✓ All 47 counties represented"
        )

    # ------------------------------------------------------
    # Missingness
    # ------------------------------------------------------

    print(
        "\nMissing values by analytical variable:"
    )

    identifier_columns = {
        "country",
        "iso3",
        "adm1_name",
        "date",
        "year",
        "month",
        "year_month"
    }

    analytical_columns = [
        column
        for column in panel.columns
        if column not in identifier_columns
    ]

    missing_summary = []

    for column in analytical_columns:

        missing = (
            panel[
                column
            ]
            .isna()
            .sum()
        )

        percentage = (
            missing
            /
            len(panel)
            *
            100
        )

        missing_summary.append(
            (
                column,
                missing,
                percentage
            )
        )

    missing_summary = sorted(
        missing_summary,
        key=lambda x:
            x[2],
        reverse=True
    )

    for (
        column,
        missing,
        percentage
    ) in missing_summary:

        print(
            f"   {column:<40} "
            f"{missing:>7,} "
            f"({percentage:>6.1f}%)"
        )

    # ------------------------------------------------------
    # Core variable ranges
    # ------------------------------------------------------

    print(
        "\nCore variable ranges:"
    )

    core_variables = [

        "rainfall_mm",

        "ndvi",

        "soil_moisture",

        "conflict_events",

        "fatalities",

        "population",

        "population_density",

        "road_density_km_per_100km2",

        "nearest_marketplace_km"
    ]

    for column in core_variables:

        if column not in panel.columns:

            continue

        numeric = pd.to_numeric(
            panel[
                column
            ],
            errors="coerce"
        )

        if numeric.notna().any():

            print(
                f"   {column:<35} "
                f"{numeric.min():,.3f} "
                f"→ "
                f"{numeric.max():,.3f}"
            )

    # ------------------------------------------------------
    # Basic structural verdict
    # ------------------------------------------------------

    if (
        duplicates == 0
        and
        panel[
            "adm1_name"
        ].nunique()
        == EXPECTED_ADM1_UNITS
    ):

        print(
            "\n✓ Integrated panel passed "
            "basic structural checks."
        )

    else:

        print(
            "\n⚠ Integrated panel requires review."
        )

    print(
        "==========================================\n"
    )


# ==========================================================
# SOURCE COVERAGE SUMMARY
# ==========================================================

def print_source_coverage(
    panel
):
    """
    Show how much temporal coverage each major dynamic
    source contributes.
    """

    print(
        "\n=========================================="
    )

    print(
        "SOURCE COVERAGE"
    )

    print(
        "=========================================="
    )

    sources = {

        "Rainfall":
            "rainfall_mm",

        "Vegetation":
            "ndvi",

        "Soil moisture":
            "soil_moisture",

        "Conflict":
            "conflict_events"
    }

    for source_name, column in sources.items():

        if column not in panel.columns:

            print(
                f"{source_name:<20} NOT LOADED"
            )

            continue

        available = panel[
            panel[
                column
            ].notna()
        ]

        if available.empty:

            print(
                f"{source_name:<20} NO VALUES"
            )

            continue

        print(
            f"{source_name:<20} "
            f"{available['date'].min().strftime('%Y-%m')} "
            f"→ "
            f"{available['date'].max().strftime('%Y-%m')} "
            f"| "
            f"{available['adm1_name'].nunique()} counties"
        )

    print(
        "==========================================\n"
    )


# ==========================================================
# SAVE OUTPUTS
# ==========================================================

def save_outputs(
    panel,
    static
):

    print(
        "\n💾 Saving integrated AgriIntel datasets..."
    )

    # ------------------------------------------------------
    # Monthly panel
    # ------------------------------------------------------

    panel.to_csv(
        MONTHLY_OUTPUT_CSV,
        index=False
    )

    panel.to_excel(
        MONTHLY_OUTPUT_XLSX,
        index=False
    )

    print(
        f"   ✓ {MONTHLY_OUTPUT_CSV}"
    )

    print(
        f"   ✓ {MONTHLY_OUTPUT_XLSX}"
    )

    # ------------------------------------------------------
    # Static table
    # ------------------------------------------------------

    if static is not None:

        static.to_csv(
            STATIC_OUTPUT_CSV,
            index=False
        )

        static.to_excel(
            STATIC_OUTPUT_XLSX,
            index=False
        )

        print(
            f"   ✓ {STATIC_OUTPUT_CSV}"
        )

        print(
            f"   ✓ {STATIC_OUTPUT_XLSX}"
        )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def build_county_panel():

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL COUNTY INTELLIGENCE INTEGRATION"
    )

    print(
        "=========================================="
    )

    print(
        f"Country: {COUNTRY}"
    )

    print(
        "Level:   ADM1 × month"
    )

    print(
        "Purpose: Integrated investment intelligence"
    )

    print(
        "=========================================="
    )

    # ======================================================
    # 1. LOAD DYNAMIC DATA
    # ======================================================

    rainfall = (
        load_rainfall()
    )

    vegetation = (
        load_vegetation()
    )

    soil_moisture = (
        load_soil_moisture()
    )

    conflict = (
        load_conflict()
    )

    # ======================================================
    # 2. LOAD STATIC DATA
    # ======================================================

    population = (
        load_population()
    )

    roads = (
        load_roads()
    )

    markets = (
        load_markets()
    )

    soil = (
        load_soil()
    )

    # ======================================================
    # 3. STATIC FEATURE TABLE
    # ======================================================

    static = (
        build_static_features(
            population=population,
            roads=roads,
            markets=markets,
            soil=soil
        )
    )

    # ======================================================
    # 4. MONTHLY PANEL
    # ======================================================

    panel = (
        build_monthly_panel(
            rainfall=rainfall,
            vegetation=vegetation,
            soil_moisture=soil_moisture,
            conflict=conflict,
            static=static
        )
    )

    # ======================================================
    # 5. BASIC DERIVED FEATURES
    # ======================================================

    panel = (
        add_basic_features(
            panel
        )
    )

    # ======================================================
    # 6. VALIDATE
    # ======================================================

    validate_panel(
        panel
    )

    print_source_coverage(
        panel
    )

    # ======================================================
    # 7. SAVE
    # ======================================================

    save_outputs(
        panel=panel,
        static=static
    )

    # ======================================================
    # COMPLETE
    # ======================================================

    print(
        "\n=========================================="
    )

    print(
        "✅ AGRIINTEL COUNTY PANEL COMPLETE"
    )

    print(
        "=========================================="
    )

    print(
        f"\nRecords: "
        f"{len(panel):,}"
    )

    print(
        f"Counties: "
        f"{panel['adm1_name'].nunique()}"
    )

    print(
        f"Variables: "
        f"{len(panel.columns)}"
    )

    print(
        f"Period: "
        f"{panel['date'].min().strftime('%Y-%m')} "
        f"to "
        f"{panel['date'].max().strftime('%Y-%m')}"
    )

    print(
        "\nOutputs:"
    )

    print(
        f"   {MONTHLY_OUTPUT_XLSX}"
    )

    print(
        f"   {STATIC_OUTPUT_XLSX}"
    )

    print(
        "\n==========================================\n"
    )

    return panel


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    panel = (
        build_county_panel()
    )

    print(
        panel.tail(20)
    )