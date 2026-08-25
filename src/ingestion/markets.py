# ==========================================================
# AGRIINTEL AI
# MARKET & SERVICE HUB INGESTION PIPELINE
# ==========================================================
#
# Purpose:
#   Extract agricultural market-access proxies from the
#   Kenya OpenStreetMap dataset already downloaded by
#   roads.py.
#
# Source:
#   OpenStreetMap via Geofabrik
#
# Inputs:
#
#   data/raw/roads/
#       kenya-latest.osm.pbf
#
#   data/processed/boundaries/
#       ken_adm1.gpkg
#
# Outputs:
#
#   data/processed/markets/
#
#       kenya_markets.gpkg
#       kenya_market_access_adm1.csv
#       kenya_market_access_adm1.xlsx
#
# Layers:
#
#   marketplaces
#       Explicit OSM amenity=marketplace locations
#
#   service_hubs
#       OSM city/town/village locations
#
# Initial ADM1 indicators:
#
#   marketplace_count
#   service_hub_count
#   marketplace_density_per_1000km2
#   nearest_marketplace_km
#   nearest_service_hub_km
#
# IMPORTANT:
#
#   These are prototype market-access proxies.
#
#   A later AgriIntel stage will combine:
#
#       roads
#       markets
#       population
#
#   to calculate network/travel accessibility.
#
# ==========================================================


from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_ROADS_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "roads"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "markets"
)

BOUNDARY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "boundaries"
    / "ken_adm1.gpkg"
)

OSM_FILE = (
    RAW_ROADS_DIR
    / "kenya-latest.osm.pbf"
)

MARKET_GPKG = (
    PROCESSED_DIR
    / "kenya_markets.gpkg"
)

SUMMARY_CSV = (
    PROCESSED_DIR
    / "kenya_market_access_adm1.csv"
)

SUMMARY_XLSX = (
    PROCESSED_DIR
    / "kenya_market_access_adm1.xlsx"
)

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================================
# CONFIGURATION
# ==========================================================

COUNTRY = "Kenya"

ISO3 = "KEN"

SOURCE = "OpenStreetMap via Geofabrik"

EXPECTED_ADM1_UNITS = 47


# ==========================================================
# SERVICE HUB CLASSES
# ==========================================================
#
# Based on the Kenya OSM points layer:
#
#   village = 8,692
#   town    =   336
#   city    =     9
#
# These provide a useful prototype settlement/service-centre
# layer.
#
# We deliberately exclude:
#
#   hamlet
#   locality
#   neighbourhood
#   suburb
#   quarter
#   isolated_dwelling
#   farm
#
# because these could overstate accessibility simply because
# of differences in OSM mapping density.
#
# ==========================================================

SERVICE_HUB_CLASSES = {
    "city",
    "town",
    "village"
}


# ==========================================================
# LOAD BOUNDARIES
# ==========================================================

def load_boundaries():

    if not BOUNDARY_FILE.exists():

        raise FileNotFoundError(
            "\nKenya ADM1 boundary file was not found:\n"
            f"{BOUNDARY_FILE}\n\n"
            "Run src/ingestion/boundaries.py first."
        )

    print(
        "\n🌍 Loading Kenya ADM1 boundaries..."
    )

    boundaries = gpd.read_file(
        BOUNDARY_FILE
    )

    if boundaries.empty:

        raise ValueError(
            "Kenya ADM1 boundary dataset is empty."
        )

    if "adm1_name" not in boundaries.columns:

        raise ValueError(
            "Column 'adm1_name' was not found."
        )

    boundaries = boundaries[
        boundaries.geometry.notna()
    ].copy()

    boundaries = boundaries[
        ~boundaries.geometry.is_empty
    ].copy()

    if boundaries.crs is None:

        raise ValueError(
            "Boundary dataset has no CRS."
        )

    invalid = (
        ~boundaries.geometry.is_valid
    ).sum()

    if invalid > 0:

        print(
            f"   ⚠ Repairing {invalid} invalid geometries..."
        )

        boundaries[
            "geometry"
        ] = (
            boundaries
            .geometry
            .buffer(0)
        )

    print(
        f"   ✓ Loaded {len(boundaries)} administrative units"
    )

    if len(boundaries) != EXPECTED_ADM1_UNITS:

        print(
            f"   ⚠ Expected {EXPECTED_ADM1_UNITS} counties"
        )

    return boundaries


# ==========================================================
# CHECK OSM FILE
# ==========================================================

def check_osm_file():
    """
    Reuse the Kenya PBF downloaded by roads.py.
    """

    print(
        "\n🗺 Checking Kenya OpenStreetMap extract..."
    )

    if not OSM_FILE.exists():

        raise FileNotFoundError(
            "\nKenya OSM PBF was not found:\n"
            f"{OSM_FILE}\n\n"
            "Run src/ingestion/roads.py first."
        )

    size_mb = (
        OSM_FILE.stat().st_size
        / 1024
        / 1024
    )

    if OSM_FILE.stat().st_size < 1_000_000:

        raise RuntimeError(
            "\nKenya OSM PBF appears incomplete."
        )

    print(
        f"   ✓ Found: {OSM_FILE.name}"
    )

    print(
        f"   ✓ Size: {size_mb:,.1f} MB"
    )

    return OSM_FILE


# ==========================================================
# READ OSM POINTS
# ==========================================================

def read_osm_points(
    osm_file
):
    """
    Read OSM point features.

    The Kenya Geofabrik PBF exposes the following relevant
    fields through GDAL/pyogrio:

        name
        place
        other_tags
        geometry

    Importantly, amenity is NOT exposed as a standalone
    column in this PBF schema. Marketplace tags therefore
    need to be extracted from other_tags.
    """

    print(
        "\n📍 Reading OpenStreetMap point features..."
    )

    try:

        points = gpd.read_file(
            osm_file,
            layer="points",
            engine="pyogrio"
        )

    except Exception as error:

        raise RuntimeError(
            "\nCould not read OSM points layer.\n\n"
            "Make sure pyogrio is installed:\n\n"
            "pip install pyogrio\n\n"
            f"Original error:\n{error}"
        )

    if points.empty:

        raise RuntimeError(
            "OSM points layer is empty."
        )

    if points.crs is None:

        raise ValueError(
            "OSM points layer has no CRS."
        )

    print(
        f"   ✓ Loaded {len(points):,} OSM points"
    )

    print(
        f"   ✓ CRS: {points.crs}"
    )

    return points


# ==========================================================
# EXTRACT MARKETPLACES
# ==========================================================

def extract_marketplaces(
    points
):
    """
    Extract explicitly mapped OSM marketplaces.

    The Kenya Geofabrik PBF does not expose 'amenity' as a
    dedicated column. Instead it is stored in other_tags as:

        "amenity"=>"marketplace"

    For robustness, this function supports both:
        1. dedicated amenity column, if available;
        2. other_tags fallback.
    """

    print(
        "\n🏪 Extracting marketplaces..."
    )

    # ------------------------------------------------------
    # METHOD 1
    # Dedicated amenity column
    # ------------------------------------------------------

    if "amenity" in points.columns:

        amenity = (
            points[
                "amenity"
            ]
            .fillna("")
            .astype(str)
            .str.lower()
            .str.strip()
        )

        market_mask = (
            amenity == "marketplace"
        )

        extraction_method = (
            "dedicated amenity field"
        )

    # ------------------------------------------------------
    # METHOD 2
    # Parse amenity from other_tags
    # ------------------------------------------------------

    elif "other_tags" in points.columns:

        tags = (
            points[
                "other_tags"
            ]
            .fillna("")
            .astype(str)
        )

        market_mask = (
            tags.str.contains(
                '"amenity"=>"marketplace"',
                regex=False,
                na=False
            )
        )

        extraction_method = (
            "OSM other_tags"
        )

    else:

        raise ValueError(
            "\nCould not extract marketplaces.\n"
            "Neither 'amenity' nor 'other_tags' exists "
            "in the OSM points layer."
        )

    markets = points[
        market_mask
    ].copy()

    markets = markets[
        markets.geometry.notna()
    ].copy()

    markets = markets[
        ~markets.geometry.is_empty
    ].copy()

    # ------------------------------------------------------
    # Standardized fields
    # ------------------------------------------------------

    markets[
        "amenity"
    ] = "marketplace"

    markets[
        "feature_type"
    ] = "marketplace"

    markets[
        "market_class"
    ] = "marketplace"

    if "name" not in markets.columns:

        markets[
            "name"
        ] = None

    # ------------------------------------------------------
    # Named vs unnamed
    # ------------------------------------------------------

    markets[
        "has_name"
    ] = (
        markets[
            "name"
        ]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    )

    named_count = int(
        markets[
            "has_name"
        ].sum()
    )

    unnamed_count = (
        len(markets)
        - named_count
    )

    print(
        f"   ✓ Extraction method: "
        f"{extraction_method}"
    )

    print(
        f"   ✓ Explicit marketplaces: "
        f"{len(markets):,}"
    )

    print(
        f"   ✓ Named marketplaces: "
        f"{named_count:,}"
    )

    print(
        f"   ✓ Unnamed marketplaces: "
        f"{unnamed_count:,}"
    )

    return markets


# ==========================================================
# EXTRACT SERVICE HUBS
# ==========================================================

def extract_service_hubs(
    points
):
    """
    Extract OSM city, town and village locations.

    These are settlement/service-centre proxies and are kept
    separately from explicitly mapped marketplaces.
    """

    print(
        "\n🏙 Extracting urban/service hubs..."
    )

    if "place" not in points.columns:

        raise ValueError(
            "\nOSM points layer does not contain "
            "the 'place' field."
        )

    place = (
        points[
            "place"
        ]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    hubs = points[
        place.isin(
            SERVICE_HUB_CLASSES
        )
    ].copy()

    hubs = hubs[
        hubs.geometry.notna()
    ].copy()

    hubs = hubs[
        ~hubs.geometry.is_empty
    ].copy()

    hubs[
        "place_class"
    ] = (
        hubs[
            "place"
        ]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    hubs[
        "feature_type"
    ] = "service_hub"

    if "name" not in hubs.columns:

        hubs[
            "name"
        ] = None

    hubs[
        "has_name"
    ] = (
        hubs[
            "name"
        ]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    )

    print(
        f"   ✓ Service hubs: "
        f"{len(hubs):,}"
    )

    if not hubs.empty:

        print(
            "\n   Hub classes:"
        )

        print(
            hubs[
                "place_class"
            ]
            .value_counts()
            .to_string()
        )

    return hubs


# ==========================================================
# ASSIGN FEATURES TO COUNTIES
# ==========================================================

def assign_counties(
    features,
    boundaries
):
    """
    Spatially assign point features to ADM1 counties.

    First uses 'within'.

    Any points not assigned by 'within' are checked using
    'intersects'. This helps retain points located exactly
    on county boundaries.
    """

    if features.empty:

        features[
            "adm1_name"
        ] = None

        return features

    county_gdf = (
        boundaries[
            [
                "adm1_name",
                "geometry"
            ]
        ]
        .to_crs(
            features.crs
        )
    )

    # ------------------------------------------------------
    # Primary assignment: within
    # ------------------------------------------------------

    assigned = gpd.sjoin(
        features,
        county_gdf,
        how="left",
        predicate="within"
    )

    if "index_right" in assigned.columns:

        assigned = assigned.drop(
            columns=[
                "index_right"
            ]
        )

    # ------------------------------------------------------
    # Boundary fallback
    # ------------------------------------------------------

    missing_mask = (
        assigned[
            "adm1_name"
        ]
        .isna()
    )

    if missing_mask.any():

        missing_features = (
            assigned[
                missing_mask
            ]
            .drop(
                columns=[
                    "adm1_name"
                ],
                errors="ignore"
            )
            .copy()
        )

        fallback = gpd.sjoin(
            missing_features,
            county_gdf,
            how="left",
            predicate="intersects"
        )

        # A point exactly on a shared boundary could
        # theoretically match two counties. Keep one match
        # so the feature is not double-counted.
        fallback = (
            fallback
            .reset_index()
            .drop_duplicates(
                subset="index",
                keep="first"
            )
            .set_index(
                "index"
            )
        )

        fallback_counties = (
            fallback[
                "adm1_name"
            ]
        )

        assigned.loc[
            fallback_counties.index,
            "adm1_name"
        ] = fallback_counties

    return assigned


# ==========================================================
# COUNTY AREA
# ==========================================================

def calculate_county_areas(
    boundaries
):
    """
    Calculate county area in km².
    """

    try:

        projected = (
            boundaries
            .to_crs(
                "ESRI:102022"
            )
            .copy()
        )

    except Exception:

        projected = (
            boundaries
            .to_crs(
                "EPSG:6933"
            )
            .copy()
        )

    projected[
        "area_km2"
    ] = (
        projected
        .geometry
        .area
        / 1_000_000.0
    )

    return (
        projected[
            [
                "adm1_name",
                "area_km2"
            ]
        ]
        .drop_duplicates(
            "adm1_name"
        )
    )


# ==========================================================
# COUNTY REPRESENTATIVE POINTS
# ==========================================================

def build_county_points(
    boundaries
):
    """
    Generate an internal representative point for each county.

    representative_point() is used instead of centroid because
    centroids of irregular/coastal counties can fall outside
    their polygons.
    """

    counties = boundaries[
        [
            "adm1_name",
            "geometry"
        ]
    ].copy()

    counties[
        "geometry"
    ] = (
        counties
        .geometry
        .representative_point()
    )

    return counties


# ==========================================================
# DISTANCE TO NEAREST FEATURE
# ==========================================================

def nearest_distance(
    county_points,
    features,
    output_column
):
    """
    Calculate straight-line distance from each county's
    representative point to the nearest feature.

    Distance is returned in kilometres.

    IMPORTANT:
        This is a prototype geometric accessibility proxy,
        NOT travel distance or travel time.

        AgriIntel can later replace/complement this with
        road-network accessibility.
    """

    result = county_points[
        [
            "adm1_name",
            "geometry"
        ]
    ].copy()

    if features.empty:

        result[
            output_column
        ] = np.nan

        return result[
            [
                "adm1_name",
                output_column
            ]
        ]

    # ------------------------------------------------------
    # Metric CRS
    # ------------------------------------------------------

    try:

        county_projected = (
            result
            .to_crs(
                "ESRI:102022"
            )
        )

        feature_projected = (
            features
            .to_crs(
                "ESRI:102022"
            )
        )

    except Exception:

        county_projected = (
            result
            .to_crs(
                "EPSG:6933"
            )
        )

        feature_projected = (
            features
            .to_crs(
                "EPSG:6933"
            )
        )

    # ------------------------------------------------------
    # Nearest feature
    # ------------------------------------------------------

    nearest = gpd.sjoin_nearest(
        county_projected,
        feature_projected[
            [
                "geometry"
            ]
        ],
        how="left",
        distance_col="_distance_m"
    )

    # ------------------------------------------------------
    # Handle equal-distance duplicate matches
    # ------------------------------------------------------

    nearest = (
        nearest
        .groupby(
            "adm1_name",
            as_index=False
        )[
            "_distance_m"
        ]
        .min()
    )

    nearest[
        output_column
    ] = (
        nearest[
            "_distance_m"
        ]
        / 1000.0
    )

    return nearest[
        [
            "adm1_name",
            output_column
        ]
    ]


# ==========================================================
# AGGREGATE COUNTY INDICATORS
# ==========================================================

def aggregate_county_markets(
    markets,
    hubs,
    boundaries
):
    """
    Create initial ADM1 market-access features.
    """

    print(
        "\n📊 Calculating county market indicators..."
    )

    # ------------------------------------------------------
    # County base
    # ------------------------------------------------------

    summary = pd.DataFrame(
        {
            "adm1_name":
                boundaries[
                    "adm1_name"
                ]
                .unique()
        }
    )

    # ------------------------------------------------------
    # Marketplace count
    # ------------------------------------------------------

    market_counts = (
        markets[
            markets[
                "adm1_name"
            ].notna()
        ]
        .groupby(
            "adm1_name"
        )
        .size()
        .rename(
            "marketplace_count"
        )
        .reset_index()
    )

    # ------------------------------------------------------
    # Service hub count
    # ------------------------------------------------------

    hub_counts = (
        hubs[
            hubs[
                "adm1_name"
            ].notna()
        ]
        .groupby(
            "adm1_name"
        )
        .size()
        .rename(
            "service_hub_count"
        )
        .reset_index()
    )

    # ------------------------------------------------------
    # Optional hub breakdown
    # ------------------------------------------------------

    hub_breakdown = (
        hubs[
            hubs[
                "adm1_name"
            ].notna()
        ]
        .pivot_table(
            index="adm1_name",
            columns="place_class",
            values="geometry",
            aggfunc="count",
            fill_value=0
        )
        .reset_index()
    )

    for hub_class in [
        "city",
        "town",
        "village"
    ]:

        if hub_class not in hub_breakdown.columns:

            hub_breakdown[
                hub_class
            ] = 0

    hub_breakdown = (
        hub_breakdown[
            [
                "adm1_name",
                "city",
                "town",
                "village"
            ]
        ]
        .rename(
            columns={
                "city":
                    "city_count",
                "town":
                    "town_count",
                "village":
                    "village_count"
            }
        )
    )

    # ------------------------------------------------------
    # Merge counts
    # ------------------------------------------------------

    summary = summary.merge(
        market_counts,
        on="adm1_name",
        how="left"
    )

    summary = summary.merge(
        hub_counts,
        on="adm1_name",
        how="left"
    )

    summary = summary.merge(
        hub_breakdown,
        on="adm1_name",
        how="left"
    )

    count_columns = [
        "marketplace_count",
        "service_hub_count",
        "city_count",
        "town_count",
        "village_count"
    ]

    summary[
        count_columns
    ] = (
        summary[
            count_columns
        ]
        .fillna(0)
        .astype(int)
    )

    # ------------------------------------------------------
    # County area
    # ------------------------------------------------------

    areas = (
        calculate_county_areas(
            boundaries
        )
    )

    summary = summary.merge(
        areas,
        on="adm1_name",
        how="left"
    )

    # ------------------------------------------------------
    # Density indicators
    # ------------------------------------------------------

    summary[
        "marketplace_density_per_1000km2"
    ] = (
        summary[
            "marketplace_count"
        ]
        /
        summary[
            "area_km2"
        ]
        * 1000.0
    )

    summary[
        "service_hub_density_per_1000km2"
    ] = (
        summary[
            "service_hub_count"
        ]
        /
        summary[
            "area_km2"
        ]
        * 1000.0
    )

    # ------------------------------------------------------
    # Distance measures
    # ------------------------------------------------------

    county_points = (
        build_county_points(
            boundaries
        )
    )

    nearest_market = (
        nearest_distance(
            county_points=county_points,
            features=markets,
            output_column=(
                "nearest_marketplace_km"
            )
        )
    )

    nearest_hub = (
        nearest_distance(
            county_points=county_points,
            features=hubs,
            output_column=(
                "nearest_service_hub_km"
            )
        )
    )

    summary = summary.merge(
        nearest_market,
        on="adm1_name",
        how="left"
    )

    summary = summary.merge(
        nearest_hub,
        on="adm1_name",
        how="left"
    )

    # ------------------------------------------------------
    # Metadata
    # ------------------------------------------------------

    summary.insert(
        0,
        "country",
        COUNTRY
    )

    summary.insert(
        1,
        "iso3",
        ISO3
    )

    summary[
        "source"
    ] = SOURCE

    summary = (
        summary
        .sort_values(
            "adm1_name"
        )
        .reset_index(
            drop=True
        )
    )

    return summary


# ==========================================================
# VALIDATE
# ==========================================================

def validate_markets(
    summary,
    markets,
    hubs
):
    """
    Validate market-access dataset.
    """

    print(
        "\n=========================================="
    )

    print(
        "MARKET ACCESS DATASET VALIDATION"
    )

    print(
        "=========================================="
    )

    print(
        f"Records: "
        f"{len(summary):,}"
    )

    print(
        f"ADM1 units: "
        f"{summary['adm1_name'].nunique()}"
    )

    duplicates = (
        summary
        .duplicated(
            subset=[
                "iso3",
                "adm1_name"
            ]
        )
        .sum()
    )

    print(
        f"Duplicate counties: "
        f"{duplicates:,}"
    )

    print(
        f"Explicit marketplaces: "
        f"{len(markets):,}"
    )

    print(
        f"Service hubs: "
        f"{len(hubs):,}"
    )

    assigned_markets = (
        markets[
            "adm1_name"
        ]
        .notna()
        .sum()
    )

    assigned_hubs = (
        hubs[
            "adm1_name"
        ]
        .notna()
        .sum()
    )

    print(
        f"Mapped marketplaces assigned to counties: "
        f"{assigned_markets:,}/"
        f"{len(markets):,}"
    )

    print(
        f"Service hubs assigned to counties: "
        f"{assigned_hubs:,}/"
        f"{len(hubs):,}"
    )

    # ------------------------------------------------------
    # Coverage
    # ------------------------------------------------------

    counties_with_markets = (
        summary[
            "marketplace_count"
        ]
        .gt(0)
        .sum()
    )

    counties_with_hubs = (
        summary[
            "service_hub_count"
        ]
        .gt(0)
        .sum()
    )

    print(
        f"\nCounties with ≥1 mapped marketplace: "
        f"{counties_with_markets}/"
        f"{EXPECTED_ADM1_UNITS}"
    )

    print(
        f"Counties with no mapped marketplace: "
        f"{EXPECTED_ADM1_UNITS - counties_with_markets}"
    )

    print(
        f"Counties with ≥1 service hub: "
        f"{counties_with_hubs}/"
        f"{EXPECTED_ADM1_UNITS}"
    )

    # ------------------------------------------------------
    # Counts
    # ------------------------------------------------------

    print(
        f"\nMarketplace count range: "
        f"{summary['marketplace_count'].min()} "
        f"to "
        f"{summary['marketplace_count'].max()}"
    )

    print(
        f"Service hub count range: "
        f"{summary['service_hub_count'].min()} "
        f"to "
        f"{summary['service_hub_count'].max()}"
    )

    # ------------------------------------------------------
    # Distance ranges
    # ------------------------------------------------------

    market_distance = (
        summary[
            "nearest_marketplace_km"
        ]
        .dropna()
    )

    if not market_distance.empty:

        print(
            f"Nearest marketplace distance range: "
            f"{market_distance.min():,.1f} "
            f"to "
            f"{market_distance.max():,.1f} km"
        )

    hub_distance = (
        summary[
            "nearest_service_hub_km"
        ]
        .dropna()
    )

    if not hub_distance.empty:

        print(
            f"Nearest service hub distance range: "
            f"{hub_distance.min():,.1f} "
            f"to "
            f"{hub_distance.max():,.1f} km"
        )

    # ------------------------------------------------------
    # Missing indicators
    # ------------------------------------------------------

    required_columns = [
        "marketplace_count",
        "service_hub_count",
        "marketplace_density_per_1000km2",
        "service_hub_density_per_1000km2",
        "nearest_marketplace_km",
        "nearest_service_hub_km"
    ]

    missing = (
        summary[
            required_columns
        ]
        .isna()
        .sum()
    )

    print(
        "\nMissing indicator values:"
    )

    print(
        missing.to_string()
    )

    # ------------------------------------------------------
    # Structural validation
    # ------------------------------------------------------

    if (
        len(summary)
        == EXPECTED_ADM1_UNITS
        and summary[
            "adm1_name"
        ].nunique()
        == EXPECTED_ADM1_UNITS
        and duplicates == 0
    ):

        print(
            "\n✓ Market dataset passed "
            "ADM1 structural checks."
        )

    else:

        print(
            "\n⚠ Market dataset requires review."
        )

    print(
        "==========================================\n"
    )


# ==========================================================
# SAVE SPATIAL DATA
# ==========================================================

def save_spatial_data(
    markets,
    hubs
):
    """
    Preserve marketplace and service-hub spatial layers.
    """

    print(
        "\n💾 Saving market spatial layers..."
    )

    if MARKET_GPKG.exists():

        MARKET_GPKG.unlink()

    # ------------------------------------------------------
    # Marketplaces
    # ------------------------------------------------------

    market_columns = [
        column
        for column in [
            "osm_id",
            "name",
            "amenity",
            "market_class",
            "feature_type",
            "has_name",
            "adm1_name",
            "geometry"
        ]
        if column in markets.columns
    ]

    if not markets.empty:

        market_output = (
            markets[
                market_columns
            ]
            .to_crs(
                "EPSG:4326"
            )
        )

        market_output.to_file(
            MARKET_GPKG,
            layer="marketplaces",
            driver="GPKG"
        )

    # ------------------------------------------------------
    # Service hubs
    # ------------------------------------------------------

    hub_columns = [
        column
        for column in [
            "osm_id",
            "name",
            "place",
            "place_class",
            "feature_type",
            "has_name",
            "adm1_name",
            "geometry"
        ]
        if column in hubs.columns
    ]

    if not hubs.empty:

        hub_output = (
            hubs[
                hub_columns
            ]
            .to_crs(
                "EPSG:4326"
            )
        )

        hub_output.to_file(
            MARKET_GPKG,
            layer="service_hubs",
            driver="GPKG"
        )

    print(
        f"   ✓ {MARKET_GPKG}"
    )


# ==========================================================
# SAVE COUNTY SUMMARY
# ==========================================================

def save_summary(
    summary
):

    summary.to_csv(
        SUMMARY_CSV,
        index=False
    )

    summary.to_excel(
        SUMMARY_XLSX,
        index=False
    )

    print(
        "\n💾 County market indicators saved:"
    )

    print(
        f"   {SUMMARY_CSV}"
    )

    print(
        f"   {SUMMARY_XLSX}"
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def ingest_markets():
    """
    Complete AgriIntel market-access ingestion pipeline.
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL MARKET ACCESS INGESTION"
    )

    print(
        "=========================================="
    )

    print(
        f"Country: {COUNTRY}"
    )

    print(
        f"Source:  {SOURCE}"
    )

    print(
        "Markets: OSM amenity=marketplace"
    )

    print(
        "Hubs:    city/town/village"
    )

    print(
        "Level:   Kenya ADM1"
    )

    print(
        "=========================================="
    )

    # ------------------------------------------------------
    # 1. Boundaries
    # ------------------------------------------------------

    boundaries = (
        load_boundaries()
    )

    # ------------------------------------------------------
    # 2. Reuse Kenya PBF
    # ------------------------------------------------------

    osm_file = (
        check_osm_file()
    )

    # ------------------------------------------------------
    # 3. Read points
    # ------------------------------------------------------

    points = (
        read_osm_points(
            osm_file
        )
    )

    # ------------------------------------------------------
    # 4. Extract marketplaces
    # ------------------------------------------------------

    markets = (
        extract_marketplaces(
            points
        )
    )

    # ------------------------------------------------------
    # 5. Extract service hubs
    # ------------------------------------------------------

    hubs = (
        extract_service_hubs(
            points
        )
    )

    # ------------------------------------------------------
    # 6. Assign ADM1
    # ------------------------------------------------------

    print(
        "\n🗺 Assigning marketplaces to counties..."
    )

    markets = (
        assign_counties(
            markets,
            boundaries
        )
    )

    print(
        f"   ✓ Assigned "
        f"{markets['adm1_name'].notna().sum():,}/"
        f"{len(markets):,} marketplaces"
    )

    print(
        "\n🗺 Assigning service hubs to counties..."
    )

    hubs = (
        assign_counties(
            hubs,
            boundaries
        )
    )

    print(
        f"   ✓ Assigned "
        f"{hubs['adm1_name'].notna().sum():,}/"
        f"{len(hubs):,} service hubs"
    )

    # ------------------------------------------------------
    # 7. County indicators
    # ------------------------------------------------------

    summary = (
        aggregate_county_markets(
            markets=markets,
            hubs=hubs,
            boundaries=boundaries
        )
    )

    # ------------------------------------------------------
    # 8. Validate
    # ------------------------------------------------------

    validate_markets(
        summary=summary,
        markets=markets,
        hubs=hubs
    )

    # ------------------------------------------------------
    # 9. Save spatial layers
    # ------------------------------------------------------

    save_spatial_data(
        markets=markets,
        hubs=hubs
    )

    # ------------------------------------------------------
    # 10. Save county indicators
    # ------------------------------------------------------

    save_summary(
        summary
    )

    print(
        "\n=========================================="
    )

    print(
        "✅ MARKET ACCESS INGESTION COMPLETE"
    )

    print(
        "==========================================\n"
    )

    return summary


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    markets = ingest_markets()

    print(
        markets.tail(20)
    )