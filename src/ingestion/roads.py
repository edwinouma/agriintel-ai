# ==========================================================
# AGRIINTEL AI
# OPENSTREETMAP ROAD NETWORK INGESTION PIPELINE
# ==========================================================
#
# Purpose:
#   Download the Kenya OpenStreetMap road network and derive
#   ADM1-level road/accessibility indicators for AgriIntel.
#
# Source:
#   OpenStreetMap via Geofabrik
#
# Prototype:
#   Kenya - 47 ADM1 counties
#
# Raw input:
#   kenya-latest.osm.pbf
#
# Outputs:
#
#   data/raw/roads/
#       kenya-latest.osm.pbf
#
#   data/processed/roads/
#       kenya_roads.gpkg
#       kenya_road_accessibility_adm1.csv
#       kenya_road_accessibility_adm1.xlsx
#
# Indicators:
#
#   total_road_length_km
#   major_road_length_km
#   primary_road_length_km
#   secondary_road_length_km
#   tertiary_road_length_km
#   other_road_length_km
#   road_density_km_per_100km2
#   major_road_density_km_per_100km2
#
# ==========================================================


from pathlib import Path
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
import requests


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "roads"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "roads"
)

BOUNDARY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "boundaries"
    / "ken_adm1.gpkg"
)

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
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
# GEOFABRIK KENYA EXTRACT
# ==========================================================

OSM_URL = (
    "https://download.geofabrik.de/"
    "africa/kenya-latest.osm.pbf"
)

RAW_OSM_FILE = (
    RAW_DIR
    / "kenya-latest.osm.pbf"
)


# ==========================================================
# OUTPUT FILES
# ==========================================================

ROAD_GPKG = (
    PROCESSED_DIR
    / "kenya_roads.gpkg"
)

ROAD_SUMMARY_CSV = (
    PROCESSED_DIR
    / "kenya_road_accessibility_adm1.csv"
)

ROAD_SUMMARY_XLSX = (
    PROCESSED_DIR
    / "kenya_road_accessibility_adm1.xlsx"
)


# ==========================================================
# ROAD CLASSIFICATION
# ==========================================================

MAJOR_ROADS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link"
}

SECONDARY_ROADS = {
    "secondary",
    "secondary_link"
}

TERTIARY_ROADS = {
    "tertiary",
    "tertiary_link"
}

OTHER_INCLUDED_ROADS = {
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road"
}

ALL_INCLUDED_ROADS = (
    MAJOR_ROADS
    | SECONDARY_ROADS
    | TERTIARY_ROADS
    | OTHER_INCLUDED_ROADS
)


# ==========================================================
# HTTP SESSION
# ==========================================================

SESSION = requests.Session()

SESSION.headers.update(
    {
        "User-Agent": (
            "AgriIntel-AI/1.0 "
            "Agricultural-Investment-Intelligence"
        )
    }
)


# ==========================================================
# LOAD ADMINISTRATIVE BOUNDARIES
# ==========================================================

def load_boundaries():
    """
    Load Kenya ADM1 boundaries.
    """

    if not BOUNDARY_FILE.exists():

        raise FileNotFoundError(
            "\nKenya ADM1 boundary file not found:\n"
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
            "Column 'adm1_name' was not found "
            "in Kenya ADM1 boundaries."
        )

    boundaries = boundaries[
        boundaries.geometry.notna()
    ].copy()

    boundaries = boundaries[
        ~boundaries.geometry.is_empty
    ].copy()

    if boundaries.crs is None:

        raise ValueError(
            "Kenya ADM1 boundary dataset has no CRS."
        )

    # ------------------------------------------------------
    # Repair invalid geometries
    # ------------------------------------------------------

    invalid = (
        ~boundaries.geometry.is_valid
    ).sum()

    if invalid > 0:

        print(
            f"   ⚠ Repairing {invalid} "
            f"invalid boundary geometries..."
        )

        boundaries[
            "geometry"
        ] = (
            boundaries.geometry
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
# DOWNLOAD OSM EXTRACT
# ==========================================================

def download_osm():
    """
    Download Kenya OpenStreetMap PBF from Geofabrik.

    Existing valid-looking downloads are reused.
    """

    print(
        "\n🛣 Checking Kenya OpenStreetMap extract..."
    )

    # ------------------------------------------------------
    # Reuse existing download
    # ------------------------------------------------------

    if (
        RAW_OSM_FILE.exists()
        and RAW_OSM_FILE.stat().st_size > 1_000_000
    ):

        size_mb = (
            RAW_OSM_FILE.stat().st_size
            / 1024
            / 1024
        )

        print(
            f"   ✓ Existing file found: "
            f"{RAW_OSM_FILE.name}"
        )

        print(
            f"   ✓ Size: {size_mb:,.1f} MB"
        )

        return RAW_OSM_FILE

    print(
        "\n⬇ Downloading Kenya OSM road data..."
    )

    print(
        f"   {OSM_URL}"
    )

    temporary_file = (
        RAW_OSM_FILE.with_suffix(
            ".download"
        )
    )

    if temporary_file.exists():

        temporary_file.unlink()

    try:

        with SESSION.get(
            OSM_URL,
            stream=True,
            timeout=600
        ) as response:

            response.raise_for_status()

            total_size = int(
                response.headers.get(
                    "content-length",
                    0
                )
            )

            downloaded = 0

            with open(
                temporary_file,
                "wb"
            ) as file:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if not chunk:

                        continue

                    file.write(
                        chunk
                    )

                    downloaded += len(
                        chunk
                    )

                    if total_size > 0:

                        progress = (
                            downloaded
                            / total_size
                            * 100
                        )

                        print(
                            f"\r   Downloaded: "
                            f"{progress:5.1f}%",
                            end=""
                        )

        print()

    except requests.RequestException as error:

        if temporary_file.exists():

            temporary_file.unlink()

        raise RuntimeError(
            "\nCould not download Kenya "
            "OpenStreetMap extract.\n"
            f"{error}"
        )

    # ------------------------------------------------------
    # Basic validation
    # ------------------------------------------------------

    if (
        not temporary_file.exists()
        or temporary_file.stat().st_size < 1_000_000
    ):

        raise RuntimeError(
            "\nDownloaded OSM PBF appears incomplete."
        )

    shutil.move(
        temporary_file,
        RAW_OSM_FILE
    )

    size_mb = (
        RAW_OSM_FILE.stat().st_size
        / 1024
        / 1024
    )

    print(
        f"   ✓ Download complete"
    )

    print(
        f"   ✓ Size: {size_mb:,.1f} MB"
    )

    return RAW_OSM_FILE


# ==========================================================
# READ OSM ROAD NETWORK
# ==========================================================

def load_osm_roads(
    osm_file
):
    """
    Read the OSM 'lines' layer and retain road features.
    """

    print(
        "\n🛣 Reading OpenStreetMap road network..."
    )

    try:

        roads = gpd.read_file(
            osm_file,
            layer="lines",
            engine="pyogrio"
        )

    except Exception as error:

        raise RuntimeError(
            "\nCould not read the OSM PBF lines layer.\n\n"
            "Make sure pyogrio is installed:\n"
            "pip install pyogrio\n\n"
            f"Original error:\n{error}"
        )

    if roads.empty:

        raise RuntimeError(
            "OSM lines layer is empty."
        )

    print(
        f"   ✓ Loaded "
        f"{len(roads):,} OSM line features"
    )

    # ------------------------------------------------------
    # Locate highway field
    # ------------------------------------------------------

    if "highway" not in roads.columns:

        print(
            "\nAvailable OSM columns:"
        )

        print(
            roads.columns.tolist()
        )

        raise ValueError(
            "\nOSM 'highway' column was not found."
        )

    # ------------------------------------------------------
    # Keep mapped roads
    # ------------------------------------------------------

    roads[
        "highway"
    ] = (
        roads[
            "highway"
        ]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    roads = roads[
        roads[
            "highway"
        ].isin(
            ALL_INCLUDED_ROADS
        )
    ].copy()

    roads = roads[
        roads.geometry.notna()
    ].copy()

    roads = roads[
        ~roads.geometry.is_empty
    ].copy()

    print(
        f"   ✓ Retained "
        f"{len(roads):,} road features"
    )

    if roads.empty:

        raise RuntimeError(
            "No included road classes were found."
        )

    return roads


# ==========================================================
# CLASSIFY ROADS
# ==========================================================

def classify_road(
    highway
):
    """
    Convert detailed OSM highway class into an
    AgriIntel road category.
    """

    if highway in MAJOR_ROADS:

        return "major"

    if highway in SECONDARY_ROADS:

        return "secondary"

    if highway in TERTIARY_ROADS:

        return "tertiary"

    return "other"


def add_road_classes(
    roads
):
    """
    Add simplified AgriIntel road classification.
    """

    print(
        "\n🧭 Classifying road network..."
    )

    roads[
        "road_category"
    ] = (
        roads[
            "highway"
        ]
        .apply(
            classify_road
        )
    )

    print(
        roads[
            "road_category"
        ]
        .value_counts()
        .to_string()
    )

    return roads


# ==========================================================
# CALCULATE COUNTY AREAS
# ==========================================================

def calculate_county_areas(
    boundaries
):
    """
    Calculate county area in square kilometres.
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
# KENYA EXTRACT CHECK
# ==========================================================

def clip_to_kenya(
    roads,
    boundaries
):
    """
    Geofabrik already provides a Kenya-specific OSM extract.

    Therefore, do NOT perform an expensive national geometry
    intersection against the Kenya boundary here.

    County-level spatial intersection is performed later,
    where the spatial index restricts processing to candidate
    roads for each ADM1 county.

    The boundaries argument is retained for compatibility
    with the existing pipeline interface.
    """

    print(
        "\n✂ Restricting roads to Kenya..."
    )

    print(
        "   ✓ Geofabrik file is already a Kenya extract"
    )

    print(
        f"   ✓ Retaining {len(roads):,} road features"
    )

    return roads


# ==========================================================
# INTERSECT ROADS WITH COUNTIES — OPTIMIZED
# ==========================================================

def intersect_roads_counties(
    roads,
    boundaries
):
    """
    Efficiently split road geometries by county.

    Performance strategy
    --------------------
    Instead of a national gpd.overlay() between roughly
    480,000 roads and 47 county polygons:

        1. Project roads and counties once.
        2. Build one spatial index for the road network.
        3. Process one county at a time.
        4. Query only roads whose geometries intersect
           that county.
        5. Clip only those candidate roads.
        6. Calculate the resulting length.

    This substantially reduces unnecessary geometry
    operations and provides visible county-by-county
    progress.
    """

    print(
        "\n🗺 Intersecting roads with 47 counties..."
    )

    # ------------------------------------------------------
    # Select projected CRS
    # ------------------------------------------------------

    try:

        target_crs = "ESRI:102022"

        roads_projected = (
            roads
            .to_crs(
                target_crs
            )
            .copy()
        )

        counties_projected = (
            boundaries
            .to_crs(
                target_crs
            )
            .copy()
        )

    except Exception:

        target_crs = "EPSG:6933"

        roads_projected = (
            roads
            .to_crs(
                target_crs
            )
            .copy()
        )

        counties_projected = (
            boundaries
            .to_crs(
                target_crs
            )
            .copy()
        )

    print(
        f"   ✓ Projected CRS: {target_crs}"
    )

    print(
        f"   ✓ Roads available: "
        f"{len(roads_projected):,}"
    )

    print(
        f"   ✓ Counties available: "
        f"{len(counties_projected):,}"
    )

    # ------------------------------------------------------
    # Retain only fields needed for county calculations
    # ------------------------------------------------------

    roads_projected = (
        roads_projected[
            [
                "highway",
                "road_category",
                "geometry"
            ]
        ]
        .copy()
    )

    counties_projected = (
        counties_projected[
            [
                "adm1_name",
                "geometry"
            ]
        ]
        .copy()
    )

    # ------------------------------------------------------
    # Build spatial index once
    # ------------------------------------------------------

    print(
        "   🔎 Building road spatial index..."
    )

    spatial_index = (
        roads_projected.sindex
    )

    print(
        "   ✓ Spatial index ready"
    )

    results = []

    total_counties = len(
        counties_projected
    )

    # ------------------------------------------------------
    # Process counties individually
    # ------------------------------------------------------

    for number, (_, county) in enumerate(
        counties_projected.iterrows(),
        start=1
    ):

        adm1_name = (
            county[
                "adm1_name"
            ]
        )

        county_geometry = (
            county.geometry
        )

        print(
            f"   [{number:02d}/{total_counties:02d}] "
            f"{adm1_name}",
            end="",
            flush=True
        )

        # --------------------------------------------------
        # Spatial-index query
        #
        # Only return roads that actually intersect the
        # county geometry.
        # --------------------------------------------------

        candidate_indices = (
            spatial_index.query(
                county_geometry,
                predicate="intersects"
            )
        )

        candidate_indices = list(
            candidate_indices
        )

        if len(candidate_indices) == 0:

            print(
                " — 0 candidate roads",
                flush=True
            )

            continue

        # --------------------------------------------------
        # Retrieve candidate roads
        # --------------------------------------------------

        candidates = (
            roads_projected
            .iloc[
                candidate_indices
            ]
            .copy()
        )

        candidate_count = len(
            candidates
        )

        # --------------------------------------------------
        # Exact geometry intersection
        #
        # Because the spatial index already performed the
        # expensive candidate filtering, this operation now
        # runs only on roads relevant to this county.
        # --------------------------------------------------

        candidates[
            "geometry"
        ] = (
            candidates
            .geometry
            .intersection(
                county_geometry
            )
        )

        # --------------------------------------------------
        # Remove missing/empty geometries
        # --------------------------------------------------

        candidates = candidates[
            candidates.geometry.notna()
        ].copy()

        candidates = candidates[
            ~candidates.geometry.is_empty
        ].copy()

        if candidates.empty:

            print(
                f" — {candidate_count:,} candidates, "
                f"0 after clipping",
                flush=True
            )

            continue

        # --------------------------------------------------
        # Keep linear geometries
        #
        # Intersection may theoretically produce point or
        # geometry-collection artifacts along boundaries.
        # Only linear geometry contributes to road length.
        # --------------------------------------------------

        candidates = candidates[
            candidates.geometry.geom_type.isin(
                [
                    "LineString",
                    "MultiLineString"
                ]
            )
        ].copy()

        if candidates.empty:

            print(
                f" — {candidate_count:,} candidates, "
                f"0 linear segments",
                flush=True
            )

            continue

        # --------------------------------------------------
        # Calculate clipped road length
        # --------------------------------------------------

        candidates[
            "length_km"
        ] = (
            candidates
            .geometry
            .length
            / 1000.0
        )

        # --------------------------------------------------
        # Remove zero-length artifacts
        # --------------------------------------------------

        candidates = candidates[
            candidates[
                "length_km"
            ] > 0
        ].copy()

        if candidates.empty:

            print(
                f" — {candidate_count:,} candidates, "
                f"0 positive-length segments",
                flush=True
            )

            continue

        # --------------------------------------------------
        # Attach county
        # --------------------------------------------------

        candidates[
            "adm1_name"
        ] = adm1_name

        # --------------------------------------------------
        # Keep only required fields
        # --------------------------------------------------

        candidates = candidates[
            [
                "adm1_name",
                "highway",
                "road_category",
                "length_km",
                "geometry"
            ]
        ].copy()

        results.append(
            candidates
        )

        print(
            f" — {candidate_count:,} candidates → "
            f"{len(candidates):,} road segments",
            flush=True
        )

    # ------------------------------------------------------
    # Ensure results exist
    # ------------------------------------------------------

    if not results:

        raise RuntimeError(
            "Road/county intersection produced "
            "no records."
        )

    # ------------------------------------------------------
    # Combine all county results
    # ------------------------------------------------------

    print(
        "\n   🔗 Combining county road segments..."
    )

    combined = pd.concat(
        results,
        ignore_index=True
    )

    road_segments = (
        gpd.GeoDataFrame(
            combined,
            geometry="geometry",
            crs=target_crs
        )
    )

    print(
        f"   ✓ Created "
        f"{len(road_segments):,} "
        f"county road segments"
    )

    print(
        f"   ✓ Counties represented: "
        f"{road_segments['adm1_name'].nunique()}"
    )

    return road_segments


# ==========================================================
# AGGREGATE COUNTY ROAD INDICATORS
# ==========================================================

def aggregate_county_roads(
    road_segments,
    boundaries
):
    """
    Derive county-level road accessibility indicators.
    """

    print(
        "\n📊 Calculating county road indicators..."
    )

    # ------------------------------------------------------
    # Total road length
    # ------------------------------------------------------

    total = (
        road_segments
        .groupby(
            "adm1_name"
        )[
            "length_km"
        ]
        .sum()
        .rename(
            "total_road_length_km"
        )
    )

    # ------------------------------------------------------
    # Road length by simplified category
    # ------------------------------------------------------

    category = (
        road_segments
        .pivot_table(
            index="adm1_name",
            columns="road_category",
            values="length_km",
            aggfunc="sum",
            fill_value=0
        )
    )

    # ------------------------------------------------------
    # Ensure all expected categories exist
    # ------------------------------------------------------

    for column in [
        "major",
        "secondary",
        "tertiary",
        "other"
    ]:

        if column not in category.columns:

            category[
                column
            ] = 0.0

    category = (
        category[
            [
                "major",
                "secondary",
                "tertiary",
                "other"
            ]
        ]
        .rename(
            columns={
                "major":
                    "major_road_length_km",

                "secondary":
                    "secondary_road_length_km",

                "tertiary":
                    "tertiary_road_length_km",

                "other":
                    "other_road_length_km"
            }
        )
    )

    # ------------------------------------------------------
    # Primary road length separately
    # ------------------------------------------------------

    primary = (
        road_segments[
            road_segments[
                "highway"
            ].isin(
                {
                    "primary",
                    "primary_link"
                }
            )
        ]
        .groupby(
            "adm1_name"
        )[
            "length_km"
        ]
        .sum()
        .rename(
            "primary_road_length_km"
        )
    )

    # ------------------------------------------------------
    # County base table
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

    summary = (
        summary
        .merge(
            total,
            on="adm1_name",
            how="left"
        )
        .merge(
            category,
            on="adm1_name",
            how="left"
        )
        .merge(
            primary,
            on="adm1_name",
            how="left"
        )
    )

    # ------------------------------------------------------
    # Fill counties with no mapped roads with zero
    # ------------------------------------------------------

    road_columns = [
        "total_road_length_km",
        "major_road_length_km",
        "primary_road_length_km",
        "secondary_road_length_km",
        "tertiary_road_length_km",
        "other_road_length_km"
    ]

    summary[
        road_columns
    ] = (
        summary[
            road_columns
        ]
        .fillna(0.0)
    )

    # ------------------------------------------------------
    # Add county area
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
    # Road density
    # ------------------------------------------------------

    summary[
        "road_density_km_per_100km2"
    ] = (
        summary[
            "total_road_length_km"
        ]
        /
        summary[
            "area_km2"
        ]
        * 100.0
    )

    summary[
        "major_road_density_km_per_100km2"
    ] = (
        summary[
            "major_road_length_km"
        ]
        /
        summary[
            "area_km2"
        ]
        * 100.0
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

    # ------------------------------------------------------
    # Sort
    # ------------------------------------------------------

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
# VALIDATE ROAD DATASET
# ==========================================================

def validate_roads(
    summary
):
    """
    Validate county road accessibility dataset.
    """

    print(
        "\n=========================================="
    )

    print(
        "ROAD DATASET VALIDATION"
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

    road_columns = [
        "total_road_length_km",
        "major_road_length_km",
        "primary_road_length_km",
        "secondary_road_length_km",
        "tertiary_road_length_km",
        "other_road_length_km",
        "road_density_km_per_100km2",
        "major_road_density_km_per_100km2"
    ]

    missing = (
        summary[
            road_columns
        ]
        .isna()
        .sum()
        .sum()
    )

    print(
        f"Missing road indicators: "
        f"{missing:,}"
    )

    print(
        f"Expected records: "
        f"{EXPECTED_ADM1_UNITS}"
    )

    # ------------------------------------------------------
    # National road totals
    # ------------------------------------------------------

    print(
        f"\nTotal included road length: "
        f"{summary['total_road_length_km'].sum():,.1f} km"
    )

    print(
        f"Major road length: "
        f"{summary['major_road_length_km'].sum():,.1f} km"
    )

    print(
        f"Primary road length: "
        f"{summary['primary_road_length_km'].sum():,.1f} km"
    )

    print(
        f"Secondary road length: "
        f"{summary['secondary_road_length_km'].sum():,.1f} km"
    )

    print(
        f"Tertiary road length: "
        f"{summary['tertiary_road_length_km'].sum():,.1f} km"
    )

    # ------------------------------------------------------
    # Density
    # ------------------------------------------------------

    density = (
        summary[
            "road_density_km_per_100km2"
        ]
    )

    print(
        f"\nRoad density range: "
        f"{density.min():,.1f} "
        f"to "
        f"{density.max():,.1f} "
        f"km/100 km²"
    )

    # ------------------------------------------------------
    # Final check
    # ------------------------------------------------------

    if (
        len(summary)
        == EXPECTED_ADM1_UNITS
        and summary[
            "adm1_name"
        ].nunique()
        == EXPECTED_ADM1_UNITS
        and duplicates == 0
        and missing == 0
    ):

        print(
            "\n✓ Road dataset passed "
            "basic completeness checks."
        )

    else:

        print(
            "\n⚠ Road dataset requires review."
        )

    print(
        "==========================================\n"
    )


# ==========================================================
# SAVE ROAD NETWORK
# ==========================================================

def save_road_network(
    roads
):
    """
    Preserve cleaned Kenya road network as GeoPackage.
    """

    print(
        "\n💾 Saving Kenya road network..."
    )

    keep_columns = [
        column
        for column in [
            "osm_id",
            "name",
            "ref",
            "highway",
            "road_category",
            "geometry"
        ]
        if column in roads.columns
    ]

    output = roads[
        keep_columns
    ].copy()

    # ------------------------------------------------------
    # Store reusable network in WGS84
    # ------------------------------------------------------

    output = output.to_crs(
        "EPSG:4326"
    )

    # ------------------------------------------------------
    # Replace existing file
    # ------------------------------------------------------

    if ROAD_GPKG.exists():

        ROAD_GPKG.unlink()

    output.to_file(
        ROAD_GPKG,
        layer="roads",
        driver="GPKG"
    )

    print(
        f"   ✓ {ROAD_GPKG}"
    )


# ==========================================================
# SAVE COUNTY SUMMARY
# ==========================================================

def save_summary(
    summary
):
    """
    Save county road indicators.
    """

    summary.to_csv(
        ROAD_SUMMARY_CSV,
        index=False
    )

    summary.to_excel(
        ROAD_SUMMARY_XLSX,
        index=False
    )

    print(
        "\n💾 County road indicators saved:"
    )

    print(
        f"   {ROAD_SUMMARY_CSV}"
    )

    print(
        f"   {ROAD_SUMMARY_XLSX}"
    )


# ==========================================================
# MAIN INGESTION PIPELINE
# ==========================================================

def ingest_roads():
    """
    Complete AgriIntel road ingestion pipeline.

    Workflow
    --------
    1. Load Kenya ADM1 boundaries
    2. Reuse/download Kenya OSM PBF
    3. Extract road network
    4. Classify roads
    5. Recognize PBF as existing Kenya extract
    6. Preserve cleaned spatial network
    7. Build road spatial index
    8. Intersect roads county-by-county
    9. Calculate road lengths
    10. Calculate road densities
    11. Validate 47 counties
    12. Save CSV + Excel
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL ROAD NETWORK INGESTION"
    )

    print(
        "=========================================="
    )

    print(
        f"Country: Kenya"
    )

    print(
        f"Source:  {SOURCE}"
    )

    print(
        "Network: OpenStreetMap highways"
    )

    print(
        "Level:   Kenya ADM1"
    )

    print(
        "Method:  Spatial-index county clipping"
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
    # 2. OSM PBF
    # ------------------------------------------------------

    osm_file = (
        download_osm()
    )

    # ------------------------------------------------------
    # 3. Load roads
    # ------------------------------------------------------

    roads = (
        load_osm_roads(
            osm_file
        )
    )

    # ------------------------------------------------------
    # 4. Classify roads
    # ------------------------------------------------------

    roads = (
        add_road_classes(
            roads
        )
    )

    # ------------------------------------------------------
    # 5. Kenya extract
    #
    # No expensive national clipping.
    # ------------------------------------------------------

    roads = (
        clip_to_kenya(
            roads=roads,
            boundaries=boundaries
        )
    )

    # ------------------------------------------------------
    # 6. Preserve reusable road network
    # ------------------------------------------------------

    save_road_network(
        roads
    )

    # ------------------------------------------------------
    # 7. Efficient county intersection
    # ------------------------------------------------------

    road_segments = (
        intersect_roads_counties(
            roads=roads,
            boundaries=boundaries
        )
    )

    # ------------------------------------------------------
    # 8. County indicators
    # ------------------------------------------------------

    summary = (
        aggregate_county_roads(
            road_segments=road_segments,
            boundaries=boundaries
        )
    )

    # ------------------------------------------------------
    # 9. Validate
    # ------------------------------------------------------

    validate_roads(
        summary
    )

    # ------------------------------------------------------
    # 10. Save
    # ------------------------------------------------------

    save_summary(
        summary
    )

    print(
        "\n=========================================="
    )

    print(
        "✅ ROAD NETWORK INGESTION COMPLETE"
    )

    print(
        "==========================================\n"
    )

    return summary


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    roads = ingest_roads()

    print(
        roads.tail(20)
    )