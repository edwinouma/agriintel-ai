# ==========================================================
# AGRIINTEL AI
# WORLDPOP GLOBAL2 POPULATION INGESTION PIPELINE
# ==========================================================
#
# Purpose:
#   Download the WorldPop Global2 population raster for
#   Kenya and aggregate population to ADM1 counties.
#
# Prototype:
#   Kenya - ADM1 counties
#
# Source:
#   WorldPop Global2
#
# Release:
#   R2025A v1
#
# Resolution:
#   100 metres
#
# Population product:
#   Constrained population estimates
#
# Units:
#   Estimated persons per raster cell
#
# Prototype year:
#   2025
#
# Method:
#   1. Download Kenya population raster
#   2. Preserve raw raster
#   3. Overlay Kenya ADM1 boundaries
#   4. Sum population cells within each county
#   5. Calculate county population density
#   6. Validate all 47 counties
#   7. Save standardized processed outputs
#
# Outputs:
#
#   data/raw/population/
#
#   data/processed/population/
#       kenya_population_2025_adm1.csv
#       kenya_population_2025_adm1.xlsx
#
# ==========================================================


from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
import requests


# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "population"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "population"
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

YEAR = 2025

SOURCE = "WorldPop Global2 R2025A"

RELEASE = "R2025A"

VERSION = "v1"

RESOLUTION = "100m"

POPULATION_TYPE = "constrained"

INDICATOR = "population"

UNIT = "persons"

EXPECTED_ADM1_UNITS = 47


# ==========================================================
# WORLDPOP GLOBAL2 DOWNLOAD LOCATION
# ==========================================================
#
# Repository structure:
#
# https://data.worldpop.org/
# GIS/
# Population/
# Global_2015_2030/
# R2025A/
# YEAR/
# KEN/
# v1/
# 100m/
# constrained/
# <filename>
#
# ==========================================================

WORLDPOP_BASE_URL = (
    "https://data.worldpop.org/"
    "GIS/Population/"
    "Global_2015_2030/"
    "R2025A"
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
    Load Kenya ADM1 administrative boundaries.

    Returns
    -------
    GeoDataFrame
        Kenya ADM1 boundaries.
    """

    if not BOUNDARY_FILE.exists():

        raise FileNotFoundError(
            "\nKenya ADM1 boundary file was not found:\n"
            f"{BOUNDARY_FILE}\n\n"
            "Run src/ingestion/boundaries.py first."
        )

    print(
        "\n🌍 Loading Kenya ADM1 boundaries..."
    )

    gdf = gpd.read_file(
        BOUNDARY_FILE
    )

    if gdf.empty:

        raise ValueError(
            "Kenya ADM1 boundary dataset is empty."
        )

    if "adm1_name" not in gdf.columns:

        raise ValueError(
            "Column 'adm1_name' was not found "
            "in Kenya ADM1 boundaries."
        )

    # ------------------------------------------------------
    # Remove invalid/empty geometries
    # ------------------------------------------------------

    gdf = gdf[
        gdf.geometry.notna()
    ].copy()

    gdf = gdf[
        ~gdf.geometry.is_empty
    ].copy()

    if gdf.crs is None:

        raise ValueError(
            "Kenya ADM1 boundary dataset has no CRS."
        )

    # ------------------------------------------------------
    # Repair geometries where possible
    # ------------------------------------------------------

    invalid_count = (
        ~gdf.geometry.is_valid
    ).sum()

    if invalid_count > 0:

        print(
            f"   ⚠ Repairing {invalid_count} "
            f"invalid geometries..."
        )

        gdf[
            "geometry"
        ] = (
            gdf.geometry
            .buffer(0)
        )

    print(
        f"   ✓ Loaded {len(gdf)} administrative units"
    )

    if len(gdf) != EXPECTED_ADM1_UNITS:

        print(
            f"   ⚠ Expected "
            f"{EXPECTED_ADM1_UNITS} Kenya ADM1 units"
        )

    return gdf


# ==========================================================
# BUILD WORLDPOP FILENAME
# ==========================================================

def build_filename(
    year
):
    """
    Construct WorldPop Global2 Kenya raster filename.

    Example
    -------
    ken_pop_2025_CN_100m_R2025A_v1.tif
    """

    return (
        f"ken_pop_{year}_CN_100m_"
        f"{RELEASE}_{VERSION}.tif"
    )


# ==========================================================
# BUILD DOWNLOAD URL
# ==========================================================

def build_download_url(
    year
):
    """
    Construct WorldPop Global2 Kenya raster URL.
    """

    filename = build_filename(
        year
    )

    url = (
        f"{WORLDPOP_BASE_URL}/"
        f"{year}/"
        f"KEN/"
        f"{VERSION}/"
        f"100m/"
        f"constrained/"
        f"{filename}"
    )

    return url


# ==========================================================
# VALIDATE EXISTING RASTER
# ==========================================================

def validate_raster_file(
    raster_file
):
    """
    Check whether a local file is a valid readable raster.

    Returns
    -------
    bool
    """

    if not raster_file.exists():

        return False

    if raster_file.stat().st_size < 10000:

        return False

    try:

        with rasterio.open(
            raster_file
        ) as src:

            if src.width <= 0:

                return False

            if src.height <= 0:

                return False

            if src.count < 1:

                return False

            if src.crs is None:

                return False

        return True

    except Exception:

        return False


# ==========================================================
# DOWNLOAD WORLDPOP RASTER
# ==========================================================

def download_population_raster(
    year
):
    """
    Download WorldPop Global2 Kenya population raster.

    Existing valid local files are reused.
    """

    filename = build_filename(
        year
    )

    output_file = (
        RAW_DIR
        / filename
    )

    # ------------------------------------------------------
    # Reuse valid existing raster
    # ------------------------------------------------------

    if validate_raster_file(
        output_file
    ):

        print(
            "\n👥 Population raster already available:"
        )

        print(
            f"   ✓ {filename}"
        )

        return output_file

    # ------------------------------------------------------
    # Remove incomplete/corrupt previous download
    # ------------------------------------------------------

    if output_file.exists():

        print(
            "\n⚠ Removing incomplete population raster:"
        )

        print(
            f"   {output_file.name}"
        )

        output_file.unlink()

    url = build_download_url(
        year
    )

    print(
        f"\n👥 Downloading WorldPop {year} population..."
    )

    print(
        f"   URL:"
    )

    print(
        f"   {url}"
    )

    try:

        with SESSION.get(
            url,
            stream=True,
            timeout=300
        ) as response:

            if response.status_code == 404:

                raise RuntimeError(
                    "\nWorldPop raster was not found "
                    "at the expected location.\n\n"
                    f"URL:\n{url}"
                )

            response.raise_for_status()

            # --------------------------------------------------
            # Check content type
            # --------------------------------------------------

            content_type = (
                response.headers
                .get(
                    "content-type",
                    ""
                )
                .lower()
            )

            if (
                "text/html"
                in content_type
            ):

                raise RuntimeError(
                    "\nWorldPop returned an HTML page "
                    "instead of a GeoTIFF.\n\n"
                    f"URL:\n{url}"
                )

            total_size = int(
                response.headers.get(
                    "content-length",
                    0
                )
            )

            downloaded = 0

            with open(
                output_file,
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
                            f"\r      Downloaded: "
                            f"{progress:5.1f}%",
                            end=""
                        )

        print()

    except requests.RequestException as error:

        if output_file.exists():

            output_file.unlink()

        raise RuntimeError(
            "\nCould not download WorldPop raster.\n\n"
            f"{error}\n\n"
            f"URL:\n{url}"
        )

    except Exception:

        if output_file.exists():

            output_file.unlink()

        raise

    # ------------------------------------------------------
    # Validate downloaded raster
    # ------------------------------------------------------

    if not validate_raster_file(
        output_file
    ):

        if output_file.exists():

            output_file.unlink()

        raise RuntimeError(
            "\nDownloaded WorldPop file is not "
            "a valid GeoTIFF."
        )

    # ------------------------------------------------------
    # Display raster metadata
    # ------------------------------------------------------

    with rasterio.open(
        output_file
    ) as src:

        print(
            f"   ✓ Download complete: "
            f"{filename}"
        )

        print(
            f"   ✓ Raster size: "
            f"{src.width} × {src.height}"
        )

        print(
            f"   ✓ Bands: {src.count}"
        )

        print(
            f"   ✓ CRS: {src.crs}"
        )

        print(
            f"   ✓ NoData: {src.nodata}"
        )

    return output_file


# ==========================================================
# EXTRACT COUNTY POPULATION
# ==========================================================

def extract_county_population(
    raster_file,
    boundaries,
    year
):
    """
    Aggregate WorldPop raster values to Kenya ADM1.

    IMPORTANT
    ---------
    WorldPop population-count raster values represent
    estimated persons per raster cell.

    Therefore:

        county population = SUM(valid raster cells)

    We do NOT calculate the mean.
    """

    print(
        "\n🗺 Aggregating population to counties..."
    )

    records = []

    with rasterio.open(
        raster_file
    ) as src:

        print(
            f"   Raster CRS: {src.crs}"
        )

        print(
            f"   Raster dimensions: "
            f"{src.width} × {src.height}"
        )

        print(
            f"   NoData: {src.nodata}"
        )

        # --------------------------------------------------
        # Reproject boundaries to raster CRS
        # --------------------------------------------------

        county_gdf = (
            boundaries
            .to_crs(
                src.crs
            )
            .copy()
        )

        # --------------------------------------------------
        # Process counties
        # --------------------------------------------------

        for _, row in county_gdf.iterrows():

            adm1_name = (
                row["adm1_name"]
            )

            geometry = (
                row.geometry
            )

            print(
                f"\n   → {adm1_name}"
            )

            try:

                clipped, _ = mask(
                    src,
                    [
                        geometry.__geo_interface__
                    ],
                    crop=True,
                    filled=False,

                    # Include cells touched by county polygon.
                    # At 100 m this gives excellent coverage
                    # for small counties such as Mombasa.
                    all_touched=False
                )

            except ValueError:

                print(
                    "      ⚠ No raster overlap"
                )

                records.append(
                    {
                        "country": COUNTRY,
                        "iso3": ISO3,
                        "adm1_name": adm1_name,
                        "year": year,
                        "indicator": INDICATOR,
                        "value": np.nan,
                        "pixel_count": 0,
                        "unit": UNIT,
                        "resolution": RESOLUTION,
                        "population_type": (
                            POPULATION_TYPE
                        ),
                        "source": SOURCE
                    }
                )

                continue

            # --------------------------------------------------
            # Extract first raster band
            # --------------------------------------------------

            data = clipped[0]

            # --------------------------------------------------
            # Extract valid raster values
            # --------------------------------------------------

            if np.ma.isMaskedArray(
                data
            ):

                values = (
                    data
                    .compressed()
                )

            else:

                values = (
                    data
                    .ravel()
                )

            values = np.asarray(
                values,
                dtype=np.float64
            )

            # --------------------------------------------------
            # Finite values only
            # --------------------------------------------------

            values = values[
                np.isfinite(
                    values
                )
            ]

            # --------------------------------------------------
            # Remove NoData
            # --------------------------------------------------

            if src.nodata is not None:

                values = values[
                    values != src.nodata
                ]

            # --------------------------------------------------
            # Population cannot be negative
            # --------------------------------------------------

            values = values[
                values >= 0
            ]

            # --------------------------------------------------
            # Calculate county population
            # --------------------------------------------------

            if len(values) == 0:

                population = np.nan

                pixel_count = 0

            else:

                population = float(
                    np.sum(
                        values,
                        dtype=np.float64
                    )
                )

                pixel_count = int(
                    len(values)
                )

            # --------------------------------------------------
            # Report
            # --------------------------------------------------

            if np.isnan(
                population
            ):

                print(
                    "      ⚠ Missing population"
                )

            else:

                print(
                    f"      ✓ Population: "
                    f"{population:,.0f}"
                )

                print(
                    f"      ✓ Raster cells: "
                    f"{pixel_count:,}"
                )

            # --------------------------------------------------
            # Record
            # --------------------------------------------------

            records.append(
                {
                    "country": COUNTRY,

                    "iso3": ISO3,

                    "adm1_name": adm1_name,

                    "year": year,

                    "indicator": INDICATOR,

                    "value": population,

                    "pixel_count": pixel_count,

                    "unit": UNIT,

                    "resolution": RESOLUTION,

                    "population_type": (
                        POPULATION_TYPE
                    ),

                    "source": SOURCE
                }
            )

    return pd.DataFrame(
        records
    )


# ==========================================================
# CALCULATE COUNTY AREA
# ==========================================================

def calculate_county_areas(
    boundaries
):
    """
    Calculate county land/polygon area in km².

    Uses an equal-area projection for Africa.
    """

    print(
        "\n📐 Calculating county areas..."
    )

    # ------------------------------------------------------
    # Africa Albers Equal Area Conic
    # ------------------------------------------------------

    try:

        area_gdf = (
            boundaries
            .to_crs(
                "ESRI:102022"
            )
            .copy()
        )

    except Exception:

        # --------------------------------------------------
        # Fallback equal-area CRS
        # --------------------------------------------------

        area_gdf = (
            boundaries
            .to_crs(
                "EPSG:6933"
            )
            .copy()
        )

    area_gdf[
        "area_km2"
    ] = (
        area_gdf
        .geometry
        .area
        / 1_000_000.0
    )

    areas = (
        area_gdf[
            [
                "adm1_name",
                "area_km2"
            ]
        ]
        .drop_duplicates(
            subset=[
                "adm1_name"
            ]
        )
        .copy()
    )

    print(
        f"   ✓ Areas calculated for "
        f"{len(areas)} counties"
    )

    return areas


# ==========================================================
# ADD POPULATION DENSITY
# ==========================================================

def add_population_density(
    population,
    boundaries
):
    """
    Add population density in persons/km².
    """

    print(
        "\n👥 Calculating population density..."
    )

    areas = (
        calculate_county_areas(
            boundaries
        )
    )

    population = population.merge(
        areas,
        on="adm1_name",
        how="left"
    )

    population[
        "population_density"
    ] = (
        population[
            "value"
        ]
        /
        population[
            "area_km2"
        ]
    )

    valid_density = (
        population[
            "population_density"
        ]
        .dropna()
    )

    if not valid_density.empty:

        print(
            f"   ✓ Density range: "
            f"{valid_density.min():,.1f} "
            f"to "
            f"{valid_density.max():,.1f} "
            f"persons/km²"
        )

    return population


# ==========================================================
# VALIDATE POPULATION DATASET
# ==========================================================

def validate_population(
    df
):
    """
    Validate final county population dataset.
    """

    print(
        "\n=========================================="
    )

    print(
        "POPULATION DATASET VALIDATION"
    )

    print(
        "=========================================="
    )

    # ------------------------------------------------------
    # Basic counts
    # ------------------------------------------------------

    print(
        f"Records: "
        f"{len(df):,}"
    )

    print(
        f"ADM1 units: "
        f"{df['adm1_name'].nunique()}"
    )

    print(
        f"Year: "
        f"{df['year'].min()}"
    )

    print(
        f"Missing population values: "
        f"{df['value'].isna().sum():,}"
    )

    print(
        f"Missing density values: "
        f"{df['population_density'].isna().sum():,}"
    )

    # ------------------------------------------------------
    # Duplicate check
    # ------------------------------------------------------

    duplicates = (
        df.duplicated(
            subset=[
                "iso3",
                "adm1_name",
                "year",
                "indicator"
            ]
        )
        .sum()
    )

    print(
        f"Duplicate records: "
        f"{duplicates:,}"
    )

    # ------------------------------------------------------
    # Expected records
    # ------------------------------------------------------

    print(
        f"Expected records: "
        f"{EXPECTED_ADM1_UNITS}"
    )

    # ------------------------------------------------------
    # Population statistics
    # ------------------------------------------------------

    valid = (
        df[
            "value"
        ]
        .dropna()
    )

    if not valid.empty:

        print(
            f"\nMinimum county population: "
            f"{valid.min():,.0f}"
        )

        print(
            f"Maximum county population: "
            f"{valid.max():,.0f}"
        )

        print(
            f"Mean county population: "
            f"{valid.mean():,.0f}"
        )

        print(
            f"Median county population: "
            f"{valid.median():,.0f}"
        )

        print(
            f"National population: "
            f"{valid.sum():,.0f}"
        )

    # ------------------------------------------------------
    # Density statistics
    # ------------------------------------------------------

    density = (
        df[
            "population_density"
        ]
        .dropna()
    )

    if not density.empty:

        print(
            f"\nMinimum population density: "
            f"{density.min():,.1f} persons/km²"
        )

        print(
            f"Maximum population density: "
            f"{density.max():,.1f} persons/km²"
        )

        print(
            f"Mean population density: "
            f"{density.mean():,.1f} persons/km²"
        )

    # ------------------------------------------------------
    # Pixel support
    # ------------------------------------------------------

    pixels = (
        df[
            "pixel_count"
        ]
        .dropna()
    )

    if not pixels.empty:

        print(
            f"\nRaster cells per county:"
        )

        print(
            f"   Minimum: "
            f"{pixels.min():,.0f}"
        )

        print(
            f"   Median: "
            f"{pixels.median():,.0f}"
        )

        print(
            f"   Maximum: "
            f"{pixels.max():,.0f}"
        )

    # ------------------------------------------------------
    # Missing counties
    # ------------------------------------------------------

    missing = (
        df[
            df[
                "value"
            ].isna()
        ][
            "adm1_name"
        ]
        .tolist()
    )

    if missing:

        print(
            "\n⚠ Counties with missing population:"
        )

        for county in missing:

            print(
                f"   - {county}"
            )

    # ------------------------------------------------------
    # Final status
    # ------------------------------------------------------

    if (
        len(df)
        == EXPECTED_ADM1_UNITS
        and df["value"].isna().sum() == 0
        and duplicates == 0
    ):

        print(
            "\n✓ Population dataset passed "
            "basic completeness checks."
        )

    else:

        print(
            "\n⚠ Population dataset requires review."
        )

    print(
        "==========================================\n"
    )


# ==========================================================
# SAVE PROCESSED DATA
# ==========================================================

def save_processed_data(
    df,
    year
):
    """
    Save county-level WorldPop outputs.
    """

    csv_file = (
        PROCESSED_DIR
        / f"kenya_population_{year}_adm1.csv"
    )

    excel_file = (
        PROCESSED_DIR
        / f"kenya_population_{year}_adm1.xlsx"
    )

    df.to_csv(
        csv_file,
        index=False
    )

    df.to_excel(
        excel_file,
        index=False
    )

    print(
        "\n💾 Processed population data saved:"
    )

    print(
        f"   {csv_file}"
    )

    print(
        f"   {excel_file}"
    )

    return (
        csv_file,
        excel_file
    )


# ==========================================================
# MAIN POPULATION INGESTION PIPELINE
# ==========================================================

def ingest_population(
    year=YEAR
):
    """
    Complete AgriIntel WorldPop Global2 pipeline.

    Workflow
    --------
    1. Load Kenya ADM1 boundaries
    2. Download WorldPop 100 m constrained raster
    3. Preserve raw GeoTIFF
    4. Aggregate raster population to counties
    5. Calculate county area
    6. Calculate population density
    7. Validate
    8. Save CSV + Excel
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL POPULATION INGESTION"
    )

    print(
        "=========================================="
    )

    print(
        f"Country:      {COUNTRY}"
    )

    print(
        f"Source:       {SOURCE}"
    )

    print(
        f"Year:         {year}"
    )

    print(
        f"Resolution:   {RESOLUTION}"
    )

    print(
        f"Population:   {POPULATION_TYPE}"
    )

    print(
        "Method:       Raster zonal aggregation"
    )

    print(
        "=========================================="
    )

    # ------------------------------------------------------
    # 1. Load boundaries
    # ------------------------------------------------------

    boundaries = (
        load_boundaries()
    )

    # ------------------------------------------------------
    # 2. Download WorldPop raster
    # ------------------------------------------------------

    raster_file = (
        download_population_raster(
            year=year
        )
    )

    # ------------------------------------------------------
    # 3. Aggregate to ADM1
    # ------------------------------------------------------

    population = (
        extract_county_population(
            raster_file=raster_file,
            boundaries=boundaries,
            year=year
        )
    )

    if population.empty:

        raise RuntimeError(
            "\nPopulation aggregation produced "
            "an empty dataset."
        )

    # ------------------------------------------------------
    # 4. Add population density
    # ------------------------------------------------------

    population = (
        add_population_density(
            population=population,
            boundaries=boundaries
        )
    )

    # ------------------------------------------------------
    # 5. Remove duplicates
    # ------------------------------------------------------

    population = (
        population
        .drop_duplicates(
            subset=[
                "iso3",
                "adm1_name",
                "year",
                "indicator"
            ]
        )
        .copy()
    )

    # ------------------------------------------------------
    # 6. Sort
    # ------------------------------------------------------

    population = (
        population
        .sort_values(
            [
                "adm1_name"
            ]
        )
        .reset_index(
            drop=True
        )
    )

    # ------------------------------------------------------
    # 7. Validate
    # ------------------------------------------------------

    validate_population(
        population
    )

    # ------------------------------------------------------
    # 8. Save
    # ------------------------------------------------------

    save_processed_data(
        df=population,
        year=year
    )

    print(
        "\n=========================================="
    )

    print(
        "✅ POPULATION INGESTION COMPLETE"
    )

    print(
        "==========================================\n"
    )

    return population


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    # ------------------------------------------------------
    # Prototype:
    #   WorldPop Global2 2025
    #
    # We deliberately start with ONE recent population
    # surface. Population does not need the same monthly
    # historical treatment as rainfall/NDVI/soil moisture.
    # ------------------------------------------------------

    population = ingest_population(
        year=2025
    )

    print(
        population.tail(20)
    )