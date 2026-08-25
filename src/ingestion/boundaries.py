# ==========================================================
# AGRIINTEL AI
# Administrative Boundary Ingestion
# ==========================================================
#
# Purpose:
#   Download, standardize, validate, and save administrative
#   boundaries used by AgriIntel.
#
# Prototype country:
#   Kenya
#
# Data source:
#   geoBoundaries
#
# Outputs:
#   data/raw/boundaries/
#   data/processed/boundaries/
#
# ==========================================================

from pathlib import Path

import geopandas as gpd
import requests


# ==========================================================
# PROJECT PATHS
# ==========================================================

# boundaries.py is located at:
# agriintel/src/ingestion/boundaries.py

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "boundaries"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "boundaries"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# GEOboundaries CONFIGURATION
# ==========================================================

GEOBoundaries_API = (
    "https://www.geoboundaries.org/api/current/gbOpen/{iso3}/{adm_level}/"
)


# ==========================================================
# GET DOWNLOAD URL
# ==========================================================

def get_boundary_metadata(
    iso3: str,
    adm_level: str
) -> dict:
    """
    Retrieve boundary metadata from geoBoundaries.

    Parameters
    ----------
    iso3 : str
        ISO3 country code, e.g. KEN.

    adm_level : str
        Administrative level, e.g. ADM0, ADM1, ADM2.

    Returns
    -------
    dict
        geoBoundaries metadata.
    """

    iso3 = iso3.upper()
    adm_level = adm_level.upper()

    url = GEOBoundaries_API.format(
        iso3=iso3,
        adm_level=adm_level
    )

    print(
        f"🌍 Retrieving boundary metadata: "
        f"{iso3} {adm_level}"
    )

    response = requests.get(
        url,
        timeout=60
    )

    response.raise_for_status()

    metadata = response.json()

    return metadata


# ==========================================================
# DOWNLOAD BOUNDARY
# ==========================================================

def download_boundary(
    iso3: str,
    adm_level: str
) -> Path:
    """
    Download a geoBoundaries GeoJSON file.

    The original file is stored in:

        data/raw/boundaries/

    Returns
    -------
    Path
        Path to downloaded GeoJSON.
    """

    iso3 = iso3.upper()
    adm_level = adm_level.upper()

    metadata = get_boundary_metadata(
        iso3=iso3,
        adm_level=adm_level
    )

    download_url = metadata.get("gjDownloadURL")

    if not download_url:
        raise ValueError(
            f"No GeoJSON download URL found for "
            f"{iso3} {adm_level}"
        )

    output_file = (
        RAW_DIR /
        f"{iso3.lower()}_{adm_level.lower()}_raw.geojson"
    )

    print(
        f"⬇️ Downloading {iso3} {adm_level} boundaries..."
    )

    response = requests.get(
        download_url,
        timeout=120
    )

    response.raise_for_status()

    with open(output_file, "wb") as file:
        file.write(response.content)

    print(
        f"✅ Raw boundary saved:\n"
        f"   {output_file}"
    )

    return output_file


# ==========================================================
# STANDARDIZE BOUNDARY
# ==========================================================

def standardize_boundary(
    input_file: Path,
    country: str,
    iso3: str,
    adm_level: str
) -> gpd.GeoDataFrame:
    """
    Standardize geoBoundaries administrative boundaries
    to the AgriIntel spatial schema.

    Returns
    -------
    GeoDataFrame
    """

    iso3 = iso3.upper()
    adm_level = adm_level.upper()

    print(
        f"🔧 Standardizing {iso3} {adm_level}..."
    )

    gdf = gpd.read_file(input_file)

    if gdf.empty:
        raise ValueError(
            f"Boundary file is empty: {input_file}"
        )

    # ------------------------------------------------------
    # Preserve original geoBoundaries attributes
    # ------------------------------------------------------

    gdf["country"] = country
    gdf["iso3"] = iso3
    gdf["adm_level"] = adm_level

    # ------------------------------------------------------
    # Standardize boundary name
    # ------------------------------------------------------

    if "shapeName" not in gdf.columns:
        raise ValueError(
            "Expected column 'shapeName' was not found "
            "in geoBoundaries data."
        )

    gdf["adm_name"] = (
        gdf["shapeName"]
        .astype(str)
        .str.strip()
    )

    # ------------------------------------------------------
    # Standardize boundary ID
    # ------------------------------------------------------

    if "shapeID" in gdf.columns:

        gdf["adm_id"] = (
            gdf["shapeID"]
            .astype(str)
            .str.strip()
        )

    else:

        gdf["adm_id"] = (
            iso3
            + "_"
            + adm_level
            + "_"
            + gdf.index.astype(str)
        )

    # ------------------------------------------------------
    # Level-specific names
    # ------------------------------------------------------

    if adm_level == "ADM0":
        gdf["adm0_name"] = gdf["adm_name"]

    elif adm_level == "ADM1":
        gdf["adm1_name"] = gdf["adm_name"]

    elif adm_level == "ADM2":
        gdf["adm2_name"] = gdf["adm_name"]

    # ------------------------------------------------------
    # Ensure WGS84
    # ------------------------------------------------------

    if gdf.crs is None:

        print(
            "⚠️ CRS missing. Assuming EPSG:4326."
        )

        gdf = gdf.set_crs(
            epsg=4326
        )

    else:

        gdf = gdf.to_crs(
            epsg=4326
        )

    # ------------------------------------------------------
    # Repair invalid geometries
    # ------------------------------------------------------

    invalid_count = (~gdf.geometry.is_valid).sum()

    if invalid_count > 0:

        print(
            f"⚠️ Repairing {invalid_count} "
            f"invalid geometries..."
        )

        gdf["geometry"] = (
            gdf.geometry.make_valid()
        )

    # ------------------------------------------------------
    # Remove empty geometries
    # ------------------------------------------------------

    before = len(gdf)

    gdf = gdf[
        gdf.geometry.notna()
        & ~gdf.geometry.is_empty
    ].copy()

    removed = before - len(gdf)

    if removed > 0:
        print(
            f"⚠️ Removed {removed} empty geometries."
        )

    # ------------------------------------------------------
    # Remove duplicate IDs
    # ------------------------------------------------------

    duplicates = gdf["adm_id"].duplicated().sum()

    if duplicates > 0:

        print(
            f"⚠️ Removing {duplicates} duplicate "
            f"administrative IDs."
        )

        gdf = (
            gdf
            .drop_duplicates(
                subset=["adm_id"]
            )
            .copy()
        )

    return gdf


# ==========================================================
# SAVE STANDARDIZED BOUNDARY
# ==========================================================

def save_boundary(
    gdf: gpd.GeoDataFrame,
    iso3: str,
    adm_level: str
) -> Path:
    """
    Save standardized boundary as GeoPackage.

    GeoPackage is preferred over shapefile because it:
      - preserves long column names
      - supports UTF-8
      - stores CRS correctly
      - is a single file
    """

    iso3 = iso3.upper()
    adm_level = adm_level.upper()

    output_file = (
        PROCESSED_DIR /
        f"{iso3.lower()}_{adm_level.lower()}.gpkg"
    )

    layer_name = (
        f"{iso3.lower()}_{adm_level.lower()}"
    )

    gdf.to_file(
        output_file,
        layer=layer_name,
        driver="GPKG"
    )

    print(
        f"💾 Processed boundary saved:\n"
        f"   {output_file}"
    )

    return output_file


# ==========================================================
# VALIDATE BOUNDARY
# ==========================================================

def validate_boundary(
    gdf: gpd.GeoDataFrame,
    adm_level: str
) -> None:
    """
    Run basic validation checks.
    """

    adm_level = adm_level.upper()

    print("\n------------------------------------------")
    print(f"BOUNDARY VALIDATION: {adm_level}")
    print("------------------------------------------")

    print(
        f"Number of administrative units: {len(gdf)}"
    )

    print(
        f"CRS: {gdf.crs}"
    )

    print(
        f"Invalid geometries: "
        f"{(~gdf.geometry.is_valid).sum()}"
    )

    print(
        f"Empty geometries: "
        f"{gdf.geometry.is_empty.sum()}"
    )

    print(
        f"Duplicate IDs: "
        f"{gdf['adm_id'].duplicated().sum()}"
    )

    print("\nAdministrative units:")

    names = (
        gdf["adm_name"]
        .dropna()
        .sort_values()
        .tolist()
    )

    for name in names:
        print(f"  - {name}")

    print("------------------------------------------\n")


# ==========================================================
# MAIN INGESTION FUNCTION
# ==========================================================

def ingest_boundaries(
    country: str,
    iso3: str,
    levels=None
) -> dict:
    """
    Complete AgriIntel boundary ingestion pipeline.

    Parameters
    ----------
    country : str
        Country name.

    iso3 : str
        ISO3 country code.

    levels : list
        Administrative levels to retrieve.

    Returns
    -------
    dict
        Dictionary containing processed boundary paths.
    """

    if levels is None:
        levels = [
            "ADM0",
            "ADM1",
            "ADM2"
        ]

    outputs = {}

    print("\n==========================================")
    print("AGRIINTEL BOUNDARY INGESTION")
    print("==========================================")
    print(f"Country: {country}")
    print(f"ISO3:    {iso3}")
    print("==========================================\n")

    for adm_level in levels:

        print(
            f"\n========== {adm_level} ==========\n"
        )

        raw_file = download_boundary(
            iso3=iso3,
            adm_level=adm_level
        )

        gdf = standardize_boundary(
            input_file=raw_file,
            country=country,
            iso3=iso3,
            adm_level=adm_level
        )

        validate_boundary(
            gdf=gdf,
            adm_level=adm_level
        )

        processed_file = save_boundary(
            gdf=gdf,
            iso3=iso3,
            adm_level=adm_level
        )

        outputs[adm_level] = processed_file

    print("\n==========================================")
    print("✅ BOUNDARY INGESTION COMPLETE")
    print("==========================================\n")

    return outputs


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    outputs = ingest_boundaries(
        country="Kenya",
        iso3="KEN",
        levels=[
            "ADM0",
            "ADM1",
            "ADM2"
        ]
    )

    print("Generated files:")

    for level, path in outputs.items():
        print(
            f"{level}: {path}"
        )