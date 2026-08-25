# ==========================================================
# AGRIINTEL AI
# ACLED CONFLICT / SECURITY INGESTION PIPELINE
# ==========================================================
#
# Purpose:
#   Download and process ACLED conflict/security event data
#   for Kenya and create ADM1 monthly indicators for the
#   AgriIntel prototype.
#
# Source:
#   ACLED - Armed Conflict Location & Event Data
#
# Authentication:
#   myACLED OAuth
#
# Outputs:
#
#   data/raw/conflict/
#       kenya_acled_events.csv
#
#   data/processed/conflict/
#       kenya_acled_events.gpkg
#       kenya_conflict_monthly_adm1.csv
#       kenya_conflict_monthly_adm1.xlsx
#
# Monthly indicators:
#
#   conflict_events
#   fatalities
#   battles
#   explosions_remote_violence
#   violence_against_civilians
#   protests
#   riots
#   strategic_developments
#   political_violence_events
#
# ==========================================================


from pathlib import Path
from getpass import getpass
import time

import geopandas as gpd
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
    / "conflict"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "conflict"
)

BOUNDARY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "boundaries"
    / "ken_adm1.gpkg"
)

RAW_CSV = (
    RAW_DIR
    / "kenya_acled_events.csv"
)

EVENT_GPKG = (
    PROCESSED_DIR
    / "kenya_acled_events.gpkg"
)

MONTHLY_CSV = (
    PROCESSED_DIR
    / "kenya_conflict_monthly_adm1.csv"
)

MONTHLY_XLSX = (
    PROCESSED_DIR
    / "kenya_conflict_monthly_adm1.xlsx"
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

SOURCE = "ACLED"

EXPECTED_ADM1_UNITS = 47

START_YEAR = 2000

END_YEAR = 2026


# ==========================================================
# ACLED API
# ==========================================================

TOKEN_URL = (
    "https://acleddata.com/oauth/token"
)

API_URL = (
    "https://acleddata.com/api/acled/read"
)

PAGE_LIMIT = 5000

MAX_RETRIES = 3


# ==========================================================
# EVENT TYPES
# ==========================================================

EVENT_TYPES = [
    "Battles",
    "Explosions/Remote violence",
    "Violence against civilians",
    "Protests",
    "Riots",
    "Strategic developments"
]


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

    invalid = (
        ~boundaries.geometry.is_valid
    ).sum()

    if invalid > 0:

        print(
            f"   ⚠ Repairing {invalid} "
            f"invalid geometries..."
        )

        boundaries[
            "geometry"
        ] = (
            boundaries
            .geometry
            .buffer(0)
        )

    boundaries = boundaries.to_crs(
        "EPSG:4326"
    )

    print(
        f"   ✓ Loaded {len(boundaries)} "
        f"administrative units"
    )

    if len(boundaries) != EXPECTED_ADM1_UNITS:

        print(
            f"   ⚠ Expected "
            f"{EXPECTED_ADM1_UNITS} counties"
        )

    return boundaries


# ==========================================================
# ACLED AUTHENTICATION
# ==========================================================

def request_new_acled_token(
    username,
    password
):
    """
    Request a completely new ACLED OAuth token pair.
    """

    payload = {
        "username": username,
        "password": password,
        "grant_type": "password",
        "client_id": "acled",
        "scope": "authenticated"
    }

    headers = {
        "Content-Type":
            "application/x-www-form-urlencoded"
    }

    response = requests.post(
        TOKEN_URL,
        data=payload,
        headers=headers,
        timeout=60
    )

    if response.status_code != 200:

        raise RuntimeError(
            "\nACLED authentication failed.\n"
            f"HTTP status: {response.status_code}\n"
            f"{response.text[:1000]}"
        )

    try:

        token_data = response.json()

    except Exception:

        raise RuntimeError(
            "\nACLED authentication returned "
            "invalid JSON."
        )

    access_token = token_data.get(
        "access_token"
    )

    refresh_token = token_data.get(
        "refresh_token"
    )

    if not access_token:

        raise RuntimeError(
            "\nACLED authentication succeeded "
            "but no access token was returned."
        )

    return {
        "access_token": access_token,
        "refresh_token": refresh_token
    }


def authenticate_acled():
    """
    Authenticate with ACLED OAuth.

    The username/password are retained only in memory for
    this Python process so that the pipeline can request a
    new token if ACLED rejects the current one.
    """

    print(
        "\n🔐 Authenticating with ACLED..."
    )

    username = input(
        "Enter your myACLED email: "
    ).strip()

    password = getpass(
        "Enter your myACLED password: "
    )

    if not username:

        raise ValueError(
            "ACLED email cannot be empty."
        )

    if not password:

        raise ValueError(
            "ACLED password cannot be empty."
        )

    token_data = request_new_acled_token(
        username=username,
        password=password
    )

    auth = {
        "username": username,
        "password": password,
        "access_token":
            token_data["access_token"],
        "refresh_token":
            token_data.get("refresh_token")
    }

    print(
        "   ✓ ACLED authentication successful"
    )

    if auth.get(
        "refresh_token"
    ):

        print(
            "   ✓ Refresh token received"
        )

    return auth


# ==========================================================
# REFRESH ACLED TOKEN
# ==========================================================

def refresh_acled_token(
    auth
):
    """
    Try to renew the ACLED access token.

    First attempt:
        OAuth refresh_token.

    Fallback:
        Request a completely new token using the credentials
        already held in memory for this Python process.
    """

    print(
        "      🔄 Renewing ACLED authentication..."
    )

    refresh_token = auth.get(
        "refresh_token"
    )

    # ------------------------------------------------------
    # 1. Try refresh token
    # ------------------------------------------------------

    if refresh_token:

        payload = {
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
            "client_id": "acled"
        }

        headers = {
            "Content-Type":
                "application/x-www-form-urlencoded"
        }

        try:

            response = requests.post(
                TOKEN_URL,
                data=payload,
                headers=headers,
                timeout=60
            )

            if response.status_code == 200:

                token_data = (
                    response.json()
                )

                new_access_token = (
                    token_data.get(
                        "access_token"
                    )
                )

                if new_access_token:

                    auth[
                        "access_token"
                    ] = new_access_token

                    new_refresh_token = (
                        token_data.get(
                            "refresh_token"
                        )
                    )

                    if new_refresh_token:

                        auth[
                            "refresh_token"
                        ] = new_refresh_token

                    print(
                        "      ✓ ACLED token refreshed"
                    )

                    return auth

            else:

                print(
                    "      ⚠ Refresh-token request "
                    f"returned HTTP "
                    f"{response.status_code}"
                )

        except requests.RequestException as error:

            print(
                "      ⚠ Refresh-token request failed:"
            )

            print(
                f"        {error}"
            )

        except Exception:

            print(
                "      ⚠ ACLED refresh response "
                "could not be interpreted"
            )

    # ------------------------------------------------------
    # 2. Request completely new token
    # ------------------------------------------------------

    print(
        "      ↻ Requesting a new ACLED token..."
    )

    token_data = request_new_acled_token(
        username=auth["username"],
        password=auth["password"]
    )

    auth[
        "access_token"
    ] = token_data[
        "access_token"
    ]

    if token_data.get(
        "refresh_token"
    ):

        auth[
            "refresh_token"
        ] = token_data[
            "refresh_token"
        ]

    print(
        "      ✓ New ACLED token obtained"
    )

    return auth


# ==========================================================
# BUILD ACLED REQUEST HEADERS
# ==========================================================

def build_acled_headers(
    auth
):
    """
    Build the Authorization header using the current token.
    """

    return {
        "Authorization":
            f"Bearer {auth['access_token']}",
        "Accept":
            "application/json"
    }


# ==========================================================
# SEND ACLED REQUEST
# ==========================================================

def send_acled_request(
    auth,
    params,
    year,
    page
):
    """
    Send one ACLED API request.

    Automatically renew authentication once if ACLED returns
    HTTP 401.
    """

    for attempt in range(
        1,
        MAX_RETRIES + 1
    ):

        headers = build_acled_headers(
            auth
        )

        try:

            response = requests.get(
                API_URL,
                params=params,
                headers=headers,
                timeout=120
            )

        except requests.RequestException as error:

            if attempt < MAX_RETRIES:

                print(
                    f"      ⚠ Network request failed "
                    f"(attempt {attempt}/"
                    f"{MAX_RETRIES})"
                )

                print(
                    f"        {error}"
                )

                time.sleep(
                    2 * attempt
                )

                continue

            raise RuntimeError(
                f"\nACLED request failed for "
                f"{year}, page {page}.\n"
                f"{error}"
            )

        # --------------------------------------------------
        # Token rejected
        # --------------------------------------------------

        if response.status_code == 401:

            print(
                f"      ⚠ ACLED token rejected "
                f"for {year}, page {page}"
            )

            auth = refresh_acled_token(
                auth
            )

            print(
                "      ↻ Retrying request..."
            )

            continue

        # --------------------------------------------------
        # Rate limiting / temporary server problems
        # --------------------------------------------------

        if response.status_code in [
            429,
            500,
            502,
            503,
            504
        ]:

            if attempt < MAX_RETRIES:

                wait_seconds = (
                    3 * attempt
                )

                print(
                    f"      ⚠ ACLED returned HTTP "
                    f"{response.status_code}"
                )

                print(
                    f"      ↻ Retrying in "
                    f"{wait_seconds} seconds..."
                )

                time.sleep(
                    wait_seconds
                )

                continue

        # --------------------------------------------------
        # Other HTTP errors
        # --------------------------------------------------

        if response.status_code != 200:

            raise RuntimeError(
                f"\nACLED request failed for "
                f"{year}, page {page}.\n"
                f"HTTP status: "
                f"{response.status_code}\n"
                f"{response.text[:1000]}"
            )

        return response

    raise RuntimeError(
        f"\nACLED request failed after "
        f"{MAX_RETRIES} attempts for "
        f"{year}, page {page}."
    )


# ==========================================================
# DOWNLOAD ACLED DATA
# ==========================================================

def download_acled_events(
    auth,
    start_year=START_YEAR,
    end_year=END_YEAR
):
    """
    Download Kenya ACLED events using pagination.

    Data are requested year-by-year so that:
        - individual requests remain manageable;
        - progress is visible;
        - failures are easier to diagnose.
    """

    print(
        "\n⚔ Downloading Kenya ACLED events..."
    )

    all_records = []

    # ------------------------------------------------------
    # Process one year at a time
    # ------------------------------------------------------

    for year in range(
        start_year,
        end_year + 1
    ):

        print(
            f"\n   → {year}"
        )

        page = 1

        year_records = []

        while True:

            params = {
                "_format": "json",
                "country": COUNTRY,
                "year": year,
                "limit": PAGE_LIMIT,
                "page": page
            }

            response = send_acled_request(
                auth=auth,
                params=params,
                year=year,
                page=page
            )

            try:

                payload = response.json()

            except Exception:

                raise RuntimeError(
                    f"\nACLED returned invalid JSON "
                    f"for {year}, page {page}."
                )

            # --------------------------------------------------
            # ACLED JSON status check
            # --------------------------------------------------

            status = payload.get(
                "status"
            )

            if status is not None:

                try:

                    status_code = int(
                        status
                    )

                except Exception:

                    status_code = 200

                if status_code != 200:

                    raise RuntimeError(
                        f"\nACLED API returned status "
                        f"{status} for {year}, "
                        f"page {page}."
                    )

            records = payload.get(
                "data",
                []
            )

            if not records:

                break

            year_records.extend(
                records
            )

            print(
                f"      Page {page}: "
                f"{len(records):,} events"
            )

            # --------------------------------------------------
            # Final page
            # --------------------------------------------------

            if len(records) < PAGE_LIMIT:

                break

            page += 1

            time.sleep(
                0.3
            )

        print(
            f"      ✓ {len(year_records):,} "
            f"events"
        )

        all_records.extend(
            year_records
        )

        # Small courtesy pause between years
        time.sleep(
            0.3
        )

    if not all_records:

        raise RuntimeError(
            "\nNo Kenya ACLED records were returned "
            "for the requested period."
        )

    df = pd.DataFrame(
        all_records
    )

    # ------------------------------------------------------
    # Remove duplicate event IDs if the API returned any
    # duplicate records across pages/requests.
    # ------------------------------------------------------

    if "event_id_cnty" in df.columns:

        before = len(
            df
        )

        df = (
            df
            .drop_duplicates(
                subset=[
                    "event_id_cnty"
                ],
                keep="first"
            )
            .reset_index(
                drop=True
            )
        )

        removed = (
            before
            - len(df)
        )

        if removed > 0:

            print(
                f"\n   ⚠ Removed "
                f"{removed:,} duplicate "
                f"ACLED event IDs"
            )

    print(
        "\n   ✓ Total events downloaded: "
        f"{len(df):,}"
    )

    # ------------------------------------------------------
    # Save raw API response
    # ------------------------------------------------------

    df.to_csv(
        RAW_CSV,
        index=False
    )

    print(
        f"   ✓ Raw events saved: "
        f"{RAW_CSV}"
    )

    return df


# ==========================================================
# STANDARDIZE ACLED EVENTS
# ==========================================================

def standardize_events(
    df
):
    """
    Standardize ACLED fields needed by AgriIntel.
    """

    print(
        "\n🧹 Standardizing ACLED event data..."
    )

    df = df.copy()

    required = [
        "event_date",
        "event_type",
        "latitude",
        "longitude",
        "fatalities"
    ]

    missing_required = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing_required:

        raise ValueError(
            "\nRequired ACLED fields are missing:\n"
            f"{missing_required}"
        )

    # ------------------------------------------------------
    # Date
    # ------------------------------------------------------

    df[
        "event_date"
    ] = pd.to_datetime(
        df[
            "event_date"
        ],
        errors="coerce"
    )

    # ------------------------------------------------------
    # Coordinates
    # ------------------------------------------------------

    df[
        "latitude"
    ] = pd.to_numeric(
        df[
            "latitude"
        ],
        errors="coerce"
    )

    df[
        "longitude"
    ] = pd.to_numeric(
        df[
            "longitude"
        ],
        errors="coerce"
    )

    # ------------------------------------------------------
    # Fatalities
    # ------------------------------------------------------

    df[
        "fatalities"
    ] = (
        pd.to_numeric(
            df[
                "fatalities"
            ],
            errors="coerce"
        )
        .fillna(0)
    )

    # ------------------------------------------------------
    # Remove unusable records
    # ------------------------------------------------------

    before = len(
        df
    )

    df = df.dropna(
        subset=[
            "event_date",
            "latitude",
            "longitude"
        ]
    ).copy()

    dropped = (
        before
        - len(df)
    )

    if dropped > 0:

        print(
            f"   ⚠ Dropped {dropped:,} events "
            f"with missing date/coordinates"
        )

    # ------------------------------------------------------
    # Date components
    # ------------------------------------------------------

    df[
        "date"
    ] = (
        df[
            "event_date"
        ]
        .dt.normalize()
    )

    df[
        "year"
    ] = (
        df[
            "event_date"
        ]
        .dt.year
    )

    df[
        "month"
    ] = (
        df[
            "event_date"
        ]
        .dt.month
    )

    df[
        "year_month"
    ] = (
        df[
            "event_date"
        ]
        .dt.to_period(
            "M"
        )
        .astype(str)
    )

    df[
        "month_date"
    ] = (
        df[
            "event_date"
        ]
        .dt.to_period(
            "M"
        )
        .dt.to_timestamp()
    )

    # ------------------------------------------------------
    # Event type
    # ------------------------------------------------------

    df[
        "event_type"
    ] = (
        df[
            "event_type"
        ]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    print(
        f"   ✓ Standardized "
        f"{len(df):,} events"
    )

    print(
        f"   ✓ Date range: "
        f"{df['event_date'].min().date()} "
        f"to "
        f"{df['event_date'].max().date()}"
    )

    print(
        "\n   Event types:"
    )

    print(
        df[
            "event_type"
        ]
        .value_counts()
        .to_string()
    )

    return df


# ==========================================================
# CREATE EVENT GEODATAFRAME
# ==========================================================

def create_event_geodataframe(
    df
):
    """
    Convert ACLED coordinates into spatial points.
    """

    print(
        "\n📍 Creating ACLED event geometries..."
    )

    events = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(
            df[
                "longitude"
            ],
            df[
                "latitude"
            ]
        ),
        crs="EPSG:4326"
    )

    print(
        f"   ✓ Created "
        f"{len(events):,} event points"
    )

    return events


# ==========================================================
# ASSIGN EVENTS TO ADM1 BOUNDARIES
# ==========================================================

def assign_events_to_counties(
    events,
    boundaries
):
    """
    Spatially assign each ACLED event to the same ADM1
    boundaries used by all other AgriIntel datasets.

    ACLED's own admin1 label is retained separately for QA.
    """

    print(
        "\n🗺 Assigning ACLED events to Kenya counties..."
    )

    events = events.copy()

    # ------------------------------------------------------
    # Preserve ACLED ADM1
    # ------------------------------------------------------

    if "admin1" in events.columns:

        events[
            "acled_admin1"
        ] = events[
            "admin1"
        ]

    else:

        events[
            "acled_admin1"
        ] = None

    # ------------------------------------------------------
    # Avoid collision with boundary adm1_name
    # ------------------------------------------------------

    if "adm1_name" in events.columns:

        events = events.drop(
            columns=[
                "adm1_name"
            ]
        )

    county_layer = (
        boundaries[
            [
                "adm1_name",
                "geometry"
            ]
        ]
        .to_crs(
            events.crs
        )
    )

    # ------------------------------------------------------
    # Primary assignment
    # ------------------------------------------------------

    assigned = gpd.sjoin(
        events,
        county_layer,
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
    # Boundary-point fallback
    # ------------------------------------------------------

    missing_mask = (
        assigned[
            "adm1_name"
        ]
        .isna()
    )

    if missing_mask.any():

        missing_events = (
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
            missing_events,
            county_layer,
            how="left",
            predicate="intersects"
        )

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

        assigned.loc[
            fallback.index,
            "adm1_name"
        ] = (
            fallback[
                "adm1_name"
            ]
        )

    assigned_count = (
        assigned[
            "adm1_name"
        ]
        .notna()
        .sum()
    )

    print(
        f"   ✓ Spatially assigned "
        f"{assigned_count:,}/"
        f"{len(assigned):,} events"
    )

    # ------------------------------------------------------
    # QA comparison
    # ------------------------------------------------------

    comparable = assigned[
        assigned[
            "adm1_name"
        ].notna()
        &
        assigned[
            "acled_admin1"
        ].notna()
    ].copy()

    if not comparable.empty:

        comparable[
            "_spatial_norm"
        ] = (
            comparable[
                "adm1_name"
            ]
            .astype(str)
            .str.lower()
            .str.replace(
                r"[^a-z0-9]",
                "",
                regex=True
            )
        )

        comparable[
            "_acled_norm"
        ] = (
            comparable[
                "acled_admin1"
            ]
            .astype(str)
            .str.lower()
            .str.replace(
                r"[^a-z0-9]",
                "",
                regex=True
            )
        )

        agreement = (
            comparable[
                "_spatial_norm"
            ]
            ==
            comparable[
                "_acled_norm"
            ]
        ).mean() * 100

        print(
            f"   ✓ Spatial/ACLED ADM1 "
            f"name agreement: "
            f"{agreement:.1f}%"
        )

    unassigned = (
        assigned[
            "adm1_name"
        ]
        .isna()
        .sum()
    )

    if unassigned > 0:

        print(
            f"   ⚠ Unassigned events: "
            f"{unassigned:,}"
        )

    return assigned


# ==========================================================
# CREATE EVENT INDICATORS
# ==========================================================

def add_event_indicators(
    events
):
    """
    Create binary event-category indicators.
    """

    events = events.copy()

    events[
        "event_count"
    ] = 1

    events[
        "battles"
    ] = (
        events[
            "event_type"
        ]
        .eq(
            "Battles"
        )
        .astype(int)
    )

    events[
        "explosions_remote_violence"
    ] = (
        events[
            "event_type"
        ]
        .eq(
            "Explosions/Remote violence"
        )
        .astype(int)
    )

    events[
        "violence_against_civilians"
    ] = (
        events[
            "event_type"
        ]
        .eq(
            "Violence against civilians"
        )
        .astype(int)
    )

    events[
        "protests"
    ] = (
        events[
            "event_type"
        ]
        .eq(
            "Protests"
        )
        .astype(int)
    )

    events[
        "riots"
    ] = (
        events[
            "event_type"
        ]
        .eq(
            "Riots"
        )
        .astype(int)
    )

    events[
        "strategic_developments"
    ] = (
        events[
            "event_type"
        ]
        .eq(
            "Strategic developments"
        )
        .astype(int)
    )

    # ------------------------------------------------------
    # Political violence:
    #
    # Battles
    # + Explosions/Remote violence
    # + Violence against civilians
    # ------------------------------------------------------

    events[
        "political_violence_events"
    ] = (
        events[
            [
                "battles",
                "explosions_remote_violence",
                "violence_against_civilians"
            ]
        ]
        .sum(
            axis=1
        )
    )

    return events


# ==========================================================
# BUILD COMPLETE COUNTY-MONTH PANEL
# ==========================================================

def build_monthly_panel(
    events,
    boundaries
):
    """
    Aggregate events to ADM1-month.

    A complete county-month grid is created so months with
    zero events are explicitly represented as zero.
    """

    print(
        "\n📊 Aggregating conflict indicators "
        "to ADM1-month..."
    )

    events = events.copy()

    valid_events = events[
        events[
            "adm1_name"
        ].notna()
    ].copy()

    if valid_events.empty:

        raise RuntimeError(
            "No spatially assigned ACLED events "
            "are available for aggregation."
        )

    # ------------------------------------------------------
    # Monthly aggregation
    # ------------------------------------------------------

    monthly = (
        valid_events
        .groupby(
            [
                "adm1_name",
                "month_date"
            ],
            as_index=False
        )
        .agg(
            conflict_events=(
                "event_count",
                "sum"
            ),

            fatalities=(
                "fatalities",
                "sum"
            ),

            battles=(
                "battles",
                "sum"
            ),

            explosions_remote_violence=(
                "explosions_remote_violence",
                "sum"
            ),

            violence_against_civilians=(
                "violence_against_civilians",
                "sum"
            ),

            protests=(
                "protests",
                "sum"
            ),

            riots=(
                "riots",
                "sum"
            ),

            strategic_developments=(
                "strategic_developments",
                "sum"
            ),

            political_violence_events=(
                "political_violence_events",
                "sum"
            )
        )
    )

    # ------------------------------------------------------
    # Complete requested county-month grid
    #
    # Because we are deliberately downloading every year
    # from start_year to end_year, months with no events
    # should still appear as zero.
    # ------------------------------------------------------

    first_month = pd.Timestamp(
        year=START_YEAR,
        month=1,
        day=1
    )

    current_month = pd.Timestamp.today().to_period(
        "M"
    ).to_timestamp()

    requested_last_month = pd.Timestamp(
        year=END_YEAR,
        month=12,
        day=1
    )

    last_month = min(
        requested_last_month,
        current_month
    )

    months = pd.date_range(
        start=first_month,
        end=last_month,
        freq="MS"
    )

    counties = (
        boundaries[
            "adm1_name"
        ]
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    full_index = pd.MultiIndex.from_product(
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
        full_index
        .to_frame(
            index=False
        )
    )

    monthly = monthly.rename(
        columns={
            "month_date":
                "date"
        }
    )

    panel = panel.merge(
        monthly,
        on=[
            "adm1_name",
            "date"
        ],
        how="left"
    )

    # ------------------------------------------------------
    # Zero = no recorded event for county-month
    # ------------------------------------------------------

    indicator_columns = [
        "conflict_events",
        "fatalities",
        "battles",
        "explosions_remote_violence",
        "violence_against_civilians",
        "protests",
        "riots",
        "strategic_developments",
        "political_violence_events"
    ]

    panel[
        indicator_columns
    ] = (
        panel[
            indicator_columns
        ]
        .fillna(0)
    )

    count_columns = [
        "conflict_events",
        "battles",
        "explosions_remote_violence",
        "violence_against_civilians",
        "protests",
        "riots",
        "strategic_developments",
        "political_violence_events"
    ]

    panel[
        count_columns
    ] = (
        panel[
            count_columns
        ]
        .astype(int)
    )

    panel[
        "fatalities"
    ] = (
        panel[
            "fatalities"
        ]
        .astype(float)
    )

    # ------------------------------------------------------
    # Date components
    # ------------------------------------------------------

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
        "source"
    ] = SOURCE

    panel = panel[
        [
            "country",
            "iso3",
            "adm1_name",
            "date",
            "year",
            "month",
            "year_month",
            "conflict_events",
            "fatalities",
            "political_violence_events",
            "battles",
            "explosions_remote_violence",
            "violence_against_civilians",
            "protests",
            "riots",
            "strategic_developments",
            "source"
        ]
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

    print(
        f"   ✓ Monthly records: "
        f"{len(panel):,}"
    )

    print(
        f"   ✓ Counties: "
        f"{panel['adm1_name'].nunique()}"
    )

    print(
        f"   ✓ Coverage: "
        f"{panel['date'].min().date()} "
        f"to "
        f"{panel['date'].max().date()}"
    )

    return panel


# ==========================================================
# VALIDATE
# ==========================================================

def validate_conflict(
    events,
    monthly
):
    """
    Validate ACLED event and monthly datasets.
    """

    print(
        "\n=========================================="
    )

    print(
        "CONFLICT DATASET VALIDATION"
    )

    print(
        "=========================================="
    )

    print(
        f"Event records: "
        f"{len(events):,}"
    )

    print(
        f"ADM1 units in monthly panel: "
        f"{monthly['adm1_name'].nunique()}"
    )

    print(
        f"Monthly records: "
        f"{len(monthly):,}"
    )

    print(
        f"\nEvent date range: "
        f"{events['event_date'].min().date()} "
        f"to "
        f"{events['event_date'].max().date()}"
    )

    assigned_events = events[
        events[
            "adm1_name"
        ].notna()
    ]

    print(
        f"\nSpatially assigned events: "
        f"{len(assigned_events):,}"
    )

    print(
        f"Total recorded fatalities: "
        f"{assigned_events['fatalities'].sum():,.0f}"
    )

    print(
        f"Battles: "
        f"{assigned_events['battles'].sum():,}"
    )

    print(
        f"Explosions/remote violence: "
        f"{assigned_events['explosions_remote_violence'].sum():,}"
    )

    print(
        f"Violence against civilians: "
        f"{assigned_events['violence_against_civilians'].sum():,}"
    )

    print(
        f"Protests: "
        f"{assigned_events['protests'].sum():,}"
    )

    print(
        f"Riots: "
        f"{assigned_events['riots'].sum():,}"
    )

    print(
        f"Strategic developments: "
        f"{assigned_events['strategic_developments'].sum():,}"
    )

    # ------------------------------------------------------
    # Duplicate event IDs
    # ------------------------------------------------------

    if "event_id_cnty" in events.columns:

        duplicates = (
            events[
                "event_id_cnty"
            ]
            .duplicated()
            .sum()
        )

        print(
            f"\nDuplicate ACLED event IDs: "
            f"{duplicates:,}"
        )

    # ------------------------------------------------------
    # Monthly duplicates
    # ------------------------------------------------------

    monthly_duplicates = (
        monthly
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
        f"{monthly_duplicates:,}"
    )

    indicator_columns = [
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

    missing = (
        monthly[
            indicator_columns
        ]
        .isna()
        .sum()
        .sum()
    )

    print(
        f"Missing monthly indicator values: "
        f"{missing:,}"
    )

    # ------------------------------------------------------
    # Reconciliation
    # ------------------------------------------------------

    event_total = len(
        assigned_events
    )

    monthly_total = int(
        monthly[
            "conflict_events"
        ]
        .sum()
    )

    print(
        f"\nAssigned event total: "
        f"{event_total:,}"
    )

    print(
        f"Monthly aggregated event total: "
        f"{monthly_total:,}"
    )

    if event_total == monthly_total:

        print(
            "   ✓ Event totals reconcile"
        )

    else:

        print(
            "   ⚠ Event totals do not reconcile"
        )

    # ------------------------------------------------------
    # Structural check
    # ------------------------------------------------------

    if (
        monthly[
            "adm1_name"
        ].nunique()
        == EXPECTED_ADM1_UNITS
        and monthly_duplicates == 0
        and missing == 0
        and event_total == monthly_total
    ):

        print(
            "\n✓ Conflict dataset passed "
            "basic completeness checks."
        )

    else:

        print(
            "\n⚠ Conflict dataset requires review."
        )

    print(
        "==========================================\n"
    )


# ==========================================================
# SAVE EVENT SPATIAL DATA
# ==========================================================

def save_event_geopackage(
    events
):
    """
    Save event-level ACLED points for future AgriIntel
    spatial analysis.
    """

    print(
        "\n💾 Saving ACLED spatial event layer..."
    )

    if EVENT_GPKG.exists():

        EVENT_GPKG.unlink()

    keep_columns = [
        column
        for column in [
            "event_id_cnty",
            "event_date",
            "year",
            "month",
            "year_month",
            "event_type",
            "sub_event_type",
            "actor1",
            "actor2",
            "country",
            "acled_admin1",
            "admin2",
            "admin3",
            "location",
            "latitude",
            "longitude",
            "fatalities",
            "adm1_name",
            "geometry"
        ]
        if column in events.columns
    ]

    output = (
        events[
            keep_columns
        ]
        .to_crs(
            "EPSG:4326"
        )
    )

    output.to_file(
        EVENT_GPKG,
        layer="acled_events",
        driver="GPKG"
    )

    print(
        f"   ✓ {EVENT_GPKG}"
    )


# ==========================================================
# SAVE MONTHLY DATA
# ==========================================================

def save_monthly(
    monthly
):

    monthly.to_csv(
        MONTHLY_CSV,
        index=False
    )

    monthly.to_excel(
        MONTHLY_XLSX,
        index=False
    )

    print(
        "\n💾 Monthly conflict indicators saved:"
    )

    print(
        f"   {MONTHLY_CSV}"
    )

    print(
        f"   {MONTHLY_XLSX}"
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def ingest_conflict(
    start_year=START_YEAR,
    end_year=END_YEAR
):
    """
    Complete AgriIntel ACLED ingestion pipeline.
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL CONFLICT INGESTION"
    )

    print(
        "=========================================="
    )

    print(
        f"Country: Kenya"
    )

    print(
        f"Source:  ACLED"
    )

    print(
        f"Period requested: "
        f"{start_year} - {end_year}"
    )

    print(
        "Level:   Kenya ADM1 × month"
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
    # 2. Authenticate
    # ------------------------------------------------------

    auth = (
        authenticate_acled()
    )

    # ------------------------------------------------------
    # 3. Download
    # ------------------------------------------------------

    raw_events = (
        download_acled_events(
            auth=auth,
            start_year=start_year,
            end_year=end_year
        )
    )

    # ------------------------------------------------------
    # 4. Standardize
    # ------------------------------------------------------

    events = (
        standardize_events(
            raw_events
        )
    )

    # ------------------------------------------------------
    # 5. Spatial points
    # ------------------------------------------------------

    events = (
        create_event_geodataframe(
            events
        )
    )

    # ------------------------------------------------------
    # 6. Assign counties
    # ------------------------------------------------------

    events = (
        assign_events_to_counties(
            events=events,
            boundaries=boundaries
        )
    )

    # ------------------------------------------------------
    # 7. Event indicators
    # ------------------------------------------------------

    events = (
        add_event_indicators(
            events
        )
    )

    # ------------------------------------------------------
    # 8. Monthly panel
    # ------------------------------------------------------

    monthly = (
        build_monthly_panel(
            events=events,
            boundaries=boundaries
        )
    )

    # ------------------------------------------------------
    # 9. Validate
    # ------------------------------------------------------

    validate_conflict(
        events=events,
        monthly=monthly
    )

    # ------------------------------------------------------
    # 10. Save event spatial layer
    # ------------------------------------------------------

    save_event_geopackage(
        events
    )

    # ------------------------------------------------------
    # 11. Save monthly indicators
    # ------------------------------------------------------

    save_monthly(
        monthly
    )

    print(
        "\n=========================================="
    )

    print(
        "✅ CONFLICT INGESTION COMPLETE"
    )

    print(
        "==========================================\n"
    )

    return monthly


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    conflict = ingest_conflict(
        start_year=2000,
        end_year=2026
    )

    print(
        conflict.tail(20)
    )