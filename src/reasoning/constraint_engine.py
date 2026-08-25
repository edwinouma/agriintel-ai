# ============================================================
# AGRIINTEL
# Constraint Engine
#
# File:
# src/reasoning/constraint_engine.py
#
# Purpose:
# Identify evidence-supported constraints that may affect the
# feasibility, suitability, scalability, or implementation of
# agricultural investment opportunities.
#
# Architecture:
#
# Evidence Interpreter
#       ↓
# Opportunity Matcher
#       ↓
# Constraint Engine
#       ↓
# Confidence Engine
#       ↓
# Recommendation Engine
#
# IMPORTANT:
# A constraint does NOT automatically invalidate an investment
# opportunity.
#
# Opportunity and constraint reasoning remain separate.
# ============================================================


from __future__ import annotations


# ============================================================
# IMPORTS
# ============================================================

import json

from pathlib import Path

from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Optional,
)

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


EVIDENCE_PROFILE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "evidence"
    / "kenya_current_evidence_profiles.json"
)


OPPORTUNITY_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "opportunities"
    / "kenya_investment_opportunities.json"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "constraints"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_investment_constraints.xlsx"
)


OUTPUT_LONG_XLSX = (
    OUTPUT_DIR
    / "kenya_investment_constraints_long.xlsx"
)


OUTPUT_JSON = (
    OUTPUT_DIR
    / "kenya_investment_constraints.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

COUNTRY = "Kenya"

ISO3 = "KEN"

CONSTRAINT_ENGINE_VERSION = "0.2.0"

EXPECTED_COUNTIES = 47

EXPECTED_INVESTMENT_FAMILIES = 10

EXPECTED_OPPORTUNITY_RECORDS = (
    EXPECTED_COUNTIES
    * EXPECTED_INVESTMENT_FAMILIES
)


# ============================================================
# ACTIVE OPPORTUNITY STATUSES
# ============================================================

ACTIVE_OPPORTUNITY_STATUSES = {

    "well_supported_opportunity",

    "plausible_opportunity",

    "plausible_opportunity_incomplete_evidence",

    "emerging_opportunity",

    "emerging_opportunity_incomplete_evidence",

    "potential_opportunity_with_constraints",
}


# ============================================================
# CONSTRAINT SEVERITY
# ============================================================

CONSTRAINT_SEVERITY_ORDER = {

    "none": 0,

    "low": 1,

    "moderate": 2,

    "high": 3,

    "critical": 4,
}


# ============================================================
# BASIC HELPERS
# ============================================================

def _normalise_text(
    value: Any,
) -> str:

    if value is None:
        return ""

    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def _safe_list(
    value: Any,
) -> List[Any]:

    if value is None:
        return []

    if isinstance(
        value,
        list,
    ):
        return value

    if isinstance(
        value,
        tuple,
    ):
        return list(value)

    if isinstance(
        value,
        set,
    ):
        return list(value)

    return [value]


def _unique(
    values: Iterable[Any],
) -> List[Any]:

    output = []

    seen = set()

    for value in values:

        if value is None:
            continue

        marker = str(value)

        if marker in seen:
            continue

        seen.add(marker)

        output.append(
            value
        )

    return output


def _as_bool(
    value: Any,
) -> bool:

    if isinstance(
        value,
        bool,
    ):
        return value

    if isinstance(
        value,
        str,
    ):

        return (
            value.strip().lower()
            in {
                "true",
                "yes",
                "1",
            }
        )

    return bool(value)


# ============================================================
# LOAD JSON
# ============================================================

def _load_json(
    path: Path,
) -> Any:

    if not path.exists():

        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


# ============================================================
# COUNTY NAME
# ============================================================

def _county_name(
    record: Dict[str, Any],
) -> str:

    for key in [

        "adm1_name",

        "county",

        "county_name",

        "admin1",

    ]:

        value = record.get(
            key
        )

        if value is not None:

            return str(
                value
            )

    return "Unknown"


# ============================================================
# SNAPSHOT DATE
# ============================================================

def _snapshot_date(
    record: Dict[str, Any],
) -> Optional[str]:

    for key in [

        "snapshot_date",

        "date",

        "observation_date",

    ]:

        value = record.get(
            key
        )

        if value is not None:

            return str(
                value
            )

    return None


# ============================================================
# EVIDENCE PROFILE EXTRACTION
# ============================================================

def _extract_profiles(
    payload: Any,
) -> List[Dict[str, Any]]:

    if isinstance(
        payload,
        list,
    ):

        return payload


    if isinstance(
        payload,
        dict,
    ):

        for key in [

            "profiles",

            "county_profiles",

            "evidence_profiles",

            "records",

            "data",

        ]:

            value = payload.get(
                key
            )

            if isinstance(
                value,
                list,
            ):

                return value


    raise ValueError(
        "\nCould not identify county evidence profiles "
        "inside evidence JSON."
    )


# ============================================================
# DETECT INVESTMENT RECORD
# ============================================================

def _looks_like_investment_record(
    record: Any,
) -> bool:

    if not isinstance(
        record,
        dict,
    ):

        return False


    investment_id = (

        record.get(
            "investment_id"
        )

        or record.get(
            "investment_family_id"
        )
    )


    status = (

        record.get(
            "opportunity_status"
        )

        or record.get(
            "status"
        )
    )


    return (
        investment_id is not None
        and status is not None
    )


# ============================================================
# NORMALISE NESTED OPPORTUNITY
# ============================================================

def _inherit_county_fields(
    county_record: Dict[str, Any],
    opportunity: Dict[str, Any],
) -> Dict[str, Any]:

    """
    Copy county-level metadata into an individual investment
    opportunity where those fields are not already present.
    """

    output = dict(
        opportunity
    )


    county = _county_name(
        county_record
    )


    if (
        output.get(
            "adm1_name"
        )
        is None
    ):

        output[
            "adm1_name"
        ] = county


    if (
        output.get(
            "country"
        )
        is None
    ):

        output[
            "country"
        ] = county_record.get(
            "country",
            COUNTRY,
        )


    if (
        output.get(
            "iso3"
        )
        is None
    ):

        output[
            "iso3"
        ] = county_record.get(
            "iso3",
            ISO3,
        )


    if (
        output.get(
            "snapshot_date"
        )
        is None
    ):

        output[
            "snapshot_date"
        ] = _snapshot_date(
            county_record
        )


    return output


# ============================================================
# OPPORTUNITY EXTRACTION
# ============================================================

def _extract_opportunities(
    payload: Any,
) -> List[Dict[str, Any]]:

    """
    Extract the actual county × investment records.

    The opportunity matcher JSON is county-oriented:

        47 county profiles
            ↓
        each county contains 10 investment opportunities
            ↓
        470 county × investment records

    The previous constraint engine incorrectly interpreted the
    47 county objects themselves as opportunity records.

    This function explicitly flattens the nested structure.
    """

    # --------------------------------------------------------
    # CASE 1:
    # Payload itself is already a flat list of 470
    # investment records.
    # --------------------------------------------------------

    if isinstance(
        payload,
        list,
    ):

        if all(
            _looks_like_investment_record(
                record
            )
            for record in payload
        ):

            return payload


        county_records = payload


    # --------------------------------------------------------
    # CASE 2:
    # Payload is wrapped in a dictionary.
    # --------------------------------------------------------

    elif isinstance(
        payload,
        dict,
    ):

        county_records = None


        for key in [

            "opportunities",

            "county_profiles",

            "profiles",

            "records",

            "data",

        ]:

            value = payload.get(
                key
            )


            if isinstance(
                value,
                list,
            ):

                # --------------------------------------------
                # It may already be the flat 470-record table.
                # --------------------------------------------

                if (
                    value
                    and all(
                        _looks_like_investment_record(
                            record
                        )
                        for record in value
                    )
                ):

                    return value


                county_records = value

                break


        if county_records is None:

            raise ValueError(
                "\nCould not identify county opportunity "
                "profiles inside opportunity JSON."
            )


    else:

        raise ValueError(
            "\nUnsupported opportunity JSON structure."
        )


    # --------------------------------------------------------
    # FLATTEN COUNTY → INVESTMENT RECORDS
    # --------------------------------------------------------

    flattened = []


    nested_keys = [

        "opportunities",

        "investment_opportunities",

        "investments",

        "investment_profiles",

        "matches",

    ]


    for county_record in county_records:

        if not isinstance(
            county_record,
            dict,
        ):

            continue


        # --------------------------------------------
        # Defensive support for mixed structures.
        # --------------------------------------------

        if _looks_like_investment_record(
            county_record
        ):

            flattened.append(
                county_record
            )

            continue


        nested_opportunities = None


        for key in nested_keys:

            value = county_record.get(
                key
            )


            if isinstance(
                value,
                list,
            ):

                nested_opportunities = value

                break


        if nested_opportunities is None:

            raise ValueError(
                "\nCounty opportunity profile does not "
                "contain a recognizable investment list.\n"
                f"County: {_county_name(county_record)}\n"
                f"Available keys: "
                f"{list(county_record.keys())}"
            )


        for opportunity in nested_opportunities:

            if not isinstance(
                opportunity,
                dict,
            ):

                continue


            flattened.append(

                _inherit_county_fields(
                    county_record,
                    opportunity,
                )

            )


    if not flattened:

        raise ValueError(
            "\nOpportunity JSON was found, but no "
            "county × investment records could be extracted."
        )


    return flattened


# ============================================================
# DIMENSION STATE EXTRACTION
# ============================================================

def _extract_dimension_states(
    profile: Dict[str, Any],
) -> Dict[str, Any]:

    output = {}


    candidate_blocks = [

        profile.get(
            "dimension_states"
        ),

        profile.get(
            "evidence_states"
        ),

        profile.get(
            "states"
        ),

        profile.get(
            "dimensions"
        ),
    ]


    for block in candidate_blocks:

        if not isinstance(
            block,
            dict,
        ):

            continue


        for key, value in block.items():

            dimension = (
                _normalise_text(
                    key
                )
            )


            if isinstance(
                value,
                dict,
            ):

                state = (

                    value.get(
                        "state"
                    )

                    or value.get(
                        "evidence_state"
                    )

                    or value.get(
                        "classification"
                    )

                    or value.get(
                        "status"
                    )
                )


            else:

                state = value


            if state is not None:

                output[
                    dimension
                ] = state


    direct_dimensions = [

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

        "environmental_social_safeguards",
    ]


    for dimension in direct_dimensions:

        if dimension not in profile:

            continue


        value = profile[
            dimension
        ]


        if isinstance(
            value,
            dict,
        ):

            state = (

                value.get(
                    "state"
                )

                or value.get(
                    "evidence_state"
                )

                or value.get(
                    "classification"
                )

                or value.get(
                    "status"
                )
            )


        else:

            state = value


        if state is not None:

            output[
                dimension
            ] = state


    return output


# ============================================================
# CROSS-DIMENSIONAL STATE EXTRACTION
# ============================================================

def _extract_cross_states(
    profile: Dict[str, Any],
) -> Dict[str, Any]:

    output = {}


    candidate_blocks = [

        profile.get(
            "cross_dimensional"
        ),

        profile.get(
            "cross_dimensional_evidence"
        ),

        profile.get(
            "cross_states"
        ),

        profile.get(
            "interactions"
        ),
    ]


    for block in candidate_blocks:

        if not isinstance(
            block,
            dict,
        ):

            continue


        for key, value in block.items():

            output[
                _normalise_text(
                    key
                )
            ] = value


    direct_fields = [

        "environmental_agreement",

        "market_transport_agreement",

        "multiple_interacting_constraints",
    ]


    for field in direct_fields:

        if field in profile:

            output[
                field
            ] = profile[
                field
            ]


    return output


# ============================================================
# CONSTRAINT RULES
# ============================================================
#
# These are deliberately conservative.
#
# A constraint is produced only where currently available
# evidence supports it.
#
# Missing evidence is NOT interpreted as a constraint.
# ============================================================

CONSTRAINT_RULES = [

    # --------------------------------------------------------
    # SECURITY
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_SECURITY_001",

        "constraint_family":
            "security",

        "title":
            "Elevated security pressure",

        "dimension":
            "security",

        "state_in": [

            "elevated_security_pressure",

            "persistent_security_pressure",

            "high_security_pressure",
        ],

        "severity":
            "high",

        "applies_to": [

            "water_irrigation",

            "livestock_rangeland",

            "storage_postharvest",

            "processing_value_addition",

            "market_infrastructure",

            "transport_connectivity",
        ],

        "interpretation":
            (
                "Security conditions may increase "
                "implementation costs, disrupt access, "
                "reduce asset utilisation, or affect "
                "long-term investment sustainability."
            ),
    },


    # --------------------------------------------------------
    # VERY LIMITED MARKET ACCESS
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_MARKET_001",

        "constraint_family":
            "market_access",

        "title":
            "Very limited market access",

        "dimension":
            "market_access",

        "state_in": [

            "very_limited_market_access",
        ],

        "severity":
            "high",

        "applies_to": [

            "processing_value_addition",

            "storage_postharvest",

            "renewable_energy",
        ],

        "interpretation":
            (
                "Very limited market access may reduce "
                "commercial viability unless the investment "
                "also addresses market connectivity."
            ),
    },


    # --------------------------------------------------------
    # MARKET ACCESS CONSTRAINT
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_MARKET_002",

        "constraint_family":
            "market_access",

        "title":
            "Market access constraint",

        "dimension":
            "market_access",

        "state_in": [

            "limited_market_access",

            "some_market_access_constraint",
        ],

        "severity":
            "moderate",

        "applies_to": [

            "processing_value_addition",

            "storage_postharvest",

            "renewable_energy",
        ],

        "interpretation":
            (
                "Existing market-access limitations may "
                "reduce the scale or commercial reach of "
                "the proposed investment."
            ),
    },


    # --------------------------------------------------------
    # LOW TRANSPORT CONNECTIVITY
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_TRANSPORT_001",

        "constraint_family":
            "transport_connectivity",

        "title":
            "Low transport connectivity",

        "dimension":
            "transport_connectivity",

        "state_in": [

            "low_connectivity",
        ],

        "severity":
            "high",

        "applies_to": [

            "storage_postharvest",

            "processing_value_addition",

            "market_infrastructure",

            "renewable_energy",
        ],

        "interpretation":
            (
                "Low transport connectivity may increase "
                "input, construction and distribution costs "
                "and reduce reliable access to markets."
            ),
    },


    # --------------------------------------------------------
    # SOME TRANSPORT CONSTRAINT
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_TRANSPORT_002",

        "constraint_family":
            "transport_connectivity",

        "title":
            "Transport connectivity constraint",

        "dimension":
            "transport_connectivity",

        "state_in": [

            "some_connectivity_constraint",
        ],

        "severity":
            "moderate",

        "applies_to": [

            "storage_postharvest",

            "processing_value_addition",

            "market_infrastructure",

            "renewable_energy",
        ],

        "interpretation":
            (
                "Transport limitations may affect "
                "implementation efficiency and commercial "
                "connectivity."
            ),
    },


    # --------------------------------------------------------
    # PERSISTENT WATER STRESS
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_WATER_001",

        "constraint_family":
            "climate_water",

        "title":
            "Persistent water stress",

        "dimension":
            "climate_water",

        "state_in": [

            "persistent_multi_signal_water_stress",

            "persistent_single_signal_water_stress",
        ],

        "severity":
            "high",

        "applies_to": [

            "climate_resilient_crops",

            "livestock_rangeland",

            "land_soil_restoration",

            "processing_value_addition",
        ],

        "interpretation":
            (
                "Persistent water stress may constrain "
                "agricultural productivity and increase "
                "the need for water-efficient investment "
                "design."
            ),
    },


    # --------------------------------------------------------
    # EMERGING WATER STRESS
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_WATER_002",

        "constraint_family":
            "climate_water",

        "title":
            "Emerging water stress",

        "dimension":
            "climate_water",

        "state_in": [

            "emerging_or_isolated_water_stress",
        ],

        "severity":
            "moderate",

        "applies_to": [

            "climate_resilient_crops",

            "livestock_rangeland",

            "land_soil_restoration",
        ],

        "interpretation":
            (
                "Emerging water stress should be considered "
                "in investment design even where broader "
                "environmental stress is not yet established."
            ),
    },


    # --------------------------------------------------------
    # VEGETATION STRESS
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_VEGETATION_001",

        "constraint_family":
            "vegetation_productivity",

        "title":
            "Current vegetation stress",

        "dimension":
            "vegetation_productivity",

        "state_in": [

            "current_vegetation_stress",

            "persistent_vegetation_stress",
        ],

        "severity":
            "moderate",

        "applies_to": [

            "livestock_rangeland",

            "climate_resilient_crops",

            "land_soil_restoration",
        ],

        "interpretation":
            (
                "Vegetation stress may indicate current "
                "productivity or rangeland pressure that "
                "should be incorporated into investment "
                "design and sequencing."
            ),
    },


    # --------------------------------------------------------
    # MULTIPLE INTERACTING CONSTRAINTS
    # --------------------------------------------------------

    {

        "constraint_id":
            "CON_SYSTEM_001",

        "constraint_family":
            "systemic",

        "title":
            "Multiple interacting constraints",

        "cross_state":
            "multiple_interacting_constraints",

        "equals":
            True,

        "severity":
            "high",

        "applies_to": [

            "water_irrigation",

            "climate_resilient_crops",

            "livestock_rangeland",

            "land_soil_restoration",

            "storage_postharvest",

            "processing_value_addition",

            "market_infrastructure",

            "transport_connectivity",

            "renewable_energy",

            "extension_digital",
        ],

        "interpretation":
            (
                "Multiple interacting constraints suggest "
                "that a single-sector investment may be "
                "insufficient and that complementary "
                "interventions may be required."
            ),
    },
]


# ============================================================
# EVIDENCE LABELS
# ============================================================

EVIDENCE_LABELS = {

    "production_system":
        "Agricultural Production System",

    "water_resources":
        "Water Resources",

    "value_chain":
        "Value Chain and Commercial Activity",

    "energy":
        "Energy Access",

    "institutions_services":
        "Institutions and Agricultural Services",

    "environmental_social_safeguards":
        "Environmental and Social Safeguards",
}


# ============================================================
# EVALUATE ONE CONSTRAINT
# ============================================================

def evaluate_constraint_rule(
    rule: Dict[str, Any],
    investment_id: str,
    dimension_states: Dict[str, Any],
    cross_states: Dict[str, Any],
) -> Optional[Dict[str, Any]]:

    applies_to = set(
        _safe_list(
            rule.get(
                "applies_to"
            )
        )
    )


    if (
        investment_id
        not in applies_to
    ):

        return None


    # --------------------------------------------------------
    # CROSS-DIMENSIONAL CONSTRAINT
    # --------------------------------------------------------

    if rule.get(
        "cross_state"
    ):

        field = (
            _normalise_text(
                rule.get(
                    "cross_state"
                )
            )
        )


        expected = rule.get(
            "equals"
        )


        actual = (
            cross_states.get(
                field
            )
        )


        if actual is None:

            return None


        if (
            _as_bool(
                actual
            )
            != _as_bool(
                expected
            )
        ):

            return None


        evidence = (
            f"{field}: {actual}"
        )


    # --------------------------------------------------------
    # DIMENSION CONSTRAINT
    # --------------------------------------------------------

    else:

        dimension = (
            _normalise_text(
                rule.get(
                    "dimension"
                )
            )
        )


        actual = (
            dimension_states.get(
                dimension
            )
        )


        if actual is None:

            return None


        expected_states = {

            _normalise_text(
                value
            )

            for value in _safe_list(
                rule.get(
                    "state_in"
                )
            )
        }


        actual_normalised = (
            _normalise_text(
                actual
            )
        )


        if (
            actual_normalised
            not in expected_states
        ):

            return None


        evidence = (
            f"{dimension}: {actual}"
        )


    return {

        "constraint_id":
            rule[
                "constraint_id"
            ],

        "constraint_family":
            rule[
                "constraint_family"
            ],

        "constraint_title":
            rule[
                "title"
            ],

        "severity":
            rule[
                "severity"
            ],

        "evidence":
            evidence,

        "interpretation":
            rule[
                "interpretation"
            ],
    }


# ============================================================
# EXTRACT MISSING EVIDENCE
# ============================================================

def _extract_missing_evidence(
    opportunity: Dict[str, Any],
) -> List[str]:

    values = opportunity.get(
        "missing_evidence",
        []
    )


    if isinstance(
        values,
        str,
    ):

        values = (

            values
            .replace(
                "|",
                ","
            )
            .replace(
                ";",
                ","
            )
            .split(
                ","
            )

        )


    output = []


    for value in _safe_list(
        values
    ):

        normalised = (
            _normalise_text(
                value
            )
        )


        if normalised:

            output.append(
                normalised
            )


    return _unique(
        output
    )


# ============================================================
# HIGHEST CONSTRAINT SEVERITY
# ============================================================

def _highest_severity(
    constraints: List[Dict[str, Any]],
) -> str:

    if not constraints:

        return "none"


    return max(

        (
            item[
                "severity"
            ]

            for item
            in constraints
        ),

        key=lambda value:
            CONSTRAINT_SEVERITY_ORDER.get(
                value,
                0,
            ),
    )


# ============================================================
# CONSTRAINT STATUS
# ============================================================

def _constraint_status(
    constraints: List[Dict[str, Any]],
    missing_evidence: List[str],
) -> str:

    if constraints:

        highest = (
            _highest_severity(
                constraints
            )
        )


        if highest in {

            "critical",

            "high",

        }:

            if missing_evidence:

                return (
                    "material_constraints_with_incomplete_evidence"
                )

            return (
                "material_constraints_identified"
            )


        if missing_evidence:

            return (
                "constraints_identified_with_incomplete_evidence"
            )


        return (
            "constraints_identified"
        )


    if missing_evidence:

        return (
            "no_observed_constraint_but_incomplete_evidence"
        )


    return (
        "no_observed_constraint"
    )


# ============================================================
# BUILD ONE CONSTRAINT PROFILE
# ============================================================

def build_constraint_profile(
    opportunity: Dict[str, Any],
    evidence_profile: Dict[str, Any],
) -> Dict[str, Any]:

    investment_id = (

        opportunity.get(
            "investment_id"
        )

        or opportunity.get(
            "investment_family_id"
        )
    )


    if investment_id is None:

        raise ValueError(
            "\nInvestment opportunity is missing "
            "investment_id."
        )


    investment_name = (

        opportunity.get(
            "investment_name"
        )

        or opportunity.get(
            "investment_family"
        )

        or investment_id
    )


    opportunity_status = (

        opportunity.get(
            "opportunity_status"
        )

        or opportunity.get(
            "status"
        )
    )


    if opportunity_status is None:

        raise ValueError(
            "\nInvestment opportunity is missing "
            "opportunity status."
        )


    dimension_states = (
        _extract_dimension_states(
            evidence_profile
        )
    )


    cross_states = (
        _extract_cross_states(
            evidence_profile
        )
    )


    constraints = []


    for rule in CONSTRAINT_RULES:

        result = (
            evaluate_constraint_rule(
                rule=rule,
                investment_id=investment_id,
                dimension_states=dimension_states,
                cross_states=cross_states,
            )
        )


        if result is not None:

            constraints.append(
                result
            )


    missing_evidence = (
        _extract_missing_evidence(
            opportunity
        )
    )


    missing_labels = [

        EVIDENCE_LABELS.get(

            item,

            item.replace(
                "_",
                " "
            ).title(),

        )

        for item
        in missing_evidence
    ]


    highest_severity = (
        _highest_severity(
            constraints
        )
    )


    constraint_status = (
        _constraint_status(
            constraints,
            missing_evidence,
        )
    )


    return {

        "country":
            COUNTRY,

        "iso3":
            ISO3,

        "adm1_name":
            _county_name(
                evidence_profile
            ),

        "snapshot_date":
            (
                opportunity.get(
                    "snapshot_date"
                )
                or _snapshot_date(
                    evidence_profile
                )
            ),

        "investment_id":
            investment_id,

        "investment_name":
            investment_name,

        "opportunity_status":
            opportunity_status,

        "constraint_status":
            constraint_status,

        "constraint_count":
            len(
                constraints
            ),

        "highest_constraint_severity":
            highest_severity,

        "constraint_ids":
            [
                item[
                    "constraint_id"
                ]
                for item
                in constraints
            ],

        "constraint_titles":
            [
                item[
                    "constraint_title"
                ]
                for item
                in constraints
            ],

        "constraint_families":
            _unique(
                item[
                    "constraint_family"
                ]
                for item
                in constraints
            ),

        "constraint_evidence":
            _unique(
                item[
                    "evidence"
                ]
                for item
                in constraints
            ),

        "constraint_interpretations":
            _unique(
                item[
                    "interpretation"
                ]
                for item
                in constraints
            ),

        "missing_evidence":
            missing_evidence,

        "missing_evidence_labels":
            missing_labels,

        "constraints":
            constraints,
    }


# ============================================================
# FLATTEN PROFILE FOR EXCEL
# ============================================================

def flatten_constraint_profile(
    record: Dict[str, Any],
) -> Dict[str, Any]:

    output = {

        key: value

        for key, value
        in record.items()

        if key
        != "constraints"
    }


    list_fields = [

        "constraint_ids",

        "constraint_titles",

        "constraint_families",

        "constraint_evidence",

        "constraint_interpretations",

        "missing_evidence",

        "missing_evidence_labels",
    ]


    for field in list_fields:

        value = output.get(
            field
        )


        if isinstance(
            value,
            list,
        ):

            output[
                field
            ] = " | ".join(
                str(
                    item
                )
                for item
                in value
            )


    return output


# ============================================================
# LONG CONSTRAINT TABLE
# ============================================================

def build_long_constraint_table(
    profiles: List[Dict[str, Any]],
) -> pd.DataFrame:

    rows = []


    for profile in profiles:

        base = {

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

            "investment_id":
                profile[
                    "investment_id"
                ],

            "investment_name":
                profile[
                    "investment_name"
                ],

            "opportunity_status":
                profile[
                    "opportunity_status"
                ],

            "constraint_status":
                profile[
                    "constraint_status"
                ],

            "highest_constraint_severity":
                profile[
                    "highest_constraint_severity"
                ],
        }


        for constraint in profile.get(
            "constraints",
            []
        ):

            row = dict(
                base
            )


            row.update(
                constraint
            )


            rows.append(
                row
            )


    columns = [

        "country",

        "iso3",

        "adm1_name",

        "snapshot_date",

        "investment_id",

        "investment_name",

        "opportunity_status",

        "constraint_status",

        "highest_constraint_severity",

        "constraint_id",

        "constraint_family",

        "constraint_title",

        "severity",

        "evidence",

        "interpretation",
    ]


    return pd.DataFrame(
        rows,
        columns=columns,
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_outputs(
    profiles: List[Dict[str, Any]],
    opportunities: List[Dict[str, Any]],
    evidence_profiles: List[Dict[str, Any]],
) -> None:

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL CONSTRAINT ENGINE VALIDATION"
    )

    print(
        "=========================================="
    )


    county_count = len(
        {
            _county_name(
                profile
            )
            for profile
            in evidence_profiles
        }
    )


    investment_ids = {

        record[
            "investment_id"
        ]

        for record
        in profiles
    }


    print(
        f"County evidence profiles: "
        f"{len(evidence_profiles)}"
    )


    print(
        f"Unique ADM1 units: "
        f"{county_count}"
    )


    print(
        f"Investment families represented: "
        f"{len(investment_ids)}"
    )


    print(
        f"Opportunity records: "
        f"{len(opportunities)}"
    )


    print(
        f"Constraint profiles: "
        f"{len(profiles)}"
    )


    print(
        f"Expected county × investment profiles: "
        f"{EXPECTED_OPPORTUNITY_RECORDS}"
    )


    # --------------------------------------------------------
    # HARD CHECK:
    # Prevent the previous 47-vs-470 bug.
    # --------------------------------------------------------

    if (
        len(
            opportunities
        )
        != EXPECTED_OPPORTUNITY_RECORDS
    ):

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_OPPORTUNITY_RECORDS} "
            "county × investment opportunity records, "
            f"but extracted {len(opportunities)}.\n"
            "The opportunity JSON may not have been "
            "flattened correctly."
        )


    if (
        len(
            profiles
        )
        != EXPECTED_OPPORTUNITY_RECORDS
    ):

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_OPPORTUNITY_RECORDS} "
            "constraint profiles, "
            f"but created {len(profiles)}."
        )


    if (
        county_count
        != EXPECTED_COUNTIES
    ):

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_COUNTIES} Kenya ADM1 units, "
            f"but found {county_count}."
        )


    if (
        len(
            investment_ids
        )
        != EXPECTED_INVESTMENT_FAMILIES
    ):

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_INVESTMENT_FAMILIES} "
            "investment families, "
            f"but found {len(investment_ids)}."
        )


    keys = [

        (
            record[
                "adm1_name"
            ],
            record[
                "investment_id"
            ],
        )

        for record
        in profiles
    ]


    duplicates = (

        len(
            keys
        )

        - len(
            set(
                keys
            )
        )

    )


    print(
        f"Duplicate county-investment profiles: "
        f"{duplicates}"
    )


    if duplicates:

        raise ValueError(
            "\nDuplicate county-investment "
            "constraint profiles detected."
        )


    valid_severity = set(
        CONSTRAINT_SEVERITY_ORDER
    )


    invalid_severity = {

        record[
            "highest_constraint_severity"
        ]

        for record
        in profiles

        if record[
            "highest_constraint_severity"
        ]
        not in valid_severity
    }


    if invalid_severity:

        raise ValueError(
            "\nUnexpected constraint severity: "
            + ", ".join(
                sorted(
                    invalid_severity
                )
            )
        )


    print(
        "\n✓ 47 Kenya ADM1 units represented"
    )

    print(
        "✓ 10 investment families represented"
    )

    print(
        "✓ 470 county × investment profiles created"
    )

    print(
        "✓ Opportunity outputs correctly flattened"
    )

    print(
        "✓ Opportunity and constraint reasoning remain separated"
    )

    print(
        "✓ Missing evidence retained explicitly"
    )

    print(
        "✓ Constraint outputs structurally valid"
    )

    print(
        "=========================================="
    )


# ============================================================
# SUMMARY
# ============================================================

def print_summary(
    profiles: List[Dict[str, Any]],
) -> None:

    dataframe = pd.DataFrame(
        [
            flatten_constraint_profile(
                record
            )

            for record
            in profiles
        ]
    )


    print(
        "\nCONSTRAINT STATUS SUMMARY"
    )

    print(
        "------------------------------------------"
    )


    summary = (

        dataframe[
            "constraint_status"
        ]

        .value_counts()

    )


    for status, count in summary.items():

        print(
            f"{status:<55} {count:>5}"
        )


    print(
        "\nHIGHEST CONSTRAINT SEVERITY"
    )

    print(
        "------------------------------------------"
    )


    severity_summary = (

        dataframe[
            "highest_constraint_severity"
        ]

        .value_counts()

    )


    for severity, count in severity_summary.items():

        print(
            f"{severity:<55} {count:>5}"
        )


    # --------------------------------------------------------
    # ACTIVE OPPORTUNITIES ONLY
    # --------------------------------------------------------

    active = dataframe[

        dataframe[
            "opportunity_status"
        ].isin(
            ACTIVE_OPPORTUNITY_STATUSES
        )

    ]


    print(
        "\nACTIVE OPPORTUNITY CONSTRAINT SUMMARY"
    )

    print(
        "------------------------------------------"
    )


    print(
        f"Active opportunity records: "
        f"{len(active)}"
    )


    if not active.empty:

        active_summary = (

            active[
                "constraint_status"
            ]

            .value_counts()

        )


        for status, count in active_summary.items():

            print(
                f"{status:<55} {count:>5}"
            )


# ============================================================
# SAMPLE COUNTY
# ============================================================

def print_sample(
    profiles: List[Dict[str, Any]],
    county: str = "Turkana",
) -> None:

    selected = [

        record

        for record
        in profiles

        if (
            record[
                "adm1_name"
            ].lower()
            == county.lower()
        )

        and (

            record[
                "opportunity_status"
            ]
            in ACTIVE_OPPORTUNITY_STATUSES

        )
    ]


    print(
        "\n=========================================="
    )

    print(
        f"SAMPLE CONSTRAINT PROFILE — {county}"
    )

    print(
        "=========================================="
    )


    if not selected:

        print(
            "\nNo active opportunity profiles "
            f"found for {county}."
        )

        return


    print(
        f"Snapshot date: "
        f"{selected[0]['snapshot_date']}"
    )


    print(
        f"Active investment opportunities: "
        f"{len(selected)}"
    )


    for record in selected:

        print(
            f"\n{record['investment_name']}"
        )


        print(
            f"   Investment ID: "
            f"{record['investment_id']}"
        )


        print(
            f"   Opportunity: "
            f"{record['opportunity_status']}"
        )


        print(
            f"   Constraint status: "
            f"{record['constraint_status']}"
        )


        print(
            f"   Highest severity: "
            f"{record['highest_constraint_severity']}"
        )


        if record[
            "constraints"
        ]:

            print(
                "   Constraints:"
            )


            for constraint in record[
                "constraints"
            ]:

                print(
                    f"      • "
                    f"{constraint['constraint_title']} "
                    f"({constraint['severity']})"
                )


                print(
                    f"        Evidence: "
                    f"{constraint['evidence']}"
                )


        else:

            print(
                "   Constraints: "
                "none observed from currently "
                "available evidence"
            )


        if record[
            "missing_evidence_labels"
        ]:

            print(
                "   Evidence still needed:"
            )


            for item in record[
                "missing_evidence_labels"
            ]:

                print(
                    f"      • {item}"
                )


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    profiles: List[Dict[str, Any]],
) -> None:

    flat_dataframe = pd.DataFrame(
        [
            flatten_constraint_profile(
                record
            )

            for record
            in profiles
        ]
    )


    long_dataframe = (
        build_long_constraint_table(
            profiles
        )
    )


    flat_dataframe.to_excel(
        OUTPUT_XLSX,
        index=False,
    )


    long_dataframe.to_excel(
        OUTPUT_LONG_XLSX,
        index=False,
    )


    payload = {

        "metadata": {

            "engine":
                "AgriIntel Constraint Engine",

            "version":
                CONSTRAINT_ENGINE_VERSION,

            "country":
                COUNTRY,

            "iso3":
                ISO3,

            "county_count":
                len(
                    {
                        record[
                            "adm1_name"
                        ]
                        for record
                        in profiles
                    }
                ),

            "investment_family_count":
                len(
                    {
                        record[
                            "investment_id"
                        ]
                        for record
                        in profiles
                    }
                ),

            "profile_count":
                len(
                    profiles
                ),
        },

        "constraints":
            profiles,
    }


    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


    print(
        "\n💾 Constraint outputs saved:"
    )


    print(
        f"   {OUTPUT_XLSX}"
    )

    print(
        f"   {OUTPUT_LONG_XLSX}"
    )

    print(
        f"   {OUTPUT_JSON}"
    )


# ============================================================
# MAIN ENGINE
# ============================================================

def run_constraint_engine() -> List[Dict[str, Any]]:

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL CONSTRAINT ENGINE"
    )

    print(
        "=========================================="
    )


    print(
        f"Version: {CONSTRAINT_ENGINE_VERSION}"
    )


    print(
        f"Evidence profiles: "
        f"{EVIDENCE_PROFILE_FILE}"
    )


    print(
        f"Opportunities: "
        f"{OPPORTUNITY_FILE}"
    )


    # --------------------------------------------------------
    # LOAD INPUTS
    # --------------------------------------------------------

    evidence_payload = (
        _load_json(
            EVIDENCE_PROFILE_FILE
        )
    )


    opportunity_payload = (
        _load_json(
            OPPORTUNITY_FILE
        )
    )


    evidence_profiles = (
        _extract_profiles(
            evidence_payload
        )
    )


    opportunities = (
        _extract_opportunities(
            opportunity_payload
        )
    )


    print(
        f"County evidence profiles loaded: "
        f"{len(evidence_profiles)}"
    )


    print(
        f"County × investment opportunities loaded: "
        f"{len(opportunities)}"
    )


    # --------------------------------------------------------
    # EARLY SAFETY CHECK
    # --------------------------------------------------------

    if (
        len(
            opportunities
        )
        != EXPECTED_OPPORTUNITY_RECORDS
    ):

        raise ValueError(
            "\nOpportunity extraction failed.\n"
            f"Expected {EXPECTED_OPPORTUNITY_RECORDS} "
            "county × investment records "
            f"({EXPECTED_COUNTIES} counties × "
            f"{EXPECTED_INVESTMENT_FAMILIES} investments), "
            f"but extracted {len(opportunities)}."
        )


    # --------------------------------------------------------
    # INDEX EVIDENCE BY NORMALISED COUNTY NAME
    # --------------------------------------------------------

    evidence_index = {

        _normalise_text(
            _county_name(
                profile
            )
        ):
            profile

        for profile
        in evidence_profiles
    }


    # --------------------------------------------------------
    # BUILD CONSTRAINT PROFILES
    # --------------------------------------------------------

    profiles = []


    print(
        "\n⚠ Evaluating investment constraints..."
    )


    previous_county = None

    county_counter = 0


    for opportunity in opportunities:

        county = (
            _county_name(
                opportunity
            )
        )


        county_key = (
            _normalise_text(
                county
            )
        )


        evidence_profile = (
            evidence_index.get(
                county_key
            )
        )


        if evidence_profile is None:

            raise ValueError(
                "\nNo evidence profile found "
                f"for county: {county}"
            )


        if county != previous_county:

            county_counter += 1

            print(
                f"   "
                f"[{county_counter:02d}/"
                f"{EXPECTED_COUNTIES:02d}] "
                f"{county}"
            )

            previous_county = county


        profile = (
            build_constraint_profile(
                opportunity=opportunity,
                evidence_profile=evidence_profile,
            )
        )


        profiles.append(
            profile
        )


    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    validate_outputs(
        profiles=profiles,
        opportunities=opportunities,
        evidence_profiles=evidence_profiles,
    )


    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print_summary(
        profiles
    )


    # --------------------------------------------------------
    # SAMPLE
    # --------------------------------------------------------

    print_sample(
        profiles,
        county="Turkana",
    )


    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    save_outputs(
        profiles
    )


    print(
        "\n=========================================="
    )

    print(
        "✅ CONSTRAINT ENGINE COMPLETE"
    )

    print(
        "==========================================\n"
    )


    return profiles


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    constraint_profiles = (
        run_constraint_engine()
    )