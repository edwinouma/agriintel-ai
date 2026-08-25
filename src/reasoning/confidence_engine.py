# ============================================================
# AGRIINTEL
# Confidence Engine
#
# File:
# src/reasoning/confidence_engine.py
#
# Purpose:
# Estimate how strongly available evidence supports each
# county × investment opportunity assessment.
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
# IMPORTANT CONCEPTUAL RULE:
#
# Confidence is NOT investment suitability.
# Confidence is NOT opportunity strength.
# Confidence is NOT implementation feasibility.
#
# Confidence answers:
#
# "How strongly does the currently available evidence support
#  the assessment being made?"
#
# A county can therefore have:
#
#   strong opportunity + high confidence + high constraint
#
# without contradiction.
# ============================================================


from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


CONSTRAINT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "constraints"
    / "kenya_investment_constraints.json"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "confidence"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_investment_confidence.xlsx"
)


OUTPUT_LONG_XLSX = (
    OUTPUT_DIR
    / "kenya_investment_confidence_long.xlsx"
)


OUTPUT_JSON = (
    OUTPUT_DIR
    / "kenya_investment_confidence.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

COUNTRY = "Kenya"
ISO3 = "KEN"

CONFIDENCE_ENGINE_VERSION = "0.1.0"

EXPECTED_COUNTIES = 47
EXPECTED_INVESTMENT_FAMILIES = 10

EXPECTED_RECORDS = (
    EXPECTED_COUNTIES
    * EXPECTED_INVESTMENT_FAMILIES
)


# ============================================================
# CONFIDENCE COMPONENT WEIGHTS
# ============================================================
#
# These weights are intentionally explicit and transparent.
#
# 1. Evidence completeness:
#       Is the evidence required for this investment available?
#
# 2. Knowledge support:
#       Are relevant KB relationships actually evaluable and
#       supported?
#
# 3. Evidence agreement:
#       Do independent signals corroborate one another?
#
# The score is NOT a probability.
# ============================================================

WEIGHT_COMPLETENESS = 0.40
WEIGHT_KNOWLEDGE = 0.40
WEIGHT_AGREEMENT = 0.20


# ============================================================
# CONFIDENCE CLASSIFICATION
# ============================================================

CONFIDENCE_THRESHOLDS = {

    "high": 0.75,

    "moderate": 0.50,

    "low": 0.25,
}


# ============================================================
# KNOWLEDGE STRENGTH WEIGHTS
# ============================================================

KNOWLEDGE_STRENGTH_WEIGHTS = {

    "strong": 1.00,

    "moderate": 0.70,

    "limited": 0.40,

    "weak": 0.25,
}


# ============================================================
# RELATIONSHIP EVALUATION WEIGHTS
# ============================================================
#
# Supported relationships contribute fully.
#
# Qualified support contributes partially.
#
# Not-supported relationships do not contribute support.
#
# Not-assessable relationships are treated as missing
# knowledge evidence rather than negative evidence.
# ============================================================

RELATIONSHIP_STATUS_WEIGHTS = {

    "supported": 1.00,

    "supported_with_qualification": 0.70,

    "partially_supported": 0.50,

    "not_supported": 0.00,
}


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
# BASIC HELPERS
# ============================================================

def _normalise_text(value: Any) -> str:

    if value is None:
        return ""

    return (
        str(value)
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def _safe_list(value: Any) -> List[Any]:

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, set):
        return list(value)

    return [value]


def _unique(values: Iterable[Any]) -> List[Any]:

    output = []
    seen = set()

    for value in values:

        if value is None:
            continue

        marker = str(value)

        if marker in seen:
            continue

        seen.add(marker)
        output.append(value)

    return output


def _safe_float(
    value: Any,
    default: float = 0.0,
) -> float:

    try:

        if value is None:
            return default

        return float(value)

    except (TypeError, ValueError):

        return default


def _clip(
    value: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:

    return max(
        minimum,
        min(maximum, value),
    )


# ============================================================
# LOAD JSON
# ============================================================

def _load_json(path: Path) -> Any:

    if not path.exists():

        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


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

        value = record.get(key)

        if value is not None:
            return str(value)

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

        value = record.get(key)

        if value is not None:
            return str(value)

    return None


# ============================================================
# GENERIC PROFILE EXTRACTION
# ============================================================

def _extract_profiles(
    payload: Any,
) -> List[Dict[str, Any]]:

    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict):

        for key in [

            "profiles",

            "county_profiles",

            "evidence_profiles",

            "records",

            "data",

        ]:

            value = payload.get(key)

            if isinstance(value, list):
                return value

    raise ValueError(
        "\nCould not identify profiles inside JSON."
    )


# ============================================================
# OPPORTUNITY RECORD DETECTION
# ============================================================

def _looks_like_opportunity(
    record: Any,
) -> bool:

    if not isinstance(record, dict):
        return False

    investment_id = (
        record.get("investment_id")
        or record.get("investment_family_id")
    )

    status = (
        record.get("opportunity_status")
        or record.get("status")
    )

    return (
        investment_id is not None
        and status is not None
    )


# ============================================================
# INHERIT COUNTY METADATA
# ============================================================

def _inherit_county_fields(
    county_record: Dict[str, Any],
    opportunity: Dict[str, Any],
) -> Dict[str, Any]:

    output = dict(opportunity)

    if output.get("adm1_name") is None:
        output["adm1_name"] = _county_name(county_record)

    if output.get("country") is None:
        output["country"] = county_record.get(
            "country",
            COUNTRY,
        )

    if output.get("iso3") is None:
        output["iso3"] = county_record.get(
            "iso3",
            ISO3,
        )

    if output.get("snapshot_date") is None:
        output["snapshot_date"] = _snapshot_date(
            county_record
        )

    return output


# ============================================================
# EXTRACT OPPORTUNITIES
# ============================================================

def _extract_opportunities(
    payload: Any,
) -> List[Dict[str, Any]]:

    """
    Flatten the opportunity matcher output to:

        47 counties × 10 investment families = 470 records
    """

    if isinstance(payload, list):

        if (
            payload
            and all(
                _looks_like_opportunity(record)
                for record in payload
            )
        ):
            return payload

        county_records = payload

    elif isinstance(payload, dict):

        county_records = None

        for key in [

            "opportunities",

            "county_profiles",

            "profiles",

            "records",

            "data",

        ]:

            value = payload.get(key)

            if isinstance(value, list):

                if (
                    value
                    and all(
                        _looks_like_opportunity(record)
                        for record in value
                    )
                ):
                    return value

                county_records = value
                break

        if county_records is None:

            raise ValueError(
                "\nCould not identify opportunity records."
            )

    else:

        raise ValueError(
            "\nUnsupported opportunity JSON structure."
        )


    flattened = []

    nested_keys = [

        "opportunities",

        "investment_opportunities",

        "investments",

        "investment_profiles",

        "matches",
    ]


    for county_record in county_records:

        if not isinstance(county_record, dict):
            continue

        if _looks_like_opportunity(county_record):

            flattened.append(county_record)
            continue


        nested = None

        for key in nested_keys:

            value = county_record.get(key)

            if isinstance(value, list):

                nested = value
                break


        if nested is None:

            raise ValueError(
                "\nCould not identify nested opportunities "
                f"for county {_county_name(county_record)}."
            )


        for opportunity in nested:

            if not isinstance(opportunity, dict):
                continue

            flattened.append(
                _inherit_county_fields(
                    county_record,
                    opportunity,
                )
            )


    return flattened


# ============================================================
# EXTRACT CONSTRAINT RECORDS
# ============================================================

def _extract_constraints(
    payload: Any,
) -> List[Dict[str, Any]]:

    if isinstance(payload, list):
        return payload

    if isinstance(payload, dict):

        for key in [

            "constraints",

            "profiles",

            "records",

            "data",

        ]:

            value = payload.get(key)

            if isinstance(value, list):
                return value

    raise ValueError(
        "\nCould not identify constraint records."
    )


# ============================================================
# MISSING EVIDENCE EXTRACTION
# ============================================================

def _extract_missing_evidence(
    opportunity: Dict[str, Any],
) -> List[str]:

    value = opportunity.get(
        "missing_evidence",
        []
    )


    if isinstance(value, str):

        value = (
            value
            .replace("|", ",")
            .replace(";", ",")
            .split(",")
        )


    output = []

    for item in _safe_list(value):

        item = _normalise_text(item)

        if item:
            output.append(item)


    return _unique(output)


# ============================================================
# REQUIRED EVIDENCE EXTRACTION
# ============================================================

def _extract_required_evidence(
    opportunity: Dict[str, Any],
) -> List[str]:

    """
    Try to recover the investment's evidence requirements
    from opportunity matcher output.

    Different field names are supported defensively.
    """

    candidate_fields = [

        "required_evidence",

        "required_dimensions",

        "evidence_requirements",

        "primary_evidence",

        "relevant_evidence_dimensions",
    ]


    for field in candidate_fields:

        value = opportunity.get(field)

        if value is None:
            continue


        if isinstance(value, str):

            value = (
                value
                .replace("|", ",")
                .replace(";", ",")
                .split(",")
            )


        result = [

            _normalise_text(item)

            for item in _safe_list(value)

            if _normalise_text(item)

        ]


        if result:
            return _unique(result)


    return []


# ============================================================
# EVIDENCE COMPLETENESS SCORE
# ============================================================

def calculate_completeness_score(
    opportunity: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:

    missing = _extract_missing_evidence(
        opportunity
    )


    required = _extract_required_evidence(
        opportunity
    )


    # --------------------------------------------------------
    # BEST CASE:
    # Required dimensions explicitly available.
    # --------------------------------------------------------

    if required:

        required_set = set(required)
        missing_set = set(missing)

        missing_required = (
            required_set
            & missing_set
        )

        available_count = (
            len(required_set)
            - len(missing_required)
        )

        score = (
            available_count
            / len(required_set)
        )


        return _clip(score), {

            "method":
                "explicit_required_dimensions",

            "required_count":
                len(required_set),

            "available_count":
                available_count,

            "missing_count":
                len(missing_required),

            "required_dimensions":
                sorted(required_set),

            "missing_dimensions":
                sorted(missing_required),
        }


    # --------------------------------------------------------
    # FALLBACK:
    #
    # Opportunity matcher already explicitly reports missing
    # evidence. Since the total denominator is unavailable,
    # use a conservative bounded completeness estimate.
    #
    # This is intentionally transparent rather than pretending
    # to know the true denominator.
    # --------------------------------------------------------

    missing_count = len(missing)


    fallback_scores = {

        0: 1.00,

        1: 0.75,

        2: 0.55,

        3: 0.35,

        4: 0.20,
    }


    score = fallback_scores.get(
        missing_count,
        0.10,
    )


    return score, {

        "method":
            "missing_evidence_fallback",

        "required_count":
            None,

        "available_count":
            None,

        "missing_count":
            missing_count,

        "required_dimensions":
            [],

        "missing_dimensions":
            missing,
    }


# ============================================================
# RELATIONSHIP EVALUATION EXTRACTION
# ============================================================

def _extract_relationship_evaluations(
    opportunity: Dict[str, Any],
) -> List[Dict[str, Any]]:

    candidate_fields = [

        "relationship_evaluations",

        "knowledge_relationships",

        "evaluated_relationships",

        "relationship_results",
    ]


    for field in candidate_fields:

        value = opportunity.get(field)

        if isinstance(value, list):

            return [
                item
                for item in value
                if isinstance(item, dict)
            ]


    return []


# ============================================================
# KNOWLEDGE SUPPORT SCORE
# ============================================================

def calculate_knowledge_score(
    opportunity: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:

    evaluations = (
        _extract_relationship_evaluations(
            opportunity
        )
    )


    # --------------------------------------------------------
    # Preferred method:
    # Score individual machine-readable KB evaluations.
    # --------------------------------------------------------

    if evaluations:

        numerator = 0.0
        denominator = 0.0

        supported_count = 0
        assessable_count = 0
        not_assessable_count = 0


        for evaluation in evaluations:

            status = _normalise_text(

                evaluation.get(
                    "evaluation"
                )

                or evaluation.get(
                    "status"
                )

                or evaluation.get(
                    "result"
                )
            )


            strength = _normalise_text(

                evaluation.get(
                    "knowledge_strength"
                )

                or evaluation.get(
                    "strength"
                )

                or "moderate"
            )


            strength_weight = (
                KNOWLEDGE_STRENGTH_WEIGHTS.get(
                    strength,
                    0.70,
                )
            )


            if status == "not_assessable":

                not_assessable_count += 1
                continue


            if status not in RELATIONSHIP_STATUS_WEIGHTS:

                continue


            assessable_count += 1

            denominator += strength_weight


            status_weight = (
                RELATIONSHIP_STATUS_WEIGHTS[
                    status
                ]
            )


            numerator += (
                strength_weight
                * status_weight
            )


            if status in {

                "supported",

                "supported_with_qualification",

                "partially_supported",
            }:

                supported_count += 1


        if denominator > 0:

            score = (
                numerator
                / denominator
            )


            return _clip(score), {

                "method":
                    "machine_readable_relationships",

                "relationship_count":
                    len(evaluations),

                "assessable_count":
                    assessable_count,

                "supported_count":
                    supported_count,

                "not_assessable_count":
                    not_assessable_count,
            }


    # --------------------------------------------------------
    # FALLBACK:
    # Use supporting relationship counts.
    # --------------------------------------------------------

    supporting = _safe_list(

        opportunity.get(
            "supporting_relationships",
            []
        )

    )


    constraining = _safe_list(

        opportunity.get(
            "constraining_relationships",
            []
        )

    )


    supporting = [
        item
        for item in supporting
        if item
    ]


    constraining = [
        item
        for item in constraining
        if item
    ]


    support_count = len(
        supporting
    )


    # Constraint relationships do NOT reduce confidence.
    #
    # Their existence may itself mean the system has useful
    # evidence about implementation conditions.
    # --------------------------------------------------------

    if support_count >= 3:

        score = 0.90

    elif support_count == 2:

        score = 0.75

    elif support_count == 1:

        score = 0.55

    else:

        score = 0.20


    return score, {

        "method":
            "supporting_relationship_count_fallback",

        "relationship_count":
            support_count + len(constraining),

        "assessable_count":
            None,

        "supported_count":
            support_count,

        "not_assessable_count":
            None,
    }


# ============================================================
# CROSS-DIMENSIONAL EVIDENCE
# ============================================================

def _extract_cross_states(
    profile: Dict[str, Any],
) -> Dict[str, Any]:

    output = {}


    for field in [

        "cross_dimensional",

        "cross_dimensional_evidence",

        "cross_states",

        "interactions",

    ]:

        block = profile.get(field)

        if not isinstance(block, dict):
            continue


        for key, value in block.items():

            output[
                _normalise_text(key)
            ] = value


    for field in [

        "environmental_agreement",

        "market_transport_agreement",

        "multiple_interacting_constraints",

    ]:

        if field in profile:

            output[field] = profile[field]


    return output


# ============================================================
# EVIDENCE AGREEMENT SCORE
# ============================================================

def calculate_agreement_score(
    opportunity: Dict[str, Any],
    evidence_profile: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:

    cross = _extract_cross_states(
        evidence_profile
    )


    investment_id = _normalise_text(

        opportunity.get(
            "investment_id"
        )

        or opportunity.get(
            "investment_family_id"
        )

    )


    agreement_signals = []


    # --------------------------------------------------------
    # ENVIRONMENTAL INVESTMENTS
    # --------------------------------------------------------

    environmental_investments = {

        "water_irrigation",

        "climate_resilient_crops",

        "livestock_rangeland",

        "land_soil_restoration",
    }


    if investment_id in environmental_investments:

        if "environmental_agreement" in cross:

            value = bool(
                cross[
                    "environmental_agreement"
                ]
            )

            agreement_signals.append(
                (
                    "environmental_agreement",
                    value,
                )
            )


    # --------------------------------------------------------
    # MARKET / CONNECTIVITY INVESTMENTS
    # --------------------------------------------------------

    market_investments = {

        "market_infrastructure",

        "transport_connectivity",

        "storage_postharvest",

        "processing_value_addition",
    }


    if investment_id in market_investments:

        if "market_transport_agreement" in cross:

            value = bool(
                cross[
                    "market_transport_agreement"
                ]
            )

            agreement_signals.append(
                (
                    "market_transport_agreement",
                    value,
                )
            )


    # --------------------------------------------------------
    # SYSTEMIC INTERACTION
    # --------------------------------------------------------

    if "multiple_interacting_constraints" in cross:

        if bool(
            cross[
                "multiple_interacting_constraints"
            ]
        ):

            agreement_signals.append(
                (
                    "multiple_interacting_constraints",
                    True,
                )
            )


    # --------------------------------------------------------
    # If explicit corroboration indicators exist, use them.
    # --------------------------------------------------------

    if agreement_signals:

        positive = sum(
            1
            for _, value
            in agreement_signals
            if value
        )


        score = (
            positive
            / len(agreement_signals)
        )


        # Avoid interpreting one negative agreement flag as
        # absolute zero-confidence. Lack of corroboration is
        # weaker than contradictory evidence.
        # ----------------------------------------------------

        score = (
            0.35
            + (
                0.65
                * score
            )
        )


        return _clip(score), {

            "method":
                "cross_dimensional_agreement",

            "signal_count":
                len(agreement_signals),

            "positive_signal_count":
                positive,

            "signals":
                [
                    {
                        "signal": name,
                        "agreement": value,
                    }
                    for name, value
                    in agreement_signals
                ],
        }


    # --------------------------------------------------------
    # Neutral fallback:
    #
    # No explicit agreement evidence should not be interpreted
    # as either agreement or contradiction.
    # --------------------------------------------------------

    return 0.50, {

        "method":
            "neutral_no_explicit_agreement_signal",

        "signal_count":
            0,

        "positive_signal_count":
            0,

        "signals":
            [],
    }


# ============================================================
# CONFIDENCE CLASSIFICATION
# ============================================================

def classify_confidence(
    score: float,
) -> str:

    if score >= CONFIDENCE_THRESHOLDS["high"]:
        return "high_confidence"

    if score >= CONFIDENCE_THRESHOLDS["moderate"]:
        return "moderate_confidence"

    if score >= CONFIDENCE_THRESHOLDS["low"]:
        return "low_confidence"

    return "very_low_confidence"


# ============================================================
# CONFIDENCE QUALIFIER
# ============================================================

def confidence_qualifier(
    completeness_score: float,
    knowledge_score: float,
    agreement_score: float,
    missing_evidence: List[str],
) -> str:

    limitations = []


    if completeness_score < 0.50:

        limitations.append(
            "substantial evidence gaps"
        )


    elif missing_evidence:

        limitations.append(
            "some required evidence remains unavailable"
        )


    if knowledge_score < 0.50:

        limitations.append(
            "limited machine-evaluable knowledge support"
        )


    if agreement_score < 0.50:

        limitations.append(
            "limited cross-dimensional corroboration"
        )


    if not limitations:

        return (
            "Assessment is supported by relatively complete "
            "and mutually reinforcing evidence."
        )


    return (
        "Confidence is qualified by "
        + "; ".join(limitations)
        + "."
    )


# ============================================================
# BUILD ONE CONFIDENCE PROFILE
# ============================================================

def build_confidence_profile(
    opportunity: Dict[str, Any],
    evidence_profile: Dict[str, Any],
    constraint_profile: Dict[str, Any],
) -> Dict[str, Any]:

    investment_id = (

        opportunity.get("investment_id")
        or opportunity.get("investment_family_id")
    )


    if investment_id is None:

        raise ValueError(
            "\nOpportunity record missing investment_id."
        )


    investment_name = (

        opportunity.get("investment_name")

        or opportunity.get("investment_family")

        or investment_id
    )


    opportunity_status = (

        opportunity.get("opportunity_status")

        or opportunity.get("status")
    )


    missing_evidence = (
        _extract_missing_evidence(
            opportunity
        )
    )


    completeness_score, completeness_details = (
        calculate_completeness_score(
            opportunity
        )
    )


    knowledge_score, knowledge_details = (
        calculate_knowledge_score(
            opportunity
        )
    )


    agreement_score, agreement_details = (
        calculate_agreement_score(
            opportunity,
            evidence_profile,
        )
    )


    confidence_score = (

        WEIGHT_COMPLETENESS
        * completeness_score

        + WEIGHT_KNOWLEDGE
        * knowledge_score

        + WEIGHT_AGREEMENT
        * agreement_score
    )


    confidence_score = _clip(
        confidence_score
    )


    confidence_class = (
        classify_confidence(
            confidence_score
        )
    )


    qualifier = (
        confidence_qualifier(
            completeness_score,
            knowledge_score,
            agreement_score,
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

        # ----------------------------------------------------
        # Constraint information is carried forward but is NOT
        # mathematically subtracted from confidence.
        # ----------------------------------------------------

        "constraint_status":
            constraint_profile.get(
                "constraint_status"
            ),

        "highest_constraint_severity":
            constraint_profile.get(
                "highest_constraint_severity",
                "none",
            ),

        # ----------------------------------------------------
        # Confidence
        # ----------------------------------------------------

        "confidence_score":
            round(
                confidence_score,
                4,
            ),

        "confidence_pct":
            round(
                confidence_score
                * 100,
                1,
            ),

        "confidence_class":
            confidence_class,

        # ----------------------------------------------------
        # Components
        # ----------------------------------------------------

        "evidence_completeness_score":
            round(
                completeness_score,
                4,
            ),

        "knowledge_support_score":
            round(
                knowledge_score,
                4,
            ),

        "evidence_agreement_score":
            round(
                agreement_score,
                4,
            ),

        "missing_evidence":
            missing_evidence,

        "confidence_qualifier":
            qualifier,

        "confidence_components": {

            "evidence_completeness":
                completeness_details,

            "knowledge_support":
                knowledge_details,

            "evidence_agreement":
                agreement_details,
        },
    }


# ============================================================
# FLATTEN FOR EXCEL
# ============================================================

def flatten_confidence_profile(
    record: Dict[str, Any],
) -> Dict[str, Any]:

    output = {

        key: value

        for key, value
        in record.items()

        if key != "confidence_components"
    }


    if isinstance(
        output.get("missing_evidence"),
        list,
    ):

        output["missing_evidence"] = " | ".join(
            output["missing_evidence"]
        )


    components = record.get(
        "confidence_components",
        {}
    )


    completeness = components.get(
        "evidence_completeness",
        {}
    )


    knowledge = components.get(
        "knowledge_support",
        {}
    )


    agreement = components.get(
        "evidence_agreement",
        {}
    )


    output[
        "completeness_method"
    ] = completeness.get(
        "method"
    )


    output[
        "required_evidence_count"
    ] = completeness.get(
        "required_count"
    )


    output[
        "available_evidence_count"
    ] = completeness.get(
        "available_count"
    )


    output[
        "missing_evidence_count"
    ] = completeness.get(
        "missing_count"
    )


    output[
        "knowledge_method"
    ] = knowledge.get(
        "method"
    )


    output[
        "relationship_count"
    ] = knowledge.get(
        "relationship_count"
    )


    output[
        "assessable_relationship_count"
    ] = knowledge.get(
        "assessable_count"
    )


    output[
        "supported_relationship_count"
    ] = knowledge.get(
        "supported_count"
    )


    output[
        "not_assessable_relationship_count"
    ] = knowledge.get(
        "not_assessable_count"
    )


    output[
        "agreement_method"
    ] = agreement.get(
        "method"
    )


    output[
        "agreement_signal_count"
    ] = agreement.get(
        "signal_count"
    )


    output[
        "positive_agreement_signal_count"
    ] = agreement.get(
        "positive_signal_count"
    )


    return output


# ============================================================
# BUILD LONG COMPONENT TABLE
# ============================================================

def build_long_component_table(
    profiles: List[Dict[str, Any]],
) -> pd.DataFrame:

    rows = []


    for profile in profiles:

        base = {

            "country":
                profile["country"],

            "iso3":
                profile["iso3"],

            "adm1_name":
                profile["adm1_name"],

            "snapshot_date":
                profile["snapshot_date"],

            "investment_id":
                profile["investment_id"],

            "investment_name":
                profile["investment_name"],

            "opportunity_status":
                profile["opportunity_status"],

            "confidence_score":
                profile["confidence_score"],

            "confidence_class":
                profile["confidence_class"],
        }


        components = profile.get(
            "confidence_components",
            {}
        )


        component_scores = {

            "evidence_completeness":
                profile[
                    "evidence_completeness_score"
                ],

            "knowledge_support":
                profile[
                    "knowledge_support_score"
                ],

            "evidence_agreement":
                profile[
                    "evidence_agreement_score"
                ],
        }


        component_weights = {

            "evidence_completeness":
                WEIGHT_COMPLETENESS,

            "knowledge_support":
                WEIGHT_KNOWLEDGE,

            "evidence_agreement":
                WEIGHT_AGREEMENT,
        }


        for component_name in [

            "evidence_completeness",

            "knowledge_support",

            "evidence_agreement",

        ]:

            row = dict(base)

            row[
                "component"
            ] = component_name

            row[
                "component_score"
            ] = component_scores[
                component_name
            ]

            row[
                "component_weight"
            ] = component_weights[
                component_name
            ]

            row[
                "weighted_contribution"
            ] = round(

                component_scores[
                    component_name
                ]

                * component_weights[
                    component_name
                ],

                4,
            )

            row[
                "method"
            ] = (
                components
                .get(
                    component_name,
                    {}
                )
                .get(
                    "method"
                )
            )

            rows.append(row)


    return pd.DataFrame(rows)


# ============================================================
# INDEX RECORDS
# ============================================================

def _build_index(
    records: List[Dict[str, Any]],
) -> Dict[Tuple[str, str], Dict[str, Any]]:

    output = {}


    for record in records:

        county = _normalise_text(
            _county_name(record)
        )


        investment_id = _normalise_text(

            record.get("investment_id")

            or record.get(
                "investment_family_id"
            )
        )


        if not county or not investment_id:
            continue


        key = (
            county,
            investment_id,
        )


        if key in output:

            raise ValueError(
                "\nDuplicate county × investment record "
                f"detected: {key}"
            )


        output[key] = record


    return output


# ============================================================
# VALIDATION
# ============================================================

def validate_outputs(
    profiles: List[Dict[str, Any]],
    opportunities: List[Dict[str, Any]],
    constraints: List[Dict[str, Any]],
    evidence_profiles: List[Dict[str, Any]],
) -> None:

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL CONFIDENCE ENGINE VALIDATION"
    )

    print(
        "=========================================="
    )


    counties = {

        record["adm1_name"]

        for record
        in profiles
    }


    investments = {

        record["investment_id"]

        for record
        in profiles
    }


    keys = [

        (
            record["adm1_name"],
            record["investment_id"],
        )

        for record
        in profiles
    ]


    duplicates = (
        len(keys)
        - len(set(keys))
    )


    print(
        f"County evidence profiles: "
        f"{len(evidence_profiles)}"
    )

    print(
        f"Opportunity records: "
        f"{len(opportunities)}"
    )

    print(
        f"Constraint records: "
        f"{len(constraints)}"
    )

    print(
        f"Confidence profiles: "
        f"{len(profiles)}"
    )

    print(
        f"Unique ADM1 units: "
        f"{len(counties)}"
    )

    print(
        f"Investment families represented: "
        f"{len(investments)}"
    )

    print(
        f"Duplicate county-investment profiles: "
        f"{duplicates}"
    )


    if len(opportunities) != EXPECTED_RECORDS:

        raise ValueError(
            f"\nExpected {EXPECTED_RECORDS} opportunity "
            f"records but found {len(opportunities)}."
        )


    if len(constraints) != EXPECTED_RECORDS:

        raise ValueError(
            f"\nExpected {EXPECTED_RECORDS} constraint "
            f"records but found {len(constraints)}."
        )


    if len(profiles) != EXPECTED_RECORDS:

        raise ValueError(
            f"\nExpected {EXPECTED_RECORDS} confidence "
            f"profiles but created {len(profiles)}."
        )


    if len(counties) != EXPECTED_COUNTIES:

        raise ValueError(
            f"\nExpected {EXPECTED_COUNTIES} counties "
            f"but found {len(counties)}."
        )


    if (
        len(investments)
        != EXPECTED_INVESTMENT_FAMILIES
    ):

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_INVESTMENT_FAMILIES} "
            "investment families but found "
            f"{len(investments)}."
        )


    if duplicates:

        raise ValueError(
            "\nDuplicate confidence profiles detected."
        )


    for record in profiles:

        score = record[
            "confidence_score"
        ]

        if not (
            0.0
            <= score
            <= 1.0
        ):

            raise ValueError(
                "\nConfidence score outside [0,1]."
            )


    print(
        "\n✓ 47 Kenya ADM1 units represented"
    )

    print(
        "✓ 10 investment families represented"
    )

    print(
        "✓ 470 county × investment confidence profiles created"
    )

    print(
        "✓ Confidence scores bounded between 0 and 1"
    )

    print(
        "✓ Constraints carried forward without reducing confidence"
    )

    print(
        "✓ Evidence gaps retained explicitly"
    )

    print(
        "✓ Confidence components remain auditable"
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

    df = pd.DataFrame(
        [
            flatten_confidence_profile(record)
            for record in profiles
        ]
    )


    print(
        "\nCONFIDENCE CLASS SUMMARY"
    )

    print(
        "------------------------------------------"
    )


    summary = (
        df[
            "confidence_class"
        ]
        .value_counts()
    )


    for status, count in summary.items():

        print(
            f"{status:<45} {count:>5}"
        )


    print(
        "\nCONFIDENCE SCORE SUMMARY"
    )

    print(
        "------------------------------------------"
    )


    print(
        f"Minimum: "
        f"{df['confidence_pct'].min():.1f}%"
    )

    print(
        f"Mean:    "
        f"{df['confidence_pct'].mean():.1f}%"
    )

    print(
        f"Median:  "
        f"{df['confidence_pct'].median():.1f}%"
    )

    print(
        f"Maximum: "
        f"{df['confidence_pct'].max():.1f}%"
    )


    active = df[
        df[
            "opportunity_status"
        ].isin(
            ACTIVE_OPPORTUNITY_STATUSES
        )
    ]


    print(
        "\nACTIVE OPPORTUNITY CONFIDENCE"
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
                "confidence_class"
            ]
            .value_counts()
        )


        for status, count in active_summary.items():

            print(
                f"{status:<45} {count:>5}"
            )


        print(
            "\nActive opportunity confidence score:"
        )

        print(
            f"   Mean:   "
            f"{active['confidence_pct'].mean():.1f}%"
        )

        print(
            f"   Median: "
            f"{active['confidence_pct'].median():.1f}%"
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
            record["adm1_name"].lower()
            == county.lower()
        )

        and (

            record["opportunity_status"]
            in ACTIVE_OPPORTUNITY_STATUSES

        )
    ]


    print(
        "\n=========================================="
    )

    print(
        f"SAMPLE CONFIDENCE PROFILE — {county}"
    )

    print(
        "=========================================="
    )


    if not selected:

        print(
            f"\nNo active opportunity profiles "
            f"found for {county}."
        )

        return


    print(
        f"Snapshot date: "
        f"{selected[0]['snapshot_date']}"
    )

    print(
        f"Active opportunities: "
        f"{len(selected)}"
    )


    for record in selected:

        print(
            f"\n{record['investment_name']}"
        )

        print(
            f"   Opportunity: "
            f"{record['opportunity_status']}"
        )

        print(
            f"   Confidence: "
            f"{record['confidence_class']} "
            f"({record['confidence_pct']:.1f}%)"
        )

        print(
            f"   Evidence completeness: "
            f"{record['evidence_completeness_score'] * 100:.1f}%"
        )

        print(
            f"   Knowledge support: "
            f"{record['knowledge_support_score'] * 100:.1f}%"
        )

        print(
            f"   Evidence agreement: "
            f"{record['evidence_agreement_score'] * 100:.1f}%"
        )

        print(
            f"   Constraint severity: "
            f"{record['highest_constraint_severity']}"
        )

        if record["missing_evidence"]:

            print(
                "   Missing evidence:"
            )

            for item in record[
                "missing_evidence"
            ]:

                print(
                    f"      • "
                    f"{item.replace('_', ' ').title()}"
                )


        print(
            f"   Interpretation: "
            f"{record['confidence_qualifier']}"
        )


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    profiles: List[Dict[str, Any]],
) -> None:

    flat_df = pd.DataFrame(
        [
            flatten_confidence_profile(record)
            for record in profiles
        ]
    )


    long_df = (
        build_long_component_table(
            profiles
        )
    )


    flat_df.to_excel(
        OUTPUT_XLSX,
        index=False,
    )


    long_df.to_excel(
        OUTPUT_LONG_XLSX,
        index=False,
    )


    payload = {

        "metadata": {

            "engine":
                "AgriIntel Confidence Engine",

            "version":
                CONFIDENCE_ENGINE_VERSION,

            "country":
                COUNTRY,

            "iso3":
                ISO3,

            "profile_count":
                len(profiles),

            "confidence_weights": {

                "evidence_completeness":
                    WEIGHT_COMPLETENESS,

                "knowledge_support":
                    WEIGHT_KNOWLEDGE,

                "evidence_agreement":
                    WEIGHT_AGREEMENT,
            },

            "important_note":
                (
                    "Confidence measures evidentiary support "
                    "for the assessment and does not represent "
                    "investment feasibility or probability "
                    "of investment success."
                ),
        },

        "confidence_profiles":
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
        "\n💾 Confidence outputs saved:"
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

def run_confidence_engine() -> List[Dict[str, Any]]:

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL CONFIDENCE ENGINE"
    )

    print(
        "=========================================="
    )

    print(
        f"Version: {CONFIDENCE_ENGINE_VERSION}"
    )

    print(
        f"Evidence profiles: "
        f"{EVIDENCE_PROFILE_FILE}"
    )

    print(
        f"Opportunities: "
        f"{OPPORTUNITY_FILE}"
    )

    print(
        f"Constraints: "
        f"{CONSTRAINT_FILE}"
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

    constraint_payload = (
        _load_json(
            CONSTRAINT_FILE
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

    constraints = (
        _extract_constraints(
            constraint_payload
        )
    )


    print(
        f"\nCounty evidence profiles loaded: "
        f"{len(evidence_profiles)}"
    )

    print(
        f"County × investment opportunities loaded: "
        f"{len(opportunities)}"
    )

    print(
        f"County × investment constraints loaded: "
        f"{len(constraints)}"
    )


    # --------------------------------------------------------
    # EARLY STRUCTURAL CHECKS
    # --------------------------------------------------------

    if len(opportunities) != EXPECTED_RECORDS:

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_RECORDS} opportunity records "
            f"but extracted {len(opportunities)}."
        )


    if len(constraints) != EXPECTED_RECORDS:

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_RECORDS} constraint records "
            f"but extracted {len(constraints)}."
        )


    # --------------------------------------------------------
    # INDEX EVIDENCE
    # --------------------------------------------------------

    evidence_index = {

        _normalise_text(
            _county_name(profile)
        ):
            profile

        for profile
        in evidence_profiles
    }


    # --------------------------------------------------------
    # INDEX CONSTRAINTS
    # --------------------------------------------------------

    constraint_index = (
        _build_index(
            constraints
        )
    )


    # --------------------------------------------------------
    # BUILD CONFIDENCE PROFILES
    # --------------------------------------------------------

    profiles = []


    print(
        "\n🧠 Estimating evidentiary confidence..."
    )


    previous_county = None
    county_counter = 0


    for opportunity in opportunities:

        county = _county_name(
            opportunity
        )

        county_key = _normalise_text(
            county
        )

        investment_id = _normalise_text(

            opportunity.get(
                "investment_id"
            )

            or opportunity.get(
                "investment_family_id"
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


        constraint_profile = (
            constraint_index.get(
                (
                    county_key,
                    investment_id,
                )
            )
        )


        if constraint_profile is None:

            raise ValueError(
                "\nNo constraint profile found for "
                f"{county} × {investment_id}"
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
            build_confidence_profile(
                opportunity=opportunity,
                evidence_profile=evidence_profile,
                constraint_profile=constraint_profile,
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
        constraints=constraints,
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
        "✅ CONFIDENCE ENGINE COMPLETE"
    )

    print(
        "==========================================\n"
    )


    return profiles


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    confidence_profiles = (
        run_confidence_engine()
    )