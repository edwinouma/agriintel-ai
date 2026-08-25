# ============================================================
# AGRIINTEL
# Recommendation Engine
#
# File:
# src/reasoning/recommendation_engine.py
#
# Purpose:
# Convert AgriIntel opportunity, constraint, and confidence
# assessments into transparent investment recommendations.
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
#
# This engine does NOT create another weighted suitability
# score.
#
# It synthesizes:
#
#   1. Opportunity status
#   2. Evidentiary confidence
#   3. Constraint severity
#   4. Evidence completeness
#
# into an explainable decision recommendation.
#
# A recommendation therefore answers:
#
# "Given what AgriIntel currently knows, what should a
# decision-maker do next with this investment opportunity?"
#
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


CONFIDENCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "confidence"
    / "kenya_investment_confidence.json"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "recommendations"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_investment_recommendations.xlsx"
)


OUTPUT_LONG_XLSX = (
    OUTPUT_DIR
    / "kenya_investment_recommendations_long.xlsx"
)


OUTPUT_JSON = (
    OUTPUT_DIR
    / "kenya_investment_recommendations.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

COUNTRY = "Kenya"
ISO3 = "KEN"

RECOMMENDATION_ENGINE_VERSION = "0.2.0"

EXPECTED_COUNTIES = 47
EXPECTED_INVESTMENT_FAMILIES = 10

EXPECTED_RECORDS = (
    EXPECTED_COUNTIES
    * EXPECTED_INVESTMENT_FAMILIES
)


# ============================================================
# OPPORTUNITY GROUPS
# ============================================================

STRONG_OPPORTUNITY_STATUSES = {

    "well_supported_opportunity",
}


PLAUSIBLE_OPPORTUNITY_STATUSES = {

    "plausible_opportunity",

    "plausible_opportunity_incomplete_evidence",
}


EMERGING_OPPORTUNITY_STATUSES = {

    "emerging_opportunity",

    "emerging_opportunity_incomplete_evidence",
}


LEGACY_POTENTIAL_STATUSES = {

    "potential_opportunity_with_constraints",
}


NO_SIGNAL_STATUSES = {

    "no_current_opportunity_signal",
}


ACTIVE_OPPORTUNITY_STATUSES = (

    STRONG_OPPORTUNITY_STATUSES
    | PLAUSIBLE_OPPORTUNITY_STATUSES
    | EMERGING_OPPORTUNITY_STATUSES
    | LEGACY_POTENTIAL_STATUSES
)


# ============================================================
# RECOMMENDATION CLASSES
# ============================================================
#
# PRIORITIZE
# ----------
# Strong/plausible opportunity with adequate confidence and
# no major observed implementation constraint.
#
# CONDITIONAL PRIORITY
# --------------------
# Investment opportunity is supported, but material
# constraints must be addressed before implementation.
#
# INVESTIGATE FURTHER
# -------------------
# Opportunity exists but evidence is incomplete or confidence
# remains too limited for prioritization.
#
# MONITOR
# -------
# Weak/emerging signal that should be watched rather than
# immediately developed into an investment.
#
# NO CURRENT SIGNAL
# -----------------
# Current evidence does not support this investment family.
#
# ============================================================

RECOMMENDATION_PRIORITY = "prioritize"

RECOMMENDATION_CONDITIONAL = "conditional_priority"

RECOMMENDATION_INVESTIGATE = "investigate_further"

RECOMMENDATION_MONITOR = "monitor"

RECOMMENDATION_NO_SIGNAL = "no_current_signal"


# ============================================================
# RECOMMENDATION DISPLAY LABELS
# ============================================================

RECOMMENDATION_LABELS = {

    RECOMMENDATION_PRIORITY:
        "Prioritize",

    RECOMMENDATION_CONDITIONAL:
        "Conditional Priority",

    RECOMMENDATION_INVESTIGATE:
        "Investigate Further",

    RECOMMENDATION_MONITOR:
        "Monitor",

    RECOMMENDATION_NO_SIGNAL:
        "No Current Signal",
}


# ============================================================
# RECOMMENDATION ORDER
# ============================================================
#
# Used only for sorting/presentation.
#
# This is NOT an investment score.
# ============================================================

RECOMMENDATION_ORDER = {

    RECOMMENDATION_PRIORITY: 1,

    RECOMMENDATION_CONDITIONAL: 2,

    RECOMMENDATION_INVESTIGATE: 3,

    RECOMMENDATION_MONITOR: 4,

    RECOMMENDATION_NO_SIGNAL: 5,
}


# ============================================================
# CONFIDENCE ORDER
# ============================================================

CONFIDENCE_ORDER = {

    "high_confidence": 4,

    "moderate_confidence": 3,

    "low_confidence": 2,

    "very_low_confidence": 1,
}


# ============================================================
# CONSTRAINT ORDER
# ============================================================

CONSTRAINT_ORDER = {

    "none": 0,

    "low": 1,

    "moderate": 2,

    "high": 3,

    "critical": 4,
}


# ============================================================
# HELPERS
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

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, set):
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

    except (
        TypeError,
        ValueError,
    ):

        return default


def _humanise(
    value: Any,
) -> str:

    if value is None:
        return ""

    return (
        str(value)
        .replace("_", " ")
        .strip()
        .title()
    )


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
# INVESTMENT ID
# ============================================================

def _investment_id(
    record: Dict[str, Any],
) -> str:

    return _normalise_text(

        record.get("investment_id")

        or record.get(
            "investment_family_id"
        )

    )


# ============================================================
# EXTRACT LIST FROM JSON PAYLOAD
# ============================================================

def _extract_records(
    payload: Any,
    candidate_keys: List[str],
) -> List[Dict[str, Any]]:

    if isinstance(payload, list):

        return [
            record
            for record in payload
            if isinstance(record, dict)
        ]


    if isinstance(payload, dict):

        for key in candidate_keys:

            value = payload.get(key)

            if isinstance(value, list):

                return [
                    record
                    for record in value
                    if isinstance(record, dict)
                ]


    raise ValueError(
        "\nCould not identify records inside JSON payload."
    )


# ============================================================
# OPPORTUNITY RECORD DETECTION
# ============================================================

def _looks_like_opportunity(
    record: Dict[str, Any],
) -> bool:

    investment = _investment_id(
        record
    )

    status = (

        record.get(
            "opportunity_status"
        )

        or record.get(
            "status"
        )
    )

    return bool(
        investment
        and status is not None
    )


# ============================================================
# FLATTEN OPPORTUNITY OUTPUT
# ============================================================

def _extract_opportunities(
    payload: Any,
) -> List[Dict[str, Any]]:

    if isinstance(payload, list):

        records = payload

    elif isinstance(payload, dict):

        records = None

        for key in [

            "opportunities",

            "county_profiles",

            "profiles",

            "records",

            "data",

        ]:

            value = payload.get(key)

            if isinstance(value, list):

                records = value
                break

        if records is None:

            raise ValueError(
                "\nCould not identify opportunity records."
            )

    else:

        raise ValueError(
            "\nUnsupported opportunity JSON structure."
        )


    if (
        records
        and all(
            _looks_like_opportunity(record)
            for record in records
            if isinstance(record, dict)
        )
    ):

        return records


    flattened = []


    for county_record in records:

        if not isinstance(
            county_record,
            dict,
        ):
            continue


        if _looks_like_opportunity(
            county_record
        ):

            flattened.append(
                county_record
            )

            continue


        nested = None


        for key in [

            "opportunities",

            "investment_opportunities",

            "investment_profiles",

            "investments",

            "matches",

        ]:

            value = county_record.get(key)

            if isinstance(value, list):

                nested = value
                break


        if nested is None:

            raise ValueError(
                "\nCould not identify nested opportunities "
                f"for {_county_name(county_record)}."
            )


        for opportunity in nested:

            if not isinstance(
                opportunity,
                dict,
            ):
                continue


            output = dict(
                opportunity
            )


            output.setdefault(
                "adm1_name",
                _county_name(
                    county_record
                ),
            )


            output.setdefault(
                "country",
                county_record.get(
                    "country",
                    COUNTRY,
                ),
            )


            output.setdefault(
                "iso3",
                county_record.get(
                    "iso3",
                    ISO3,
                ),
            )


            output.setdefault(
                "snapshot_date",
                county_record.get(
                    "snapshot_date"
                ),
            )


            flattened.append(
                output
            )


    return flattened


# ============================================================
# BUILD COUNTY × INVESTMENT INDEX
# ============================================================

def _build_index(
    records: List[Dict[str, Any]],
) -> Dict[Tuple[str, str], Dict[str, Any]]:

    index = {}


    for record in records:

        county = _normalise_text(
            _county_name(
                record
            )
        )


        investment = _investment_id(
            record
        )


        if not county or not investment:

            continue


        key = (
            county,
            investment,
        )


        if key in index:

            raise ValueError(
                "\nDuplicate county × investment record: "
                f"{key}"
            )


        index[key] = record


    return index


# ============================================================
# MISSING EVIDENCE
# ============================================================

def _extract_missing_evidence(
    record: Dict[str, Any],
) -> List[str]:

    value = record.get(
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


    for item in _safe_list(
        value
    ):

        item = _normalise_text(
            item
        )

        if item:
            output.append(
                item
            )


    return _unique(
        output
    )


# ============================================================
# MISSING EVIDENCE LABELS
# ============================================================

def _extract_missing_evidence_labels(
    record: Dict[str, Any],
) -> List[str]:

    value = record.get(
        "missing_evidence_labels",
        []
    )


    if isinstance(value, str):

        value = (
            value
            .replace("|", ",")
            .replace(";", ",")
            .split(",")
        )


    return _unique(
        [
            str(item).strip()
            for item in _safe_list(value)
            if item is not None and str(item).strip()
        ]
    )


# ============================================================
# SUPPORTING EVIDENCE
# ============================================================

def _extract_supporting_evidence(
    record: Dict[str, Any],
) -> List[str]:

    value = record.get(
        "supporting_evidence",
        []
    )


    if isinstance(value, str):

        value = (
            value
            .replace("|", ",")
            .split(",")
        )


    output = []


    for item in _safe_list(
        value
    ):

        if isinstance(
            item,
            dict,
        ):

            dimension = (
                item.get("dimension")
                or item.get("evidence_dimension")
                or item.get("name")
            )


            state = (
                item.get("state")
                or item.get("value")
                or item.get("evidence_state")
            )


            if dimension and state:

                output.append(
                    f"{_humanise(dimension)}: "
                    f"{_humanise(state)}"
                )

            elif state:

                output.append(
                    _humanise(state)
                )

            elif dimension:

                output.append(
                    _humanise(dimension)
                )


        elif item is not None:

            output.append(
                str(item)
            )


    return _unique(
        output
    )


# ============================================================
# SUPPORTING RELATIONSHIPS
# ============================================================

def _extract_supporting_relationships(
    record: Dict[str, Any],
) -> List[str]:

    return _unique(

        [
            str(value)

            for value in _safe_list(

                record.get(
                    "supporting_relationships",
                    []
                )

            )

            if value
        ]
    )


# ============================================================
# EXTRACT CONSTRAINTS
# ============================================================

def _extract_constraints(
    record: Dict[str, Any],
) -> List[Dict[str, Any]]:

    value = record.get(
        "constraints",
        []
    )


    if not isinstance(
        value,
        list,
    ):

        return []


    return [

        item

        for item in value

        if isinstance(
            item,
            dict,
        )
    ]


# ============================================================
# CONFIDENCE LEVEL
# ============================================================

def _confidence_level(
    confidence: Dict[str, Any],
) -> str:

    return _normalise_text(

        confidence.get(
            "confidence_class"
        )

    )


# ============================================================
# CONSTRAINT SEVERITY
# ============================================================

def _constraint_severity(
    constraint: Dict[str, Any],
) -> str:

    severity = _normalise_text(

        constraint.get(
            "highest_constraint_severity",
            "none",
        )

    )


    if severity not in CONSTRAINT_ORDER:

        return "none"


    return severity


# ============================================================
# OPPORTUNITY STATUS
# ============================================================

def _opportunity_status(
    opportunity: Dict[str, Any],
) -> str:

    return _normalise_text(

        opportunity.get(
            "opportunity_status"
        )

        or opportunity.get(
            "status"
        )

    )


# ============================================================
# EVIDENCE COMPLETENESS
# ============================================================

def _evidence_completeness(
    confidence: Dict[str, Any],
) -> float:

    return _safe_float(

        confidence.get(
            "evidence_completeness_score"
        ),

        default=0.0,
    )


# ============================================================
# DETERMINE RECOMMENDATION
# ============================================================

def determine_recommendation(
    opportunity: Dict[str, Any],
    constraint: Dict[str, Any],
    confidence: Dict[str, Any],
) -> Tuple[str, List[str]]:

    """
    Transparent decision rules.

    No weighted investment suitability score is created.
    """

    status = _opportunity_status(
        opportunity
    )


    confidence_level = (
        _confidence_level(
            confidence
        )
    )


    constraint_severity = (
        _constraint_severity(
            constraint
        )
    )


    completeness = (
        _evidence_completeness(
            confidence
        )
    )


    reasons = []


    # ========================================================
    # RULE 1
    # NO CURRENT OPPORTUNITY SIGNAL
    # ========================================================

    if status in NO_SIGNAL_STATUSES:

        reasons.append(
            "Current evidence does not support an "
            "investment opportunity signal for this "
            "investment family."
        )

        return (
            RECOMMENDATION_NO_SIGNAL,
            reasons,
        )


    # ========================================================
    # RULE 2
    # VERY LOW CONFIDENCE
    # ========================================================

    if confidence_level == "very_low_confidence":

        reasons.append(
            "The opportunity signal cannot currently be "
            "used for prioritization because evidentiary "
            "confidence is very low."
        )


        if completeness < 0.50:

            reasons.append(
                "Substantial required evidence remains "
                "unavailable."
            )


        return (
            RECOMMENDATION_INVESTIGATE,
            reasons,
        )


    # ========================================================
    # RULE 3
    # LOW CONFIDENCE
    # ========================================================

    if confidence_level == "low_confidence":

        if status in EMERGING_OPPORTUNITY_STATUSES:

            reasons.append(
                "An emerging opportunity signal is present, "
                "but confidence remains low."
            )

            reasons.append(
                "Additional evidence should be collected "
                "before advancing the investment."
            )

            return (
                RECOMMENDATION_MONITOR,
                reasons,
            )


        reasons.append(
            "An opportunity signal is present, but current "
            "evidence is not sufficiently strong for "
            "prioritization."
        )


        if completeness < 0.75:

            reasons.append(
                "Important evidence gaps remain."
            )


        return (
            RECOMMENDATION_INVESTIGATE,
            reasons,
        )


    # ========================================================
    # RULE 4
    # HIGH / CRITICAL CONSTRAINT
    # ========================================================

    if constraint_severity in {

        "high",

        "critical",

    }:

        reasons.append(
            "The opportunity is supported by the current "
            "evidence, but material implementation "
            "constraints have been identified."
        )


        reasons.append(
            "The investment should only advance if the "
            "identified constraints can be mitigated or "
            "explicitly incorporated into project design."
        )


        return (
            RECOMMENDATION_CONDITIONAL,
            reasons,
        )


    # ========================================================
    # RULE 5
    # MODERATE CONSTRAINT
    # ========================================================

    if constraint_severity == "moderate":

        if confidence_level in {

            "high_confidence",

            "moderate_confidence",

        }:

            reasons.append(
                "The opportunity is supported by the "
                "available evidence."
            )

            reasons.append(
                "Moderate implementation constraints require "
                "mitigation during detailed investment design."
            )


            return (
                RECOMMENDATION_CONDITIONAL,
                reasons,
            )


    # ========================================================
    # RULE 6
    # STRONG OPPORTUNITY + ADEQUATE CONFIDENCE
    # ========================================================

    if status in STRONG_OPPORTUNITY_STATUSES:

        if confidence_level in {

            "high_confidence",

            "moderate_confidence",

        }:

            reasons.append(
                "The opportunity is strongly supported by "
                "the currently available evidence."
            )


            if completeness < 1.0:

                reasons.append(
                    "Some evidence gaps remain and should be "
                    "addressed during investment preparation."
                )


            return (
                RECOMMENDATION_PRIORITY,
                reasons,
            )


    # ========================================================
    # RULE 7
    # PLAUSIBLE OPPORTUNITY
    # ========================================================

    if status in PLAUSIBLE_OPPORTUNITY_STATUSES:

        if confidence_level == "high_confidence":

            reasons.append(
                "A plausible investment opportunity is "
                "supported with high evidentiary confidence."
            )


            if completeness >= 0.75:

                return (
                    RECOMMENDATION_PRIORITY,
                    reasons,
                )


            reasons.append(
                "Evidence gaps remain too important for "
                "unqualified prioritization."
            )


            return (
                RECOMMENDATION_INVESTIGATE,
                reasons,
            )


        if confidence_level == "moderate_confidence":

            if completeness >= 0.75:

                reasons.append(
                    "A plausible investment opportunity is "
                    "supported with moderate confidence and "
                    "relatively complete evidence."
                )

                return (
                    RECOMMENDATION_PRIORITY,
                    reasons,
                )


            reasons.append(
                "A plausible opportunity is supported with "
                "moderate confidence, but important evidence "
                "is still missing."
            )


            return (
                RECOMMENDATION_INVESTIGATE,
                reasons,
            )


    # ========================================================
    # RULE 8
    # EMERGING OPPORTUNITY
    # ========================================================

    if status in EMERGING_OPPORTUNITY_STATUSES:

        reasons.append(
            "An emerging investment opportunity signal is "
            "present."
        )


        if completeness < 0.75:

            reasons.append(
                "Evidence remains incomplete and the signal "
                "should be monitored while additional "
                "evidence is collected."
            )


        return (
            RECOMMENDATION_MONITOR,
            reasons,
        )


    # ========================================================
    # RULE 9
    # LEGACY POTENTIAL STATUS
    # ========================================================

    if status in LEGACY_POTENTIAL_STATUSES:

        if constraint_severity in {

            "moderate",

            "high",

            "critical",

        }:

            reasons.append(
                "A potential investment opportunity is "
                "present but material constraints require "
                "attention."
            )

            return (
                RECOMMENDATION_CONDITIONAL,
                reasons,
            )


        reasons.append(
            "A potential investment opportunity is present "
            "and warrants further investigation."
        )

        return (
            RECOMMENDATION_INVESTIGATE,
            reasons,
        )


    # ========================================================
    # CONSERVATIVE FALLBACK
    # ========================================================

    reasons.append(
        "The current evidence does not support immediate "
        "investment prioritization."
    )

    reasons.append(
        "Further assessment is recommended."
    )


    return (
        RECOMMENDATION_INVESTIGATE,
        reasons,
    )


# ============================================================
# NEXT ACTION
# ============================================================

def determine_next_action(
    recommendation: str,
    constraint_severity: str,
    missing_evidence: List[str],
) -> str:

    if recommendation == RECOMMENDATION_PRIORITY:

        if missing_evidence:

            return (
                "Advance to investment concept development "
                "while validating remaining evidence gaps."
            )

        return (
            "Advance to investment concept development and "
            "detailed feasibility assessment."
        )


    if recommendation == RECOMMENDATION_CONDITIONAL:

        return (
            "Assess mitigation options for identified "
            "constraints before advancing to detailed "
            "investment design."
        )


    if recommendation == RECOMMENDATION_INVESTIGATE:

        if missing_evidence:

            return (
                "Collect and validate missing evidence before "
                "making a prioritization decision."
            )

        return (
            "Undertake targeted technical assessment before "
            "investment prioritization."
        )


    if recommendation == RECOMMENDATION_MONITOR:

        return (
            "Monitor the opportunity signal and reassess when "
            "new evidence becomes available."
        )


    return (
        "Do not prioritize under current conditions; reassess "
        "when evidence or conditions materially change."
    )


# ============================================================
# BUILD RECOMMENDATION NARRATIVE
# ============================================================

def build_recommendation_narrative(
    investment_name: str,
    recommendation: str,
    confidence_class: str,
    constraint_severity: str,
    missing_evidence: List[str],
) -> str:

    label = RECOMMENDATION_LABELS[
        recommendation
    ]


    confidence_text = (
        _humanise(
            confidence_class
        )
        .replace(
            " Confidence",
            "",
        )
        .lower()
    )


    investment_name = str(
        investment_name
    )


    if recommendation == RECOMMENDATION_PRIORITY:

        narrative = (
            f"{investment_name} is recommended for "
            f"prioritization based on the current evidence, "
            f"with {confidence_text} evidentiary confidence."
        )


    elif recommendation == RECOMMENDATION_CONDITIONAL:

        narrative = (
            f"{investment_name} represents a conditional "
            f"investment priority. The opportunity signal is "
            f"supported with {confidence_text} confidence, "
            f"but {constraint_severity} implementation "
            f"constraints require mitigation."
        )


    elif recommendation == RECOMMENDATION_INVESTIGATE:

        narrative = (
            f"{investment_name} warrants further "
            f"investigation before prioritization. Current "
            f"evidence indicates an opportunity signal, but "
            f"the assessment is not yet sufficiently complete "
            f"for an unqualified investment recommendation."
        )


    elif recommendation == RECOMMENDATION_MONITOR:

        narrative = (
            f"{investment_name} should currently be "
            f"monitored rather than prioritized. Evidence "
            f"suggests an emerging opportunity signal, but "
            f"additional corroboration is needed."
        )


    else:

        narrative = (
            f"Current evidence does not support prioritizing "
            f"{investment_name} in this county at this time."
        )


    if (
        missing_evidence
        and recommendation
        != RECOMMENDATION_NO_SIGNAL
    ):

        missing_text = ", ".join(
            _humanise(item)
            for item
            in missing_evidence
        )


        narrative += (
            f" Additional evidence is still required on "
            f"{missing_text}."
        )


    return narrative


# ============================================================
# BUILD ONE RECOMMENDATION PROFILE
# ============================================================

def build_recommendation_profile(
    opportunity: Dict[str, Any],
    constraint: Dict[str, Any],
    confidence: Dict[str, Any],
) -> Dict[str, Any]:

    county = _county_name(
        opportunity
    )


    investment_id = (
        _investment_id(
            opportunity
        )
    )


    investment_name = (

        opportunity.get(
            "investment_name"
        )

        or opportunity.get(
            "investment_family"
        )

        or confidence.get(
            "investment_name"
        )

        or investment_id
    )


    opportunity_status = (
        _opportunity_status(
            opportunity
        )
    )


    confidence_class = (
        _confidence_level(
            confidence
        )
    )


    confidence_score = (
        _safe_float(
            confidence.get(
                "confidence_score"
            )
        )
    )


    confidence_pct = (
        _safe_float(
            confidence.get(
                "confidence_pct"
            ),
            confidence_score * 100,
        )
    )


    completeness = (
        _evidence_completeness(
            confidence
        )
    )


    constraint_status = (

        constraint.get(
            "constraint_status"
        )

        or "unknown"
    )


    constraint_severity = (
        _constraint_severity(
            constraint
        )
    )


    missing_evidence = _unique(

        _extract_missing_evidence(
            opportunity
        )

        + _extract_missing_evidence(
            confidence
        )

        + _extract_missing_evidence(
            constraint
        )
    )


    missing_evidence_labels = _unique(

        _extract_missing_evidence_labels(
            opportunity
        )

        + _extract_missing_evidence_labels(
            confidence
        )

        + _extract_missing_evidence_labels(
            constraint
        )
    )


    if not missing_evidence_labels:

        missing_evidence_labels = [
            _humanise(item)
            for item in missing_evidence
        ]


    supporting_evidence = (
        _extract_supporting_evidence(
            opportunity
        )
    )


    supporting_relationships = (
        _extract_supporting_relationships(
            opportunity
        )
    )


    constraints = (
        _extract_constraints(
            constraint
        )
    )


    recommendation, reasons = (
        determine_recommendation(
            opportunity=opportunity,
            constraint=constraint,
            confidence=confidence,
        )
    )


    next_action = (
        determine_next_action(
            recommendation=recommendation,
            constraint_severity=constraint_severity,
            missing_evidence=missing_evidence,
        )
    )


    narrative = (
        build_recommendation_narrative(
            investment_name=investment_name,
            recommendation=recommendation,
            confidence_class=confidence_class,
            constraint_severity=constraint_severity,
            missing_evidence=missing_evidence,
        )
    )


    return {

        "country":
            opportunity.get(
                "country",
                COUNTRY,
            ),

        "iso3":
            opportunity.get(
                "iso3",
                ISO3,
            ),

        "adm1_name":
            county,

        "snapshot_date":
            (
                opportunity.get(
                    "snapshot_date"
                )

                or confidence.get(
                    "snapshot_date"
                )

                or constraint.get(
                    "snapshot_date"
                )
            ),

        "investment_id":
            investment_id,

        "investment_name":
            investment_name,

        # ----------------------------------------------------
        # SOURCE ASSESSMENTS
        # ----------------------------------------------------

        "opportunity_status":
            opportunity_status,

        "confidence_class":
            confidence_class,

        "confidence_score":
            round(
                confidence_score,
                4,
            ),

        "confidence_pct":
            round(
                confidence_pct,
                1,
            ),

        "evidence_completeness_score":
            round(
                completeness,
                4,
            ),

        "constraint_status":
            constraint_status,

        "highest_constraint_severity":
            constraint_severity,

        # ----------------------------------------------------
        # FINAL RECOMMENDATION
        # ----------------------------------------------------

        "recommendation":
            recommendation,

        "recommendation_label":
            RECOMMENDATION_LABELS[
                recommendation
            ],

        "recommendation_order":
            RECOMMENDATION_ORDER[
                recommendation
            ],

        "recommendation_reasons":
            reasons,

        "next_action":
            next_action,

        "recommendation_narrative":
            narrative,

        # ----------------------------------------------------
        # AUDITABLE EVIDENCE
        # ----------------------------------------------------

        "supporting_relationships":
            supporting_relationships,

        "supporting_evidence":
            supporting_evidence,

        "constraints":
            constraints,

        "missing_evidence":
            missing_evidence,

        "missing_evidence_labels":
            missing_evidence_labels,
    }


# ============================================================
# FLATTEN FOR EXCEL
# ============================================================

def flatten_recommendation(
    record: Dict[str, Any],
) -> Dict[str, Any]:

    output = dict(
        record
    )


    for field in [

        "recommendation_reasons",

        "supporting_relationships",

        "supporting_evidence",

        "missing_evidence",

        "missing_evidence_labels",

    ]:

        value = output.get(
            field
        )

        if isinstance(
            value,
            list,
        ):

            output[field] = " | ".join(
                str(item)
                for item in value
            )


    constraints = output.get(
        "constraints",
        []
    )


    constraint_names = []
    constraint_details = []


    for constraint in constraints:

        if not isinstance(
            constraint,
            dict,
        ):
            continue


        name = (

            constraint.get(
                "constraint_title"
            )

            or constraint.get(
                "constraint_name"
            )

            or constraint.get(
                "name"
            )

            or constraint.get(
                "constraint"
            )

            or "Observed constraint"
        )


        severity = (
            constraint.get(
                "severity"
            )
        )


        evidence = (
            constraint.get(
                "evidence"
            )
        )


        constraint_names.append(
            str(name)
        )


        text = str(
            name
        )


        if severity:

            text += (
                f" ({severity})"
            )


        if evidence:

            text += (
                f": {evidence}"
            )


        constraint_details.append(
            text
        )


    output[
        "constraint_names"
    ] = " | ".join(
        constraint_names
    )


    output[
        "constraint_details"
    ] = " | ".join(
        constraint_details
    )


    output[
        "constraint_count"
    ] = len(
        constraints
    )


    output.pop(
        "constraints",
        None,
    )


    return output


# ============================================================
# BUILD LONG TABLE
# ============================================================

def build_long_table(
    recommendations: List[Dict[str, Any]],
) -> pd.DataFrame:

    rows = []


    for record in recommendations:

        base = {

            "country":
                record["country"],

            "iso3":
                record["iso3"],

            "adm1_name":
                record["adm1_name"],

            "snapshot_date":
                record["snapshot_date"],

            "investment_id":
                record["investment_id"],

            "investment_name":
                record["investment_name"],

            "recommendation":
                record["recommendation"],

            "recommendation_label":
                record["recommendation_label"],

            "opportunity_status":
                record["opportunity_status"],

            "confidence_class":
                record["confidence_class"],

            "confidence_pct":
                record["confidence_pct"],

            "constraint_severity":
                record[
                    "highest_constraint_severity"
                ],
        }


        # ----------------------------------------------------
        # SUPPORTING EVIDENCE
        # ----------------------------------------------------

        for item in record.get(
            "supporting_evidence",
            []
        ):

            row = dict(
                base
            )

            row[
                "information_type"
            ] = "supporting_evidence"

            row[
                "information"
            ] = str(
                item
            )

            rows.append(
                row
            )


        # ----------------------------------------------------
        # KNOWLEDGE RELATIONSHIPS
        # ----------------------------------------------------

        for item in record.get(
            "supporting_relationships",
            []
        ):

            row = dict(
                base
            )

            row[
                "information_type"
            ] = "supporting_relationship"

            row[
                "information"
            ] = str(
                item
            )

            rows.append(
                row
            )


        # ----------------------------------------------------
        # CONSTRAINTS
        # ----------------------------------------------------

        for item in record.get(
            "constraints",
            []
        ):

            if not isinstance(
                item,
                dict,
            ):
                continue


            name = (

                item.get(
                    "constraint_title"
                )

                or item.get(
                    "constraint_name"
                )

                or item.get(
                    "name"
                )

                or item.get(
                    "constraint"
                )

                or "Observed constraint"
            )


            severity = (
                item.get(
                    "severity"
                )
            )


            evidence = (
                item.get(
                    "evidence"
                )
            )


            text = str(
                name
            )


            if severity:

                text += (
                    f" [{severity}]"
                )


            if evidence:

                text += (
                    f" — {evidence}"
                )


            row = dict(
                base
            )

            row[
                "information_type"
            ] = "constraint"

            row[
                "information"
            ] = text

            rows.append(
                row
            )


        # ----------------------------------------------------
        # MISSING EVIDENCE
        # ----------------------------------------------------

        for item in (
            record.get(
                "missing_evidence_labels"
            )
            or record.get(
                "missing_evidence",
                []
            )
        ):

            row = dict(
                base
            )

            row[
                "information_type"
            ] = "missing_evidence"

            row[
                "information"
            ] = _humanise(
                item
            )

            rows.append(
                row
            )


        # ----------------------------------------------------
        # NEXT ACTION
        # ----------------------------------------------------

        row = dict(
            base
        )

        row[
            "information_type"
        ] = "next_action"

        row[
            "information"
        ] = record[
            "next_action"
        ]

        rows.append(
            row
        )


    return pd.DataFrame(
        rows
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_outputs(
    recommendations: List[Dict[str, Any]],
    opportunities: List[Dict[str, Any]],
    constraints: List[Dict[str, Any]],
    confidence: List[Dict[str, Any]],
) -> None:

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL RECOMMENDATION ENGINE VALIDATION"
    )

    print(
        "=========================================="
    )


    counties = {

        record[
            "adm1_name"
        ]

        for record
        in recommendations
    }


    investments = {

        record[
            "investment_id"
        ]

        for record
        in recommendations
    }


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
        in recommendations
    ]


    duplicates = (
        len(keys)
        - len(set(keys))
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
        f"Confidence records: "
        f"{len(confidence)}"
    )

    print(
        f"Recommendation records: "
        f"{len(recommendations)}"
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
        f"Duplicate county-investment records: "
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


    if len(confidence) != EXPECTED_RECORDS:

        raise ValueError(
            f"\nExpected {EXPECTED_RECORDS} confidence "
            f"records but found {len(confidence)}."
        )


    if len(recommendations) != EXPECTED_RECORDS:

        raise ValueError(
            f"\nExpected {EXPECTED_RECORDS} recommendation "
            f"records but created "
            f"{len(recommendations)}."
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
            f"{EXPECTED_INVESTMENT_FAMILIES} investment "
            "families but found "
            f"{len(investments)}."
        )


    if duplicates:

        raise ValueError(
            "\nDuplicate county × investment "
            "recommendations detected."
        )


    valid_recommendations = set(
        RECOMMENDATION_LABELS.keys()
    )


    invalid = [

        record[
            "recommendation"
        ]

        for record
        in recommendations

        if record[
            "recommendation"
        ]
        not in valid_recommendations
    ]


    if invalid:

        raise ValueError(
            "\nInvalid recommendation classes detected: "
            f"{sorted(set(invalid))}"
        )


    print(
        "\n✓ 47 Kenya ADM1 units represented"
    )

    print(
        "✓ 10 investment families represented"
    )

    print(
        "✓ 470 county × investment recommendations created"
    )

    print(
        "✓ No additional suitability score introduced"
    )

    print(
        "✓ Opportunity, confidence and constraints remain separate"
    )

    print(
        "✓ Missing evidence retained explicitly"
    )

    print(
        "✓ Recommendation logic remains auditable"
    )

    print(
        "=========================================="
    )


# ============================================================
# SUMMARY
# ============================================================

def print_summary(
    recommendations: List[Dict[str, Any]],
) -> None:

    df = pd.DataFrame(

        [
            flatten_recommendation(
                record
            )

            for record
            in recommendations
        ]
    )


    print(
        "\nRECOMMENDATION SUMMARY"
    )

    print(
        "------------------------------------------"
    )


    summary = (
        df[
            "recommendation"
        ]
        .value_counts()
    )


    ordered = sorted(

        summary.index,

        key=lambda value:
            RECOMMENDATION_ORDER.get(
                value,
                999,
            )
    )


    for recommendation in ordered:

        count = summary[
            recommendation
        ]


        label = (
            RECOMMENDATION_LABELS.get(
                recommendation,
                recommendation,
            )
        )


        print(
            f"{label:<40} {count:>5}"
        )


    active = df[
        df[
            "opportunity_status"
        ].isin(
            ACTIVE_OPPORTUNITY_STATUSES
        )
    ]


    print(
        "\nACTIVE OPPORTUNITY RECOMMENDATIONS"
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
                "recommendation"
            ]
            .value_counts()
        )


        active_ordered = sorted(

            active_summary.index,

            key=lambda value:
                RECOMMENDATION_ORDER.get(
                    value,
                    999,
                )
        )


        for recommendation in active_ordered:

            count = active_summary[
                recommendation
            ]


            label = (
                RECOMMENDATION_LABELS.get(
                    recommendation,
                    recommendation,
                )
            )


            print(
                f"{label:<40} {count:>5}"
            )


# ============================================================
# TOP RECOMMENDATIONS
# ============================================================

def print_top_recommendations(
    recommendations: List[Dict[str, Any]],
    limit: int = 15,
) -> None:

    active = [

        record

        for record
        in recommendations

        if record[
            "recommendation"
        ]
        != RECOMMENDATION_NO_SIGNAL
    ]


    active = sorted(

        active,

        key=lambda record: (

            RECOMMENDATION_ORDER.get(
                record[
                    "recommendation"
                ],
                999,
            ),

            -CONFIDENCE_ORDER.get(
                record[
                    "confidence_class"
                ],
                0,
            ),

            -record[
                "confidence_score"
            ],

            CONSTRAINT_ORDER.get(
                record[
                    "highest_constraint_severity"
                ],
                999,
            ),

            record[
                "adm1_name"
            ],

            record[
                "investment_name"
            ],
        )
    )


    print(
        "\nTOP CURRENT INVESTMENT RECOMMENDATIONS"
    )

    print(
        "------------------------------------------"
    )


    if not active:

        print(
            "No current investment recommendations."
        )

        return


    for index, record in enumerate(
        active[:limit],
        start=1,
    ):

        print(
            f"{index:>2}. "
            f"{record['adm1_name']} — "
            f"{record['investment_name']}"
        )

        print(
            f"    Recommendation: "
            f"{record['recommendation_label']}"
        )

        print(
            f"    Confidence: "
            f"{record['confidence_pct']:.1f}%"
        )

        print(
            f"    Constraint: "
            f"{record['highest_constraint_severity']}"
        )


# ============================================================
# SAMPLE COUNTY
# ============================================================

def print_sample(
    recommendations: List[Dict[str, Any]],
    county: str = "Turkana",
) -> None:

    selected = [

        record

        for record
        in recommendations

        if (
            record[
                "adm1_name"
            ].lower()
            == county.lower()
        )

        and (
            record[
                "recommendation"
            ]
            != RECOMMENDATION_NO_SIGNAL
        )
    ]


    selected = sorted(

        selected,

        key=lambda record: (

            RECOMMENDATION_ORDER.get(
                record[
                    "recommendation"
                ],
                999,
            ),

            -record[
                "confidence_score"
            ],
        )
    )


    print(
        "\n=========================================="
    )

    print(
        f"SAMPLE RECOMMENDATION PROFILE — {county}"
    )

    print(
        "=========================================="
    )


    if not selected:

        print(
            f"\nNo current investment recommendations "
            f"found for {county}."
        )

        return


    print(
        f"Snapshot date: "
        f"{selected[0]['snapshot_date']}"
    )

    print(
        f"Current recommendations: "
        f"{len(selected)}"
    )


    for record in selected:

        print(
            f"\n{record['investment_name']}"
        )


        print(
            f"   Recommendation: "
            f"{record['recommendation_label']}"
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
            f"   Constraint severity: "
            f"{record['highest_constraint_severity']}"
        )


        print(
            "   Why:"
        )


        for reason in record[
            "recommendation_reasons"
        ]:

            print(
                f"      • {reason}"
            )


        if record[
            "supporting_evidence"
        ]:

            print(
                "   Supporting evidence:"
            )


            for evidence in record[
                "supporting_evidence"
            ]:

                print(
                    f"      • {evidence}"
                )


        if record[
            "constraints"
        ]:

            print(
                "   Constraints:"
            )


            for item in record[
                "constraints"
            ]:

                name = (

                    item.get(
                        "constraint_title"
                    )

                    or item.get(
                        "constraint_name"
                    )

                    or item.get(
                        "name"
                    )

                    or item.get(
                        "constraint"
                    )

                    or "Observed constraint"
                )


                severity = (
                    item.get(
                        "severity",
                        ""
                    )
                )


                print(
                    f"      • {name}"
                    + (
                        f" ({severity})"
                        if severity
                        else ""
                    )
                )


                evidence = (
                    item.get(
                        "evidence"
                    )
                )


                interpretation = (
                    item.get(
                        "interpretation"
                    )
                )


                if evidence:

                    print(
                        f"        Evidence: {evidence}"
                    )


                if interpretation:

                    print(
                        f"        Interpretation: {interpretation}"
                    )


        if record[
            "missing_evidence"
        ]:

            print(
                "   Evidence still needed:"
            )


            display_missing = (
                record.get(
                    "missing_evidence_labels"
                )
                or record[
                    "missing_evidence"
                ]
            )


            for item in display_missing:

                print(
                    f"      • "
                    f"{item}"
                )


        print(
            f"   Next action: "
            f"{record['next_action']}"
        )


        print(
            f"   Decision narrative: "
            f"{record['recommendation_narrative']}"
        )


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    recommendations: List[Dict[str, Any]],
) -> None:

    flat_df = pd.DataFrame(

        [
            flatten_recommendation(
                record
            )

            for record
            in recommendations
        ]
    )


    # --------------------------------------------------------
    # Sort for easier inspection.
    #
    # recommendation_order is a presentation order only.
    # --------------------------------------------------------

    flat_df = flat_df.sort_values(

        by=[

            "recommendation_order",

            "confidence_score",

            "adm1_name",

            "investment_name",
        ],

        ascending=[

            True,

            False,

            True,

            True,
        ],

    ).reset_index(
        drop=True
    )


    long_df = (
        build_long_table(
            recommendations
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
                "AgriIntel Recommendation Engine",

            "version":
                RECOMMENDATION_ENGINE_VERSION,

            "country":
                COUNTRY,

            "iso3":
                ISO3,

            "record_count":
                len(
                    recommendations
                ),

            "recommendation_classes":
                RECOMMENDATION_LABELS,

            "important_note":
                (
                    "Recommendations synthesize opportunity "
                    "signals, evidentiary confidence, "
                    "implementation constraints and evidence "
                    "gaps. They are decision-support outputs "
                    "rather than predictions of investment "
                    "success."
                ),
        },

        "recommendations":
            recommendations,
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
        "\n💾 Recommendation outputs saved:"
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

def run_recommendation_engine() -> List[Dict[str, Any]]:

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL RECOMMENDATION ENGINE"
    )

    print(
        "=========================================="
    )


    print(
        f"Version: "
        f"{RECOMMENDATION_ENGINE_VERSION}"
    )


    print(
        f"Opportunities: "
        f"{OPPORTUNITY_FILE}"
    )


    print(
        f"Constraints: "
        f"{CONSTRAINT_FILE}"
    )


    print(
        f"Confidence: "
        f"{CONFIDENCE_FILE}"
    )


    # ========================================================
    # LOAD
    # ========================================================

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


    confidence_payload = (
        _load_json(
            CONFIDENCE_FILE
        )
    )


    opportunities = (
        _extract_opportunities(
            opportunity_payload
        )
    )


    constraints = (
        _extract_records(

            constraint_payload,

            [

                "constraints",

                "constraint_profiles",

                "profiles",

                "records",

                "data",
            ],
        )
    )


    confidence = (
        _extract_records(

            confidence_payload,

            [

                "confidence_profiles",

                "confidence",

                "profiles",

                "records",

                "data",
            ],
        )
    )


    print(
        f"\nCounty × investment opportunities loaded: "
        f"{len(opportunities)}"
    )


    print(
        f"County × investment constraints loaded: "
        f"{len(constraints)}"
    )


    print(
        f"County × investment confidence records loaded: "
        f"{len(confidence)}"
    )


    # ========================================================
    # EARLY STRUCTURAL VALIDATION
    # ========================================================

    if len(opportunities) != EXPECTED_RECORDS:

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_RECORDS} opportunity records "
            f"but found {len(opportunities)}."
        )


    if len(constraints) != EXPECTED_RECORDS:

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_RECORDS} constraint records "
            f"but found {len(constraints)}."
        )


    if len(confidence) != EXPECTED_RECORDS:

        raise ValueError(
            "\nExpected "
            f"{EXPECTED_RECORDS} confidence records "
            f"but found {len(confidence)}."
        )


    # ========================================================
    # INDEX
    # ========================================================

    constraint_index = (
        _build_index(
            constraints
        )
    )


    confidence_index = (
        _build_index(
            confidence
        )
    )


    # ========================================================
    # REASONING
    # ========================================================

    print(
        "\n🎯 Synthesizing investment recommendations..."
    )


    recommendations = []

    previous_county = None
    county_counter = 0


    for opportunity in opportunities:

        county = _county_name(
            opportunity
        )


        county_key = _normalise_text(
            county
        )


        investment_id = (
            _investment_id(
                opportunity
            )
        )


        key = (
            county_key,
            investment_id,
        )


        constraint = (
            constraint_index.get(
                key
            )
        )


        confidence_record = (
            confidence_index.get(
                key
            )
        )


        if constraint is None:

            raise ValueError(
                "\nConstraint record not found for "
                f"{county} × {investment_id}"
            )


        if confidence_record is None:

            raise ValueError(
                "\nConfidence record not found for "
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


        recommendation = (
            build_recommendation_profile(
                opportunity=opportunity,
                constraint=constraint,
                confidence=confidence_record,
            )
        )


        recommendations.append(
            recommendation
        )


    # ========================================================
    # VALIDATION
    # ========================================================

    validate_outputs(
        recommendations=recommendations,
        opportunities=opportunities,
        constraints=constraints,
        confidence=confidence,
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print_summary(
        recommendations
    )


    # ========================================================
    # TOP RECOMMENDATIONS
    # ========================================================

    print_top_recommendations(
        recommendations,
        limit=15,
    )


    # ========================================================
    # SAMPLE COUNTY
    # ========================================================

    print_sample(
        recommendations,
        county="Turkana",
    )


    # ========================================================
    # SAVE
    # ========================================================

    save_outputs(
        recommendations
    )


    print(
        "\n=========================================="
    )

    print(
        "✅ RECOMMENDATION ENGINE COMPLETE"
    )

    print(
        "==========================================\n"
    )


    return recommendations


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    recommendations = (
        run_recommendation_engine()
    )