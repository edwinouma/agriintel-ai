# ============================================================
# AGRIINTEL
# Decision Summary
#
# File:
# src/reasoning/decision_summary.py
#
# Purpose:
# Convert AgriIntel investment recommendations into concise,
# decision-facing county and national summaries.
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
#       ↓
# Decision Summary
#       ↓
# Dashboard / API
#
# IMPORTANT:
#
# This module DOES NOT:
#
#   - create a new investment score
#   - reclassify recommendations
#   - override the Recommendation Engine
#   - treat confidence as investment attractiveness
#
# It summarizes and organizes recommendations already produced
# by recommendation_engine.py.
#
# Primary presentation hierarchy:
#
#   Prioritize
#       ↓
#   Conditional Priority
#       ↓
#   Investigate Further
#       ↓
#   Monitor
#       ↓
#   No Current Signal
#
# Within the SAME recommendation class only, confidence and
# evidence completeness may be used to organize presentation.
#
# ============================================================


from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "recommendations"
    / "kenya_investment_recommendations.json"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "decision_summaries"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


OUTPUT_JSON = (
    OUTPUT_DIR
    / "kenya_decision_summary.json"
)


OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_decision_summary.xlsx"
)


OUTPUT_COUNTY_XLSX = (
    OUTPUT_DIR
    / "kenya_county_decision_summary.xlsx"
)


# ============================================================
# CONFIGURATION
# ============================================================

COUNTRY = "Kenya"
ISO3 = "KEN"

DECISION_SUMMARY_VERSION = "0.1.0"

EXPECTED_COUNTIES = 47
EXPECTED_INVESTMENT_FAMILIES = 10

EXPECTED_RECORDS = (
    EXPECTED_COUNTIES
    * EXPECTED_INVESTMENT_FAMILIES
)


# ============================================================
# RECOMMENDATION HIERARCHY
# ============================================================
#
# These values mirror recommendation_engine.py.
#
# They are used ONLY for presentation.
#
# They are NOT an investment score.
# ============================================================

RECOMMENDATION_ORDER = {

    "prioritize":
        1,

    "conditional_priority":
        2,

    "investigate_further":
        3,

    "monitor":
        4,

    "no_current_signal":
        5,
}


RECOMMENDATION_LABELS = {

    "prioritize":
        "Prioritize",

    "conditional_priority":
        "Conditional Priority",

    "investigate_further":
        "Investigate Further",

    "monitor":
        "Monitor",

    "no_current_signal":
        "No Current Signal",
}


ACTIVE_DECISION_CLASSES = {

    "prioritize",
    "conditional_priority",
    "investigate_further",
    "monitor",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def _safe_list(
    value: Any,
) -> List[Any]:
    """
    Convert a value into a list.
    """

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
        return list(
            value
        )

    if isinstance(
        value,
        set,
    ):
        return list(
            value
        )

    return [
        value
    ]


def _unique(
    values: Iterable[Any],
) -> List[Any]:
    """
    Preserve unique values while retaining order.
    """

    output = []
    seen = set()

    for value in values:

        if value is None:
            continue

        marker = str(
            value
        ).strip()

        if not marker:
            continue

        if marker in seen:
            continue

        seen.add(
            marker
        )

        output.append(
            value
        )

    return output


def _safe_float(
    value: Any,
    default: float = 0.0,
) -> float:
    """
    Safely convert value to float.
    """

    try:

        if value is None:
            return default

        if pd.isna(
            value
        ):
            return default

        return float(
            value
        )

    except (
        TypeError,
        ValueError,
    ):

        return default


def _humanise(
    value: Any,
) -> str:
    """
    Convert machine-readable labels to human-readable text.
    """

    if value is None:
        return ""

    text = str(
        value
    ).strip()

    text = text.replace(
        "_",
        " ",
    )

    return text.title()


def _join_text(
    values: Any,
    separator: str = " | ",
) -> str:
    """
    Flatten a list into a display-friendly string.
    """

    values = _safe_list(
        values
    )

    cleaned = []

    for value in values:

        if value is None:
            continue

        if isinstance(
            value,
            dict,
        ):

            text = (
                value.get(
                    "relationship_title"
                )
                or value.get(
                    "title"
                )
                or value.get(
                    "constraint_title"
                )
                or value.get(
                    "constraint_name"
                )
                or value.get(
                    "name"
                )
                or value.get(
                    "evidence"
                )
                or str(
                    value
                )
            )

        else:

            text = str(
                value
            )

        text = text.strip()

        if text:
            cleaned.append(
                text
            )

    return separator.join(
        str(item)
        for item in _unique(
            cleaned
        )
    )


# ============================================================
# LOAD RECOMMENDATIONS
# ============================================================

def load_recommendations(
    path: Path = INPUT_FILE,
) -> List[Dict[str, Any]]:
    """
    Load Recommendation Engine output.
    """

    if not path.exists():

        raise FileNotFoundError(
            "\nRecommendation file not found:\n"
            f"{path}\n\n"
            "Run recommendation_engine.py first."
        )


    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        payload = json.load(
            file
        )


    # --------------------------------------------------------
    # Support either:
    #
    # 1. direct list
    # 2. wrapped JSON dictionary
    # --------------------------------------------------------

    if isinstance(
        payload,
        list,
    ):

        records = payload


    elif isinstance(
        payload,
        dict,
    ):

        candidate_keys = [

            "recommendations",

            "records",

            "data",

            "results",
        ]


        records = None


        for key in candidate_keys:

            value = payload.get(
                key
            )

            if isinstance(
                value,
                list,
            ):

                records = value
                break


        if records is None:

            raise ValueError(
                "\nCould not locate recommendation records "
                "inside recommendation JSON.\n"
            )


    else:

        raise ValueError(
            "\nUnexpected recommendation JSON structure.\n"
        )


    records = [
        record
        for record in records
        if isinstance(
            record,
            dict,
        )
    ]


    if not records:

        raise ValueError(
            "\nRecommendation file contains no usable records.\n"
        )


    return records


# ============================================================
# VALIDATE INPUT
# ============================================================

def validate_recommendations(
    records: List[Dict[str, Any]],
) -> None:
    """
    Validate fields required by the Decision Summary.
    """

    required_fields = {

        "adm1_name",
        "investment_id",
        "investment_name",
        "recommendation",
        "recommendation_label",
        "confidence_class",
        "confidence_pct",
        "evidence_completeness_score",
        "next_action",
        "recommendation_narrative",
    }


    observed_fields = set()

    for record in records:

        observed_fields.update(
            record.keys()
        )


    missing_fields = (
        required_fields
        - observed_fields
    )


    if missing_fields:

        raise ValueError(
            "\nRecommendation input is missing required fields:\n"
            + "\n".join(
                f"   - {field}"
                for field
                in sorted(
                    missing_fields
                )
            )
        )


    unknown_recommendations = sorted(
        {
            str(
                record.get(
                    "recommendation"
                )
            )
            for record in records
            if record.get(
                "recommendation"
            )
            not in RECOMMENDATION_ORDER
        }
    )


    if unknown_recommendations:

        raise ValueError(
            "\nUnknown recommendation classes detected:\n"
            + "\n".join(
                f"   - {value}"
                for value
                in unknown_recommendations
            )
        )


# ============================================================
# SORT RECOMMENDATIONS
# ============================================================

def sort_recommendations(
    records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Organize recommendations for presentation.

    IMPORTANT:

    recommendation_order is the primary hierarchy.

    Confidence and completeness are used only to organize
    records WITHIN the same recommendation class.

    Therefore this function does not construct a composite
    investment score.
    """

    def sort_key(
        record: Dict[str, Any],
    ):

        recommendation = (
            record.get(
                "recommendation"
            )
        )


        order = RECOMMENDATION_ORDER.get(
            recommendation,
            999,
        )


        confidence = _safe_float(
            record.get(
                "confidence_pct"
            )
        )


        completeness = _safe_float(
            record.get(
                "evidence_completeness_score"
            )
        )


        investment_name = str(
            record.get(
                "investment_name",
                "",
            )
        )


        return (

            order,

            -confidence,

            -completeness,

            investment_name,
        )


    return sorted(
        records,
        key=sort_key,
    )


# ============================================================
# EXTRACT CONSTRAINT NAMES
# ============================================================

def extract_constraint_names(
    record: Dict[str, Any],
) -> List[str]:
    """
    Extract readable constraint names.
    """

    constraints = _safe_list(
        record.get(
            "constraints"
        )
    )


    output = []


    for constraint in constraints:

        if isinstance(
            constraint,
            dict,
        ):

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


        else:

            name = str(
                constraint
            )


        if name:

            output.append(
                str(
                    name
                )
            )


    return _unique(
        output
    )


# ============================================================
# BUILD DECISION ITEM
# ============================================================

def build_decision_item(
    record: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Convert one Recommendation Engine record into a compact
    decision-facing investment item.

    No recommendation logic is changed here.
    """

    recommendation = (
        record.get(
            "recommendation"
        )
    )


    recommendation_label = (
        record.get(
            "recommendation_label"
        )

        or RECOMMENDATION_LABELS.get(
            recommendation,
            _humanise(
                recommendation
            ),
        )
    )


    missing_evidence = _unique(

        _safe_list(
            record.get(
                "missing_evidence"
            )
        )
    )


    missing_evidence_labels = _unique(

        _safe_list(
            record.get(
                "missing_evidence_labels"
            )
        )
    )


    if not missing_evidence_labels:

        missing_evidence_labels = [
            _humanise(
                item
            )
            for item
            in missing_evidence
        ]


    constraint_names = (
        extract_constraint_names(
            record
        )
    )


    return {

        "investment_id":
            record.get(
                "investment_id"
            ),

        "investment_name":
            record.get(
                "investment_name"
            ),

        "recommendation":
            recommendation,

        "recommendation_label":
            recommendation_label,

        "recommendation_order":
            RECOMMENDATION_ORDER.get(
                recommendation,
                record.get(
                    "recommendation_order"
                ),
            ),

        "opportunity_status":
            record.get(
                "opportunity_status"
            ),

        "confidence_class":
            record.get(
                "confidence_class"
            ),

        "confidence_score":
            record.get(
                "confidence_score"
            ),

        "confidence_pct":
            record.get(
                "confidence_pct"
            ),

        "evidence_completeness_score":
            record.get(
                "evidence_completeness_score"
            ),

        "constraint_status":
            record.get(
                "constraint_status"
            ),

        "highest_constraint_severity":
            record.get(
                "highest_constraint_severity"
            ),

        "constraint_count":
            len(
                _safe_list(
                    record.get(
                        "constraints"
                    )
                )
            ),

        "constraint_names":
            constraint_names,

        "recommendation_reasons":
            _safe_list(
                record.get(
                    "recommendation_reasons"
                )
            ),

        "next_action":
            record.get(
                "next_action"
            ),

        "recommendation_narrative":
            record.get(
                "recommendation_narrative"
            ),

        "supporting_relationships":
            _safe_list(
                record.get(
                    "supporting_relationships"
                )
            ),

        "supporting_evidence":
            _safe_list(
                record.get(
                    "supporting_evidence"
                )
            ),

        "constraints":
            _safe_list(
                record.get(
                    "constraints"
                )
            ),

        "missing_evidence":
            missing_evidence,

        "missing_evidence_labels":
            missing_evidence_labels,
    }


# ============================================================
# BUILD COUNTY HEADLINE
# ============================================================

def build_county_headline(
    county: str,
    sorted_records: List[Dict[str, Any]],
) -> str:
    """
    Produce a short decision-facing county headline.

    The headline describes recommendation classes only.
    """

    counts = Counter(
        record.get(
            "recommendation"
        )
        for record
        in sorted_records
    )


    prioritize = counts.get(
        "prioritize",
        0,
    )

    conditional = counts.get(
        "conditional_priority",
        0,
    )

    investigate = counts.get(
        "investigate_further",
        0,
    )

    monitor = counts.get(
        "monitor",
        0,
    )


    if prioritize > 0:

        headline = (
            f"{county} has {prioritize} investment "
            f"{'family' if prioritize == 1 else 'families'} "
            "recommended for prioritization"
        )


        if conditional > 0:

            headline += (
                f" and {conditional} conditional "
                f"{'priority' if conditional == 1 else 'priorities'}"
            )


        return (
            headline
            + "."
        )


    if conditional > 0:

        return (
            f"{county} currently has no unqualified priority, "
            f"but {conditional} investment "
            f"{'family is' if conditional == 1 else 'families are'} "
            "identified as conditional priorities."
        )


    if investigate > 0:

        return (
            f"{county} currently requires further assessment "
            "before investment prioritization, with "
            f"{investigate} investment "
            f"{'family' if investigate == 1 else 'families'} "
            "requiring additional investigation."
        )


    if monitor > 0:

        return (
            f"{county} currently shows emerging investment "
            "signals that should be monitored rather than "
            "immediately prioritized."
        )


    return (
        f"Current evidence does not identify an investment "
        f"family for immediate prioritization in {county}."
    )


# ============================================================
# BUILD COUNTY DECISION SUMMARY
# ============================================================

def build_county_summary(
    county: str,
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build the complete decision summary for one county.
    """

    sorted_records = (
        sort_recommendations(
            records
        )
    )


    decision_items = [
        build_decision_item(
            record
        )
        for record
        in sorted_records
    ]


    by_class = {

        recommendation: [
            item
            for item
            in decision_items
            if item[
                "recommendation"
            ]
            == recommendation
        ]

        for recommendation
        in RECOMMENDATION_ORDER
    }


    counts = {

        recommendation:
            len(
                items
            )

        for (
            recommendation,
            items,
        )
        in by_class.items()
    }


    # --------------------------------------------------------
    # Leading recommendations
    #
    # These are NOT "Top Investments".
    #
    # They are the first decision-relevant items according to
    # the Recommendation Engine's categorical hierarchy.
    # --------------------------------------------------------

    active_items = [
        item
        for item
        in decision_items
        if item[
            "recommendation"
        ]
        in ACTIVE_DECISION_CLASSES
    ]


    leading_recommendations = (
        active_items[
            :3
        ]
    )


    # --------------------------------------------------------
    # Evidence gaps across county
    # --------------------------------------------------------

    missing_evidence_labels = _unique(

        item

        for record
        in decision_items

        for item
        in record.get(
            "missing_evidence_labels",
            [],
        )
    )


    # --------------------------------------------------------
    # Constraints across county
    # --------------------------------------------------------

    observed_constraints = _unique(

        constraint

        for record
        in decision_items

        for constraint
        in record.get(
            "constraint_names",
            [],
        )
    )


    # --------------------------------------------------------
    # Next actions
    # --------------------------------------------------------

    next_actions = _unique(

        record.get(
            "next_action"
        )

        for record
        in active_items

        if record.get(
            "next_action"
        )
    )


    # --------------------------------------------------------
    # Snapshot date
    # --------------------------------------------------------

    snapshot_dates = _unique(

        record.get(
            "snapshot_date"
        )

        for record
        in records

        if record.get(
            "snapshot_date"
        )
    )


    snapshot_date = (
        snapshot_dates[0]
        if snapshot_dates
        else None
    )


    return {

        "country":
            records[0].get(
                "country",
                COUNTRY,
            ),

        "iso3":
            records[0].get(
                "iso3",
                ISO3,
            ),

        "adm1_name":
            county,

        "snapshot_date":
            snapshot_date,

        "decision_summary_version":
            DECISION_SUMMARY_VERSION,

        # ----------------------------------------------------
        # HEADLINE
        # ----------------------------------------------------

        "decision_headline":
            build_county_headline(
                county=county,
                sorted_records=sorted_records,
            ),

        # ----------------------------------------------------
        # COUNTS
        # ----------------------------------------------------

        "investment_families_assessed":
            len(
                decision_items
            ),

        "prioritize_count":
            counts[
                "prioritize"
            ],

        "conditional_priority_count":
            counts[
                "conditional_priority"
            ],

        "investigate_further_count":
            counts[
                "investigate_further"
            ],

        "monitor_count":
            counts[
                "monitor"
            ],

        "no_current_signal_count":
            counts[
                "no_current_signal"
            ],

        # ----------------------------------------------------
        # DECISION GROUPS
        # ----------------------------------------------------

        "leading_recommendations":
            leading_recommendations,

        "prioritize":
            by_class[
                "prioritize"
            ],

        "conditional_priority":
            by_class[
                "conditional_priority"
            ],

        "investigate_further":
            by_class[
                "investigate_further"
            ],

        "monitor":
            by_class[
                "monitor"
            ],

        "no_current_signal":
            by_class[
                "no_current_signal"
            ],

        # ----------------------------------------------------
        # CROSS-INVESTMENT DECISION INFORMATION
        # ----------------------------------------------------

        "observed_constraints":
            observed_constraints,

        "missing_evidence":
            missing_evidence_labels,

        "recommended_next_actions":
            next_actions,

        # ----------------------------------------------------
        # FULL ORDERED RECORDS
        # ----------------------------------------------------

        "all_investment_decisions":
            decision_items,
    }


# ============================================================
# BUILD ALL COUNTY SUMMARIES
# ============================================================

def build_county_summaries(
    records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Build summaries for all counties.
    """

    grouped = {}


    for record in records:

        county = str(
            record.get(
                "adm1_name",
                "",
            )
        ).strip()


        if not county:
            continue


        grouped.setdefault(
            county,
            [],
        ).append(
            record
        )


    summaries = []


    for county in sorted(
        grouped
    ):

        summary = (
            build_county_summary(
                county=county,
                records=grouped[
                    county
                ],
            )
        )


        summaries.append(
            summary
        )


    return summaries


# ============================================================
# NATIONAL SUMMARY
# ============================================================

def build_national_summary(
    records: List[Dict[str, Any]],
    county_summaries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build a descriptive national summary.

    IMPORTANT:

    This does not create a national investment ranking.

    It summarizes how often each investment family receives
    each Recommendation Engine classification across counties.
    """

    investment_groups = {}


    for record in records:

        investment_id = str(
            record.get(
                "investment_id",
                "",
            )
        )


        investment_groups.setdefault(
            investment_id,
            [],
        ).append(
            record
        )


    investment_summary = []


    for (
        investment_id,
        investment_records,
    ) in investment_groups.items():

        if not investment_records:
            continue


        investment_name = (
            investment_records[0].get(
                "investment_name"
            )
        )


        counts = Counter(
            record.get(
                "recommendation"
            )
            for record
            in investment_records
        )


        confidence_values = [

            _safe_float(
                record.get(
                    "confidence_pct"
                )
            )

            for record
            in investment_records

            if record.get(
                "confidence_pct"
            )
            is not None
        ]


        completeness_values = [

            _safe_float(
                record.get(
                    "evidence_completeness_score"
                )
            )

            for record
            in investment_records

            if record.get(
                "evidence_completeness_score"
            )
            is not None
        ]


        investment_summary.append(
            {

                "investment_id":
                    investment_id,

                "investment_name":
                    investment_name,

                "counties_assessed":
                    len(
                        investment_records
                    ),

                "prioritize_count":
                    counts.get(
                        "prioritize",
                        0,
                    ),

                "conditional_priority_count":
                    counts.get(
                        "conditional_priority",
                        0,
                    ),

                "investigate_further_count":
                    counts.get(
                        "investigate_further",
                        0,
                    ),

                "monitor_count":
                    counts.get(
                        "monitor",
                        0,
                    ),

                "no_current_signal_count":
                    counts.get(
                        "no_current_signal",
                        0,
                    ),

                # --------------------------------------------
                # Descriptive evidence statistics only.
                #
                # These are NOT used to construct a national
                # investment score.
                # --------------------------------------------

                "mean_confidence_pct":
                    round(
                        sum(
                            confidence_values
                        )
                        / len(
                            confidence_values
                        ),
                        1,
                    )
                    if confidence_values
                    else None,

                "mean_evidence_completeness":
                    round(
                        sum(
                            completeness_values
                        )
                        / len(
                            completeness_values
                        ),
                        4,
                    )
                    if completeness_values
                    else None,
            }
        )


    # --------------------------------------------------------
    # Presentation sorting
    #
    # First show investment families with more counties in
    # Prioritize, then Conditional Priority.
    #
    # This is descriptive prevalence of categorical decisions,
    # NOT a composite ranking score.
    # --------------------------------------------------------

    investment_summary = sorted(
        investment_summary,
        key=lambda item: (
            -item[
                "prioritize_count"
            ],
            -item[
                "conditional_priority_count"
            ],
            -item[
                "investigate_further_count"
            ],
            str(
                item.get(
                    "investment_name",
                    "",
                )
            ),
        ),
    )


    county_counts = Counter(
        record.get(
            "recommendation"
        )
        for record
        in records
    )


    counties_with_priority = sum(

        1
        for summary
        in county_summaries
        if summary[
            "prioritize_count"
        ]
        > 0
    )


    counties_with_conditional = sum(

        1
        for summary
        in county_summaries
        if summary[
            "conditional_priority_count"
        ]
        > 0
    )


    return {

        "country":
            COUNTRY,

        "iso3":
            ISO3,

        "decision_summary_version":
            DECISION_SUMMARY_VERSION,

        "counties_assessed":
            len(
                county_summaries
            ),

        "investment_families_assessed":
            len(
                investment_groups
            ),

        "recommendation_records":
            len(
                records
            ),

        "counties_with_at_least_one_priority":
            counties_with_priority,

        "counties_with_at_least_one_conditional_priority":
            counties_with_conditional,

        "recommendation_distribution": {

            "prioritize":
                county_counts.get(
                    "prioritize",
                    0,
                ),

            "conditional_priority":
                county_counts.get(
                    "conditional_priority",
                    0,
                ),

            "investigate_further":
                county_counts.get(
                    "investigate_further",
                    0,
                ),

            "monitor":
                county_counts.get(
                    "monitor",
                    0,
                ),

            "no_current_signal":
                county_counts.get(
                    "no_current_signal",
                    0,
                ),
        },

        "investment_family_summary":
            investment_summary,
    }


# ============================================================
# BUILD COMPLETE DECISION SUMMARY
# ============================================================

def build_decision_summary(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Build complete national + county decision summary.
    """

    county_summaries = (
        build_county_summaries(
            records
        )
    )


    national_summary = (
        build_national_summary(
            records=records,
            county_summaries=county_summaries,
        )
    )


    return {

        "metadata": {

            "country":
                COUNTRY,

            "iso3":
                ISO3,

            "decision_summary_version":
                DECISION_SUMMARY_VERSION,

            "source":
                "AgriIntel Recommendation Engine",

            "methodological_note":
                (
                    "Decision summaries organize categorical "
                    "recommendations produced by the AgriIntel "
                    "Recommendation Engine. They do not create "
                    "a new investment suitability score. "
                    "Confidence and evidence completeness "
                    "describe evidentiary strength and are not "
                    "interpreted as investment attractiveness."
                ),
        },

        "national_summary":
            national_summary,

        "county_summaries":
            county_summaries,
    }


# ============================================================
# FLATTEN COUNTY SUMMARY FOR EXCEL
# ============================================================

def flatten_county_summary(
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Create one compact Excel row per county.
    """

    leading = _safe_list(
        summary.get(
            "leading_recommendations"
        )
    )


    leading_names = [
        item.get(
            "investment_name"
        )
        for item
        in leading
        if isinstance(
            item,
            dict,
        )
    ]


    leading_labels = [
        (
            f"{item.get('investment_name')}: "
            f"{item.get('recommendation_label')}"
        )
        for item
        in leading
        if isinstance(
            item,
            dict,
        )
    ]


    return {

        "country":
            summary.get(
                "country"
            ),

        "iso3":
            summary.get(
                "iso3"
            ),

        "adm1_name":
            summary.get(
                "adm1_name"
            ),

        "snapshot_date":
            summary.get(
                "snapshot_date"
            ),

        "decision_headline":
            summary.get(
                "decision_headline"
            ),

        "investment_families_assessed":
            summary.get(
                "investment_families_assessed"
            ),

        "prioritize_count":
            summary.get(
                "prioritize_count"
            ),

        "conditional_priority_count":
            summary.get(
                "conditional_priority_count"
            ),

        "investigate_further_count":
            summary.get(
                "investigate_further_count"
            ),

        "monitor_count":
            summary.get(
                "monitor_count"
            ),

        "no_current_signal_count":
            summary.get(
                "no_current_signal_count"
            ),

        "leading_recommendations":
            " | ".join(
                str(item)
                for item
                in leading_names
                if item
            ),

        "leading_recommendation_classes":
            " | ".join(
                leading_labels
            ),

        "observed_constraints":
            _join_text(
                summary.get(
                    "observed_constraints"
                )
            ),

        "missing_evidence":
            _join_text(
                summary.get(
                    "missing_evidence"
                )
            ),

        "recommended_next_actions":
            _join_text(
                summary.get(
                    "recommended_next_actions"
                )
            ),
    }


# ============================================================
# BUILD INVESTMENT-LEVEL EXCEL TABLE
# ============================================================

def build_investment_decision_table(
    county_summaries: List[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Build dashboard-friendly county × investment table.
    """

    rows = []


    for summary in county_summaries:

        county = summary.get(
            "adm1_name"
        )


        snapshot_date = summary.get(
            "snapshot_date"
        )


        for item in summary.get(
            "all_investment_decisions",
            [],
        ):

            row = {

                "country":
                    summary.get(
                        "country"
                    ),

                "iso3":
                    summary.get(
                        "iso3"
                    ),

                "adm1_name":
                    county,

                "snapshot_date":
                    snapshot_date,

                "investment_id":
                    item.get(
                        "investment_id"
                    ),

                "investment_name":
                    item.get(
                        "investment_name"
                    ),

                "recommendation":
                    item.get(
                        "recommendation"
                    ),

                "recommendation_label":
                    item.get(
                        "recommendation_label"
                    ),

                "recommendation_order":
                    item.get(
                        "recommendation_order"
                    ),

                "opportunity_status":
                    item.get(
                        "opportunity_status"
                    ),

                "confidence_class":
                    item.get(
                        "confidence_class"
                    ),

                "confidence_pct":
                    item.get(
                        "confidence_pct"
                    ),

                "evidence_completeness_score":
                    item.get(
                        "evidence_completeness_score"
                    ),

                "constraint_status":
                    item.get(
                        "constraint_status"
                    ),

                "highest_constraint_severity":
                    item.get(
                        "highest_constraint_severity"
                    ),

                "constraint_count":
                    item.get(
                        "constraint_count"
                    ),

                "constraint_names":
                    _join_text(
                        item.get(
                            "constraint_names"
                        )
                    ),

                "recommendation_reasons":
                    _join_text(
                        item.get(
                            "recommendation_reasons"
                        )
                    ),

                "next_action":
                    item.get(
                        "next_action"
                    ),

                "recommendation_narrative":
                    item.get(
                        "recommendation_narrative"
                    ),

                "supporting_relationships":
                    _join_text(
                        item.get(
                            "supporting_relationships"
                        )
                    ),

                "supporting_evidence":
                    _join_text(
                        item.get(
                            "supporting_evidence"
                        )
                    ),

                "missing_evidence":
                    _join_text(
                        item.get(
                            "missing_evidence_labels"
                        )
                    ),
            }


            rows.append(
                row
            )


    dataframe = pd.DataFrame(
        rows
    )


    if not dataframe.empty:

        dataframe = (
            dataframe
            .sort_values(
                [
                    "adm1_name",
                    "recommendation_order",
                    "confidence_pct",
                    "evidence_completeness_score",
                    "investment_name",
                ],
                ascending=[
                    True,
                    True,
                    False,
                    False,
                    True,
                ],
            )
            .reset_index(
                drop=True
            )
        )


    return dataframe


# ============================================================
# BUILD NATIONAL INVESTMENT TABLE
# ============================================================

def build_national_investment_table(
    national_summary: Dict[str, Any],
) -> pd.DataFrame:
    """
    Convert national investment-family summary to dataframe.
    """

    return pd.DataFrame(
        national_summary.get(
            "investment_family_summary",
            [],
        )
    )


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    summary: Dict[str, Any],
) -> None:
    """
    Save JSON and Excel outputs.
    """

    county_summaries = (
        summary[
            "county_summaries"
        ]
    )


    national_summary = (
        summary[
            "national_summary"
        ]
    )


    # --------------------------------------------------------
    # JSON
    # --------------------------------------------------------

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


    # --------------------------------------------------------
    # County summary table
    # --------------------------------------------------------

    county_rows = [
        flatten_county_summary(
            county
        )
        for county
        in county_summaries
    ]


    county_df = pd.DataFrame(
        county_rows
    )


    county_df.to_excel(
        OUTPUT_COUNTY_XLSX,
        index=False,
    )


    # --------------------------------------------------------
    # Detailed decision workbook
    # --------------------------------------------------------

    investment_df = (
        build_investment_decision_table(
            county_summaries
        )
    )


    national_df = (
        build_national_investment_table(
            national_summary
        )
    )


    with pd.ExcelWriter(
        OUTPUT_XLSX,
        engine="openpyxl",
    ) as writer:

        county_df.to_excel(
            writer,
            sheet_name="County Summary",
            index=False,
        )


        investment_df.to_excel(
            writer,
            sheet_name="Investment Decisions",
            index=False,
        )


        national_df.to_excel(
            writer,
            sheet_name="National Investment View",
            index=False,
        )


        distribution_df = pd.DataFrame(
            [
                {
                    "recommendation":
                        recommendation,

                    "count":
                        count,
                }
                for (
                    recommendation,
                    count,
                )
                in national_summary[
                    "recommendation_distribution"
                ].items()
            ]
        )


        distribution_df.to_excel(
            writer,
            sheet_name="Recommendation Distribution",
            index=False,
        )


# ============================================================
# VALIDATE OUTPUT
# ============================================================

def validate_output(
    records: List[Dict[str, Any]],
    summary: Dict[str, Any],
) -> None:
    """
    Validate Decision Summary output.
    """

    county_summaries = (
        summary.get(
            "county_summaries",
            [],
        )
    )


    print(
        "\n=========================================="
    )

    print(
        "DECISION SUMMARY VALIDATION"
    )

    print(
        "=========================================="
    )


    print(
        f"Recommendation records: "
        f"{len(records):,}"
    )


    print(
        f"County summaries: "
        f"{len(county_summaries):,}"
    )


    unique_counties = {
        record.get(
            "adm1_name"
        )
        for record
        in records
        if record.get(
            "adm1_name"
        )
    }


    unique_investments = {
        record.get(
            "investment_id"
        )
        for record
        in records
        if record.get(
            "investment_id"
        )
    }


    print(
        f"ADM1 units: "
        f"{len(unique_counties):,}"
    )


    print(
        f"Investment families: "
        f"{len(unique_investments):,}"
    )


    print(
        f"Expected recommendation records: "
        f"{EXPECTED_RECORDS:,}"
    )


    # --------------------------------------------------------
    # Duplicate county × investment records
    # --------------------------------------------------------

    keys = [

        (
            record.get(
                "adm1_name"
            ),
            record.get(
                "investment_id"
            ),
        )

        for record
        in records
    ]


    duplicate_count = (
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
        f"Duplicate county × investment records: "
        f"{duplicate_count:,}"
    )


    # --------------------------------------------------------
    # Recommendation distribution
    # --------------------------------------------------------

    distribution = Counter(
        record.get(
            "recommendation"
        )
        for record
        in records
    )


    print(
        "\nRecommendation distribution:"
    )


    for recommendation in RECOMMENDATION_ORDER:

        print(
            f"   "
            f"{RECOMMENDATION_LABELS[recommendation]:<24}"
            f"{distribution.get(recommendation, 0):>5}"
        )


    # --------------------------------------------------------
    # County completeness
    # --------------------------------------------------------

    incomplete_counties = []


    for county_summary in county_summaries:

        count = county_summary.get(
            "investment_families_assessed",
            0,
        )


        if (
            count
            != EXPECTED_INVESTMENT_FAMILIES
        ):

            incomplete_counties.append(
                (
                    county_summary.get(
                        "adm1_name"
                    ),
                    count,
                )
            )


    if incomplete_counties:

        print(
            "\n⚠ Counties with unexpected investment-family counts:"
        )


        for (
            county,
            count,
        ) in incomplete_counties:

            print(
                f"   {county}: {count}"
            )


    else:

        print(
            "\n✓ All counties contain the expected "
            "investment-family records"
        )


    # --------------------------------------------------------
    # Final structural checks
    # --------------------------------------------------------

    errors = []


    if duplicate_count > 0:

        errors.append(
            "Duplicate county × investment records detected."
        )


    if (
        len(
            unique_counties
        )
        != EXPECTED_COUNTIES
    ):

        errors.append(
            f"Expected {EXPECTED_COUNTIES} counties but found "
            f"{len(unique_counties)}."
        )


    if (
        len(
            unique_investments
        )
        != EXPECTED_INVESTMENT_FAMILIES
    ):

        errors.append(
            f"Expected {EXPECTED_INVESTMENT_FAMILIES} "
            f"investment families but found "
            f"{len(unique_investments)}."
        )


    if (
        len(
            records
        )
        != EXPECTED_RECORDS
    ):

        errors.append(
            f"Expected {EXPECTED_RECORDS} recommendation "
            f"records but found {len(records)}."
        )


    if incomplete_counties:

        errors.append(
            "One or more counties have incomplete "
            "investment-family coverage."
        )


    if errors:

        print(
            "\n⚠ DECISION SUMMARY VALIDATION WARNINGS"
        )


        for error in errors:

            print(
                f"   • {error}"
            )


    else:

        print(
            "\n✓ Decision summary structure valid"
        )

        print(
            "✓ No duplicate county × investment records"
        )

        print(
            "✓ Expected county coverage confirmed"
        )

        print(
            "✓ Expected investment-family coverage confirmed"
        )


# ============================================================
# PRINT SAMPLE COUNTY
# ============================================================

def print_sample_county(
    summary: Dict[str, Any],
    preferred_county: str = "Turkana",
) -> None:
    """
    Print one sample county summary for inspection.
    """

    county_summaries = (
        summary.get(
            "county_summaries",
            [],
        )
    )


    if not county_summaries:
        return


    sample = next(
        (
            item
            for item
            in county_summaries
            if str(
                item.get(
                    "adm1_name",
                    "",
                )
            ).lower()
            == preferred_county.lower()
        ),
        county_summaries[0],
    )


    print(
        "\n=========================================="
    )

    print(
        f"SAMPLE DECISION SUMMARY — "
        f"{str(sample.get('adm1_name')).upper()}"
    )

    print(
        "=========================================="
    )


    print(
        f"\n{sample.get('decision_headline')}"
    )


    print(
        "\nLeading recommendations:"
    )


    leading = sample.get(
        "leading_recommendations",
        [],
    )


    if not leading:

        print(
            "   None"
        )


    for index, item in enumerate(
        leading,
        start=1,
    ):

        print(
            f"\n   {index}. "
            f"{item.get('investment_name')}"
        )

        print(
            f"      Recommendation: "
            f"{item.get('recommendation_label')}"
        )

        print(
            f"      Confidence: "
            f"{item.get('confidence_pct')}%"
        )

        print(
            f"      Next action: "
            f"{item.get('next_action')}"
        )


    print(
        "\nObserved constraints:"
    )


    constraints = sample.get(
        "observed_constraints",
        [],
    )


    if constraints:

        for item in constraints:

            print(
                f"   • {item}"
            )

    else:

        print(
            "   None recorded"
        )


    print(
        "\nMissing evidence:"
    )


    missing = sample.get(
        "missing_evidence",
        [],
    )


    if missing:

        for item in missing:

            print(
                f"   • {item}"
            )

    else:

        print(
            "   None recorded"
        )


# ============================================================
# RUN DECISION SUMMARY
# ============================================================

def run_decision_summary(
    input_file: Path = INPUT_FILE,
) -> Dict[str, Any]:
    """
    Execute the complete Decision Summary pipeline.
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL DECISION SUMMARY"
    )

    print(
        "=========================================="
    )


    print(
        f"Input: {input_file}"
    )


    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    records = (
        load_recommendations(
            input_file
        )
    )


    print(
        f"Recommendation records loaded: "
        f"{len(records):,}"
    )


    # --------------------------------------------------------
    # Validate source
    # --------------------------------------------------------

    validate_recommendations(
        records
    )


    print(
        "✓ Recommendation input structure valid"
    )


    # --------------------------------------------------------
    # Build
    # --------------------------------------------------------

    summary = (
        build_decision_summary(
            records
        )
    )


    print(
        "✓ County decision summaries built"
    )

    print(
        "✓ National decision summary built"
    )


    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_output(
        records=records,
        summary=summary,
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_outputs(
        summary
    )


    print(
        "\n=========================================="
    )

    print(
        "OUTPUTS"
    )

    print(
        "=========================================="
    )


    print(
        f"JSON:\n   {OUTPUT_JSON}"
    )


    print(
        f"\nCounty summary:\n   "
        f"{OUTPUT_COUNTY_XLSX}"
    )


    print(
        f"\nDecision workbook:\n   "
        f"{OUTPUT_XLSX}"
    )


    # --------------------------------------------------------
    # Sample
    # --------------------------------------------------------

    print_sample_county(
        summary
    )


    print(
        "\n=========================================="
    )

    print(
        "✅ DECISION SUMMARY COMPLETE"
    )

    print(
        "=========================================="
    )


    return summary


# ============================================================
# RUN DIRECTLY
# ============================================================

if __name__ == "__main__":

    run_decision_summary()