"""
AgriIntel AI
============
Opportunity Matcher

File:
    src/reasoning/opportunity_matcher.py

Purpose
-------
Translate interpreted county evidence into transparent agricultural
investment opportunity hypotheses.

The matcher sits between:

    Evidence Interpreter
            ↓
    Opportunity Matcher
            ↓
    Constraint Engine
            ↓
    Confidence Engine
            ↓
    Recommendation Engine

The matcher DOES NOT make final investment recommendations.

Instead, it:

1. Reads interpreted county evidence produced by evidence_interpreter.py.
2. Evaluates knowledge relationships defined in knowledge_base.py.
3. Maps supported relationships to investment families defined in
   investment_ontology.py.
4. Preserves the evidence trail explaining why an investment family
   was matched.
5. Records missing evidence that prevents stronger conclusions.
6. Records qualifying or counter-evidence.
7. Produces transparent opportunity hypotheses.

Design principle
----------------
AgriIntel must not become a hand-coded weighted scoring system.

Therefore this module DOES NOT use rules such as:

    irrigation_score += 5

or:

    if rainfall_zscore < -1:
        recommend_irrigation()

Instead, reasoning follows:

    observed evidence
        → interpreted evidence state
        → knowledge relationship
        → investment relevance
        → opportunity hypothesis

Final recommendations are produced later by recommendation_engine.py.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DATA_DIR = PROJECT_ROOT / "data"

EVIDENCE_DIR = DATA_DIR / "processed" / "evidence"
OUTPUT_DIR = DATA_DIR / "processed" / "opportunities"

DEFAULT_PROFILE_FILE = (
    EVIDENCE_DIR
    / "kenya_current_evidence_profiles.json"
)

DEFAULT_OUTPUT_XLSX = (
    OUTPUT_DIR
    / "kenya_investment_opportunities.xlsx"
)

DEFAULT_OUTPUT_LONG_XLSX = (
    OUTPUT_DIR
    / "kenya_investment_opportunities_long.xlsx"
)

DEFAULT_OUTPUT_JSON = (
    OUTPUT_DIR
    / "kenya_investment_opportunities.json"
)


# ============================================================
# KNOWLEDGE IMPORTS
# ============================================================

try:
    from src.knowledge import knowledge_base as kb_module
except ImportError:
    kb_module = None

try:
    from src.knowledge import investment_ontology as ontology_module
except ImportError:
    ontology_module = None


# ============================================================
# GENERAL HELPERS
# ============================================================

def _normalise_text(value: Any) -> str:
    """
    Convert a value into a lower-case underscore-separated string.
    """

    if value is None:
        return ""

    text = str(value).strip().lower()

    for char in [
        " ",
        "-",
        "/",
        "\\",
        "(",
        ")",
        ",",
        ":",
        ";",
        ".",
    ]:
        text = text.replace(char, "_")

    while "__" in text:
        text = text.replace("__", "_")

    return text.strip("_")


def _safe_list(value: Any) -> List[Any]:
    """
    Convert a value into a list.
    """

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
    """
    Preserve order while removing duplicates.
    """

    seen = set()
    output = []

    for value in values:
        marker = str(value)

        if marker not in seen:
            seen.add(marker)
            output.append(value)

    return output


def _first_present(
    mapping: Dict[str, Any],
    keys: Iterable[str],
    default: Any = None,
) -> Any:
    """
    Return the first existing non-null value among possible keys.
    """

    for key in keys:
        if key in mapping:
            value = mapping[key]

            if value is not None:
                return value

    return default


def _extract_mapping_from_module(
    module: Any,
    candidate_names: Iterable[str],
) -> Optional[Dict[str, Any]]:
    """
    Discover a dictionary exposed by a module.

    This allows the reasoning layer to tolerate small naming differences
    while the AgriIntel knowledge architecture is still evolving.
    """

    if module is None:
        return None

    for name in candidate_names:
        value = getattr(module, name, None)

        if isinstance(value, dict) and value:
            return value

    return None


def _extract_sequence_from_module(
    module: Any,
    candidate_names: Iterable[str],
) -> Optional[List[Any]]:
    """
    Discover a list/tuple exposed by a module.
    """

    if module is None:
        return None

    for name in candidate_names:
        value = getattr(module, name, None)

        if isinstance(value, (list, tuple)) and value:
            return list(value)

    return None


# ============================================================
# LOAD INVESTMENT ONTOLOGY
# ============================================================

def load_investment_families() -> Dict[str, Dict[str, Any]]:
    """
    Load investment families from investment_ontology.py.

    The ontology may currently expose its data using slightly different
    variable names, so several sensible names are checked.
    """

    candidate_dict_names = [
        "INVESTMENT_FAMILIES",
        "investment_families",
        "INVESTMENT_ONTOLOGY",
        "investment_ontology",
        "ONTOLOGY",
    ]

    mapping = _extract_mapping_from_module(
        ontology_module,
        candidate_dict_names,
    )

    if mapping is not None:
        return _normalise_investment_family_mapping(mapping)

    candidate_list_names = [
        "INVESTMENTS",
        "investments",
        "INVESTMENT_FAMILY_LIST",
    ]

    sequence = _extract_sequence_from_module(
        ontology_module,
        candidate_list_names,
    )

    if sequence is not None:
        mapping = {}

        for item in sequence:

            if not isinstance(item, dict):
                continue

            investment_id = _first_present(
                item,
                [
                    "id",
                    "investment_id",
                    "family_id",
                    "key",
                ],
            )

            if investment_id is None:
                continue

            mapping[str(investment_id)] = item

        if mapping:
            return _normalise_investment_family_mapping(mapping)

    raise RuntimeError(
        "\nCould not discover the investment-family dictionary in "
        "src/knowledge/investment_ontology.py.\n\n"
        "Expected one of the following module variables:\n"
        "   INVESTMENT_FAMILIES\n"
        "   investment_families\n"
        "   INVESTMENT_ONTOLOGY\n"
        "   investment_ontology\n"
    )


def _normalise_investment_family_mapping(
    mapping: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """
    Convert ontology records to a predictable internal representation.
    """

    output = {}

    for key, value in mapping.items():

        if isinstance(value, str):
            value = {
                "name": value,
            }

        if not isinstance(value, dict):
            continue

        record = deepcopy(value)

        investment_id = str(
            _first_present(
                record,
                [
                    "id",
                    "investment_id",
                    "family_id",
                ],
                default=key,
            )
        )

        name = _first_present(
            record,
            [
                "name",
                "label",
                "title",
                "investment_family",
            ],
            default=investment_id.replace("_", " ").title(),
        )

        record["_investment_id"] = investment_id
        record["_investment_name"] = str(name)

        output[investment_id] = record

    return output


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def load_knowledge_relationships() -> List[Dict[str, Any]]:
    """
    Load knowledge relationships from knowledge_base.py.
    """

    candidate_dict_names = [
        "KNOWLEDGE_BASE",
        "knowledge_base",
        "KNOWLEDGE_RELATIONSHIPS",
        "knowledge_relationships",
        "RELATIONSHIPS",
    ]

    mapping = _extract_mapping_from_module(
        kb_module,
        candidate_dict_names,
    )

    relationships = []

    if mapping is not None:

        for relationship_id, value in mapping.items():

            if not isinstance(value, dict):
                continue

            record = deepcopy(value)

            record.setdefault(
                "id",
                relationship_id,
            )

            relationships.append(record)

    if not relationships:

        candidate_list_names = [
            "KNOWLEDGE_BASE",
            "knowledge_base",
            "KNOWLEDGE_RELATIONSHIPS",
            "knowledge_relationships",
            "RELATIONSHIPS",
        ]

        sequence = _extract_sequence_from_module(
            kb_module,
            candidate_list_names,
        )

        if sequence is not None:

            for item in sequence:

                if isinstance(item, dict):
                    relationships.append(
                        deepcopy(item)
                    )

    if not relationships:
        raise RuntimeError(
            "\nCould not discover knowledge relationships in "
            "src/knowledge/knowledge_base.py.\n\n"
            "Expected a dictionary or list named something like:\n"
            "   KNOWLEDGE_BASE\n"
            "   KNOWLEDGE_RELATIONSHIPS\n"
            "   knowledge_relationships\n"
        )

    return [
        _normalise_relationship(record)
        for record in relationships
    ]


def _normalise_relationship(
    record: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Convert a KB relationship into a predictable internal structure.
    """

    relationship_id = _first_present(
        record,
        [
            "id",
            "relationship_id",
            "knowledge_id",
            "rule_id",
        ],
    )

    title = _first_present(
        record,
        [
            "name",
            "title",
            "label",
            "relationship_name",
        ],
        default=relationship_id,
    )

    relationship_type = _first_present(
        record,
        [
            "relationship_type",
            "type",
            "relation",
        ],
        default="conditional",
    )

    strength = _first_present(
        record,
        [
            "strength",
            "knowledge_strength",
            "evidence_strength",
        ],
        default="moderate",
    )

    investments = _first_present(
        record,
        [
            "investments",
            "investment_families",
            "investment_ids",
            "relevant_investments",
            "supports_investments",
        ],
        default=[],
    )

    trigger = _first_present(
        record,
        [
            "trigger",
            "triggers",
            "required_states",
            "evidence_states",
            "conditions",
            "state_conditions",
            "when",
        ],
        default={},
    )

    missing_evidence = _first_present(
        record,
        [
            "required_confirmation",
            "missing_evidence",
            "evidence_gaps",
            "missing_dimensions",
            "critical_gaps",
        ],
        default=[],
    )

    description = _first_present(
        record,
        [
            "description",
            "interpretation",
            "rationale",
            "statement",
        ],
        default="",
    )

    output = deepcopy(record)

    output["_relationship_id"] = str(
        relationship_id
        if relationship_id is not None
        else "unknown_relationship"
    )

    output["_title"] = str(title)

    output["_relationship_type"] = _normalise_text(
        relationship_type
    )

    output["_strength"] = _normalise_text(strength)

    output["_investments"] = [
        str(item)
        for item in _safe_list(investments)
    ]

    output["_trigger"] = trigger

    output["_missing_evidence"] = [
        str(item)
        for item in _safe_list(missing_evidence)
    ]

    output["_description"] = str(description)

    return output


# ============================================================
# LOAD EVIDENCE PROFILES
# ============================================================

def load_evidence_profiles(
    profile_file: Path = DEFAULT_PROFILE_FILE,
) -> List[Dict[str, Any]]:
    """
    Load interpreted evidence profiles.
    """

    profile_file = Path(profile_file)

    if not profile_file.exists():
        raise FileNotFoundError(
            f"\nEvidence profile file not found:\n"
            f"{profile_file}\n\n"
            "Run:\n"
            "   python src/reasoning/evidence_interpreter.py\n"
            "first."
        )

    with open(
        profile_file,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if isinstance(data, list):
        profiles = data

    elif isinstance(data, dict):

        for key in [
            "profiles",
            "county_profiles",
            "evidence_profiles",
            "records",
            "data",
        ]:

            if (
                key in data
                and isinstance(data[key], list)
            ):
                profiles = data[key]
                break

        else:

            # Some JSON structures may use county names as keys.
            if all(
                isinstance(value, dict)
                for value in data.values()
            ):
                profiles = []

                for county, profile in data.items():

                    record = deepcopy(profile)

                    record.setdefault(
                        "adm1_name",
                        county,
                    )

                    profiles.append(record)

            else:
                raise ValueError(
                    "Unsupported evidence-profile JSON structure."
                )

    else:
        raise ValueError(
            "Evidence-profile JSON must contain a list or dictionary."
        )

    if not profiles:
        raise ValueError(
            "Evidence-profile JSON contains no county profiles."
        )

    return profiles


# ============================================================
# PROFILE INTERPRETATION
# ============================================================

DIMENSION_ALIASES = {
    "climate_water": [
        "climate_water",
        "climate_and_water",
    ],
    "vegetation_productivity": [
        "vegetation_productivity",
        "vegetation_and_productivity",
    ],
    "soil_land": [
        "soil_land",
        "soil_and_land_resources",
    ],
    "market_access": [
        "market_access",
    ],
    "transport_connectivity": [
        "transport_connectivity",
        "transport_and_connectivity",
    ],
    "security": [
        "security",
        "security_conflict",
        "security_and_conflict",
    ],
    "population_demand": [
        "population_demand",
        "population_and_demand",
    ],
    "production_system": [
        "production_system",
        "agricultural_production_system",
    ],
    "water_resources": [
        "water_resources",
    ],
    "value_chain": [
        "value_chain",
        "value_chain_commercial_activity",
    ],
    "energy": [
        "energy",
        "energy_access",
    ],
    "institutions_services": [
        "institutions_services",
        "institutions_agricultural_services",
    ],
    "environmental_social_safeguards": [
        "environmental_social_safeguards",
    ],
}


def extract_county_name(
    profile: Dict[str, Any],
) -> str:
    """
    Discover county name from profile.
    """

    value = _first_present(
        profile,
        [
            "adm1_name",
            "county",
            "county_name",
            "admin1",
            "name",
        ],
    )

    if value is None:
        return "Unknown"

    return str(value)


def extract_snapshot_date(
    profile: Dict[str, Any],
) -> Optional[str]:
    """
    Discover evidence snapshot date.
    """

    value = _first_present(
        profile,
        [
            "snapshot_date",
            "date",
            "evidence_date",
            "reference_date",
        ],
    )

    if value is None:
        return None

    return str(value)


def extract_dimension_states(
    profile: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Extract ontology evidence states from a county profile.
    """

    states = {}

    possible_containers = [
        profile,
    ]

    for container_name in [
        "dimensions",
        "evidence_dimensions",
        "states",
        "interpreted_evidence",
        "evidence_states",
    ]:

        value = profile.get(container_name)

        if isinstance(value, dict):
            possible_containers.append(value)

    for canonical_dimension, aliases in DIMENSION_ALIASES.items():

        found = None

        for container in possible_containers:

            for alias in aliases:

                if alias in container:
                    found = container[alias]
                    break

            if found is not None:
                break

        if isinstance(found, dict):

            state = _first_present(
                found,
                [
                    "state",
                    "status",
                    "interpretation",
                    "value",
                ],
            )

            if state is not None:
                states[canonical_dimension] = state

        elif found is not None:
            states[canonical_dimension] = found

    return states


def extract_cross_dimensional_states(
    profile: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Extract cross-dimensional evidence produced by evidence_interpreter.py.
    """

    output = {}

    containers = [profile]

    for key in [
        "cross_dimensional",
        "cross_dimensional_evidence",
        "cross_dimension",
        "interactions",
    ]:

        value = profile.get(key)

        if isinstance(value, dict):
            containers.append(value)

    aliases = {
        "environmental_agreement": [
            "environmental_agreement",
            "environment_agreement",
        ],
        "market_transport_agreement": [
            "market_transport_agreement",
            "market_access_transport_agreement",
        ],
        "multiple_interacting_constraints": [
            "multiple_interacting_constraints",
            "interacting_constraints",
        ],
    }

    for canonical, keys in aliases.items():

        for container in containers:

            for key in keys:

                if key in container:
                    output[canonical] = container[key]
                    break

            if canonical in output:
                break

    return output


# ============================================================
# KNOWLEDGE RELATIONSHIP EVALUATION
# ============================================================

NEGATIVE_STATE_MARKERS = (
    "no_clear",
    "relatively_accessible",
    "relatively_high",
    "lower_relative",
    "no_evidence",
    "not_observed",
)

STRESS_STATE_MARKERS = (
    "stress",
    "constraint",
    "limited",
    "low_connectivity",
    "very_limited",
    "high_population",
    "elevated_population",
    "security_activity",
    "persistent",
    "deterioration",
)


def _state_contains(
    actual_state: Any,
    expected: Any,
) -> bool:
    """
    Flexible comparison between actual and expected evidence states.
    """

    actual = _normalise_text(actual_state)
    expected = _normalise_text(expected)

    if not actual or not expected:
        return False

    return (
        actual == expected
        or expected in actual
        or actual in expected
    )


def _format_dimension_evidence(
    dimension: str,
    actual_state: Any,
) -> str:
    """Create a concise explainability string for matched evidence."""

    labels = {
        "climate_water": "Climate/water",
        "vegetation_productivity": "Vegetation/productivity",
        "soil_land": "Soil/land",
        "market_access": "Market access",
        "transport_connectivity": "Transport connectivity",
        "security": "Security",
        "population_demand": "Population/demand",
        "production_system": "Production system",
        "water_resources": "Water resources",
        "value_chain": "Value chain",
        "energy": "Energy",
        "institutions_services": "Institutions/services",
        "environmental_social_safeguards": "Environmental/social safeguards",
    }

    return f"{labels.get(dimension, dimension)}: {actual_state}"


def _evaluate_trigger(
    trigger: Any,
    dimension_states: Dict[str, Any],
    cross_states: Dict[str, Any],
) -> Tuple[str, List[str], List[str]]:
    """
    Evaluate one KB v0.2 machine-readable trigger.

    Returns one of:
        supported
        not_supported
        not_assessable

    Evaluation is intentionally strict. Missing evidence never becomes
    supporting evidence and there is no relationship-prefix fallback.
    """

    if not isinstance(trigger, dict) or not trigger:
        return (
            "not_assessable",
            [],
            ["Machine-readable trigger is missing"],
        )

    # --------------------------------------------------------
    # Relationship explicitly unavailable with current evidence
    # --------------------------------------------------------
    if "unavailable" in trigger:

        info = trigger.get("unavailable")

        reason = (
            info.get("reason")
            if isinstance(info, dict)
            else str(info)
        )

        return (
            "not_assessable",
            [],
            [reason or "Required evidence is not yet available"],
        )

    # --------------------------------------------------------
    # Cross-dimensional state
    # --------------------------------------------------------
    if "cross_state" in trigger:

        spec = trigger.get("cross_state")

        if not isinstance(spec, dict):
            return (
                "not_assessable",
                [],
                ["Invalid cross-dimensional trigger"],
            )

        name = spec.get("name")
        expected = spec.get("equals")

        if not name or name not in cross_states:
            return (
                "not_assessable",
                [],
                [f"Cross-dimensional evidence unavailable: {name}"],
            )

        actual = cross_states.get(name)

        if actual == expected:
            return (
                "supported",
                [f"{name}: {actual}"],
                [],
            )

        return (
            "not_supported",
            [],
            [f"{name}: observed {actual}, required {expected}"],
        )

    # --------------------------------------------------------
    # ALL: every child must be supported
    # --------------------------------------------------------
    if "all" in trigger:

        children = trigger.get("all")

        if not isinstance(children, list) or not children:
            return (
                "not_assessable",
                [],
                ["Invalid 'all' trigger"],
            )

        results = [
            _evaluate_trigger(
                child,
                dimension_states,
                cross_states,
            )
            for child in children
        ]

        matched = _unique(
            item
            for _, evidence, _ in results
            for item in evidence
        )

        notes = _unique(
            item
            for _, _, child_notes in results
            for item in child_notes
        )

        statuses = [
            status
            for status, _, _ in results
        ]

        if "not_supported" in statuses:
            return (
                "not_supported",
                matched,
                notes,
            )

        if "not_assessable" in statuses:
            return (
                "not_assessable",
                matched,
                notes,
            )

        return (
            "supported",
            matched,
            notes,
        )

    # --------------------------------------------------------
    # ANY: at least one child must be supported
    # --------------------------------------------------------
    if "any" in trigger:

        children = trigger.get("any")

        if not isinstance(children, list) or not children:
            return (
                "not_assessable",
                [],
                ["Invalid 'any' trigger"],
            )

        results = [
            _evaluate_trigger(
                child,
                dimension_states,
                cross_states,
            )
            for child in children
        ]

        supported = [
            result
            for result in results
            if result[0] == "supported"
        ]

        if supported:

            matched = _unique(
                item
                for _, evidence, _ in supported
                for item in evidence
            )

            return (
                "supported",
                matched,
                [],
            )

        statuses = [
            status
            for status, _, _ in results
        ]

        notes = _unique(
            item
            for _, _, child_notes in results
            for item in child_notes
        )

        if statuses and all(
            status == "not_supported"
            for status in statuses
        ):
            return (
                "not_supported",
                [],
                notes,
            )

        return (
            "not_assessable",
            [],
            notes,
        )

    # --------------------------------------------------------
    # Dimension state
    # --------------------------------------------------------
    if (
        "dimension" in trigger
        and "state_in" in trigger
    ):

        dimension = _normalise_text(
            trigger.get("dimension")
        )

        expected_states = _safe_list(
            trigger.get("state_in")
        )

        actual = dimension_states.get(
            dimension
        )

        if actual is None:
            return (
                "not_assessable",
                [],
                [f"{dimension}: evidence unavailable"],
            )

        actual_norm = _normalise_text(
            actual
        )

        expected_norm = {
            _normalise_text(value)
            for value in expected_states
        }

        # Exact normalized matching is deliberate.
        if actual_norm in expected_norm:
            return (
                "supported",
                [
                    _format_dimension_evidence(
                        dimension,
                        actual,
                    )
                ],
                [],
            )

        return (
            "not_supported",
            [],
            [
                f"{dimension}: observed '{actual}', "
                f"required one of {expected_states}"
            ],
        )

    return (
        "not_assessable",
        [],
        [f"Unsupported trigger structure: {trigger}"],
    )


def evaluate_relationship(
    relationship: Dict[str, Any],
    dimension_states: Dict[str, Any],
    cross_states: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate one relationship using only its explicit KB v0.2 trigger.

    required_confirmation is retained as missing evidence for later
    confidence/recommendation reasoning. It does not make a satisfied
    trigger false.
    """

    status, matched, qualifying = (
        _evaluate_trigger(
            relationship["_trigger"],
            dimension_states,
            cross_states,
        )
    )

    return {
        "relationship_id":
            relationship["_relationship_id"],

        "relationship_title":
            relationship["_title"],

        "relationship_type":
            relationship["_relationship_type"],

        "knowledge_strength":
            relationship["_strength"],

        "status":
            status,

        "investments":
            relationship["_investments"],

        "supporting_evidence":
            matched,

        "qualifying_evidence":
            qualifying,

        "missing_evidence":
            relationship["_missing_evidence"],

        "description":
            relationship["_description"],
    }


# ============================================================
# OPPORTUNITY CLASSIFICATION
# ============================================================

SUPPORT_STATUSES = {
    "supported",
    "supported_with_qualification",
}


def classify_opportunity(
    supporting_relationships: List[Dict[str, Any]],
    constraining_relationships: List[Dict[str, Any]],
    missing_evidence: List[str],
) -> str:
    """
    Produce a qualitative opportunity status.

    IMPORTANT:
    This is NOT a numeric investment score.

    It only summarizes the current evidence position.
    """

    support_count = len(
        supporting_relationships
    )

    strong_support = any(
        relationship.get(
            "knowledge_strength"
        ) == "strong"
        for relationship
        in supporting_relationships
    )

    if support_count == 0:
        return "no_current_opportunity_signal"

    if constraining_relationships:
        return "potential_opportunity_with_constraints"

    if missing_evidence:

        if strong_support:
            return "plausible_opportunity_incomplete_evidence"

        return "emerging_opportunity_incomplete_evidence"

    if strong_support:
        return "well_supported_opportunity"

    return "plausible_opportunity"


# ============================================================
# MATCH COUNTY OPPORTUNITIES
# ============================================================

def match_county_opportunities(
    profile: Dict[str, Any],
    relationships: List[Dict[str, Any]],
    investment_families: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Match one county evidence profile to investment families.
    """

    county = extract_county_name(
        profile
    )

    snapshot_date = extract_snapshot_date(
        profile
    )

    dimension_states = extract_dimension_states(
        profile
    )

    cross_states = extract_cross_dimensional_states(
        profile
    )

    evaluated_relationships = []

    for relationship in relationships:

        evaluation = evaluate_relationship(
            relationship,
            dimension_states,
            cross_states,
        )

        evaluated_relationships.append(
            evaluation
        )

    opportunities = []

    for (
        investment_id,
        investment_record,
    ) in investment_families.items():

        relevant_relationships = [
            relationship
            for relationship
            in evaluated_relationships
            if investment_id
            in relationship["investments"]
        ]

        supporting_relationships = [
            relationship
            for relationship
            in relevant_relationships
            if (
                relationship["status"]
                in SUPPORT_STATUSES
                and relationship[
                    "relationship_type"
                ]
                != "constrains"
            )
        ]

        constraining_relationships = [
            relationship
            for relationship
            in relevant_relationships
            if (
                relationship["status"]
                in SUPPORT_STATUSES
                and relationship[
                    "relationship_type"
                ]
                == "constrains"
            )
        ]

        non_supporting_relationships = [
            relationship
            for relationship
            in relevant_relationships
            if relationship["status"]
            == "not_supported"
        ]

        not_assessable_relationships = [
            relationship
            for relationship
            in relevant_relationships
            if relationship["status"]
            == "not_assessable"
        ]

        missing_evidence = []

        for relationship in relevant_relationships:

            if (
                relationship["status"]
                in SUPPORT_STATUSES
                or relationship["status"]
                == "not_assessable"
            ):

                missing_evidence.extend(
                    relationship[
                        "missing_evidence"
                    ]
                )

        ontology_gaps = _first_present(
            investment_record,
            [
                "current_evidence_gaps",
                "evidence_gaps",
                "critical_gaps",
                "missing_evidence",
            ],
            default=[],
        )

        missing_evidence.extend(
            [
                str(value)
                for value
                in _safe_list(
                    ontology_gaps
                )
            ]
        )

        missing_evidence = _unique(
            missing_evidence
        )

        supporting_evidence = []

        qualifying_evidence = []

        for relationship in supporting_relationships:

            supporting_evidence.extend(
                relationship[
                    "supporting_evidence"
                ]
            )

            qualifying_evidence.extend(
                relationship[
                    "qualifying_evidence"
                ]
            )

        for relationship in constraining_relationships:

            qualifying_evidence.append(
                "Constraint — "
                + relationship[
                    "relationship_title"
                ]
            )

            qualifying_evidence.extend(
                relationship[
                    "supporting_evidence"
                ]
            )

        supporting_evidence = _unique(
            supporting_evidence
        )

        qualifying_evidence = _unique(
            qualifying_evidence
        )

        opportunity_status = classify_opportunity(
            supporting_relationships,
            constraining_relationships,
            missing_evidence,
        )

        opportunity = {

            "investment_id":
                investment_id,

            "investment_name":
                investment_record[
                    "_investment_name"
                ],

            "opportunity_status":
                opportunity_status,

            "supporting_relationship_count":
                len(
                    supporting_relationships
                ),

            "constraining_relationship_count":
                len(
                    constraining_relationships
                ),

            "not_assessable_relationship_count":
                len(
                    not_assessable_relationships
                ),

            "supporting_relationships":
                supporting_relationships,

            "constraining_relationships":
                constraining_relationships,

            "non_supporting_relationships":
                non_supporting_relationships,

            "not_assessable_relationships":
                not_assessable_relationships,

            "supporting_evidence":
                supporting_evidence,

            "qualifying_evidence":
                qualifying_evidence,

            "missing_evidence":
                missing_evidence,
        }

        opportunities.append(
            opportunity
        )

    return {
        "country":
            profile.get(
                "country",
                "Kenya",
            ),

        "iso3":
            profile.get(
                "iso3",
                "KEN",
            ),

        "adm1_name":
            county,

        "snapshot_date":
            snapshot_date,

        "dimension_states":
            dimension_states,

        "cross_dimensional_evidence":
            cross_states,

        "relationship_evaluations":
            evaluated_relationships,

        "opportunities":
            opportunities,
    }


# ============================================================
# MATCH ALL COUNTIES
# ============================================================

def match_opportunities(
    profiles: List[Dict[str, Any]],
    relationships: List[Dict[str, Any]],
    investment_families: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Match all county profiles.
    """

    outputs = []

    print(
        "\n🌾 Matching evidence to investment opportunities..."
    )

    for index, profile in enumerate(
        profiles,
        start=1,
    ):

        county = extract_county_name(
            profile
        )

        county_output = (
            match_county_opportunities(
                profile=profile,
                relationships=relationships,
                investment_families=investment_families,
            )
        )

        outputs.append(
            county_output
        )

        print(
            f"   [{index:02d}/{len(profiles):02d}] "
            f"{county}"
        )

    return outputs


# ============================================================
# FLATTEN OUTPUT
# ============================================================

def opportunities_to_dataframe(
    county_results: List[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Convert county opportunity results into one row per county ×
    investment family.
    """

    rows = []

    for county in county_results:

        for opportunity in county[
            "opportunities"
        ]:

            supporting_ids = [
                relationship[
                    "relationship_id"
                ]
                for relationship
                in opportunity[
                    "supporting_relationships"
                ]
            ]

            constraining_ids = [
                relationship[
                    "relationship_id"
                ]
                for relationship
                in opportunity[
                    "constraining_relationships"
                ]
            ]

            not_assessable_ids = [
                relationship[
                    "relationship_id"
                ]
                for relationship
                in opportunity[
                    "not_assessable_relationships"
                ]
            ]

            rows.append(
                {
                    "country":
                        county["country"],

                    "iso3":
                        county["iso3"],

                    "adm1_name":
                        county["adm1_name"],

                    "snapshot_date":
                        county[
                            "snapshot_date"
                        ],

                    "investment_id":
                        opportunity[
                            "investment_id"
                        ],

                    "investment_name":
                        opportunity[
                            "investment_name"
                        ],

                    "opportunity_status":
                        opportunity[
                            "opportunity_status"
                        ],

                    "supporting_relationship_count":
                        opportunity[
                            "supporting_relationship_count"
                        ],

                    "constraining_relationship_count":
                        opportunity[
                            "constraining_relationship_count"
                        ],

                    "not_assessable_relationship_count":
                        opportunity[
                            "not_assessable_relationship_count"
                        ],

                    "supporting_relationships":
                        "; ".join(
                            supporting_ids
                        ),

                    "constraining_relationships":
                        "; ".join(
                            constraining_ids
                        ),

                    "not_assessable_relationships":
                        "; ".join(
                            not_assessable_ids
                        ),

                    "supporting_evidence":
                        " | ".join(
                            opportunity[
                                "supporting_evidence"
                            ]
                        ),

                    "qualifying_evidence":
                        " | ".join(
                            opportunity[
                                "qualifying_evidence"
                            ]
                        ),

                    "missing_evidence":
                        "; ".join(
                            opportunity[
                                "missing_evidence"
                            ]
                        ),
                }
            )

    return pd.DataFrame(
        rows
    )


def relationships_to_dataframe(
    county_results: List[Dict[str, Any]],
) -> pd.DataFrame:
    """
    Produce long county × knowledge-relationship output.
    """

    rows = []

    for county in county_results:

        for relationship in county[
            "relationship_evaluations"
        ]:

            rows.append(
                {
                    "country":
                        county["country"],

                    "iso3":
                        county["iso3"],

                    "adm1_name":
                        county["adm1_name"],

                    "snapshot_date":
                        county[
                            "snapshot_date"
                        ],

                    "relationship_id":
                        relationship[
                            "relationship_id"
                        ],

                    "relationship_title":
                        relationship[
                            "relationship_title"
                        ],

                    "relationship_type":
                        relationship[
                            "relationship_type"
                        ],

                    "knowledge_strength":
                        relationship[
                            "knowledge_strength"
                        ],

                    "status":
                        relationship[
                            "status"
                        ],

                    "investments":
                        "; ".join(
                            relationship[
                                "investments"
                            ]
                        ),

                    "supporting_evidence":
                        " | ".join(
                            relationship[
                                "supporting_evidence"
                            ]
                        ),

                    "qualifying_evidence":
                        " | ".join(
                            relationship[
                                "qualifying_evidence"
                            ]
                        ),

                    "missing_evidence":
                        "; ".join(
                            relationship[
                                "missing_evidence"
                            ]
                        ),

                    "description":
                        relationship[
                            "description"
                        ],
                }
            )

    return pd.DataFrame(
        rows
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_outputs(
    county_results: List[Dict[str, Any]],
    opportunity_df: pd.DataFrame,
    relationship_df: pd.DataFrame,
    investment_families: Dict[str, Dict[str, Any]],
    relationships: List[Dict[str, Any]],
) -> None:
    """
    Validate opportunity-matching outputs.
    """

    print(
        "\n=========================================="
    )
    print(
        "AGRIINTEL OPPORTUNITY MATCHER VALIDATION"
    )
    print(
        "=========================================="
    )

    county_count = len(
        county_results
    )

    unique_counties = len(
        {
            result["adm1_name"]
            for result
            in county_results
        }
    )

    expected_opportunity_rows = (
        county_count
        * len(investment_families)
    )

    expected_relationship_rows = (
        county_count
        * len(relationships)
    )

    print(
        f"County profiles: {county_count}"
    )

    print(
        f"Unique ADM1 units: {unique_counties}"
    )

    print(
        "Investment families: "
        f"{len(investment_families)}"
    )

    print(
        "Knowledge relationships: "
        f"{len(relationships)}"
    )

    print(
        "Opportunity records: "
        f"{len(opportunity_df):,}"
    )

    print(
        "Relationship evaluations: "
        f"{len(relationship_df):,}"
    )

    if len(opportunity_df) != expected_opportunity_rows:

        raise ValueError(
            "Opportunity record count mismatch. "
            f"Expected {expected_opportunity_rows:,}, "
            f"found {len(opportunity_df):,}."
        )

    if len(relationship_df) != expected_relationship_rows:

        raise ValueError(
            "Relationship evaluation count mismatch. "
            f"Expected {expected_relationship_rows:,}, "
            f"found {len(relationship_df):,}."
        )

    duplicate_count = opportunity_df.duplicated(
        subset=[
            "adm1_name",
            "investment_id",
        ]
    ).sum()

    print(
        f"Duplicate county-investment records: "
        f"{duplicate_count}"
    )

    if duplicate_count:
        raise ValueError(
            "Duplicate county-investment records detected."
        )

    valid_relationship_statuses = {
        "supported",
        "not_supported",
        "not_assessable",
    }

    observed_statuses = set(
        relationship_df["status"]
        .dropna()
        .unique()
    )

    invalid_statuses = (
        observed_statuses
        - valid_relationship_statuses
    )

    if invalid_statuses:
        raise ValueError(
            "Unexpected relationship status values: "
            + ", ".join(
                sorted(invalid_statuses)
            )
        )

    print(
        "\n✓ Opportunity outputs structurally valid"
    )

    print(
        "✓ KB v0.2 machine-readable triggers evaluated directly"
    )

    print(
        "=========================================="
    )


# ============================================================
# SUMMARY
# ============================================================

def print_summary(
    opportunity_df: pd.DataFrame,
    relationship_df: pd.DataFrame,
) -> None:
    """
    Print useful console summary.
    """

    print(
        "\nOPPORTUNITY STATUS SUMMARY"
    )
    print(
        "------------------------------------------"
    )

    status_counts = (
        opportunity_df[
            "opportunity_status"
        ]
        .value_counts()
    )

    for status, count in status_counts.items():

        print(
            f"{status:<48} {count:>4}"
        )

    print(
        "\nKNOWLEDGE RELATIONSHIP EVALUATION"
    )
    print(
        "------------------------------------------"
    )

    relationship_counts = (
        relationship_df["status"]
        .value_counts()
    )

    for status, count in relationship_counts.items():

        print(
            f"{status:<48} {count:>4}"
        )


def print_sample(
    county_results: List[Dict[str, Any]],
    preferred_county: str = "Turkana",
) -> None:
    """
    Print one county as an explainability example.
    """

    sample = None

    for result in county_results:

        if (
            result["adm1_name"].lower()
            == preferred_county.lower()
        ):

            sample = result
            break

    if sample is None:
        sample = county_results[0]

    print(
        "\n=========================================="
    )
    print(
        "SAMPLE INVESTMENT OPPORTUNITY PROFILE — "
        f"{sample['adm1_name']}"
    )
    print(
        "=========================================="
    )

    print(
        f"Snapshot date: {sample['snapshot_date']}"
    )

    visible_opportunities = [
        opportunity
        for opportunity
        in sample["opportunities"]
        if opportunity[
            "opportunity_status"
        ]
        != "no_current_opportunity_signal"
    ]

    if not visible_opportunities:

        print(
            "\nNo current investment opportunity "
            "signals identified."
        )

        return

    for opportunity in visible_opportunities:

        print(
            "\n"
            + opportunity[
                "investment_name"
            ]
        )

        print(
            "   Status: "
            + opportunity[
                "opportunity_status"
            ]
        )

        supporting_ids = [
            relationship[
                "relationship_id"
            ]
            for relationship
            in opportunity[
                "supporting_relationships"
            ]
        ]

        constraining_ids = [
            relationship[
                "relationship_id"
            ]
            for relationship
            in opportunity[
                "constraining_relationships"
            ]
        ]

        if supporting_ids:

            print(
                "   Supporting relationships: "
                + ", ".join(
                    supporting_ids
                )
            )

        if constraining_ids:

            print(
                "   Constraining relationships: "
                + ", ".join(
                    constraining_ids
                )
            )

        if opportunity[
            "supporting_evidence"
        ]:

            print(
                "   Supporting evidence:"
            )

            for evidence in opportunity[
                "supporting_evidence"
            ]:

                print(
                    f"      • {evidence}"
                )

        if opportunity[
            "qualifying_evidence"
        ]:

            print(
                "   Qualifications:"
            )

            for evidence in opportunity[
                "qualifying_evidence"
            ]:

                print(
                    f"      • {evidence}"
                )

        if opportunity[
            "missing_evidence"
        ]:

            print(
                "   Missing evidence: "
                + ", ".join(
                    opportunity[
                        "missing_evidence"
                    ]
                )
            )


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    county_results: List[Dict[str, Any]],
    opportunity_df: pd.DataFrame,
    relationship_df: pd.DataFrame,
    output_xlsx: Path = DEFAULT_OUTPUT_XLSX,
    output_long_xlsx: Path = DEFAULT_OUTPUT_LONG_XLSX,
    output_json: Path = DEFAULT_OUTPUT_JSON,
) -> None:
    """
    Save opportunity outputs.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    opportunity_df.to_excel(
        output_xlsx,
        index=False,
    )

    relationship_df.to_excel(
        output_long_xlsx,
        index=False,
    )

    with open(
        output_json,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            county_results,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print(
        "\n💾 Opportunity outputs saved:"
    )

    print(
        f"   {output_xlsx}"
    )

    print(
        f"   {output_long_xlsx}"
    )

    print(
        f"   {output_json}"
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_opportunity_matcher(
    profile_file: Path = DEFAULT_PROFILE_FILE,
) -> Tuple[
    List[Dict[str, Any]],
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Execute complete opportunity-matching pipeline.
    """

    print(
        "\n=========================================="
    )
    print(
        "AGRIINTEL OPPORTUNITY MATCHER"
    )
    print(
        "=========================================="
    )

    print(
        f"Evidence profiles: {profile_file}"
    )

    # --------------------------------------------------------
    # Load evidence
    # --------------------------------------------------------

    profiles = load_evidence_profiles(
        profile_file
    )

    print(
        f"County profiles loaded: {len(profiles)}"
    )

    # --------------------------------------------------------
    # Load ontology
    # --------------------------------------------------------

    investment_families = (
        load_investment_families()
    )

    print(
        "Investment families loaded: "
        f"{len(investment_families)}"
    )

    # --------------------------------------------------------
    # Load knowledge base
    # --------------------------------------------------------

    relationships = (
        load_knowledge_relationships()
    )

    print(
        "Knowledge relationships loaded: "
        f"{len(relationships)}"
    )

    # --------------------------------------------------------
    # Match
    # --------------------------------------------------------

    county_results = (
        match_opportunities(
            profiles=profiles,
            relationships=relationships,
            investment_families=investment_families,
        )
    )

    # --------------------------------------------------------
    # Flatten
    # --------------------------------------------------------

    opportunity_df = (
        opportunities_to_dataframe(
            county_results
        )
    )

    relationship_df = (
        relationships_to_dataframe(
            county_results
        )
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_outputs(
        county_results=county_results,
        opportunity_df=opportunity_df,
        relationship_df=relationship_df,
        investment_families=investment_families,
        relationships=relationships,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print_summary(
        opportunity_df,
        relationship_df,
    )

    print_sample(
        county_results,
        preferred_county="Turkana",
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_outputs(
        county_results=county_results,
        opportunity_df=opportunity_df,
        relationship_df=relationship_df,
    )

    print(
        "\n=========================================="
    )
    print(
        "✅ OPPORTUNITY MATCHING COMPLETE"
    )
    print(
        "==========================================\n"
    )

    return (
        county_results,
        opportunity_df,
        relationship_df,
    )


# ============================================================
# RUN DIRECTLY
# ============================================================

if __name__ == "__main__":

    results, opportunities, relationships = (
        run_opportunity_matcher()
    )