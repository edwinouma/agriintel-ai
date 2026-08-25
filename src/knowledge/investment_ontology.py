# ==========================================================
# AGRIINTEL AI
# AGRICULTURAL INVESTMENT ONTOLOGY
# ==========================================================
#
# File:
#   src/knowledge/investment_ontology.py
#
# Purpose:
#   Define the agricultural investment universe understood
#   by AgriIntel AI.
#
# IMPORTANT:
#   This module DOES NOT:
#
#       - score counties,
#       - rank counties,
#       - prescribe investments,
#       - assign arbitrary weights,
#       - define statistical thresholds,
#       - generate final recommendations.
#
#   It defines:
#
#       Investment family
#           ↓
#       Investment types
#           ↓
#       Decision questions
#           ↓
#       Relevant evidence dimensions
#           ↓
#       Required evidence
#           ↓
#       Useful supporting evidence
#           ↓
#       Potential constraints
#           ↓
#       Complementary investments
#
#   Actual evidence-to-investment relationships are handled
#   by the AgriIntel knowledge base and reasoning engine.
#
# ==========================================================


from copy import deepcopy
from typing import Dict, List, Optional


# ==========================================================
# ONTOLOGY VERSION
# ==========================================================

ONTOLOGY_VERSION = "0.1.0"

ONTOLOGY_COUNTRY = "Kenya"

ONTOLOGY_LEVEL = "ADM1"

ONTOLOGY_DESCRIPTION = (
    "Prototype agricultural investment ontology for "
    "AgriIntel AI. The ontology defines investment families "
    "and their evidence requirements without assigning "
    "investment suitability scores."
)


# ==========================================================
# EVIDENCE DIMENSIONS
# ==========================================================
#
# These dimensions provide a common vocabulary connecting:
#
#   engineered features
#           ↓
#   knowledge rules
#           ↓
#   investment opportunities
#
# ==========================================================

EVIDENCE_DIMENSIONS = {

    "climate_water": {
        "name": "Climate and Water",
        "description": (
            "Rainfall conditions, rainfall variability, "
            "water stress, soil moisture and persistence "
            "of hydrometeorological conditions."
        )
    },

    "vegetation_productivity": {
        "name": "Vegetation and Productivity",
        "description": (
            "Vegetation condition, vegetation anomalies, "
            "persistence and temporal productivity signals."
        )
    },

    "soil_land": {
        "name": "Soil and Land Resources",
        "description": (
            "Soil physical and chemical characteristics "
            "relevant to agricultural production and "
            "land-management decisions."
        )
    },

    "market_access": {
        "name": "Market Access",
        "description": (
            "Physical proximity and density of marketplaces "
            "and agricultural service hubs."
        )
    },

    "transport_connectivity": {
        "name": "Transport and Connectivity",
        "description": (
            "Road availability, road density, major-road "
            "connectivity and physical accessibility."
        )
    },

    "security": {
        "name": "Security and Conflict",
        "description": (
            "Conflict incidence, political violence, "
            "violence against civilians, fatalities and "
            "recent security dynamics."
        )
    },

    "population_demand": {
        "name": "Population and Demand",
        "description": (
            "Population concentration, population density "
            "and potential exposure or demand."
        )
    },

    "production_system": {
        "name": "Agricultural Production System",
        "description": (
            "Crop, livestock, fisheries and farming-system "
            "characteristics relevant to investment design."
        )
    },

    "water_resources": {
        "name": "Water Resources",
        "description": (
            "Groundwater, surface water, irrigation water "
            "availability and sustainable water-resource "
            "potential."
        )
    },

    "value_chain": {
        "name": "Value Chain and Commercial Activity",
        "description": (
            "Production volumes, commodity flows, producer "
            "organization, processing capacity and value-"
            "chain structure."
        )
    },

    "energy": {
        "name": "Energy Access",
        "description": (
            "Electricity, renewable-energy potential and "
            "energy availability for agricultural systems."
        )
    },

    "institutions_services": {
        "name": "Institutions and Agricultural Services",
        "description": (
            "Extension services, cooperatives, financial "
            "services, digital connectivity and institutional "
            "capacity."
        )
    },

    "environmental_safeguards": {
        "name": "Environmental and Social Safeguards",
        "description": (
            "Protected areas, ecosystems, land tenure, "
            "environmental sensitivity and social safeguards."
        )
    }
}


# ==========================================================
# DATA AVAILABILITY STATUS
# ==========================================================
#
# This tells the reasoning engine whether AgriIntel currently
# possesses direct evidence for a dimension.
#
# "available"
#       Current prototype has direct evidence.
#
# "partial"
#       Some evidence exists, but important components are
#       missing.
#
# "missing"
#       Evidence must be obtained before strong conclusions
#       depending on that dimension can be made.
#
# ==========================================================

EVIDENCE_AVAILABILITY = {

    "climate_water": "available",

    "vegetation_productivity": "available",

    "soil_land": "available",

    "market_access": "available",

    "transport_connectivity": "available",

    "security": "available",

    "population_demand": "available",

    "production_system": "missing",

    "water_resources": "missing",

    "value_chain": "missing",

    "energy": "missing",

    "institutions_services": "missing",

    "environmental_safeguards": "missing"
}


# ==========================================================
# INVESTMENT ONTOLOGY
# ==========================================================

INVESTMENT_ONTOLOGY = {

    # ======================================================
    # 1. WATER MANAGEMENT AND IRRIGATION
    # ======================================================

    "water_irrigation": {

        "name":
            "Water Management and Irrigation",

        "description":
            (
                "Investments that improve agricultural water "
                "availability, storage, efficiency and "
                "resilience."
            ),

        "investment_types": [

            "Small-scale irrigation",

            "Community irrigation schemes",

            "Water harvesting systems",

            "Farm ponds and water storage",

            "Agricultural water pans",

            "Drip and efficient irrigation systems",

            "Solar-powered irrigation",

            "Livestock water infrastructure",

            "Watershed and catchment management"
        ],

        "decision_questions": [

            (
                "Is agricultural production constrained by "
                "persistent or recurrent water stress?"
            ),

            (
                "Is rainfall variability sufficiently high "
                "to justify improved water management?"
            ),

            (
                "Is there evidence that vegetation or soil "
                "moisture responds adversely to rainfall "
                "shortfalls?"
            ),

            (
                "Are sustainable water resources available "
                "to support irrigation or water-storage "
                "investment?"
            ),

            (
                "Would market and transport conditions allow "
                "additional agricultural production to reach "
                "consumers?"
            )
        ],

        "primary_evidence": [

            "climate_water",

            "water_resources",

            "production_system"
        ],

        "supporting_evidence": [

            "vegetation_productivity",

            "soil_land",

            "market_access",

            "transport_connectivity",

            "population_demand",

            "security"
        ],

        "critical_missing_evidence": [

            "water_resources",

            "production_system"
        ],

        "potential_constraints": [

            "Insufficient sustainable water availability",

            "Groundwater depletion risk",

            "High irrigation infrastructure cost",

            "Poor market accessibility",

            "Poor transport connectivity",

            "Security constraints",

            "Unsuitable soils for intended production",

            "Environmental or catchment degradation risk"
        ],

        "complementary_investments": [

            "climate_resilient_crops",

            "storage_postharvest",

            "renewable_energy",

            "market_infrastructure",

            "transport_connectivity",

            "land_soil_restoration"
        ]
    },


    # ======================================================
    # 2. CLIMATE-RESILIENT CROP PRODUCTION
    # ======================================================

    "climate_resilient_crops": {

        "name":
            "Climate-Resilient Crop Production",

        "description":
            (
                "Investments that improve crop production "
                "under climatic variability and changing "
                "environmental conditions."
            ),

        "investment_types": [

            "Drought-tolerant crop systems",

            "Climate-resilient seed systems",

            "Crop diversification",

            "Conservation agriculture",

            "Agroforestry",

            "Climate-smart farming practices",

            "Integrated soil and water management",

            "Farmer climate advisory services"
        ],

        "decision_questions": [

            (
                "Do rainfall and soil-moisture patterns "
                "indicate recurrent production stress?"
            ),

            (
                "Does vegetation evidence indicate recurrent "
                "or persistent productivity constraints?"
            ),

            (
                "Are soil characteristics compatible with "
                "the proposed crop systems?"
            ),

            (
                "Which crops and farming systems currently "
                "dominate the area?"
            ),

            (
                "Would diversification reduce exposure to "
                "climate variability?"
            )
        ],

        "primary_evidence": [

            "climate_water",

            "vegetation_productivity",

            "soil_land",

            "production_system"
        ],

        "supporting_evidence": [

            "market_access",

            "transport_connectivity",

            "population_demand",

            "institutions_services"
        ],

        "critical_missing_evidence": [

            "production_system"
        ],

        "potential_constraints": [

            "Unsuitable soil characteristics",

            "Insufficient water availability",

            "Limited access to improved inputs",

            "Weak extension systems",

            "Poor market access",

            "Security constraints",

            "Limited farmer adoption capacity"
        ],

        "complementary_investments": [

            "water_irrigation",

            "land_soil_restoration",

            "storage_postharvest",

            "extension_digital",

            "market_infrastructure"
        ]
    },


    # ======================================================
    # 3. LIVESTOCK AND RANGELAND SYSTEMS
    # ======================================================

    "livestock_rangeland": {

        "name":
            "Livestock and Rangeland Systems",

        "description":
            (
                "Investments supporting livestock production, "
                "pastoral systems, fodder availability and "
                "sustainable rangeland management."
            ),

        "investment_types": [

            "Rangeland rehabilitation",

            "Livestock water points",

            "Drought-resilient fodder systems",

            "Fodder production",

            "Pasture improvement",

            "Livestock market infrastructure",

            "Animal-health service infrastructure",

            "Livestock aggregation facilities",

            "Pastoral mobility support systems"
        ],

        "decision_questions": [

            (
                "Does vegetation evidence indicate recurrent "
                "rangeland stress?"
            ),

            (
                "Are rainfall and soil-moisture conditions "
                "consistent with water-constrained livestock "
                "systems?"
            ),

            (
                "Is livestock production economically "
                "important in the county?"
            ),

            (
                "Are livestock markets accessible?"
            ),

            (
                "Are conflict or mobility constraints likely "
                "to affect livestock systems?"
            )
        ],

        "primary_evidence": [

            "production_system",

            "vegetation_productivity",

            "climate_water"
        ],

        "supporting_evidence": [

            "water_resources",

            "market_access",

            "transport_connectivity",

            "security",

            "soil_land"
        ],

        "critical_missing_evidence": [

            "production_system"
        ],

        "potential_constraints": [

            "Severe water scarcity",

            "Rangeland degradation",

            "Livestock disease burden",

            "Poor veterinary service access",

            "Conflict and insecurity",

            "Poor livestock market connectivity",

            "Unsustainable grazing pressure"
        ],

        "complementary_investments": [

            "water_irrigation",

            "market_infrastructure",

            "transport_connectivity",

            "renewable_energy",

            "extension_digital",

            "land_soil_restoration"
        ]
    },


    # ======================================================
    # 4. LAND AND SOIL RESTORATION
    # ======================================================

    "land_soil_restoration": {

        "name":
            "Land and Soil Restoration",

        "description":
            (
                "Investments aimed at restoring soil health, "
                "reducing degradation and improving long-term "
                "agricultural productivity."
            ),

        "investment_types": [

            "Soil fertility restoration",

            "Organic matter improvement",

            "Erosion control",

            "Terracing",

            "Agroforestry",

            "Land rehabilitation",

            "Integrated soil fertility management",

            "Watershed restoration",

            "Regenerative agriculture"
        ],

        "decision_questions": [

            (
                "Do soil characteristics indicate constraints "
                "that could be addressed through soil "
                "management?"
            ),

            (
                "Does vegetation evidence suggest persistent "
                "productivity limitations?"
            ),

            (
                "Are rainfall conditions contributing to "
                "erosion or degradation risk?"
            ),

            (
                "What agricultural production systems would "
                "benefit from restoration?"
            )
        ],

        "primary_evidence": [

            "soil_land",

            "vegetation_productivity",

            "production_system"
        ],

        "supporting_evidence": [

            "climate_water",

            "population_demand",

            "environmental_safeguards"
        ],

        "critical_missing_evidence": [

            "production_system"
        ],

        "potential_constraints": [

            "High restoration cost",

            "Slow investment returns",

            "Land-tenure constraints",

            "Limited farmer adoption",

            "Insufficient extension support",

            "Environmental safeguard concerns"
        ],

        "complementary_investments": [

            "climate_resilient_crops",

            "water_irrigation",

            "extension_digital"
        ]
    },


    # ======================================================
    # 5. STORAGE AND POST-HARVEST SYSTEMS
    # ======================================================

    "storage_postharvest": {

        "name":
            "Storage and Post-Harvest Systems",

        "description":
            (
                "Investments that reduce post-harvest losses, "
                "improve storage and strengthen agricultural "
                "supply chains."
            ),

        "investment_types": [

            "Warehouse infrastructure",

            "Cold storage",

            "Community storage facilities",

            "Hermetic storage systems",

            "Packhouses",

            "Collection centres",

            "Drying facilities",

            "Post-harvest handling systems"
        ],

        "decision_questions": [

            (
                "Is agricultural production sufficiently "
                "large or concentrated to justify storage?"
            ),

            (
                "Are producers distant from major markets?"
            ),

            (
                "Would storage reduce losses or improve "
                "marketing flexibility?"
            ),

            (
                "Are transport and energy systems sufficient "
                "to operate the proposed infrastructure?"
            )
        ],

        "primary_evidence": [

            "production_system",

            "value_chain",

            "market_access"
        ],

        "supporting_evidence": [

            "transport_connectivity",

            "population_demand",

            "energy",

            "security"
        ],

        "critical_missing_evidence": [

            "production_system",

            "value_chain"
        ],

        "potential_constraints": [

            "Insufficient production volume",

            "Poor road connectivity",

            "Unreliable electricity",

            "High operating costs",

            "Weak producer organization",

            "Security constraints"
        ],

        "complementary_investments": [

            "processing_value_addition",

            "market_infrastructure",

            "transport_connectivity",

            "renewable_energy"
        ]
    },


    # ======================================================
    # 6. PROCESSING AND VALUE ADDITION
    # ======================================================

    "processing_value_addition": {

        "name":
            "Agro-Processing and Value Addition",

        "description":
            (
                "Investments that transform agricultural "
                "products, increase value capture and develop "
                "local agro-industrial activity."
            ),

        "investment_types": [

            "Food processing facilities",

            "Livestock processing",

            "Milk processing",

            "Grain milling",

            "Fruit and vegetable processing",

            "Oilseed processing",

            "Packaging facilities",

            "Small and medium agro-processing enterprises"
        ],

        "decision_questions": [

            (
                "Is there sufficient and reliable agricultural "
                "production to supply processing facilities?"
            ),

            (
                "Are markets sufficiently accessible?"
            ),

            (
                "Is energy infrastructure adequate?"
            ),

            (
                "Would processing reduce transport costs or "
                "post-harvest losses?"
            ),

            (
                "Is there sufficient demand for processed "
                "products?"
            )
        ],

        "primary_evidence": [

            "production_system",

            "value_chain",

            "market_access",

            "energy"
        ],

        "supporting_evidence": [

            "transport_connectivity",

            "population_demand",

            "institutions_services",

            "security"
        ],

        "critical_missing_evidence": [

            "production_system",

            "value_chain",

            "energy"
        ],

        "potential_constraints": [

            "Insufficient raw-material supply",

            "Unreliable electricity",

            "Poor road connectivity",

            "Weak market demand",

            "Limited finance",

            "Insufficient technical capacity",

            "Security constraints"
        ],

        "complementary_investments": [

            "storage_postharvest",

            "market_infrastructure",

            "transport_connectivity",

            "renewable_energy",

            "extension_digital"
        ]
    },


    # ======================================================
    # 7. MARKET INFRASTRUCTURE
    # ======================================================

    "market_infrastructure": {

        "name":
            "Agricultural Market Infrastructure",

        "description":
            (
                "Investments that improve physical market "
                "access, aggregation, trading and producer-"
                "buyer connectivity."
            ),

        "investment_types": [

            "Wholesale markets",

            "Rural marketplaces",

            "Livestock markets",

            "Aggregation centres",

            "Collection centres",

            "Market sheds",

            "Market information infrastructure",

            "Producer-to-market platforms"
        ],

        "decision_questions": [

            (
                "Are producers underserved by existing "
                "marketplaces?"
            ),

            (
                "Are market distances high relative to "
                "production potential?"
            ),

            (
                "Is population or commercial demand sufficient "
                "to support additional market infrastructure?"
            ),

            (
                "Are roads sufficient to connect proposed "
                "markets with producers and consumers?"
            )
        ],

        "primary_evidence": [

            "market_access",

            "production_system",

            "value_chain"
        ],

        "supporting_evidence": [

            "transport_connectivity",

            "population_demand",

            "security"
        ],

        "critical_missing_evidence": [

            "production_system",

            "value_chain"
        ],

        "potential_constraints": [

            "Insufficient production volume",

            "Poor transport connectivity",

            "Low commercial demand",

            "Security constraints",

            "Weak producer organization"
        ],

        "complementary_investments": [

            "transport_connectivity",

            "storage_postharvest",

            "processing_value_addition",

            "extension_digital"
        ]
    },


    # ======================================================
    # 8. TRANSPORT CONNECTIVITY
    # ======================================================

    "transport_connectivity": {

        "name":
            "Agricultural Transport Connectivity",

        "description":
            (
                "Investments improving physical connectivity "
                "between production areas, markets, service "
                "centres and processing facilities."
            ),

        "investment_types": [

            "Feeder-road improvement",

            "Rural access roads",

            "Farm-to-market roads",

            "Bridge and crossing infrastructure",

            "Agricultural transport hubs",

            "Last-mile logistics infrastructure"
        ],

        "decision_questions": [

            (
                "Does poor road connectivity constrain "
                "agricultural market access?"
            ),

            (
                "Are productive areas geographically isolated "
                "from markets or service hubs?"
            ),

            (
                "Would improved connectivity unlock other "
                "agricultural investments?"
            ),

            (
                "Are there sufficient production and market "
                "flows to justify infrastructure investment?"
            )
        ],

        "primary_evidence": [

            "transport_connectivity",

            "market_access",

            "production_system"
        ],

        "supporting_evidence": [

            "population_demand",

            "value_chain",

            "security"
        ],

        "critical_missing_evidence": [

            "production_system",

            "value_chain"
        ],

        "potential_constraints": [

            "High infrastructure cost",

            "Low traffic or commodity volumes",

            "Environmental constraints",

            "Security constraints",

            "Maintenance sustainability"
        ],

        "complementary_investments": [

            "market_infrastructure",

            "storage_postharvest",

            "processing_value_addition"
        ]
    },


    # ======================================================
    # 9. RENEWABLE ENERGY FOR AGRICULTURE
    # ======================================================

    "renewable_energy": {

        "name":
            "Renewable Energy for Agriculture",

        "description":
            (
                "Renewable-energy investments supporting "
                "irrigation, storage, processing and other "
                "agricultural activities."
            ),

        "investment_types": [

            "Solar irrigation",

            "Solar water pumping",

            "Solar cold storage",

            "Renewable-powered processing",

            "Mini-grids for agricultural clusters",

            "Solar drying systems"
        ],

        "decision_questions": [

            (
                "Does inadequate energy access constrain "
                "agricultural investment?"
            ),

            (
                "Could renewable energy improve the viability "
                "of irrigation, storage or processing?"
            ),

            (
                "Is renewable-energy resource potential "
                "sufficient?"
            ),

            (
                "Is agricultural demand sufficient to justify "
                "energy infrastructure?"
            )
        ],

        "primary_evidence": [

            "energy",

            "production_system"
        ],

        "supporting_evidence": [

            "climate_water",

            "market_access",

            "population_demand",

            "value_chain"
        ],

        "critical_missing_evidence": [

            "energy",

            "production_system"
        ],

        "potential_constraints": [

            "High capital cost",

            "Insufficient demand",

            "Maintenance capacity",

            "Limited finance",

            "Weak technical support"
        ],

        "complementary_investments": [

            "water_irrigation",

            "storage_postharvest",

            "processing_value_addition"
        ]
    },


    # ======================================================
    # 10. EXTENSION, DIGITAL AND AGRICULTURAL SERVICES
    # ======================================================

    "extension_digital": {

        "name":
            "Extension, Digital and Agricultural Services",

        "description":
            (
                "Investments improving farmers' access to "
                "knowledge, advisory services, digital tools, "
                "finance and agricultural support systems."
            ),

        "investment_types": [

            "Digital agricultural advisory systems",

            "Climate information services",

            "Extension-service strengthening",

            "Digital market information",

            "Farmer decision-support systems",

            "Digital financial services",

            "Early-warning services",

            "Remote agricultural monitoring"
        ],

        "decision_questions": [

            (
                "Would farmers benefit from improved climate "
                "or market information?"
            ),

            (
                "Are agricultural services geographically "
                "difficult to access?"
            ),

            (
                "Could digital systems reduce information or "
                "service-access barriers?"
            ),

            (
                "Is digital connectivity sufficient to "
                "support the proposed intervention?"
            )
        ],

        "primary_evidence": [

            "production_system",

            "institutions_services"
        ],

        "supporting_evidence": [

            "climate_water",

            "market_access",

            "population_demand",

            "transport_connectivity"
        ],

        "critical_missing_evidence": [

            "production_system",

            "institutions_services"
        ],

        "potential_constraints": [

            "Poor digital connectivity",

            "Low digital literacy",

            "Weak extension capacity",

            "Limited device access",

            "Insufficient institutional capacity"
        ],

        "complementary_investments": [

            "climate_resilient_crops",

            "livestock_rangeland",

            "market_infrastructure",

            "land_soil_restoration"
        ]
    }
}


# ==========================================================
# VALID INVESTMENT IDS
# ==========================================================

INVESTMENT_IDS = tuple(
    INVESTMENT_ONTOLOGY.keys()
)


# ==========================================================
# GET INVESTMENT
# ==========================================================

def get_investment(
    investment_id: str
) -> Dict:
    """
    Return one investment-family definition.
    """

    if investment_id not in INVESTMENT_ONTOLOGY:

        raise KeyError(
            f"Unknown investment ID: {investment_id}"
        )

    return deepcopy(
        INVESTMENT_ONTOLOGY[
            investment_id
        ]
    )


# ==========================================================
# GET ALL INVESTMENTS
# ==========================================================

def get_all_investments() -> Dict:
    """
    Return the complete investment ontology.
    """

    return deepcopy(
        INVESTMENT_ONTOLOGY
    )


# ==========================================================
# GET INVESTMENT NAME
# ==========================================================

def get_investment_name(
    investment_id: str
) -> str:

    return get_investment(
        investment_id
    )[
        "name"
    ]


# ==========================================================
# GET INVESTMENT TYPES
# ==========================================================

def get_investment_types(
    investment_id: str
) -> List[str]:

    return get_investment(
        investment_id
    )[
        "investment_types"
    ]


# ==========================================================
# GET EVIDENCE DIMENSION
# ==========================================================

def get_evidence_dimension(
    dimension_id: str
) -> Dict:

    if dimension_id not in EVIDENCE_DIMENSIONS:

        raise KeyError(
            f"Unknown evidence dimension: "
            f"{dimension_id}"
        )

    return deepcopy(
        EVIDENCE_DIMENSIONS[
            dimension_id
        ]
    )


# ==========================================================
# GET EVIDENCE AVAILABILITY
# ==========================================================

def get_evidence_availability(
    dimension_id: str
) -> str:

    if dimension_id not in EVIDENCE_AVAILABILITY:

        return "unknown"

    return EVIDENCE_AVAILABILITY[
        dimension_id
    ]


# ==========================================================
# GET INVESTMENT EVIDENCE STATUS
# ==========================================================

def get_investment_evidence_status(
    investment_id: str
) -> Dict:
    """
    Summarize which evidence dimensions required by an
    investment are currently available or missing.

    This does NOT determine suitability.

    It only tells the future reasoning engine whether the
    evidence base is sufficiently developed to assess the
    investment.
    """

    investment = get_investment(
        investment_id
    )

    primary = investment[
        "primary_evidence"
    ]

    supporting = investment[
        "supporting_evidence"
    ]

    critical_missing = investment[
        "critical_missing_evidence"
    ]

    status = {

        "investment_id":
            investment_id,

        "investment_name":
            investment[
                "name"
            ],

        "primary_evidence": {},

        "supporting_evidence": {},

        "critical_missing_evidence": {}
    }

    for dimension in primary:

        status[
            "primary_evidence"
        ][
            dimension
        ] = get_evidence_availability(
            dimension
        )

    for dimension in supporting:

        status[
            "supporting_evidence"
        ][
            dimension
        ] = get_evidence_availability(
            dimension
        )

    for dimension in critical_missing:

        status[
            "critical_missing_evidence"
        ][
            dimension
        ] = get_evidence_availability(
            dimension
        )

    return status


# ==========================================================
# FIND INVESTMENTS USING AN EVIDENCE DIMENSION
# ==========================================================

def find_investments_by_evidence(
    dimension_id: str
) -> List[str]:
    """
    Find investment families for which a given evidence
    dimension is primary or supporting evidence.
    """

    if dimension_id not in EVIDENCE_DIMENSIONS:

        raise KeyError(
            f"Unknown evidence dimension: "
            f"{dimension_id}"
        )

    matches = []

    for (
        investment_id,
        investment
    ) in INVESTMENT_ONTOLOGY.items():

        evidence_dimensions = set(
            investment[
                "primary_evidence"
            ]
            +
            investment[
                "supporting_evidence"
            ]
        )

        if dimension_id in evidence_dimensions:

            matches.append(
                investment_id
            )

    return matches


# ==========================================================
# GET COMPLEMENTARY INVESTMENTS
# ==========================================================

def get_complementary_investments(
    investment_id: str
) -> List[Dict]:
    """
    Return complementary investment families.
    """

    investment = get_investment(
        investment_id
    )

    results = []

    for complementary_id in investment[
        "complementary_investments"
    ]:

        if complementary_id not in INVESTMENT_ONTOLOGY:

            continue

        results.append(
            {
                "investment_id":
                    complementary_id,

                "investment_name":
                    INVESTMENT_ONTOLOGY[
                        complementary_id
                    ][
                        "name"
                    ]
            }
        )

    return results


# ==========================================================
# IDENTIFY CURRENT EVIDENCE GAPS
# ==========================================================

def identify_evidence_gaps(
    investment_id: str
) -> List[Dict]:
    """
    Return evidence dimensions that are currently missing
    or only partially represented.

    This function deliberately does not fill gaps using
    assumptions.
    """

    investment = get_investment(
        investment_id
    )

    relevant_dimensions = []

    for dimension in (
        investment[
            "primary_evidence"
        ]
        +
        investment[
            "supporting_evidence"
        ]
    ):

        if dimension not in relevant_dimensions:

            relevant_dimensions.append(
                dimension
            )

    gaps = []

    for dimension in relevant_dimensions:

        availability = (
            get_evidence_availability(
                dimension
            )
        )

        if availability in [
            "missing",
            "partial"
        ]:

            gaps.append(
                {
                    "dimension_id":
                        dimension,

                    "dimension_name":
                        EVIDENCE_DIMENSIONS[
                            dimension
                        ][
                            "name"
                        ],

                    "availability":
                        availability,

                    "critical":
                        (
                            dimension
                            in
                            investment[
                                "critical_missing_evidence"
                            ]
                        )
                }
            )

    return gaps


# ==========================================================
# CAN INVESTMENT BE FULLY ASSESSED?
# ==========================================================

def can_fully_assess(
    investment_id: str
) -> bool:
    """
    Return False if a critical evidence dimension is
    currently missing.

    IMPORTANT:
    False does NOT mean that the investment is unsuitable.

    It means:
        "AgriIntel currently lacks enough evidence to make
         a strong assessment."
    """

    investment = get_investment(
        investment_id
    )

    for dimension in investment[
        "critical_missing_evidence"
    ]:

        availability = (
            get_evidence_availability(
                dimension
            )
        )

        if availability == "missing":

            return False

    return True


# ==========================================================
# ONTOLOGY VALIDATION
# ==========================================================

def validate_ontology():
    """
    Validate ontology consistency before it is consumed by
    downstream reasoning modules.
    """

    print(
        "\n=========================================="
    )

    print(
        "AGRIINTEL INVESTMENT ONTOLOGY VALIDATION"
    )

    print(
        "=========================================="
    )

    print(
        f"Version: {ONTOLOGY_VERSION}"
    )

    print(
        f"Country prototype: {ONTOLOGY_COUNTRY}"
    )

    print(
        f"Investment families: "
        f"{len(INVESTMENT_ONTOLOGY)}"
    )

    print(
        f"Evidence dimensions: "
        f"{len(EVIDENCE_DIMENSIONS)}"
    )

    errors = []

    required_fields = [

        "name",

        "description",

        "investment_types",

        "decision_questions",

        "primary_evidence",

        "supporting_evidence",

        "critical_missing_evidence",

        "potential_constraints",

        "complementary_investments"
    ]

    # ------------------------------------------------------
    # Validate investments
    # ------------------------------------------------------

    for (
        investment_id,
        investment
    ) in INVESTMENT_ONTOLOGY.items():

        # --------------------------------------------------
        # Required fields
        # --------------------------------------------------

        for field in required_fields:

            if field not in investment:

                errors.append(
                    f"{investment_id}: "
                    f"missing field '{field}'"
                )

        # --------------------------------------------------
        # Evidence dimensions
        # --------------------------------------------------

        evidence_fields = [

            "primary_evidence",

            "supporting_evidence",

            "critical_missing_evidence"
        ]

        for field in evidence_fields:

            for dimension in investment.get(
                field,
                []
            ):

                if dimension not in EVIDENCE_DIMENSIONS:

                    errors.append(
                        f"{investment_id}: "
                        f"unknown evidence dimension "
                        f"'{dimension}'"
                    )

        # --------------------------------------------------
        # Complementary investments
        # --------------------------------------------------

        for complementary_id in investment.get(
            "complementary_investments",
            []
        ):

            if complementary_id not in INVESTMENT_ONTOLOGY:

                errors.append(
                    f"{investment_id}: "
                    f"unknown complementary investment "
                    f"'{complementary_id}'"
                )

        # --------------------------------------------------
        # Critical evidence should normally also appear in
        # primary/supporting evidence.
        # --------------------------------------------------

        all_relevant = set(
            investment.get(
                "primary_evidence",
                []
            )
            +
            investment.get(
                "supporting_evidence",
                []
            )
        )

        for dimension in investment.get(
            "critical_missing_evidence",
            []
        ):

            if dimension not in all_relevant:

                errors.append(
                    f"{investment_id}: "
                    f"critical evidence '{dimension}' "
                    f"is not listed as relevant evidence"
                )

    # ------------------------------------------------------
    # Validate availability configuration
    # ------------------------------------------------------

    valid_availability = {
        "available",
        "partial",
        "missing"
    }

    for (
        dimension,
        status
    ) in EVIDENCE_AVAILABILITY.items():

        if dimension not in EVIDENCE_DIMENSIONS:

            errors.append(
                f"Availability configuration references "
                f"unknown dimension '{dimension}'"
            )

        if status not in valid_availability:

            errors.append(
                f"Invalid availability status "
                f"'{status}' for '{dimension}'"
            )

    # ------------------------------------------------------
    # Print results
    # ------------------------------------------------------

    if errors:

        print(
            f"\n❌ Ontology validation failed "
            f"with {len(errors)} issue(s):"
        )

        for error in errors:

            print(
                f"   • {error}"
            )

        raise ValueError(
            "Investment ontology validation failed."
        )

    print(
        "\n✓ All investment families structurally valid"
    )

    print(
        "✓ All evidence dimensions valid"
    )

    print(
        "✓ All complementary relationships valid"
    )

    print(
        "✓ Evidence availability configuration valid"
    )

    print(
        "\nEvidence availability:"
    )

    for (
        dimension,
        status
    ) in EVIDENCE_AVAILABILITY.items():

        name = EVIDENCE_DIMENSIONS[
            dimension
        ][
            "name"
        ]

        print(
            f"   {name:<40} {status}"
        )

    print(
        "\nInvestment assessment readiness:"
    )

    for (
        investment_id,
        investment
    ) in INVESTMENT_ONTOLOGY.items():

        ready = can_fully_assess(
            investment_id
        )

        status = (
            "FULL"
            if ready
            else
            "PARTIAL"
        )

        gaps = identify_evidence_gaps(
            investment_id
        )

        critical_gaps = [
            gap
            for gap in gaps
            if gap[
                "critical"
            ]
        ]

        print(
            f"   {investment['name']:<45} "
            f"{status:<8} "
            f"critical gaps: "
            f"{len(critical_gaps)}"
        )

    print(
        "\n=========================================="
    )

    print(
        "✅ INVESTMENT ONTOLOGY VALID"
    )

    print(
        "=========================================="
    )

    return True


# ==========================================================
# SUMMARY
# ==========================================================

def print_ontology_summary():

    print(
        "\nAGRIINTEL INVESTMENT FAMILIES"
    )

    print(
        "------------------------------------------"
    )

    for (
        index,
        (
            investment_id,
            investment
        )
    ) in enumerate(
        INVESTMENT_ONTOLOGY.items(),
        start=1
    ):

        print(
            f"\n{index}. "
            f"{investment['name']}"
        )

        print(
            f"   ID: {investment_id}"
        )

        print(
            f"   Investment types: "
            f"{len(investment['investment_types'])}"
        )

        print(
            f"   Primary evidence: "
            f"{', '.join(investment['primary_evidence'])}"
        )

        gaps = identify_evidence_gaps(
            investment_id
        )

        if gaps:

            gap_names = [
                gap[
                    "dimension_name"
                ]
                for gap in gaps
            ]

            print(
                "   Current evidence gaps: "
                +
                ", ".join(
                    gap_names
                )
            )

        else:

            print(
                "   Current evidence gaps: None"
            )


# ==========================================================
# RUN DIRECTLY
# ==========================================================

if __name__ == "__main__":

    validate_ontology()

    print_ontology_summary()