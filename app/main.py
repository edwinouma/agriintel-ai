"""
AgriIntel AI
============

Main Streamlit application entry point.

This module is intentionally lightweight.

Responsibilities
----------------
1. Configure the Streamlit application.
2. Apply global application styling.
3. Render the application sidebar.
4. Control application navigation.
5. Delegate workspace rendering to view modules.

Business logic, data processing, reasoning logic, charts,
maps and reusable UI components MUST NOT be implemented here.

Administrative geography is represented generically as an
"analysis unit". Country-specific terminology such as County,
Region, Province or District should be supplied through the
country configuration.

Application Architecture
------------------------
app/main.py
    -> app/views/
    -> app/components/
    -> app/services/

The ``views`` directory is intentionally used instead of
Streamlit's reserved ``pages`` directory. Navigation is managed
centrally by this module so that AgriIntel has one consistent
application navigation system.

Run
---
streamlit run app/main.py
"""

from pathlib import Path
import sys

import streamlit as st


# ============================================================
# PROJECT PATH
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# VIEW IMPORTS
# ============================================================

from app.views.data_review import render_data_review_page
from app.views.national import render_national_page
from app.views.unit import render_unit_page
from app.views.investment import render_investment_page
from app.views.explainability import render_explainability_page


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AgriIntel AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# GLOBAL STYLING
# ============================================================

def apply_global_styles() -> None:
    """
    Apply lightweight application-wide styling.

    Only genuinely global presentation rules belong here.
    View-specific styling should remain inside reusable
    components or the relevant view module.
    """

    st.markdown(
        """
        <style>

        /* ----------------------------------------------------
           Main application container
        ---------------------------------------------------- */

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1600px;
        }


        /* ----------------------------------------------------
           Headings
        ---------------------------------------------------- */

        h1 {
            font-weight: 700;
            letter-spacing: -0.02em;
        }

        h2 {
            font-weight: 650;
            letter-spacing: -0.015em;
        }

        h3 {
            font-weight: 600;
        }


        /* ----------------------------------------------------
           Sidebar
        ---------------------------------------------------- */

        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(128, 128, 128, 0.15);
        }


        /* ----------------------------------------------------
           Metric cards
        ---------------------------------------------------- */

        div[data-testid="stMetric"] {
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 12px;
            padding: 1rem;
        }


        /* ----------------------------------------------------
           Dataframes
        ---------------------------------------------------- */

        div[data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
        }


        /* ----------------------------------------------------
           Reduce unnecessary Streamlit visual clutter
        ---------------------------------------------------- */

        #MainMenu {
            visibility: hidden;
        }

        footer {
            visibility: hidden;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar() -> str:
    """
    Render the primary AgriIntel navigation.

    Returns
    -------
    str
        Selected AgriIntel workspace.
    """

    with st.sidebar:

        st.title("🌾 AgriIntel AI")

        st.caption(
            "Agricultural Investment Intelligence"
        )

        st.divider()

        page = st.radio(
            "AgriIntel workspace",
            options=[
                "Data & Evidence Review",
                "National Intelligence",
                "Unit Decision Profile",
                "Investment Explorer",
                "Evidence & Explainability",
            ],
            index=0,
            label_visibility="collapsed",
            key="agriintel_workspace",
        )

        st.divider()

        st.markdown(
            "##### Prototype"
        )

        st.caption(
            "Kenya • ADM1 Unit Level"
        )

        st.caption(
            "Evidence snapshot and investment reasoning prototype"
        )

        st.divider()

        st.caption(
            "AgriIntel converts heterogeneous agricultural evidence "
            "into explainable investment intelligence."
        )

    return page


# ============================================================
# APPLICATION HEADER
# ============================================================

def render_application_header() -> None:
    """
    Render the compact application-wide header.
    """

    col1, col2 = st.columns(
        [4, 1],
        vertical_alignment="center",
    )

    with col1:

        st.markdown(
            """
            # AgriIntel AI
            **AI-Powered Agricultural Investment Intelligence Platform**
            """
        )

    with col2:

        st.markdown(
            """
            <div style="
                text-align:right;
                font-size:0.85rem;
                opacity:0.7;
                padding-top:0.8rem;
            ">
                Kenya Prototype
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# VIEW ROUTER
# ============================================================

def render_view(view_name: str) -> None:
    """
    Route the selected AgriIntel workspace to its view renderer.

    Parameters
    ----------
    view_name : str
        Name of the workspace selected from the sidebar.
    """

    view_routes = {
        "Data & Evidence Review":
            render_data_review_page,

        "National Intelligence":
            render_national_page,

        "Unit Decision Profile":
            render_unit_page,

        "Investment Explorer":
            render_investment_page,

        "Evidence & Explainability":
            render_explainability_page,
    }

    renderer = view_routes.get(
        view_name
    )

    if renderer is None:

        st.error(
            f"Unknown AgriIntel workspace: {view_name}"
        )

        return

    renderer()


# ============================================================
# MAIN APPLICATION
# ============================================================

def main() -> None:
    """
    Run the AgriIntel Streamlit application.
    """

    apply_global_styles()

    selected_view = render_sidebar()

    render_application_header()

    st.divider()

    render_view(
        selected_view
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()