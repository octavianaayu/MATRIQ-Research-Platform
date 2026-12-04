
import streamlit as st
from pathlib import Path


# ==========================================
# MATRIQ - SIDEBAR CONFIGURATION
# ==========================================

# Locate the main project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# MATRIQ logo location
LOGO_CANDIDATES = [
    PROJECT_DIR / "assets" / "MATRIQ_logo_transparent.png",
    PROJECT_DIR / "assets" / "MATRIQ_logo.png",
]
LOGO_PATH = next((path for path in LOGO_CANDIDATES if path.is_file()), LOGO_CANDIDATES[0])


# ==========================================
# NAVIGATION CALLBACK
# ==========================================

def select_page(page):
    st.session_state["matriq_navigation"] = page


# ==========================================
# SIDEBAR RENDERING
# ==========================================

def render_sidebar():

    with st.sidebar:

        # ----------------------------------
        # Initialize navigation state
        # ----------------------------------

        if "matriq_navigation" not in st.session_state:
            st.session_state["matriq_navigation"] = "Home"

        current_page = st.session_state["matriq_navigation"]

        # ----------------------------------
        # MATRIQ BRAND IDENTITY
        # ----------------------------------

        if LOGO_PATH.is_file():

            st.image(
                str(LOGO_PATH),
                width=250
            )

        else:

            st.error(
                "MATRIQ logo not found. "
                "Please check the MATRIQ logo file in the assets folder."
            )

        # ----------------------------------
        # Sidebar divider
        # ----------------------------------

        st.markdown(
            '<div class="sidebar-divider"></div>',
            unsafe_allow_html=True
        )

        # ----------------------------------
        # Navigation heading
        # ----------------------------------

        st.markdown(
            '<div class="nav-section-title">RESEARCH PLATFORM</div>',
            unsafe_allow_html=True
        )

        # ----------------------------------
        # Navigation menu
        # ----------------------------------

        menu_items = [
            ("Home", "home"),
            ("Research Overview", "dashboard"),
            ("Dataset Explorer & EDA", "database"),
            ("Mathematical Foundations & ML Lab", "functions"),
            ("Student Learning Profiles", "groups"),
            ("Model Evaluation & Optimization", "monitoring"),
            ("Explainable Risk Prediction", "psychology"),
            ("Research Documentation", "description"),
            ("About the Researcher", "person")
        ]

        for index, (label, icon) in enumerate(menu_items):

            is_selected = current_page == label

            st.button(
                label,
                key=f"button_nav_{index}",
                icon=f":material/{icon}:",
                use_container_width=True,
                type="primary" if is_selected else "secondary",
                on_click=select_page,
                args=(label,)
            )

        # ----------------------------------
        # Sidebar footer
        # ----------------------------------

        st.markdown(
            """
            <div class="sidebar-footer">
                MATRIQ RESEARCH PLATFORM
                <br>
                <span>EXPLAINABLE MACHINE LEARNING</span>
            </div>
            """,
            unsafe_allow_html=True
        )

        return current_page
