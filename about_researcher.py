from pathlib import Path

import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
PROFILE_IMAGE = PROJECT_DIR / "assets" / "octaviana_profile.webp"


def _render_header():
    """Use the same MATRIQ hero typography as the other research modules."""
    st.html(
        """
        <div class="hero-label">MATRIQ RESEARCH PLATFORM</div>
        <h1 class="hero-title">About the Researcher</h1>
        <div class="hero-description">
            Meet the researcher behind MATRIQ and acknowledge the academic
            guidance that supports this research project.
        </div>
        """
    )


def render_about_researcher():
    """Render the About the Researcher page."""
    _render_header()

    st.markdown("")

    profile_col, details_col = st.columns([0.8, 2.2], gap="large",
                                          vertical_alignment="center")

    with profile_col:
        if PROFILE_IMAGE.is_file():
            st.image(
                str(PROFILE_IMAGE),
                width=240,
                output_format="auto"
            )
        else:
            st.warning(
                "Profile photograph not found. Please place "
                "`octaviana_profile.webp` in the project's `assets` folder."
            )

    with details_col:
        st.markdown("### Octaviana Ayu Harini")
        st.markdown(
            """
            **Master's Student in Data Science**  
            Universitas Kristen Satya Wacana (UKSW)
            """
        )
        st.write(
            "Her academic interests include the application of data science, "
            "machine learning, and explainable artificial intelligence to "
            "educational research."
        )

    st.markdown("---")

    st.markdown("## About MATRIQ")
    st.write(
        "MATRIQ (Mathematics Trajectory Intelligence & Quantification) is a "
        "research project exploring how explainable machine learning can "
        "support the early identification of mathematics underachievement. "
        "The platform aims to provide interpretable analytical insights that "
        "can inform educational decision-making while complementing—not "
        "replacing—teachers' professional judgment."
    )

    st.markdown("---")

    st.markdown("## Acknowledgements")
    st.write(
        "I would like to express my sincere appreciation to the lecturers "
        "of the Data Science programme at Universitas Kristen Satya Wacana "
        "for their knowledge, academic guidance, and valuable contributions "
        "throughout my studies and the development of this research project."
    )

    lecturers = [
        "Prof. Hanna Arini Parhusip, M.Sc.nat",
        "Dr. Suryasatriya Trihandaru, M.Sc.nat",
        "Dr. Bambang Susanto, M.S.",
        "Prof. Dr. Eko Soediyono, M.Kom",
        "Denny Indrajaya, S.Si., M.Si.D",
    ]

    for lecturer in lecturers:
        st.markdown(f"- {lecturer}")

    st.write(
        "Their support and guidance are sincerely appreciated."
    )
