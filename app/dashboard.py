"""CropShield — Multi-Page Streamlit Application Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.components.ui_helpers import inject_global_css
from app.pages.advisory_safety import render_advisory_safety
from app.pages.diagnostics import render_diagnostics
from app.pages.field_zones import render_field_zones
from app.pages.overview import render_overview
from app.pages.research_tab import render_research_tab


def page_overview() -> None:
    render_overview(REPO_ROOT)


def page_diagnostics() -> None:
    render_diagnostics(REPO_ROOT)


def page_zones() -> None:
    render_field_zones(REPO_ROOT)


def page_advisory() -> None:
    render_advisory_safety(REPO_ROOT)


def page_research() -> None:
    render_research_tab(REPO_ROOT)


def main() -> None:
    st.set_page_config(
        page_title="CropShield | Precision Crop Decision AI",
        page_icon=str(REPO_ROOT / "app" / "assets" / "cropshield_mark.svg"),
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    inject_global_css(REPO_ROOT)

    logo_full = REPO_ROOT / "app" / "assets" / "cropshield_logo.svg"
    logo_mark = REPO_ROOT / "app" / "assets" / "cropshield_mark.svg"
    if logo_full.is_file() and logo_mark.is_file():
        st.logo(str(logo_full), size="large", icon_image=str(logo_mark))

    p_overview = st.Page(page_overview, title="Overview", icon=":material/shield:", url_path="overview", default=True)
    p_diagnostics = st.Page(page_diagnostics, title="Diagnostics Lab", icon=":material/biotech:", url_path="diagnostics")
    p_zones = st.Page(page_zones, title="Field Zone Map", icon=":material/grid_view:", url_path="zones")
    p_advisory = st.Page(page_advisory, title="Advisory & Safety", icon=":material/local_hospital:", url_path="advisory")
    p_research = st.Page(page_research, title="Research & Benchmarks", icon=":material/analytics:", url_path="research")

    st.session_state["_pages"] = {
        "overview": p_overview,
        "diagnostics": p_diagnostics,
        "zones": p_zones,
        "advisory": p_advisory,
        "research": p_research,
    }

    pg = st.navigation([p_overview, p_diagnostics, p_zones, p_advisory, p_research], position="top")
    pg.run()


if __name__ == "__main__":
    main()
