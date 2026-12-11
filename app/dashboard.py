"""Main CropShield multi-page Streamlit application router."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.components.i18n import get_active_lang
from app.components.ui_helpers import inject_global_css
from app.views.advisory_safety import render_advisory_safety
from app.views.ask_cropshield import render_ask_cropshield
from app.views.diagnostics import render_diagnostics
from app.views.field_zones import render_field_zones
from app.views.overview import render_overview
from app.views.research_tab import render_research_tab
from app.views.voice_assistant import render_voice_assistant
from src.i18n.catalog import t


def main() -> None:
    """Configure CropShield multi-page shell and route active views in selected language."""
    lang = get_active_lang()
    st.set_page_config(
        page_title=t("app.page_title", lang),
        page_icon=":shield:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_global_css()

    pages = [
        st.Page(render_overview, title=t("nav.overview", lang), icon=":material/shield:", url_path="overview", default=True),
        st.Page(render_diagnostics, title=t("nav.diagnostics", lang), icon=":material/biotech:", url_path="diagnostics"),
        st.Page(render_field_zones, title=t("nav.zones", lang), icon=":material/grid_view:", url_path="zones"),
        st.Page(render_advisory_safety, title=t("nav.advisory", lang), icon=":material/medication:", url_path="advisory"),
        st.Page(render_ask_cropshield, title=t("nav.chat", lang), icon=":material/chat:", url_path="ask"),
        st.Page(render_voice_assistant, title=t("nav.voice", lang), icon=":material/record_voice_over:", url_path="voice"),
        st.Page(render_research_tab, title=t("nav.research", lang), icon=":material/analytics:", url_path="research"),
    ]
    nav = st.navigation(pages, position="top")
    nav.run()


if __name__ == "__main__":
    main()
