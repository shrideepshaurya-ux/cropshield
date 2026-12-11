"""Ask CropShield Page: Dedicated Grounded Bilingual/Trilingual Q&A Assistant."""

from __future__ import annotations

from app.components.chat_panel import render_chat_panel
from app.components.ui_helpers import render_honest_statement, render_page_header


def render_ask_cropshield() -> None:
    """Render full-page Ask CropShield grounded assistant in selected language."""
    lang = render_page_header("chat.header_title", "chat.header_sub", key_suffix="ask_chat")
    render_chat_panel(lang=lang, key_prefix="page_ask", compact=False)
    render_honest_statement(lang)
