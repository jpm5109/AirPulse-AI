"""Per-session appearance for the Streamlit dashboard."""

from pathlib import Path

import streamlit as st


def apply_apple_theme():
    """Load the shared Apple theme and layer Liquid Glass over it by default."""
    folder = Path(__file__).parent
    css = (folder / "style.css").read_text(encoding="utf-8")
    if st.session_state.get("dark_mode", True):
        css += (folder / "dark.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
