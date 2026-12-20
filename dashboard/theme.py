"""Presentation only. Keep the Apple light theme separate from the page logic."""

from pathlib import Path

import streamlit as st


def apply_apple_theme():
    """Inject the bundled stylesheet after page configuration on every rerun."""
    css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
