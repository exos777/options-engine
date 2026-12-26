"""
Optional password gate.

Set APP_PASSWORD (environment variable or Streamlit secret) and the whole
app asks for it once per browser session. Without it the app is open to
anyone with the link, so account data is kept in the browser session only
and never written to the shared database (see ui/personal_data.py).
"""

from __future__ import annotations

import hmac
import os

import streamlit as st

_OK_KEY = "_auth_ok"


def _clean(raw: str) -> str:
    """Drop spaces and wrapping quotes, which Railway keeps as typed."""
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return value


def app_password() -> str:
    value = _clean(os.environ.get("APP_PASSWORD", ""))
    if value:
        return value
    try:
        return _clean(str(st.secrets.get("APP_PASSWORD") or ""))
    except Exception:  # noqa: BLE001 — no secrets file
        return ""


def require_login() -> None:
    """Stop the page until the password is entered. No-op when none is set."""
    password = app_password()
    if not password or st.session_state.get(_OK_KEY):
        return
    st.title("Options Desk")
    with st.form("login"):
        entered = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Open", type="primary")
    if submitted:
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state[_OK_KEY] = True
            st.rerun()
        st.error("That password isn't right.")
    st.stop()
