"""Shared look: signal colours and the few HTML pieces the desks use."""

from __future__ import annotations

from html import escape

import streamlit as st

GREEN, AMBER, RED, BLUE, GREY = "#3fb950", "#d29922", "#f85149", "#58a6ff", "#8b949e"

SIGNAL_COLOR = {
    "ENTRY CONFIRMED": GREEN, "WATCH": AMBER, "WAIT": GREY,
    "INVALIDATED": RED, "MANAGE POSITION": BLUE, "EXIT": RED,
}

CSS = """
<style>
.block-container {padding-top: 2.6rem;}
.desk-card {background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.13);border-radius:8px;
  padding:12px 16px;margin-bottom:4px;}
.desk-top {display:flex;flex-wrap:wrap;gap:6px 16px;align-items:baseline;}
.desk-line {display:flex;flex-wrap:wrap;gap:4px 14px;align-items:baseline;
  padding:7px 16px;border-bottom:1px solid rgba(255,255,255,.1);}
.desk-pill {font-size:12px;font-weight:700;padding:3px 9px;border-radius:4px;
  color:#0d1117;white-space:nowrap;}
.desk-tkr {font-size:20px;font-weight:700;color:#e6edf3;}
.desk-main {font-size:16px;font-weight:600;color:#e6edf3;}
.desk-sub {font-size:13px;color:#8b949e;}
.desk-why {font-size:14px;color:#e6edf3;margin:6px 0 8px;}
.desk-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));
  gap:8px 14px;font-variant-numeric:tabular-nums;}
.desk-k {font-size:12px;color:#8b949e;}
.desk-v {font-size:15px;font-weight:600;color:#e6edf3;}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def pill(text: str, color: str) -> str:
    return f'<span class="desk-pill" style="background:{color}">{escape(text)}</span>'


def cell(label: str, value: str, color: str = "") -> str:
    style = f' style="color:{color}"' if color else ""
    return (
        f'<div><div class="desk-k">{escape(label)}</div>'
        f'<div class="desk-v"{style}>{escape(value)}</div></div>'
    )


def signed(v: float) -> str:
    return f"{'+' if v >= 0 else '−'}${abs(v):,.0f}"
