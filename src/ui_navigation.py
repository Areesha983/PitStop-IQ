"""Shared navigation for the legacy Streamlit pages directory."""
import streamlit as st


def render_navigation():
    st.markdown('''<style>
    [data-testid="stSidebarNav"] {display:none;}
    </style>''', unsafe_allow_html=True)
    with st.sidebar:
        st.markdown('''<div style="font-size:26px;font-weight:900;letter-spacing:1px;color:white;">PITSTOP <span style="color:#e10600;">IQ</span></div><div style="font-size:10px;letter-spacing:2px;color:#8493a5;">RACE INTELLIGENCE SYSTEM</div>''', unsafe_allow_html=True)
        st.divider()
        st.page_link('app.py', label='Single Lap Intelligence', icon='🏎️')
        st.page_link('pages/01_Race_Strategy_Explorer.py', label='Race Strategy Explorer', icon='📊')
        st.page_link('pages/02_Model_Insights.py', label='Model Insights', icon='📈')
        st.divider()
