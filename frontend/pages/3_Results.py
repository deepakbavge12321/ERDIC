import streamlit as st
from erdic_ui.views import render_results

st.set_page_config(page_title="ERDIC Results", layout="wide")
render_results()
