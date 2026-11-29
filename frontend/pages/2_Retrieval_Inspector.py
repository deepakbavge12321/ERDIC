import streamlit as st
from erdic_ui.common import connection_sidebar
from erdic_ui.views import render_retrieval

st.set_page_config(page_title="ERDIC Retrieval", layout="wide")
render_retrieval(connection_sidebar())
