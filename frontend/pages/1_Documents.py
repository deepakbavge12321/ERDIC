import streamlit as st
from erdic_ui.common import connection_sidebar
from erdic_ui.views import render_documents

st.set_page_config(page_title="ERDIC Documents", layout="wide")
render_documents(connection_sidebar())
