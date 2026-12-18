import streamlit as st

st.set_page_config(
    page_title="CHANEL - Recommandation Multimodale",
    layout="wide",
    initial_sidebar_state="collapsed",
)

from modules.app.config import DEFAULT_DATA_DIR
from modules.app.engine import ChanelEngine
from modules.app.ui.styles import apply_styles, render_header
from modules.app.ui.ui_image import render_image_search
from modules.app.ui.ui_text import render_text_search
from modules.app.ui.ui_combined import render_combined_search

apply_styles()


@st.cache_resource(show_spinner="Chargement du catalogue et des descripteurs...")
def load_engine():
    return ChanelEngine(data_dir=DEFAULT_DATA_DIR)


engine = load_engine()
render_header(len(engine.df_vis))

tab1, tab2, tab3 = st.tabs(
    [
        "Recherche par Image",
        "Recherche par Texte",
        "Recherche Combinée",
    ]
)

with tab1:
    render_image_search(engine)

with tab2:
    render_text_search(engine)

with tab3:
    render_combined_search(engine)
