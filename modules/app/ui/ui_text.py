import streamlit as st
from modules.app.components import render_results_grid
from modules.app.config import DEFAULT_TOP_K, TEXT_METHODS_UI

SUGGESTIONS = [
    "black quilted leather flap bag",
    "white tweed jacket",
    "pearl necklace gold",
    "sunglasses black frame",
]


def _apply_suggestion(text: str):
    st.session_state["txt_query_input"] = text


def render_text_search(engine):
    st.caption(
        f"Saisissez une description produit pour afficher les {DEFAULT_TOP_K} articles les plus similaires "
        "en termes de description sémantique."
    )

    c_input, c_model = st.columns([2.5, 1], gap="medium")
    with c_input:
        query_text = st.text_input(
            "Description recherchée",
            placeholder="Ex. : black quilted leather handbag with gold chain",
            key="txt_query_input",
        )
    with c_model:
        model_label = st.selectbox(
            "Descripteur textuel", list(TEXT_METHODS_UI.keys()), key="txt_model"
        )

    # Cas pratiques rapides via callback on_click
    st.caption("Exemples de requêtes :")
    q_cols = st.columns(len(SUGGESTIONS))
    for col, sug in zip(q_cols, SUGGESTIONS):
        with col:
            st.button(
                sug,
                use_container_width=True,
                key=f"sug_{sug}",
                on_click=_apply_suggestion,
                args=(sug,),
            )

    launch = st.button("Rechercher", type="primary", key="txt_run_btn")

    if launch:
        if not query_text.strip():
            st.warning("Veuillez saisir une description textuelle.")
            return

        with st.spinner("Recherche sémantique en cours..."):
            results = engine.recommend_by_text(
                query_text.strip(),
                top_k=DEFAULT_TOP_K,
                method=TEXT_METHODS_UI[model_label],
            )
        st.divider()
        st.subheader(f"Top {DEFAULT_TOP_K} recommandations textuelles — {model_label}")
        render_results_grid(results)
