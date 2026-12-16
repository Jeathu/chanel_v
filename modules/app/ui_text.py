import streamlit as st
from app.components import render_results_grid

TXT_MODELS = {
    "CLIP Texte": "clip_text",
    "SBERT Multilingue": "sbert",
    "TF-IDF": "tfidf",
}

SUGGESTIONS = [
    "black quilted leather flap bag",
    "white tweed jacket",
    "pearl necklace gold",
    "sunglasses black frame",
]


def render_text_search(engine):
    st.caption(
        "Saisissez une description produit pour afficher les 10 articles les plus similaires "
        "en termes de description sémantique."
    )

    c_input, c_model = st.columns([2.5, 1], gap="medium")
    with c_input:
        query_text = st.text_input(
            "Description recherchée",
            value=st.session_state.get("txt_query_prefill", ""),
            placeholder="Ex. : black quilted leather handbag with gold chain",
            key="txt_query_input",
        )
    with c_model:
        model_label = st.selectbox("Descripteur textuel", list(TXT_MODELS.keys()), key="txt_model")

    # Cas pratiques rapides pour tester/valider la plateforme
    st.caption("Exemples de requêtes :")
    q_cols = st.columns(len(SUGGESTIONS))
    for col, sug in zip(q_cols, SUGGESTIONS):
        with col:
            if st.button(sug, use_container_width=True, key=f"sug_{sug}"):
                st.session_state["txt_query_prefill"] = sug
                st.rerun()

    launch = st.button("Rechercher", type="primary", key="txt_run_btn")

    if launch:
        if not query_text.strip():
            st.warning("Veuillez saisir une description textuelle.")
            return

        with st.spinner("Recherche sémantique en cours..."):
            results = engine.recommend_by_text(
                query_text.strip(), top_k=10, method=TXT_MODELS[model_label]
            )
        st.divider()
        st.subheader(f"Top 10 recommandations textuelles — {model_label}")
        render_results_grid(results)