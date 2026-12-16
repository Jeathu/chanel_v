import streamlit as st
from PIL import Image
from app.components import render_results_grid

VIS_MODELS = {"CLIP ViT-B/32": "clip", "ResNet-50": "resnet50"}
TXT_MODELS = {"CLIP Texte": "clip_text", "SBERT Multilingue": "sbert", "TF-IDF": "tfidf"}


def render_combined_search(engine):
    st.caption(
        "Combinez une image et une description textuelle. "
        "Ajustez la pondération α entre la similarité visuelle et la similarité textuelle."
    )

    col_left, col_right = st.columns([1.3, 1], gap="large")

    with col_left:
        uploaded = st.file_uploader(
            "Image requête (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="comb_uploader",
        )
        if st.button("Utiliser une image du catalogue", key="comb_sample_btn"):
            sample = engine.df_vis.sample(1).iloc[0]
            st.session_state["comb_sample_path"] = sample["disk_path"]
            st.session_state["comb_sample_name"] = str(sample.get("title_clean", sample["product_code"]))

        query_text = st.text_area(
            "Description textuelle associée",
            placeholder="Ex. : classic black leather bag with gold chain",
            height=90,
            key="comb_text",
        )

        alpha = st.slider(
            "Pondération α (Visuel vs Textuel)",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Score final = α × Sim_Visuelle + (1 − α) × Sim_Textuelle",
            key="comb_alpha",
        )
        st.caption(f"Répartition actuelle : {alpha:.0%} Visuel  ·  {1 - alpha:.0%} Textuel")

        m1, m2 = st.columns(2)
        with m1:
            vis_label = st.selectbox("Modèle visuel", list(VIS_MODELS.keys()), key="comb_vis")
        with m2:
            txt_label = st.selectbox("Modèle textuel", list(TXT_MODELS.keys()), key="comb_txt")

        launch = st.button("Lancer la recherche combinée", type="primary", use_container_width=True, key="comb_run_btn")

    query_img = None
    caption = ""
    if uploaded is not None:
        query_img = Image.open(uploaded)
        caption = uploaded.name
    elif "comb_sample_path" in st.session_state:
        query_img = Image.open(st.session_state["comb_sample_path"])
        caption = st.session_state.get("comb_sample_name", "Exemple du catalogue")

    with col_right:
        if query_img is not None:
            st.image(query_img, caption=caption, width=260)
        else:
            st.info("Aucune image sélectionnée.")

    if launch:
        if query_img is None or not query_text.strip():
            st.warning("Veuillez fournir à la fois une image et une description textuelle.")
            return

        with st.spinner("Calcul de la similarité combinée..."):
            results = engine.recommend_combined(
                query_img=query_img,
                query_text=query_text.strip(),
                alpha=alpha,
                top_k=10,
                visual_method=VIS_MODELS[vis_label],
                text_method=TXT_MODELS[txt_label],
            )
        st.divider()
        st.subheader(f"Top 10 recommandations combinées (α = {alpha:.2f})")
        render_results_grid(results, show_details=True)