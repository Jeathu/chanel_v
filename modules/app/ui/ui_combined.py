import pandas as pd
import streamlit as st
from PIL import Image

from app.components import render_results_grid
from app.config import (
    DEFAULT_TOP_K,
    FUSION_METHODS_UI,
    TEXT_METHODS_UI,
    VISUAL_METHODS_UI,
)


def render_combined_search(engine):
    st.caption(
        f"Combinez une image et une description textuelle pour obtenir les {DEFAULT_TOP_K} "
        "articles les plus pertinents selon la stratégie de fusion choisie."
    )

    col_left, col_right = st.columns([1.3, 1], gap="large")

    with col_left:
        fusion_label = st.selectbox(
            "Méthode de fusion",
            list(FUSION_METHODS_UI.keys()),
            key="comb_fusion_type",
        )
        fusion_type = FUSION_METHODS_UI[fusion_label]

        uploaded = st.file_uploader(
            "Image requête (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="comb_uploader",
        )
        if st.button("Utiliser une image du catalogue", key="comb_sample_btn"):
            sample = engine.df_vis.sample(1).iloc[0]
            st.session_state["comb_sample_path"] = sample["disk_path"]
            st.session_state["comb_sample_name"] = str(
                sample.get("title_clean", sample["product_code"])
            )

        query_text = st.text_area(
            "Description textuelle associée",
            placeholder="Ex. : classic black leather bag with gold chain",
            height=90,
            key="comb_text",
        )

        default_alpha = float(engine.fusion_config.get("best_alpha", 0.75))
        alpha = default_alpha
        vis_method = "clip"
        txt_method = "clip_text"

        if fusion_type == "late":
            alpha = st.slider(
                "Pondération (Visuel vs Textuel)",
                min_value=0.0,
                max_value=1.0,
                value=default_alpha,
                step=0.05,
                help="Score final = α × Sim_Visuelle + (1 − α) × Sim_Textuelle",
                key="comb_alpha",
            )
            st.caption(
                f"Répartition actuelle : {alpha:.0%} Visuel · {1 - alpha:.0%} Textuel"
            )

            m1, m2 = st.columns(2)
            with m1:
                vis_label = st.selectbox(
                    "Modèle visuel", list(VISUAL_METHODS_UI.keys()), key="comb_vis"
                )
                vis_method = VISUAL_METHODS_UI[vis_label]
            with m2:
                txt_label = st.selectbox(
                    "Modèle textuel", list(TEXT_METHODS_UI.keys()), key="comb_txt"
                )
                txt_method = TEXT_METHODS_UI[txt_label]
        else:
            vk = engine.fusion_config.get("vis_key", "resnet50_finetuned")
            tk = engine.fusion_config.get("txt_key", "sbert")
            st.caption(f"Encodeurs utilisés par le modèle de fusion : `{vk}` + `{tk}`")

        launch = st.button(
            "Lancer la recherche combinée",
            type="primary",
            use_container_width=True,
            key="comb_run_btn",
        )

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
            st.warning(
                "Veuillez fournir à la fois une image et une description textuelle."
            )
            return

        with st.spinner("Calcul de la similarité combinée..."):
            results = engine.recommend_combined(
                query_img=query_img,
                query_text=query_text.strip(),
                alpha=alpha,
                top_k=DEFAULT_TOP_K,
                fusion_type=fusion_type,
                visual_method=vis_method,
                text_method=txt_method,
            )

        st.divider()
        titre = (
            f"Top {DEFAULT_TOP_K} recommandations — {fusion_label} (α = {alpha:.2f})"
            if fusion_type == "late"
            else f"Top {DEFAULT_TOP_K} recommandations — {fusion_label}"
        )
        st.subheader(titre)

        if "gmu_vis_weight" in results.columns and pd.notna(
            results["gmu_vis_weight"].iloc[0]
        ):
            gw = float(results["gmu_vis_weight"].iloc[0])
            st.caption(
                f"Pondération dynamique GMU sur cette requête : {gw:.0%} Visuel · {1 - gw:.0%} Textuel"
            )

        render_results_grid(results, show_details=(fusion_type == "late"))
