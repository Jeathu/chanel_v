import streamlit as st
from PIL import Image, ImageOps

from modules.app.components import render_results_grid
from modules.app.config import DEFAULT_TOP_K, VISUAL_METHODS_UI


def render_image_search(engine):

    st.markdown("""
    <style>
    div[data-testid="column"] {
        min-width: 0 !important;
    }
    div[data-testid="stImage"] {
        width: 100%;
        overflow: hidden;
    }

    div[data-testid="stImage"] img {
        width: 100% !important;
        max-width: 100% !important;
        display: block;
    }

    </style>
    """, unsafe_allow_html=True)

    st.caption(
        "Importez une photographie de produit ou testez "
        "avec une pièce du catalogue "
        f"pour découvrir les {DEFAULT_TOP_K} articles "
        "les plus proches visuellement."
    )

    col_left, col_right = st.columns(
        [1.2, 1],
        gap="large"
    )

    with col_left:

        uploaded = st.file_uploader(
            "Image requête (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key="img_uploader",
        )

        model_label = st.selectbox(
            "Descripteur visuel",
            list(VISUAL_METHODS_UI.keys()),
            key="img_model"
        )

        c1, c2 = st.columns(2)

        with c1:

            if st.button(
                "Choisir un exemple aléatoire",
                use_container_width=True,
                key="img_sample_btn",
            ):

                sample = engine.df_vis.sample(1).iloc[0]

                st.session_state["img_sample_path"] = (
                    sample["disk_path"]
                )

                st.session_state["img_sample_name"] = str(
                    sample.get(
                        "title_clean",
                        sample["product_code"]
                    )
                )

        with c2:

            launch = st.button(
                "Rechercher",
                type="primary",
                use_container_width=True,
                key="img_run_btn",
            )
            
    query_img = None
    caption = ""

    if uploaded is not None:

        try:
            query_img = ImageOps.exif_transpose(
                Image.open(uploaded)
            ).convert("RGB")

            caption = uploaded.name

        except (OSError, ValueError):
            st.error("Impossible de lire cette image.")

    elif "img_sample_path" in st.session_state:

        try:
            query_img = ImageOps.exif_transpose(
                Image.open(
                    st.session_state["img_sample_path"]
                )
            ).convert("RGB")
            caption = st.session_state.get(
                "img_sample_name",
                "Exemple du catalogue"
            )
        except (OSError, ValueError):
            st.error("Impossible de charger l'image du catalogue.")

    with col_right:

        if query_img is not None:

            st.image(
                query_img,
                caption=caption,
                width=260
            )

        else:

            st.info("Aucune image sélectionnée.")
    if launch:

        if query_img is None:

            st.warning(
                "Veuillez charger une image "
                "ou sélectionner un exemple."
            )

            return

        with st.spinner(
            "Calcul des similarités visuelles..."
        ):

            results = engine.recommend_by_image(
                query_img,
                top_k=DEFAULT_TOP_K,
                method=VISUAL_METHODS_UI[model_label]
            )
        st.divider()

        st.subheader(
            f"Top {DEFAULT_TOP_K} recommandations visuelles "
            f"— {model_label}"
        )

        render_results_grid(results)
