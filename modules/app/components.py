import streamlit as st
import pandas as pd


def render_results_grid(df: pd.DataFrame, n_cols: int = 4, show_details: bool = False):
    """Affiche les articles recommandés sous forme de grille éditoriale propre."""
    if df is None or df.empty:
        st.info("Aucun article correspondant trouvé.")
        return

    records = df.to_dict("records")
    for start in range(0, len(records), n_cols):
        row_items = records[start : start + n_cols]
        cols = st.columns(n_cols, gap="medium")

        for col, item in zip(cols, row_items):
            with col:
                with st.container(border=True):
                    img_path = item.get("disk_path")
                    if img_path:
                        st.image(img_path, use_container_width=True)

                    cat = str(item.get("category2_code", "")).strip()
                    title = str(item.get("title_clean", item.get("title", "Produit Chanel"))).strip()
                    short_title = f"{title[:52]}…" if len(title) > 52 else title

                    if cat:
                        st.caption(cat.upper())
                    st.markdown(f"**{short_title}**")

                    price = item.get("price_eur")
                    if pd.notna(price):
                        try:
                            st.write(f"{float(price):,.0f} €")
                        except (ValueError, TypeError):
                            pass

                    rank = item.get("rank", "")
                    score = item.get("similarity_score", 0.0)
                    if show_details and "visual_score" in item and "text_score" in item:
                        st.caption(
                            f"#{rank} · Score {score:.3f} "
                            f"(Visuel {item['visual_score']:.2f} | Texte {item['text_score']:.2f})"
                        )
                    else:
                        st.caption(f"#{rank} · Similarité {score:.3f}")