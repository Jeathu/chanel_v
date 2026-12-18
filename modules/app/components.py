import streamlit as st
import pandas as pd
from PIL import Image, ImageOps


def render_results_grid(
    df: pd.DataFrame,
    n_cols: int = 4,
    show_details: bool = False
):

    if df is None or df.empty:
        st.info("Aucun article correspondant trouvé.")
        return

    n_cols = max(1, n_cols)

    records = df.to_dict("records")

    for start in range(0, len(records), n_cols):
        row_items = records[start:start + n_cols]
        cols = st.columns(n_cols, gap="medium")

        for col, item in zip(cols, row_items):

            with col:
                with st.container(border=True):

                    img_path = item.get("disk_path")

                    if img_path:
                        try:
                            with Image.open(img_path) as source:
                                img = ImageOps.exif_transpose(source)
                                img = img.convert("RGB")

                                img = ImageOps.contain(
                                    img,
                                    (500, 500)
                                )

                                
                                canvas = Image.new(
                                    "RGB",
                                    (500, 500),
                                    color=(245, 245, 245)
                                )

                                
                                x = (500 - img.width) // 2
                                y = (500 - img.height) // 2

                                canvas.paste(img, (x, y))

                            st.image(
                                canvas,
                                use_container_width=True
                            )

                        except (OSError, ValueError):
                            st.caption("Image indisponible")

              
                    cat = str(
                        item.get("category2_code", "")
                    ).strip()

                    title = str(
                        item.get(
                            "title_clean",
                            item.get("title", "Produit Chanel")
                        )
                    ).strip()

                    short_title = (
                        f"{title[:52]}…"
                        if len(title) > 52
                        else title
                    )

                    if cat:
                        st.caption(cat.upper())

                    st.markdown(f"**{short_title}**")

                    
                    price = item.get("price_eur")

                    if pd.notna(price):
                        try:
                            st.write(
                                f"{float(price):,.0f} €"
                            )
                        except (ValueError, TypeError):
                            pass

                   
                    rank = item.get("rank", "")
                    score = item.get("similarity_score", 0.0)

                    if (
                        show_details
                        and "visual_score" in item
                        and "text_score" in item
                    ):
                        st.caption(
                            f"#{rank} · Score {score:.3f} "
                            f"(Visuel {item['visual_score']:.2f} | "
                            f"Texte {item['text_score']:.2f})"
                        )
                    else:
                        st.caption(
                            f"#{rank} · Similarité {score:.3f}"
                        )
