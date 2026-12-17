import streamlit as st


def apply_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;500;600&family=Inter:wght@300;400;500&display=swap');

        /* Masquer la sidebar et les menus Streamlit par défaut */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        #MainMenu,
        footer {
            display: none !important;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 1.5rem !important;
            padding-bottom: 3rem !important;
        }

        /* Police globale sans écraser les classes st-* des icônes */
        html, body {
            font-family: 'Inter', sans-serif;
        }

        /* En-tête Chanel style site officiel */
        .maison-nav {
            text-align: center;
            padding: 1.5rem 0 1.2rem;
            border-bottom: 1px solid rgba(128, 128, 128, 0.22);
            margin-bottom: 1.5rem;
        }
        .maison-brand {
            font-family: 'Cormorant Garamond', Georgia, serif;
            font-size: 2.6rem;
            font-weight: 500;
            letter-spacing: 0.38em;
            text-transform: uppercase;
            margin: 0;
        }
        .maison-sub {
            font-size: 0.7rem;
            letter-spacing: 0.24em;
            text-transform: uppercase;
            opacity: 0.55;
            margin-top: 0.35rem;
        }

        /* Onglets horizontaux centrés façon menu de site */
        div[data-testid="stTabs"] [role="tablist"] {
            justify-content: center;
            gap: 2.2rem;
            border-bottom: 1px solid rgba(128, 128, 128, 0.2);
            margin-bottom: 1.5rem;
        }
        div[data-testid="stTabs"] button[role="tab"] {
            font-size: 0.74rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            font-weight: 500;
            padding: 0.75rem 0.25rem;
        }

        /* Boutons sobres */
        div[data-testid="stButton"] > button[kind="primary"] {
            border-radius: 0px;
            font-size: 0.72rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            padding: 0.65rem 1.8rem;
        }
        div[data-testid="stButton"] > button[kind="secondary"] {
            border-radius: 0px;
            font-size: 0.72rem;
            letter-spacing: 0.12em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(n_products: int):
    st.markdown(
        f"""
        <div class="maison-nav">
            <div class="maison-brand">CHANEL</div>
            <div class="maison-sub">
                Recommandation Multimodale · {n_products} Pièces Indexées · Similarité Cosinus
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
