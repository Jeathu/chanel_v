from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

from app import config as cfg
from app.catalog import load_catalog, load_fusion_config, load_npz_embeddings
from app.encoders import QueryEncoders
from app.fusion import compute_deep_fusion_scores, load_fusion_models


class ChanelEngine:
    """Façade légère qui coordonne configuration, catalogue, encodeurs et fusion."""

    def __init__(self, data_dir: str | Path = cfg.DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)
        self.results_dir = self.data_dir / cfg.RESULTS_SUBDIR
        self.fusion_dir = self.results_dir / cfg.FUSION_SUBDIR
        self.device = cfg.DEVICE

        self.df_vis, self.catalog_codes = load_catalog(self.data_dir)
        self.vis_embeddings = load_npz_embeddings(
            self.results_dir / cfg.VISUAL_EMB_FILENAME, self.catalog_codes
        )
        self.text_embeddings = load_npz_embeddings(
            self.results_dir / cfg.TEXTUAL_EMB_FILENAME, self.catalog_codes
        )

        self.fusion_config = load_fusion_config(self.fusion_dir)
        self.fusion_embeddings = load_npz_embeddings(
            self.fusion_dir / cfg.FUSION_EMB_FILENAME,
            self.catalog_codes,
            keys=cfg.FUSION_EMB_KEYS,
        )
        self.fusion_models = load_fusion_models(
            self.fusion_dir,
            self.vis_embeddings,
            self.text_embeddings,
            self.fusion_config,
            self.device,
        )
        self.encoders = QueryEncoders(self.results_dir, self.df_vis, self.device)

    def _top_k_df(self, sims: np.ndarray, top_k: int, **extra_cols) -> pd.DataFrame:
        top_idx = np.argsort(sims)[::-1][:top_k]
        res = self.df_vis.iloc[top_idx].copy()
        res["similarity_score"] = sims[top_idx]
        for col, vals in extra_cols.items():
            res[col] = vals[top_idx] if isinstance(vals, np.ndarray) else vals
        res["rank"] = range(1, len(top_idx) + 1)
        return res

    def recommend_by_image(
        self,
        query_img: Image.Image,
        top_k: int = cfg.DEFAULT_TOP_K,
        method: str = cfg.DEFAULT_VISUAL_METHOD,
    ) -> pd.DataFrame:
        cat_mat = self.vis_embeddings.get(method)
        if cat_mat is None:
            raise KeyError(f"Embeddings visuels '{method}' introuvables.")
        q_vec = self.encoders.encode_image(query_img, method=method)
        return self._top_k_df(cosine_similarity(q_vec, cat_mat)[0], top_k)

    def recommend_by_text(
        self,
        query_text: str,
        top_k: int = cfg.DEFAULT_TOP_K,
        method: str = cfg.DEFAULT_TEXT_METHOD,
    ) -> pd.DataFrame:
        if method == "tfidf":
            self.text_embeddings["tfidf"] = self.encoders.ensure_tfidf()
        cat_mat = self.text_embeddings.get(method)
        if cat_mat is None:
            raise KeyError(f"Embeddings textuels '{method}' introuvables.")
        q_vec = self.encoders.encode_text(query_text, method=method)
        return self._top_k_df(cosine_similarity(q_vec, cat_mat)[0], top_k)

    def recommend_combined(
        self,
        query_img: Image.Image,
        query_text: str,
        alpha: float | None = None,
        top_k: int = cfg.DEFAULT_TOP_K,
        fusion_type: str = "auto",
        visual_method: str = cfg.DEFAULT_VISUAL_METHOD,
        text_method: str = cfg.DEFAULT_TEXT_METHOD,
    ) -> pd.DataFrame:
        if fusion_type == "auto":
            best = self.fusion_config.get("best_method", "")
            if "MLP" in best and "blackbox_mlp" in self.fusion_models:
                fusion_type = "blackbox_mlp"
            elif "GMU" in best and "gmu" in self.fusion_models:
                fusion_type = "gmu"
            else:
                fusion_type = "late"

        if fusion_type in ("blackbox_mlp", "gmu") and fusion_type in self.fusion_models:
            q_v = self.encoders.encode_image(
                query_img, method=self.fusion_config["vis_key"]
            )
            q_t = self.encoders.encode_text(
                query_text, method=self.fusion_config["txt_key"]
            )
            sims, gate_val = compute_deep_fusion_scores(
                self.fusion_models[fusion_type],
                self.fusion_embeddings[fusion_type],
                q_v,
                q_t,
                self.device,
            )
            extra = {"gmu_vis_weight": gate_val} if gate_val is not None else {}
            return self._top_k_df(sims, top_k, **extra)

        if alpha is None:
            alpha = float(self.fusion_config.get("best_alpha", 0.75))
        if text_method == "tfidf":
            self.text_embeddings["tfidf"] = self.encoders.ensure_tfidf()
        cat_vis, cat_txt = self.vis_embeddings.get(
            visual_method
        ), self.text_embeddings.get(text_method)
        if cat_vis is None or cat_txt is None:
            raise KeyError("Embeddings visuels ou textuels manquants.")

        sim_vis = cosine_similarity(
            self.encoders.encode_image(query_img, method=visual_method), cat_vis
        )[0]
        sim_txt = cosine_similarity(
            self.encoders.encode_text(query_text, method=text_method), cat_txt
        )[0]
        combined = alpha * sim_vis + (1.0 - alpha) * sim_txt
        return self._top_k_df(combined, top_k, visual_score=sim_vis, text_score=sim_txt)
