import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from transformers import (
    CLIPProcessor,
    CLIPModel,
    CLIPTokenizer,
    AutoTokenizer,
    AutoModel,
)


class ChanelEngine:
    """Moteur de recommandation multimodal (Image, Texte, Combiné)."""

    def __init__(self, data_dir: str | Path = "data"):
        self.data_dir = Path(data_dir)
        self.img_dir = self.data_dir / "images"
        self.results_dir = self.data_dir / "results"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Chargement du catalogue nettoyé
        csv_path = self.data_dir / "dataset_clean.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Catalogue introuvable : {csv_path}")

        df_all = pd.read_csv(csv_path)
        if "has_valid_image" in df_all.columns:
            df_vis = df_all[df_all["has_valid_image"]].copy()
        else:
            df_vis = df_all.copy()

        df_vis["disk_path"] = df_vis["product_code"].apply(self._find_image_path)
        self.df_vis = df_vis[df_vis["disk_path"].apply(os.path.exists)].reset_index(
            drop=True
        )
        self.catalog_codes = self.df_vis["product_code"].astype(str).tolist()

        # 2. Chargement des embeddings pré-calculés
        self.vis_embeddings: dict[str, np.ndarray] = {}
        self.text_embeddings: dict[str, np.ndarray] = {}
        self._load_embeddings()

        # 3. Modèles chargés à la demande (lazy loading)
        self._clip_model = None
        self._clip_proc = None
        self._clip_tok = None
        self._resnet = None
        self._sbert_model = None
        self._sbert_tok = None
        self._tfidf = None

    def _find_image_path(self, code: str) -> str:
        code = str(code)
        for ext in (".jpg", ".png", ".jpeg", ".webp", ".JPG", ".PNG"):
            p = self.img_dir / f"{code}{ext}"
            if p.exists():
                return str(p)
        return str(self.img_dir / f"{code}.jpg")

    def _align_to_catalog(self, matrix: np.ndarray, codes) -> np.ndarray:
        """Aligne une matrice d'embeddings sur l'ordre exact de self.df_vis."""
        if codes is None or len(codes) == len(self.df_vis):
            return matrix[: len(self.df_vis)]
        code_to_idx = {str(c): i for i, c in enumerate(codes)}
        indices = [code_to_idx[c] for c in self.catalog_codes if c in code_to_idx]
        if len(indices) == len(self.df_vis):
            return matrix[indices]
        return matrix[: len(self.df_vis)]

    def _load_embeddings(self):
        vis_path = self.results_dir / "visual_embeddings.npz"
        if vis_path.exists():
            data = np.load(vis_path, allow_pickle=True)
            codes = data["product_codes"] if "product_codes" in data.files else None
            for k in data.files:
                if k != "product_codes":
                    self.vis_embeddings[k] = self._align_to_catalog(data[k], codes)

        txt_path = self.results_dir / "textual_embeddings.npz"
        if txt_path.exists():
            data = np.load(txt_path, allow_pickle=True)
            codes = data["product_codes"] if "product_codes" in data.files else None
            for k in data.files:
                if k != "product_codes":
                    self.text_embeddings[k] = self._align_to_catalog(data[k], codes)

    # --- Chargement paresseux des encodeurs ---
    def _get_clip(self):
        if self._clip_model is None:
            name = "openai/clip-vit-base-patch32"
            self._clip_model = CLIPModel.from_pretrained(name).to(self.device).eval()
            self._clip_proc = CLIPProcessor.from_pretrained(name)
            self._clip_tok = CLIPTokenizer.from_pretrained(name)
        return self._clip_model, self._clip_proc, self._clip_tok

    def _get_resnet(self):
        if self._resnet is None:
            rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self._resnet = (
                torch.nn.Sequential(*list(rn.children())[:-1]).to(self.device).eval()
            )
        return self._resnet

    def _get_sbert(self):
        if self._sbert_model is None:
            name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
            self._sbert_tok = AutoTokenizer.from_pretrained(name)
            self._sbert_model = AutoModel.from_pretrained(name).to(self.device).eval()
        return self._sbert_model, self._sbert_tok

    def _ensure_tfidf(self):
        """Construit le vectoriseur et la matrice TF-IDF sur self.df_vis pour garantir des dimensions identiques."""
        if self._tfidf is None:
            for col in ("text_corpus", "title_clean", "title"):
                if col in self.df_vis.columns:
                    corpus = self.df_vis[col].fillna("").astype(str).tolist()
                    break
            else:
                corpus = [""] * len(self.df_vis)

            self._tfidf = TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, sublinear_tf=True, norm="l2"
            )
            self.text_embeddings["tfidf"] = (
                self._tfidf.fit_transform(corpus).toarray().astype(np.float32)
            )

    @staticmethod
    def _extract_tensor(out):
        if hasattr(out, "image_embeds"):
            return out.image_embeds
        if hasattr(out, "text_embeds"):
            return out.text_embeds
        if hasattr(out, "pooler_output"):
            return out.pooler_output
        return out

    # --- Encodage des requêtes ---
    def encode_query_image(self, img: Image.Image, method: str = "clip") -> np.ndarray:
        img_rgb = img.convert("RGB")
        if method == "clip":
            model, proc, _ = self._get_clip()
            inputs = proc(images=[img_rgb], return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = model.get_image_features(**inputs)
                feat = self._extract_tensor(out)
                feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            return feat.cpu().numpy()

        if method == "resnet50":
            model = self._get_resnet()
            tr = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )
            tensor = tr(img_rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat = model(tensor).squeeze(-1).squeeze(-1)
                feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            return feat.cpu().numpy()

        raise ValueError(f"Méthode visuelle non supportée : {method}")

    def encode_query_text(self, text: str, method: str = "clip_text") -> np.ndarray:
        text = str(text).strip()
        if method == "clip_text":
            model, _, tok = self._get_clip()
            inputs = tok(
                [text],
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = model.get_text_features(**inputs)
                feat = self._extract_tensor(out)
                feat = torch.nn.functional.normalize(feat, p=2, dim=1)
            return feat.cpu().numpy()

        if method == "sbert":
            model, tok = self._get_sbert()
            encoded = tok(
                [text],
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = model(**encoded)
                mask = (
                    encoded["attention_mask"]
                    .unsqueeze(-1)
                    .expand(out.last_hidden_state.size())
                    .float()
                )
                pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(
                    mask.sum(1), min=1e-9
                )
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            return pooled.cpu().numpy()

        if method == "tfidf":
            self._ensure_tfidf()
            return self._tfidf.transform([text]).toarray().astype(np.float32)

        raise ValueError(f"Méthode textuelle non supportée : {method}")

    # --- Option 1 : Recherche par image ---
    def recommend_by_image(
        self, query_img: Image.Image, top_k: int = 10, method: str = "clip"
    ) -> pd.DataFrame:
        cat_mat = self.vis_embeddings.get(method)
        if cat_mat is None:
            raise KeyError(
                f"Embeddings visuels '{method}' introuvables dans data/results/."
            )
        q_vec = self.encode_query_image(query_img, method=method)
        sims = cosine_similarity(q_vec, cat_mat)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]

        res = self.df_vis.iloc[top_idx].copy()
        res["similarity_score"] = sims[top_idx]
        res["rank"] = range(1, len(top_idx) + 1)
        return res

    # --- Option 2 : Recherche par texte ---
    def recommend_by_text(
        self, query_text: str, top_k: int = 10, method: str = "clip_text"
    ) -> pd.DataFrame:
        if method == "tfidf":
            self._ensure_tfidf()
        cat_mat = self.text_embeddings.get(method)
        if cat_mat is None:
            raise KeyError(
                f"Embeddings textuels '{method}' introuvables dans data/results/."
            )
        q_vec = self.encode_query_text(query_text, method=method)
        sims = cosine_similarity(q_vec, cat_mat)[0]
        top_idx = np.argsort(sims)[::-1][:top_k]

        res = self.df_vis.iloc[top_idx].copy()
        res["similarity_score"] = sims[top_idx]
        res["rank"] = range(1, len(top_idx) + 1)
        return res

    # --- Option 3 : Recherche combinée (pondération cosinus) ---
    def recommend_combined(
        self,
        query_img: Image.Image,
        query_text: str,
        alpha: float = 0.5,
        top_k: int = 10,
        visual_method: str = "clip",
        text_method: str = "clip_text",
    ) -> pd.DataFrame:
        if text_method == "tfidf":
            self._ensure_tfidf()
        cat_vis = self.vis_embeddings.get(visual_method)
        cat_txt = self.text_embeddings.get(text_method)
        if cat_vis is None or cat_txt is None:
            raise KeyError(
                "Embeddings visuels ou textuels manquants dans data/results/."
            )

        q_img = self.encode_query_image(query_img, method=visual_method)
        q_txt = self.encode_query_text(query_text, method=text_method)

        sim_vis = cosine_similarity(q_img, cat_vis)[0]
        sim_txt = cosine_similarity(q_txt, cat_txt)[0]
        combined = alpha * sim_vis + (1.0 - alpha) * sim_txt

        top_idx = np.argsort(combined)[::-1][:top_k]
        res = self.df_vis.iloc[top_idx].copy()
        res["similarity_score"] = combined[top_idx]
        res["visual_score"] = sim_vis[top_idx]
        res["text_score"] = sim_txt[top_idx]
        res["rank"] = range(1, len(top_idx) + 1)
        return res
