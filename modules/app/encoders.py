from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from transformers import (
    AutoModel,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
    CLIPTokenizer,
)
from modules.app import config as cfg
from sklearn.feature_extraction.text import TfidfVectorizer




class QueryEncoders:
    """Encode des requêtes image et texte en temps réel, avec chargement paresseux

    Les modèles (CLIP, ResNet50, SBERT, TF-IDF) ne sont chargés qu'au premier
    usage. Tous les vecteurs retournés sont normalisés L2.

    Args:
        results_dir: Dossier contenant les poids fine-tunés (ResNet)
        df_vis: DataFrame du catalogue, utilisé comme corpus TF-IDF
        device: Device d'inférence
    """

    def __init__(
        self, results_dir: Path, df_vis: pd.DataFrame, device: torch.device = cfg.DEVICE
    ):
        self.results_dir = results_dir
        self.df_vis = df_vis
        self.device = device
        self._clip = None
        self._resnet = None
        self._resnet_ft = None
        self._sbert = None
        self._word_emb = None
        self._tfidf = None
        self._tfidf_mat = None



    def _get_clip(self):
        """ Charge et met en cache CLIP """
        if self._clip is None:
            self._clip = (
                CLIPModel.from_pretrained(cfg.CLIP_MODEL_NAME).to(self.device).eval(),
                CLIPProcessor.from_pretrained(cfg.CLIP_MODEL_NAME),
                CLIPTokenizer.from_pretrained(cfg.CLIP_MODEL_NAME),
            )
        return self._clip



    def _get_resnet(self, finetuned: bool = False):
        """ Charge et met en cache ResNet50 """
        if finetuned:
            if self._resnet_ft is None:
                rn = models.resnet50(weights=None)
                state = torch.load(
                    self.results_dir / cfg.RESNET_FINETUNED_FILENAME,
                    map_location=self.device,
                    weights_only=True,
                )
                state = {k: v for k, v in state.items() if not k.startswith("fc.")}
                rn.load_state_dict(state, strict=False)
                self._resnet_ft = (
                    nn.Sequential(*list(rn.children())[:-1]).to(self.device).eval()
                )
            return self._resnet_ft

        if self._resnet is None:
            rn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self._resnet = (
                nn.Sequential(*list(rn.children())[:-1]).to(self.device).eval()
            )
        return self._resnet



    def _get_sbert(self):
        """ Charge et met en cache SBERT """
        if self._sbert is None:
            self._sbert = (
                AutoModel.from_pretrained(cfg.SBERT_MODEL_NAME).to(self.device).eval(),
                AutoTokenizer.from_pretrained(cfg.SBERT_MODEL_NAME),
            )
        return self._sbert



    def _get_word_emb(self):
        """Charge et met en cache Word Embeddings (all-MiniLM-L6-v2)"""
        if self._word_emb is None:
            self._word_emb = (
                AutoModel.from_pretrained(cfg.WORD_MODEL_NAME).to(self.device).eval(),
                AutoTokenizer.from_pretrained(cfg.WORD_MODEL_NAME),
            )
        return self._word_emb



    def ensure_tfidf(self) -> np.ndarray:
        if self._tfidf is None:
            col = next(
                (c for c in cfg.TEXT_CORPUS_COLUMNS if c in self.df_vis.columns), None
            )
            corpus = (
                self.df_vis[col].fillna("").astype(str).tolist()
                if col
                else [""] * len(self.df_vis)
            )
            self._tfidf = TfidfVectorizer(
                ngram_range=cfg.TFIDF_NGRAM_RANGE,
                min_df=cfg.TFIDF_MIN_DF,
                sublinear_tf=True,
                norm="l2",
            )
            self._tfidf_mat = (
                self._tfidf.fit_transform(corpus).toarray().astype(np.float32)
            )
        return self._tfidf_mat



    @staticmethod
    def _extract_tensor(out):
        for attr in ("image_embeds", "text_embeds", "pooler_output"):
            if hasattr(out, attr):
                return getattr(out, attr)
        return out



    def encode_image(
        self, img: Image.Image, method: str = cfg.DEFAULT_VISUAL_METHOD
    ) -> np.ndarray:
        img_rgb = img.convert("RGB")
        if method == "clip":
            model, proc, _ = self._get_clip()
            inputs = proc(images=[img_rgb], return_tensors="pt").to(self.device)
            with torch.no_grad():
                feat = self._extract_tensor(model.get_image_features(**inputs))
                return F.normalize(feat, p=2, dim=1).cpu().numpy()

        if method in ("resnet50", "resnet50_finetuned"):
            model = self._get_resnet(finetuned=(method == "resnet50_finetuned"))
            tr = transforms.Compose(
                [
                    transforms.Resize(cfg.IMAGE_SIZE),
                    transforms.ToTensor(),
                    transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD),
                ]
            )
            tensor = tr(img_rgb).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feat = model(tensor).squeeze(-1).squeeze(-1)
                return F.normalize(feat, p=2, dim=1).cpu().numpy()

        raise ValueError(f"Méthode visuelle non supportée : {method}")



    def encode_text(
        self, text: str, method: str = cfg.DEFAULT_TEXT_METHOD
    ) -> np.ndarray:
        text = str(text).strip()
        if method == "clip_text":
            model, _, tok = self._get_clip()
            inputs = tok(
                [text],
                padding=True,
                truncation=True,
                max_length=cfg.TEXT_MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                feat = self._extract_tensor(model.get_text_features(**inputs))
                return F.normalize(feat, p=2, dim=1).cpu().numpy()

        if method == "sbert":
            model, tok = self._get_sbert()
            enc = tok(
                [text],
                padding=True,
                truncation=True,
                max_length=cfg.TEXT_MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = model(**enc)
                mask = (
                    enc["attention_mask"]
                    .unsqueeze(-1)
                    .expand(out.last_hidden_state.size())
                    .float()
                )
                pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(
                    mask.sum(1), min=1e-9
                )
                return F.normalize(pooled, p=2, dim=1).cpu().numpy()

        if method == "word_embeddings":
            model, tok = self._get_word_emb()
            enc = tok(
                [text],
                padding=True,
                truncation=True,
                max_length=cfg.TEXT_MAX_LENGTH,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = model(**enc)
                mask = (
                    enc["attention_mask"]
                    .unsqueeze(-1)
                    .expand(out.last_hidden_state.size())
                    .float()
                )
                pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(
                    mask.sum(1), min=1e-9
                )
                return F.normalize(pooled, p=2, dim=1).cpu().numpy()

        if method == "tfidf":
            self.ensure_tfidf()
            return self._tfidf.transform([text]).toarray().astype(np.float32)
        raise ValueError(f"Méthode textuelle non supportée : {method}")
