import json
import os
import numpy as np
import pandas as pd
from pathlib import Path
from modules.app import config as cfg




def find_image_path(img_dir: Path, code: str) -> str:
    """Trouve le fichier image d'un produit à partir de son code_product

    Args:
        img_dir: Dossier des images
        code: Code produit

    Returns:
        Chemin de la première extension trouvée
    """
    code = str(code)
    for ext in cfg.IMAGE_EXTENSIONS:
        p = img_dir / f"{code}{ext}"
        if p.exists():
            return str(p)
    return str(img_dir / f"{code}.jpg")




def load_catalog(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Charge le catalogue et ne garde que les produits avec image sur disque

    Args:
        data_dir: Dossier racine contenant le CSV et les images

    Returns:
        Tuple ``(df_vis, catalog_codes)`` : DataFrame filtré (avec la colonne
        ``disk_path``) et liste des codes produits alignés
    """
    csv_path = data_dir / cfg.CATALOG_FILENAME
    if not csv_path.exists():
        raise FileNotFoundError(f"Catalogue introuvable : {csv_path}")

    df_all = pd.read_csv(csv_path)
    df_vis = (
        df_all[df_all["has_valid_image"]].copy()
        if "has_valid_image" in df_all.columns
        else df_all.copy()
    )
    img_dir = data_dir / cfg.IMAGES_SUBDIR
    df_vis["disk_path"] = df_vis["product_code"].apply(
        lambda c: find_image_path(img_dir, c)
    )
    df_vis = df_vis[df_vis["disk_path"].apply(os.path.exists)].reset_index(drop=True)
    return df_vis, df_vis["product_code"].astype(str).tolist()




def align_to_catalog(matrix: np.ndarray, codes, catalog_codes: list[str]) -> np.ndarray:
    """Réordonne les lignes d'une matrice d'embeddings selon le catalogue

    Args:
        matrix: Embeddings, shape ``(M, d)``
        codes: Codes produits associés aux lignes, ou ``None``
        catalog_codes: Codes du catalogue servant d'ordre de référence

    Returns:
        Matrice alignée, shape ``(N, d)``. Si l'alignement est impossible,
        tronque aux ``N`` premières lignes
    """
    if codes is None:
        return matrix[: len(catalog_codes)]
    code_to_idx = {str(c): i for i, c in enumerate(codes)}
    indices = [code_to_idx[c] for c in catalog_codes if c in code_to_idx]
    if len(indices) == len(catalog_codes):
        return matrix[indices]
    return matrix[: len(catalog_codes)]




def load_npz_embeddings(
    npz_path: Path, catalog_codes: list[str], keys: tuple[str, ...] | None = None
) -> dict[str, np.ndarray]:
    """Charge les embeddings d'un fichier ``.npz``, alignés sur le catalogue

    Args:
        npz_path: Chemin du fichier ``.npz``
        catalog_codes: Codes du catalogue servant d'ordre de référence
        keys: Clés à charger ; toutes si ``None``

    Returns:
        Dict ``{clé: matrice (N, d)}``, vide si le fichier est absent
    """
    if not npz_path.exists():
        return {}
    data = np.load(npz_path, allow_pickle=True)
    codes = data["product_codes"] if "product_codes" in data.files else None
    out = {}
    for k in data.files:
        if k == "product_codes":
            continue
        if keys is None or k in keys:
            out[k] = align_to_catalog(data[k], codes, catalog_codes)
    return out




def load_fusion_config(fusion_dir: Path) -> dict:
    """Charge la config de fusion, surchargeant les valeurs par défaut

    Args:
        fusion_dir: Dossier contenant le JSON de config

    Returns:
        Dict de config (défauts fusionnés avec le fichier s'il existe)
    """
    fusion_cfg = dict(cfg.DEFAULT_FUSION_CONFIG)
    cfg_path = fusion_dir / cfg.FUSION_CONFIG_FILENAME
    if cfg_path.exists():
        fusion_cfg.update(json.loads(cfg_path.read_text(encoding="utf-8")))
    return fusion_cfg
