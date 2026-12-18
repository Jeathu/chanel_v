import torch
import numpy as np
import torch.nn as nn
from pathlib import Path
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity
from modules.app import config as cfg




class GatedFusion(nn.Module):
    """Fusion visuel et texte par porte apprise, sortie normalisée L2

    Args:
        dv: Dimension des features visuelles
        dt: Dimension des features textuelles
        dim: Dimension de l'espace latent commun

    Returns (forward):
        Embedding fusionné ``(B, dim)`` et porte moyenne ``(B,)``
    """
    def __init__(self, dv: int, dt: int, dim: int = cfg.FUSION_LATENT_DIM):
        super().__init__()
        self.proj_v = nn.Sequential(nn.Linear(dv, dim), nn.LayerNorm(dim), nn.GELU())
        self.proj_t = nn.Sequential(nn.Linear(dt, dim), nn.LayerNorm(dim), nn.GELU())
        self.gate = nn.Linear(dim * 2, dim)
        self.head = nn.Linear(dim, dim)

    def forward(self, xv: torch.Tensor, xt: torch.Tensor):
        hv, ht = torch.tanh(self.proj_v(xv)), torch.tanh(self.proj_t(xt))
        g = torch.sigmoid(self.gate(torch.cat([hv, ht], dim=1)))
        return F.normalize(self.head(g * hv + (1.0 - g) * ht), p=2, dim=1), g.mean(
            dim=1
        )




class BlackBoxMLP(nn.Module):
    """Fusion visuel/texte par MLP sur concaténation, sortie normalisée L2

    Args:
        dv: Dimension des features visuelles.
        dt: Dimension des features textuelles.
        dim: Dimension de l'espace latent de sortie.

    Returns (forward):
        Embedding fusionné ``(B, dim)``
    """
    def __init__(self, dv: int, dt: int, dim: int = cfg.FUSION_LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dv + dt, cfg.MLP_HIDDEN_DIM),
            nn.BatchNorm1d(cfg.MLP_HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(cfg.MLP_DROPOUT),
            nn.Linear(cfg.MLP_HIDDEN_DIM, dim),
        )

    def forward(self, xv: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(torch.cat([xv, xt], dim=1)), p=2, dim=1)




def load_fusion_models(
    fusion_dir: Path,
    vis_emb: dict,
    txt_emb: dict,
    fusion_cfg: dict,
    device: torch.device = cfg.DEVICE,
) -> dict[str, nn.Module]:
    """Charge les modèles de fusion entraînés (GMU et MLP) en mode éval

    Args:
        fusion_dir: Dossier contenant le fichier de poids
        vis_emb: Embeddings visuels, indexés par clé
        txt_emb: Embeddings textuels, indexés par clé
        fusion_cfg: Config avec les clés ``vis_key`` et ``txt_key``
        device: Device cible des modèles

    Returns:
        Dict ``{"gmu": ..., "blackbox_mlp": ...}`` des modèles trouvés
        dans les poids, vide si le fichier ou les clés sont absents
    """
    pt_path = fusion_dir / cfg.FUSION_MODELS_FILENAME
    vk, tk = fusion_cfg["vis_key"], fusion_cfg["txt_key"]
    if not (pt_path.exists() and vk in vis_emb and tk in txt_emb):
        return {}

    dv, dt = vis_emb[vk].shape[1], txt_emb[tk].shape[1]
    weights = torch.load(pt_path, map_location=device, weights_only=True)
    models_dict = {}

    if "gmu" in weights:
        gmu = GatedFusion(dv, dt).to(device)
        gmu.load_state_dict(weights["gmu"])
        models_dict["gmu"] = gmu.eval()

    if "mlp" in weights:
        mlp = BlackBoxMLP(dv, dt).to(device)
        mlp.load_state_dict(weights["mlp"])
        models_dict["blackbox_mlp"] = mlp.eval()
    return models_dict




def compute_deep_fusion_scores(
    model: nn.Module,
    catalog_mat: np.ndarray,
    q_vis: np.ndarray,
    q_txt: np.ndarray,
    device: torch.device = cfg.DEVICE,
) -> tuple[np.ndarray, float | None]:
    """Score un catalogue par similarité cosinus avec une requête fusionnée

    Args:
        model: Modèle de fusion (GMU ou MLP), en mode éval
        catalog_mat: Embeddings du catalogue, shape ``(N, dim)``
        q_vis: Features visuelles de la requête, shape ``(1, dv)``
        q_txt: Features textuelles de la requête, shape ``(1, dt)``
        device: Device d'inférence

    Returns:
        Tuple ``(sims, gate_val)`` :
            - ``sims``: similarités cosinus avec chaque item, shape ``(N,)``
            - ``gate_val``: valeur de la porte (float), ou ``None`` si le
              modèle n'en retourne pas (ex. MLP).
    """
    xv = torch.tensor(q_vis, dtype=torch.float32, device=device)
    xt = torch.tensor(q_txt, dtype=torch.float32, device=device)
    with torch.no_grad():
        out = model(xv, xt)
        q_fused, gate_w = out if isinstance(out, tuple) else (out, None)
    sims = cosine_similarity(q_fused.cpu().numpy(), catalog_mat)[0]
    gate_val = float(gate_w.item()) if gate_w is not None else None
    return sims, gate_val
