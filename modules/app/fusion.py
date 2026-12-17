from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torch.nn as nn
import torch.nn.functional as F

from app import config as cfg


class GatedFusion(nn.Module):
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
    xv = torch.tensor(q_vis, dtype=torch.float32, device=device)
    xt = torch.tensor(q_txt, dtype=torch.float32, device=device)
    with torch.no_grad():
        out = model(xv, xt)
        q_fused, gate_w = out if isinstance(out, tuple) else (out, None)
    sims = cosine_similarity(q_fused.cpu().numpy(), catalog_mat)[0]
    gate_val = float(gate_w.item()) if gate_w is not None else None
    return sims, gate_val
