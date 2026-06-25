from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from config import RCMConfig
from utils import matrix_log_spd


def classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, labels)


def regularized_feature_covariance(features: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    if features.dim() != 2:
        features = features.reshape(features.size(0), -1)
    centered = features - features.mean(dim=0, keepdim=True)
    cov = centered.transpose(0, 1).matmul(centered) / float(max(features.size(0), 1))
    eye = torch.eye(cov.size(0), device=features.device, dtype=features.dtype)
    return 0.5 * (cov + cov.transpose(0, 1)) + eps * eye


def riemannian_alignment_loss(
    eeg_features: torch.Tensor, eye_features: torch.Tensor, eps: float = 1e-4
) -> torch.Tensor:
    eeg_cov = regularized_feature_covariance(eeg_features, eps)
    eye_cov = regularized_feature_covariance(eye_features, eps)
    log_eeg = matrix_log_spd(eeg_cov, eps)
    log_eye = matrix_log_spd(eye_cov, eps)
    return (log_eeg - log_eye).pow(2).mean()


def total_rcm_loss(
    outputs: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    cfg: RCMConfig,
    meta_loss: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    cls = classification_loss(outputs["logits"], labels)
    align = riemannian_alignment_loss(outputs["eeg_feat"], outputs["eye_feat"], cfg.shrinkage)
    sim = outputs.get("sim_loss")
    if sim is None:
        sim = torch.zeros((), device=labels.device, dtype=cls.dtype)
    if meta_loss is None:
        meta_loss = torch.zeros((), device=labels.device, dtype=cls.dtype)
    total = cls + cfg.lambda_meta * meta_loss + cfg.lambda_align * align + cfg.lambda_sim * sim
    return {
        "loss": total,
        "cls_loss": cls,
        "meta_loss": meta_loss,
        "align_loss": align,
        "sim_loss": sim,
    }
