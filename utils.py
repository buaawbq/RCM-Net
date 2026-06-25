import random
from typing import Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def symmetrize(matrix: torch.Tensor) -> torch.Tensor:
    return 0.5 * (matrix + matrix.transpose(-1, -2))


def matrix_log_spd(matrix: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    matrix = symmetrize(matrix)
    eigvals, eigvecs = torch.linalg.eigh(matrix)
    eigvals = eigvals.clamp_min(eps)
    log_diag = torch.diag_embed(torch.log(eigvals))
    return eigvecs.matmul(log_diag).matmul(eigvecs.transpose(-1, -2))


def add_spd_jitter(matrix: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    eye = torch.eye(matrix.size(-1), device=matrix.device, dtype=matrix.dtype)
    return symmetrize(matrix) + eps * eye


def upper_triangular_vector(matrix: torch.Tensor) -> torch.Tensor:
    n = matrix.size(-1)
    rows, cols = torch.triu_indices(n, n, device=matrix.device)
    return matrix[..., rows, cols]


def batch_covariance(features: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    if features.dim() != 2:
        features = features.reshape(features.size(0), -1)
    centered = features - features.mean(dim=0, keepdim=True)
    denom = max(features.size(0) - 1, 1)
    cov = centered.transpose(0, 1).matmul(centered) / float(denom)
    eye = torch.eye(cov.size(0), device=features.device, dtype=features.dtype)
    return symmetrize(cov) + eps * eye


@torch.no_grad()
def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    return (pred == labels).float().mean().item()


@torch.no_grad()
def macro_f1(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    pred = logits.argmax(dim=-1)
    scores = []
    for cls in range(num_classes):
        tp = ((pred == cls) & (labels == cls)).sum().float()
        fp = ((pred == cls) & (labels != cls)).sum().float()
        fn = ((pred != cls) & (labels == cls)).sum().float()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        scores.append((2.0 * precision * recall / (precision + recall + 1e-8)).item())
    return float(sum(scores) / max(len(scores), 1))


class AverageMeter:
    def __init__(self) -> None:
        self.totals: Dict[str, float] = {}
        self.counts: Dict[str, int] = {}

    def update(self, name: str, value: float, n: int = 1) -> None:
        self.totals[name] = self.totals.get(name, 0.0) + float(value) * n
        self.counts[name] = self.counts.get(name, 0) + n

    def mean(self, name: str) -> float:
        return self.totals.get(name, 0.0) / max(self.counts.get(name, 0), 1)

    def summary(self) -> Dict[str, float]:
        return {name: self.mean(name) for name in self.totals}
