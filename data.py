from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from config import RCMConfig
from utils import add_spd_jitter


def _pick_array(npz: np.lib.npyio.NpzFile, names: Sequence[str]) -> Optional[np.ndarray]:
    for name in names:
        if name in npz:
            return npz[name]
    return None


def eeg_de_to_spd(eeg: torch.Tensor, cfg: RCMConfig) -> torch.Tensor:
    if eeg.size(-1) != cfg.eeg_de_dim:
        raise ValueError(
            f"Expected EEG DE dimension {cfg.eeg_de_dim}, got trailing dimension {eeg.size(-1)}"
        )
    feat = eeg.reshape(*eeg.shape[:-1], cfg.eeg_channels, cfg.eeg_bands)
    cov = feat.matmul(feat.transpose(-1, -2)) / float(cfg.eeg_bands)
    return add_spd_jitter(cov, cfg.shrinkage)


def prepare_eeg(eeg: torch.Tensor, cfg: RCMConfig) -> torch.Tensor:
    eeg = eeg.float()
    if eeg.dim() >= 2 and eeg.shape[-2:] == (cfg.eeg_channels, cfg.eeg_channels):
        return add_spd_jitter(eeg, cfg.shrinkage)
    if eeg.size(-1) == cfg.eeg_de_dim:
        return eeg_de_to_spd(eeg, cfg)
    raise ValueError(
        "Unsupported EEG shape."
    )


@dataclass
class SubjectBatch:
    eeg: torch.Tensor
    eye: torch.Tensor
    labels: torch.Tensor
    subjects: torch.Tensor


class SubjectTensorDataset(Dataset):
    def __init__(
        self,
        eeg_spd: torch.Tensor,
        eye: torch.Tensor,
        labels: torch.Tensor,
        subjects: torch.Tensor,
    ) -> None:
        if eeg_spd.size(0) != eye.size(0) or eye.size(0) != labels.size(0):
            raise ValueError("EEG, eye and label arrays must have the same first dimension.")
        self.eeg = eeg_spd.float()
        self.eye = eye.float()
        self.labels = labels.long()
        self.subject_ids = subjects.long()
        self.subject_to_indices: Dict[int, torch.Tensor] = {}
        for subject in torch.unique(self.subject_ids).tolist():
            idx = torch.nonzero(self.subject_ids == int(subject), as_tuple=False).flatten()
            self.subject_to_indices[int(subject)] = idx

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.eeg[index], self.eye[index], self.labels[index], self.subject_ids[index]

    @property
    def subjects(self) -> List[int]:
        return sorted(self.subject_to_indices)

    @classmethod
    def from_arrays(
        cls,
        eeg: np.ndarray,
        eye: np.ndarray,
        labels: np.ndarray,
        subjects: Optional[np.ndarray],
        cfg: RCMConfig,
    ) -> "SubjectTensorDataset":
        labels_t = torch.as_tensor(labels).long()
        if labels_t.min().item() == 1 and labels_t.max().item() == cfg.num_classes:
            labels_t = labels_t - 1
        if subjects is None:
            subjects_t = torch.zeros_like(labels_t)
        else:
            subjects_t = torch.as_tensor(subjects).long()
        eeg_t = prepare_eeg(torch.as_tensor(eeg), cfg)
        eye_t = torch.as_tensor(eye).float()
        return cls(eeg_t, eye_t, labels_t, subjects_t)

    @classmethod
    def from_npz(cls, path: str | Path, cfg: RCMConfig) -> "SubjectTensorDataset":
        with np.load(path, allow_pickle=False) as npz:
            eeg = _pick_array(npz, ["eeg", "X_eeg", "eeg_de", "de", "eeg_cov", "P_e"])
            eye = _pick_array(npz, ["eye", "X_eye", "eye_features", "x_eye", "x_y"])
            labels = _pick_array(npz, ["label", "labels", "y", "emotion"])
            subjects = _pick_array(npz, ["subject", "subjects", "subject_id", "sub"])
            if eeg is None or eye is None or labels is None:
                raise KeyError(
                    "NPZ must contain EEG, eye and label arrays. Supported keys include "
                    "eeg/X_eeg/eeg_de, eye/X_eye, and label/labels/y."
                )
        return cls.from_arrays(eeg, eye, labels, subjects, cfg)


def sample_subject_batch(
    dataset: SubjectTensorDataset,
    subject: int,
    batch_size: int,
    device: torch.device,
    replace: bool = True,
) -> SubjectBatch:
    indices = dataset.subject_to_indices[int(subject)]
    if indices.numel() == 0:
        raise ValueError(f"Subject {subject} has no samples.")
    if replace or indices.numel() < batch_size:
        choice = indices[
            torch.randint(indices.numel(), (batch_size,), device=indices.device)
        ]
    else:
        perm = torch.randperm(indices.numel(), device=indices.device)[:batch_size]
        choice = indices[perm]
    return SubjectBatch(
        eeg=dataset.eeg[choice].to(device),
        eye=dataset.eye[choice].to(device),
        labels=dataset.labels[choice].to(device),
        subjects=dataset.subject_ids[choice].to(device),
    )


def subject_subset(dataset: SubjectTensorDataset, subjects: Iterable[int]) -> torch.Tensor:
    chunks = [dataset.subject_to_indices[int(subject)] for subject in subjects]
    if not chunks:
        return torch.empty(0, dtype=torch.long)
    return torch.cat(chunks, dim=0)


def semantic_task_distribution(
    domain_contexts: Dict[int, torch.Tensor],
    target_subject: int,
    candidate_subjects: Sequence[int],
    temperature: float,
    eps: float = 1e-4,
) -> torch.Tensor:
    if len(candidate_subjects) == 0:
        raise ValueError("candidate_subjects cannot be empty.")
    target = domain_contexts[int(target_subject)]
    stacked = torch.stack([domain_contexts[int(s)] for s in candidate_subjects], dim=0)
    centered = stacked - stacked.mean(dim=0, keepdim=True)
    denom = max(stacked.size(0) - 1, 1)
    cov = centered.transpose(0, 1).matmul(centered) / float(denom)
    cov = cov + eps * torch.eye(cov.size(0), device=cov.device, dtype=cov.dtype)
    inv_cov = torch.linalg.pinv(cov)
    diff = stacked - target.unsqueeze(0)
    distances = torch.sqrt((diff.matmul(inv_cov) * diff).sum(dim=-1).clamp_min(eps))
    logits = -distances / max(float(temperature), eps)
    probs = torch.softmax(logits, dim=0)
    return probs.detach()
