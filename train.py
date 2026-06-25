from __future__ import annotations

import argparse
import random
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from torch.nn.utils.stateless import functional_call
except Exception:  # pragma: no cover
    functional_call = None

from config import RCMConfig
from data import (
    SubjectBatch,
    SubjectTensorDataset,
    sample_subject_batch,
    semantic_task_distribution,
)
from losses import classification_loss, total_rcm_loss
from model import RCMNet
from utils import AverageMeter, accuracy, macro_f1, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training script for RCM-Net.")
    parser.add_argument("--data", type=str, default=None, help="Path to an NPZ dataset file.")
    parser.add_argument("--dataset", type=str, default="SEED", choices=["SEED", "SEED-IV", "SEED-V"])
    parser.add_argument("--target-subject", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--mamba-layers", type=int, default=None)
    parser.add_argument("--mc-samples", type=int, default=None)
    parser.add_argument("--calibration-shot", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> RCMConfig:
    cfg = RCMConfig.for_dataset(args.dataset)
    overrides = {
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "mamba_layers": args.mamba_layers,
        "mc_samples": args.mc_samples,
        "calibration_shot": args.calibration_shot,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
    }
    for name, value in overrides.items():
        if value is not None:
            setattr(cfg, name, value)
    return cfg

def load_dataset(args: argparse.Namespace, cfg: RCMConfig) -> SubjectTensorDataset:
    if args.data is None:
        raise ValueError("None data")
    return SubjectTensorDataset.from_npz(Path(args.data), cfg)

@torch.no_grad()
def estimate_domain_contexts(
    model: RCMNet,
    dataset: SubjectTensorDataset,
    subjects: Sequence[int],
    cfg: RCMConfig,
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    was_training = model.training
    model.eval()
    contexts: Dict[int, torch.Tensor] = {}
    for subject in subjects:
        shot = min(cfg.calibration_shot, int(dataset.subject_to_indices[int(subject)].numel()))
        batch = sample_subject_batch(dataset, subject, shot, device, replace=False)
        context = model.semantic_features(batch.eeg, batch.eye).mean(dim=0)
        contexts[int(subject)] = context.detach()
    if was_training:
        model.train()
    return contexts


def choose_episode_subjects(
    model: RCMNet,
    dataset: SubjectTensorDataset,
    source_subjects: Sequence[int],
    cfg: RCMConfig,
    epoch: int,
    device: torch.device,
) -> Tuple[int, int]:
    if len(source_subjects) == 1:
        only = int(source_subjects[0])
        return only, only
    simulated_target = int(random.choice(list(source_subjects)))
    candidates = [int(s) for s in source_subjects if int(s) != simulated_target]
    all_needed = candidates + [simulated_target]
    contexts = estimate_domain_contexts(model, dataset, all_needed, cfg, device)
    probs = semantic_task_distribution(
        contexts, simulated_target, candidates, cfg.temperature(epoch)
    )
    sampled_idx = int(torch.multinomial(probs, num_samples=1).item())
    source_subject = int(candidates[sampled_idx])
    return source_subject, simulated_target


def first_order_meta_loss(
    model: RCMNet,
    source_cls_loss: torch.Tensor,
    target_batch: SubjectBatch,
    cfg: RCMConfig,
) -> torch.Tensor:
    params = OrderedDict(
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    )
    grads = torch.autograd.grad(
        source_cls_loss,
        tuple(params.values()),
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )
    adapted = OrderedDict()
    for (name, param), grad in zip(params.items(), grads):
        adapted[name] = param if grad is None else param - cfg.inner_lr * grad.detach()

    if functional_call is None:
        target_outputs = model(target_batch.eeg, target_batch.eye, target_batch.labels)
    else:
        target_outputs = functional_call(
            model, adapted, (target_batch.eeg, target_batch.eye, target_batch.labels)
        )
    return classification_loss(target_outputs["logits"], target_batch.labels)


def train_one_epoch(
    model: RCMNet,
    dataset: SubjectTensorDataset,
    target_subject: int,
    cfg: RCMConfig,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    source_subjects = [s for s in dataset.subjects if int(s) != int(target_subject)]
    if not source_subjects:
        raise ValueError("At least one source subject is required for cross-subject training.")

    meter = AverageMeter()
    for _ in range(cfg.steps_per_epoch):
        source_subject, simulated_target = choose_episode_subjects(
            model, dataset, source_subjects, cfg, epoch, device
        )
        source_batch = sample_subject_batch(dataset, source_subject, cfg.batch_size, device)
        target_batch = sample_subject_batch(dataset, simulated_target, cfg.batch_size, device)

        outputs = model(source_batch.eeg, source_batch.eye, source_batch.labels)
        source_cls = classification_loss(outputs["logits"], source_batch.labels)
        meta = first_order_meta_loss(model, source_cls, target_batch, cfg)
        losses = total_rcm_loss(outputs, source_batch.labels, cfg, meta)

        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        with torch.no_grad():
            meter.update("loss", losses["loss"].item())
            meter.update("cls", losses["cls_loss"].item())
            meter.update("meta", losses["meta_loss"].item())
            meter.update("align", losses["align_loss"].item())
            meter.update("sim", losses["sim_loss"].item())
            meter.update("acc", accuracy(outputs["logits"], source_batch.labels))
    return meter.summary()


@torch.no_grad()
def evaluate(
    model: RCMNet,
    dataset: SubjectTensorDataset,
    subject: int,
    cfg: RCMConfig,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    indices = dataset.subject_to_indices[int(subject)]
    logits_all: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    for start in range(0, int(indices.numel()), cfg.batch_size):
        choice = indices[start : start + cfg.batch_size]
        eeg = dataset.eeg[choice].to(device)
        eye = dataset.eye[choice].to(device)
        labels = dataset.labels[choice].to(device)
        outputs = model(eeg, eye, labels)
        logits_all.append(outputs["logits"])
        labels_all.append(labels)
    logits = torch.cat(logits_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    return {
        "acc": accuracy(logits, labels),
        "f1": macro_f1(logits, labels, cfg.num_classes),
    }


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    set_seed(args.seed)
    device = torch.device(args.device)
    dataset = load_dataset(args, cfg)
    target_subject = (
        int(args.target_subject) if args.target_subject is not None else int(dataset.subjects[-1])
    )
    if target_subject not in dataset.subject_to_indices:
        raise ValueError(f"Target subject {target_subject} is not present in the dataset.")

    model = RCMNet(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.min_lr)

    print(
        f"Dataset={cfg.dataset} subjects={len(dataset.subjects)} target={target_subject} "
        f"samples={len(dataset)} device={device}"
    )
    for epoch in range(cfg.epochs):
        train_metrics = train_one_epoch(
            model, dataset, target_subject, cfg, optimizer, epoch, device
        )
        scheduler.step()
        eval_metrics = evaluate(model, dataset, target_subject, cfg, device)
        lr = scheduler.get_last_lr()[0]
        print(
            f"epoch {epoch + 1:03d}/{cfg.epochs} lr={lr:.2e} "
            f"loss={train_metrics['loss']:.4f} cls={train_metrics['cls']:.4f} "
            f"meta={train_metrics['meta']:.4f} align={train_metrics['align']:.4f} "
            f"sim={train_metrics['sim']:.4f} train_acc={train_metrics['acc']:.4f} "
            f"target_acc={eval_metrics['acc']:.4f} target_f1={eval_metrics['f1']:.4f}"
        )


if __name__ == "__main__":
    main()
