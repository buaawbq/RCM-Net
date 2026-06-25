from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import RCMConfig
from utils import matrix_log_spd, upper_triangular_vector


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SemanticPrototypeNetwork(nn.Module):
    def __init__(self, num_classes: int, semantic_dim: int) -> None:
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, semantic_dim) * 0.02)
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def forward(
        self, features: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        norm_features = F.normalize(features, dim=-1)
        norm_prototypes = F.normalize(self.prototypes, dim=-1)
        logits = self.log_scale.exp().clamp(max=100.0) * norm_features.matmul(
            norm_prototypes.transpose(0, 1)
        )
        attention = torch.softmax(logits, dim=-1)
        context = attention.matmul(self.prototypes)
        output = {"semantic_logits": logits, "semantic_attention": attention, "context": context}
        if labels is not None:
            output["sim_loss"] = F.cross_entropy(logits, labels)
        return output


class SelectiveStateBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, conv_width: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.inner_dim = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, self.inner_dim * 2)
        self.depthwise_conv = nn.Conv1d(
            self.inner_dim,
            self.inner_dim,
            kernel_size=conv_width,
            padding=conv_width - 1,
            groups=self.inner_dim,
        )
        self.delta_proj = nn.Linear(self.inner_dim, self.inner_dim)
        self.b_proj = nn.Linear(self.inner_dim, self.inner_dim)
        self.c_proj = nn.Linear(self.inner_dim, self.inner_dim)
        self.gate_proj = nn.Linear(dim, self.inner_dim)
        self.skip = nn.Parameter(torch.ones(self.inner_dim))
        self.out_proj = nn.Linear(self.inner_dim, dim)

    def forward(
        self, x: torch.Tensor, riemannian_gate: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        u, z = self.in_proj(x).chunk(2, dim=-1)
        conv = self.depthwise_conv(u.transpose(1, 2))
        conv = conv[..., : x.size(1)].transpose(1, 2)
        u = F.silu(conv)

        delta = torch.sigmoid(self.delta_proj(u))
        if riemannian_gate is not None:
            if riemannian_gate.dim() == 2:
                riemannian_gate = riemannian_gate.unsqueeze(1).expand(-1, x.size(1), -1)
            delta = delta * torch.sigmoid(self.gate_proj(riemannian_gate))

        b = torch.tanh(self.b_proj(u))
        c = torch.tanh(self.c_proj(u))
        state = torch.zeros(
            x.size(0), self.inner_dim, device=x.device, dtype=x.dtype, requires_grad=False
        )
        outputs = []
        for t in range(x.size(1)):
            state = (1.0 - delta[:, t]) * state + delta[:, t] * b[:, t]
            outputs.append(c[:, t] * state + self.skip * u[:, t])
        y = torch.stack(outputs, dim=1) * torch.sigmoid(z)
        return residual + self.out_proj(y)


class RiemannianCrossModalEncoder(nn.Module):
    def __init__(self, cfg: RCMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.eeg_proj = nn.Linear(cfg.eeg_tangent_dim, cfg.hidden_dim)
        self.eye_proj = nn.Linear(cfg.eye_dim, cfg.hidden_dim)
        self.tangent_gate_proj = nn.Linear(cfg.eeg_tangent_dim, cfg.hidden_dim)
        self.gate_layers = nn.ModuleList(
            [nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim) for _ in range(cfg.mamba_layers)]
        )
        self.eeg_blocks = nn.ModuleList(
            [
                SelectiveStateBlock(cfg.hidden_dim, cfg.state_expansion, cfg.conv_width)
                for _ in range(cfg.mamba_layers)
            ]
        )
        self.eye_blocks = nn.ModuleList(
            [
                SelectiveStateBlock(cfg.hidden_dim, cfg.state_expansion, cfg.conv_width)
                for _ in range(cfg.mamba_layers)
            ]
        )
        self.eeg_norm = nn.LayerNorm(cfg.hidden_dim)
        self.eye_norm = nn.LayerNorm(cfg.hidden_dim)

    def _match_sequence_lengths(
        self, eeg_seq: torch.Tensor, eye_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if eeg_seq.size(1) == eye_seq.size(1):
            return eeg_seq, eye_seq
        if eeg_seq.size(1) == 1:
            return eeg_seq.expand(-1, eye_seq.size(1), -1), eye_seq
        if eye_seq.size(1) == 1:
            return eeg_seq, eye_seq.expand(-1, eeg_seq.size(1), -1)
        length = min(eeg_seq.size(1), eye_seq.size(1))
        return eeg_seq[:, :length], eye_seq[:, :length]

    def forward(self, eeg_spd: torch.Tensor, eye: torch.Tensor) -> Dict[str, torch.Tensor]:
        if eeg_spd.dim() == 3:
            eeg_spd = eeg_spd.unsqueeze(1)
        if eye.dim() == 2:
            eye = eye.unsqueeze(1)

        log_eeg = matrix_log_spd(eeg_spd, eps=self.cfg.shrinkage)
        tangent = upper_triangular_vector(log_eeg)
        eeg_seq = self.eeg_proj(tangent)
        eye_seq = self.eye_proj(eye.float())
        eeg_seq, eye_seq = self._match_sequence_lengths(eeg_seq, eye_seq)

        tangent_context = self.tangent_gate_proj(tangent)
        if tangent_context.size(1) != eeg_seq.size(1):
            if tangent_context.size(1) == 1:
                tangent_context = tangent_context.expand(-1, eeg_seq.size(1), -1)
            else:
                tangent_context = tangent_context[:, : eeg_seq.size(1)]

        for gate_layer, eeg_block, eye_block in zip(
            self.gate_layers, self.eeg_blocks, self.eye_blocks
        ):
            gate = torch.sigmoid(gate_layer(torch.cat([tangent_context, eeg_seq], dim=-1)))
            eeg_seq = eeg_block(eeg_seq, gate)
            eye_seq = eye_block(eye_seq)

        eeg_seq = self.eeg_norm(eeg_seq)
        eye_seq = self.eye_norm(eye_seq)
        eeg_feat = eeg_seq.mean(dim=1)
        eye_feat = eye_seq.mean(dim=1)
        return {
            "eeg_seq": eeg_seq,
            "eye_seq": eye_seq,
            "eeg_feat": eeg_feat,
            "eye_feat": eye_feat,
            "tangent": tangent,
        }


class CausalInterventionFusion(nn.Module):
    def __init__(self, cfg: RCMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.private_eeg = MLP(cfg.hidden_dim, cfg.hidden_dim, cfg.causal_dim)
        self.private_eye = MLP(cfg.hidden_dim, cfg.hidden_dim, cfg.causal_dim)
        self.shared_encoder = MLP(cfg.hidden_dim, cfg.hidden_dim, cfg.causal_dim)

        factor_dim = cfg.causal_dim * cfg.factor_pool
        self.factor_eeg = nn.Linear(cfg.causal_dim, factor_dim)
        self.factor_eye = nn.Linear(cfg.causal_dim, factor_dim)
        self.mediator_proj = nn.Linear(cfg.causal_dim, cfg.causal_dim)
        self.mediator_norm = nn.LayerNorm(cfg.causal_dim)

        self.token_eeg = nn.Linear(cfg.causal_dim, cfg.hidden_dim)
        self.token_eye = nn.Linear(cfg.causal_dim, cfg.hidden_dim)
        self.token_mediator = nn.Linear(cfg.causal_dim, cfg.hidden_dim)
        self.q_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.pred = nn.Linear(3 * cfg.hidden_dim, cfg.num_classes)

    def _sum_pool(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), self.cfg.causal_dim, self.cfg.factor_pool).sum(dim=-1)

    def _attention_predict(
        self, shared_eeg: torch.Tensor, shared_eye: torch.Tensor, mediator: torch.Tensor
    ) -> torch.Tensor:
        tokens = torch.stack(
            [
                self.token_eeg(shared_eeg),
                self.token_eye(shared_eye),
                self.token_mediator(mediator),
            ],
            dim=1,
        )
        q = self.q_proj(tokens)
        k = self.k_proj(tokens)
        v = self.v_proj(tokens)
        scale = float(tokens.size(-1)) ** -0.5
        weights = torch.softmax(q.matmul(k.transpose(1, 2)) * scale, dim=-1)
        observed = weights.matmul(v)
        return self.pred(F.gelu(observed.flatten(start_dim=1)))

    def forward(self, eeg_feat: torch.Tensor, eye_feat: torch.Tensor) -> Dict[str, torch.Tensor]:
        private_eeg = self.private_eeg(eeg_feat)
        private_eye = self.private_eye(eye_feat)
        shared_eeg = self.shared_encoder(eeg_feat)
        shared_eye = self.shared_encoder(eye_feat)

        bilinear = self.factor_eeg(shared_eeg) * self.factor_eye(shared_eye)
        pooled = self._sum_pool(bilinear)
        mediator_base = self.mediator_norm(self.mediator_proj(pooled))

        logits_k = []
        samples = self.cfg.mc_samples if self.training else 1
        for _ in range(samples):
            if self.training:
                mask = torch.bernoulli(
                    torch.full_like(mediator_base, self.cfg.intervention_keep_prob)
                )
                mediator = mediator_base * mask
            else:
                mediator = mediator_base * self.cfg.intervention_keep_prob
            logits_k.append(self._attention_predict(shared_eeg, shared_eye, mediator))
        stacked_logits = torch.stack(logits_k, dim=0)
        probs = torch.softmax(stacked_logits, dim=-1).mean(dim=0)
        log_probs = torch.log(probs.clamp_min(1e-8))
        return {
            "logits": log_probs,
            "probs": probs,
            "private_eeg": private_eeg,
            "private_eye": private_eye,
            "shared_eeg": shared_eeg,
            "shared_eye": shared_eye,
            "mediator": mediator_base,
        }


class RCMNet(nn.Module):
    def __init__(self, cfg: RCMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = RiemannianCrossModalEncoder(cfg)
        self.semantic_in = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Linear(cfg.hidden_dim, cfg.semantic_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.semantic_dim),
        )
        self.semantic = SemanticPrototypeNetwork(cfg.num_classes, cfg.semantic_dim)
        self.causal_fusion = CausalInterventionFusion(cfg)

    def encode(self, eeg_spd: torch.Tensor, eye: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.encoder(eeg_spd, eye)

    def semantic_features(self, eeg_spd: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(eeg_spd, eye)
        initial_fusion = 0.5 * (encoded["eeg_feat"] + encoded["eye_feat"])
        return self.semantic(self.semantic_in(initial_fusion))["context"]

    def forward(
        self,
        eeg_spd: torch.Tensor,
        eye: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        encoded = self.encode(eeg_spd, eye)
        initial_fusion = 0.5 * (encoded["eeg_feat"] + encoded["eye_feat"])
        semantic = self.semantic(self.semantic_in(initial_fusion), labels)
        fused = self.causal_fusion(encoded["eeg_feat"], encoded["eye_feat"])
        return {
            **encoded,
            **semantic,
            **fused,
        }
