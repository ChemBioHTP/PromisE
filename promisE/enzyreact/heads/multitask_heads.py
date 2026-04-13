from typing import Optional

import torch
from torch import nn


def _pool_tokens(x: Optional[torch.Tensor], mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if x is None:
        return None
    if x.dim() == 3:
        if mask is not None:
            mask = mask.float()
            denom = mask.sum(dim=1, keepdim=True).clamp_min(1e-8)
            return (x * mask.unsqueeze(-1)).sum(dim=1) / denom
        return x.mean(dim=1)
    return x


class RegressionHead(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(x)).squeeze(-1)


class MultiTaskHeads(nn.Module):
    """
    Multi-head regression block for MSI and kcat tasks.
    """

    def __init__(
        self,
        base_dim: int,
        dropout: float = 0.1,
        head_dropout: Optional[float] = None,
        head_hidden: Optional[int] = None,
        use_mi_proj: bool = True,
    ):
        super().__init__()
        head_dropout = dropout if head_dropout is None else head_dropout
        head_hidden = head_hidden or base_dim
        self.shared_proj = nn.Sequential(nn.LayerNorm(base_dim), nn.Linear(base_dim, head_hidden), nn.GELU(), nn.Dropout(head_dropout))
        self.msi_head = RegressionHead(head_hidden, head_dropout)
        self.kcat_head = RegressionHead(head_hidden, head_dropout)
        self.msi_scale = nn.Parameter(torch.tensor(1.0))
        self.msi_bias = nn.Parameter(torch.tensor(0.0))
        self.mi_proj_seq = (
            nn.Sequential(nn.LayerNorm(base_dim), nn.Linear(base_dim, base_dim), nn.ReLU(), nn.Linear(base_dim, base_dim))
            if use_mi_proj
            else None
        )
        self.mi_proj_lig = (
            nn.Sequential(nn.LayerNorm(base_dim), nn.Linear(base_dim, base_dim), nn.ReLU(), nn.Linear(base_dim, base_dim))
            if use_mi_proj
            else None
        )

    def forward(
        self,
        pair_token: torch.Tensor,
        enzyme_repr: Optional[torch.Tensor],
        seq_repr: Optional[torch.Tensor] = None,
        lig_repr: Optional[torch.Tensor] = None,
        seq_mask: Optional[torch.Tensor] = None,
        lig_mask: Optional[torch.Tensor] = None,
        return_repr: bool = False,
    ):
        if pair_token.dim() == 3:
            pair_token = pair_token.mean(dim=1)
        enzyme_repr = enzyme_repr if enzyme_repr is not None else pair_token
        enzyme_pooled = _pool_tokens(enzyme_repr, seq_mask)

        shared_kcat = self.shared_proj(pair_token)
        shared_msi = self.shared_proj(enzyme_pooled)
        out_msi = self.msi_head(shared_msi)
        out_msi = self.msi_scale * out_msi + self.msi_bias
        out_kcat = self.kcat_head(shared_kcat)

        if return_repr:
            pooled_seq = _pool_tokens(seq_repr, seq_mask)
            pooled_lig = _pool_tokens(lig_repr, lig_mask)
            mi_seq = self.mi_proj_seq(pooled_seq) if self.mi_proj_seq is not None and pooled_seq is not None else pooled_seq
            mi_lig = self.mi_proj_lig(pooled_lig) if self.mi_proj_lig is not None and pooled_lig is not None else pooled_lig
            return out_msi, out_kcat, {
                "seq_repr": seq_repr,
                "lig_repr": lig_repr,
                "pair_token": pair_token,
                "mi_seq_repr": mi_seq,
                "mi_lig_repr": mi_lig,
            }

        return out_msi, out_kcat
