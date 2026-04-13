from typing import Optional

import torch
from torch import nn

from ..heads.multitask_heads import MultiTaskHeads


class MultiTaskModel(nn.Module):
    """
    Wraps a base encoder with task-specific heads for MSI and kcat prediction.
    """

    def __init__(
        self,
        base_encoder: nn.Module,
        base_dim: int,
        dropout: float = 0.1,
        head_dropout: Optional[float] = None,
        head_hidden: Optional[int] = None,
        use_mi_proj: bool = True,
        panel_refiner: Optional[nn.Module] = None,
        panel_refine_eval: bool = True,
    ):
        super().__init__()
        self.base_encoder = base_encoder
        self.heads = MultiTaskHeads(
            base_dim=base_dim,
            dropout=dropout,
            head_dropout=head_dropout,
            head_hidden=head_hidden,
            use_mi_proj=use_mi_proj,
        )
        self.panel_refiner = panel_refiner
        self.panel_refine_eval = panel_refine_eval

    def forward(
        self,
        seq_emb: torch.Tensor,
        lig_feat: torch.Tensor,
        lig_mask: Optional[torch.Tensor],
        lig_global: Optional[torch.Tensor],
        uniprot_idx: Optional[torch.Tensor] = None,
        struct_feat: Optional[torch.Tensor] = None,
        seq_tokens: Optional[torch.Tensor] = None,
        seq_mask: Optional[torch.Tensor] = None,
        clusters: Optional[list] = None,
        return_repr: bool = False,
    ):
        _ = uniprot_idx  # kept for API compatibility
        base_out = self.base_encoder.encode(
            seq_emb,
            lig_feat,
            lig_mask,
            lig_global,
            None,
            struct_feat,
            None,
            seq_tokens=seq_tokens,
            seq_mask=seq_mask,
        )
        seq_repr = None
        lig_repr = None
        if isinstance(base_out, dict):
            base_token = base_out.get("base", None)
            seq_repr = base_out.get("seq_repr", None)
            lig_repr = base_out.get("lig_repr", None)
        else:
            base_token = base_out

        pair_token = base_token

        if pair_token is None:
            raise ValueError("Base encoder must return a base representation.")

        pair_vec = pair_token.mean(dim=1) if pair_token.dim() == 3 else pair_token
        # enzyme_repr = seq_repr if seq_repr is not None else pair_vec
        # User requested equal weighting of protein representation and pair (panel) information for MSI
        if seq_repr is not None:
            enzyme_repr = 0.5 * seq_repr + 0.5 * pair_vec
        else:
            enzyme_repr = pair_vec
        if self.panel_refiner is not None and clusters is not None and (self.training or self.panel_refine_eval):
            enzyme_refined = pair_vec.clone()
            groups = {}
            for idx, cid in enumerate(clusters):
                groups.setdefault(cid, []).append(idx)
            for idxs in groups.values():
                if len(idxs) < 2:
                    continue
                h = pair_vec[idxs]
                h_ref = self.panel_refiner(h)
                h_mean = h_ref.mean(dim=0, keepdim=True)
                # enzyme_refined[idxs] = h_mean.expand(len(idxs), -1)
                # Use residual update to preserve individual variance
                enzyme_refined[idxs] = enzyme_refined[idxs] + h_mean.expand(len(idxs), -1)
            enzyme_repr = enzyme_refined
        pair_token_for_heads = lig_repr if lig_repr is not None else pair_token
        return self.heads(
            pair_token=pair_token_for_heads,
            enzyme_repr=enzyme_repr,
            seq_repr=seq_repr,
            lig_repr=lig_repr,
            seq_mask=seq_mask,
            lig_mask=lig_mask,
            return_repr=return_repr,
        )
