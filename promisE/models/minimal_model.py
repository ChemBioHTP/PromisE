from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import nn
from torch.amp import autocast

from promisE.enzyreact.module import MultiTaskModel, PLTrigoConfig, PLEvoformerModel, SmilesGraphMPNNEncoder


@dataclass
class MinimalModelConfig:
    token_dim: int = 512
    lig_hidden: int = 256
    mpnn_layers: int = 3
    mpnn_hidden: int = 256
    dropout: float = 0.1
    pair_cz: int = 64
    pair_cmul: int = 16
    pair_heads_t: int = 8
    pair_heads_z: int = 4
    pair_dropout: float = 0.1
    pair_blocks: int = 2
    pair_no_checkpoint: bool = True


class SmilesMPNNWrapper(nn.Module):
    def __init__(self, smiles_encoder: SmilesGraphMPNNEncoder, multitask_model: nn.Module):
        super().__init__()
        self.smiles_encoder = smiles_encoder
        self.multitask_model = multitask_model

    def forward(
        self,
        seq_emb: torch.Tensor,
        seq_tokens: torch.Tensor,
        seq_mask: torch.Tensor,
        iso_smiles: Sequence[str],
        struct_feat: Optional[torch.Tensor] = None,
    ):
        with autocast("cuda", enabled=False):
            lig_tok, lig_tok_mask = self.smiles_encoder.encode_batch_tokens(iso_smiles, device=seq_emb.device)
        return self.multitask_model(
            seq_emb=seq_emb,
            lig_feat=lig_tok,
            lig_mask=lig_tok_mask,
            lig_global=None,
            uniprot_idx=None,
            struct_feat=struct_feat,
            seq_tokens=seq_tokens,
            seq_mask=seq_mask,
            return_repr=False,
            clusters=None,
        )


def build_model(esm_embed_dim: int, cfg: Optional[MinimalModelConfig] = None) -> nn.Module:
    cfg = cfg or MinimalModelConfig()
    smiles_mpnn = SmilesGraphMPNNEncoder(
        hidden_dim=cfg.mpnn_hidden,
        num_layers=cfg.mpnn_layers,
        dropout=cfg.dropout,
        out_dim=cfg.lig_hidden,
    )
    pl_cfg = PLTrigoConfig(
        Ct=cfg.token_dim,
        Cz=cfg.pair_cz,
        Cmul=cfg.pair_cmul,
        heads_t=cfg.pair_heads_t,
        heads_z=cfg.pair_heads_z,
        dropout=cfg.pair_dropout,
        blocks=cfg.pair_blocks,
        use_checkpoint=not cfg.pair_no_checkpoint,
    )
    base_model = PLEvoformerModel(pl_cfg, D_esm=esm_embed_dim, D_lig_in=smiles_mpnn.output_dim)
    multitask = MultiTaskModel(
        base_encoder=base_model,
        base_dim=pl_cfg.Ct,
        dropout=cfg.dropout,
        head_dropout=cfg.dropout,
        head_hidden=pl_cfg.Ct,
        use_mi_proj=True,
        panel_refiner=None,
        panel_refine_eval=False,
    )
    return SmilesMPNNWrapper(smiles_encoder=smiles_mpnn, multitask_model=multitask)


def load_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device) -> None:
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[warn] Unexpected keys: {len(unexpected)}")
