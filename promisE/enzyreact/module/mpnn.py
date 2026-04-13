from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import nn

try:
    from rdkit import Chem
except Exception as exc:
    raise ImportError("RDKit is required for SMILES graph encoding.") from exc


def _atom_features(atom: Chem.Atom) -> np.ndarray:
    z = atom.GetAtomicNum()
    degree = atom.GetDegree()
    formal_charge = atom.GetFormalCharge()
    aromatic = int(atom.GetIsAromatic())
    in_ring = int(atom.IsInRing())
    hybrid = int(atom.GetHybridization())
    num_h = atom.GetTotalNumHs(includeNeighbors=True)
    return np.array(
        [
            z / 100.0,
            degree / 8.0,
            formal_charge / 5.0,
            aromatic,
            in_ring,
            hybrid / 10.0,
            num_h / 8.0,
        ],
        dtype=np.float32,
    )


def _bond_features(bond: Chem.Bond) -> np.ndarray:
    bt = bond.GetBondType()
    one_hot = np.zeros(4, dtype=np.float32)
    if bt == Chem.BondType.SINGLE:
        one_hot[0] = 1.0
    elif bt == Chem.BondType.DOUBLE:
        one_hot[1] = 1.0
    elif bt == Chem.BondType.TRIPLE:
        one_hot[2] = 1.0
    elif bt == Chem.BondType.AROMATIC:
        one_hot[3] = 1.0
    conj = float(bond.GetIsConjugated())
    ring = float(bond.IsInRing())
    stereo = float(int(bond.GetStereo())) / 10.0
    return np.concatenate([one_hot, np.array([conj, ring, stereo], dtype=np.float32)], axis=0)


def _smiles_to_graph(smi: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    x = np.stack([_atom_features(a) for a in mol.GetAtoms()], axis=0)
    src, dst, e = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = _bond_features(b)
        src += [i, j]
        dst += [j, i]
        e += [bf, bf]
    if len(src) == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, 7), dtype=np.float32)
    else:
        edge_index = np.stack([np.array(src, dtype=np.int64), np.array(dst, dtype=np.int64)], axis=0)
        edge_attr = np.stack(e, axis=0).astype(np.float32)
    return x, edge_index, edge_attr


class _MPNNLayer(nn.Module):
    def __init__(self, dim_h: int, dim_e: int, dropout: float):
        super().__init__()
        self.msg = nn.Sequential(
            nn.Linear(dim_h + dim_e, dim_h),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_h, dim_h),
        )
        self.upd = nn.Sequential(
            nn.Linear(2 * dim_h, dim_h),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_h, dim_h),
        )
        self.ln = nn.LayerNorm(dim_h)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index[0], edge_index[1]
        m_in = torch.cat([h[src], edge_attr], dim=-1)
        m = self.msg(m_in)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m)
        out = self.upd(torch.cat([h, agg], dim=-1))
        return self.ln(h + out)


class SmilesGraphMPNNEncoder(nn.Module):
    """
    Atom-token 2D GraphMPNN encoder.
    """

    def __init__(self, hidden_dim: int = 256, num_layers: int = 3, dropout: float = 0.1, out_dim: int = 256):
        super().__init__()
        self.atom_in = nn.Linear(7, hidden_dim)
        self.edge_in = nn.Linear(7, hidden_dim)
        self.layers = nn.ModuleList([_MPNNLayer(hidden_dim, hidden_dim, dropout) for _ in range(num_layers)])
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        self.output_dim = out_dim
        self._cache: dict[str, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    def encode_batch_tokens(self, smiles_list: List[str], device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        device = device or torch.device("cpu")
        graphs = []
        for smi in smiles_list:
            if smi not in self._cache:
                self._cache[smi] = _smiles_to_graph(smi)
            graphs.append(self._cache[smi])

        node_feats = []
        edge_index_list = []
        edge_attr_list = []
        batch_vec = []
        v_off = 0
        max_nodes = 1

        for b, g in enumerate(graphs):
            if g is None:
                x = np.zeros((1, 7), dtype=np.float32)
                ei = np.zeros((2, 0), dtype=np.int64)
                ea = np.zeros((0, 7), dtype=np.float32)
            else:
                x, ei, ea = g
            n = x.shape[0]
            max_nodes = max(max_nodes, n)
            node_feats.append(torch.from_numpy(x))
            if ei.shape[1] > 0:
                edge_index_list.append(torch.from_numpy(ei) + v_off)
                edge_attr_list.append(torch.from_numpy(ea))
            batch_vec.append(torch.full((n,), b, dtype=torch.long))
            v_off += n

        x = torch.cat(node_feats, dim=0).to(device)
        batch_vec = torch.cat(batch_vec, dim=0).to(device)
        if edge_index_list:
            edge_index = torch.cat(edge_index_list, dim=1).to(device)
            edge_attr = torch.cat(edge_attr_list, dim=0).to(device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_attr = torch.zeros((0, 7), dtype=torch.float32, device=device)

        h = self.atom_in(x)
        e = self.edge_in(edge_attr) if edge_attr.numel() else edge_attr
        for layer in self.layers:
            h = layer(h, edge_index, e)
        h = self.out_proj(h)

        bsz = len(graphs)
        tok = torch.zeros((bsz, max_nodes, self.output_dim), device=device, dtype=h.dtype)
        mask = torch.zeros((bsz, max_nodes), device=device, dtype=torch.bool)
        for b in range(bsz):
            idx = (batch_vec == b).nonzero(as_tuple=False).squeeze(-1)
            n = int(idx.numel())
            tok[b, :n] = h[idx]
            mask[b, :n] = True
        return tok, mask
