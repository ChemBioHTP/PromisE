from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class PLTrigoConfig:
    Ct: int = 512
    Cz: int = 64
    Cmul: int = 16
    heads_t: int = 8
    heads_z: int = 4
    dropout: float = 0.1
    blocks: int = 2
    use_checkpoint: bool = True
    q_chunk_token: int = 256
    q_chunk_pair: int = 128
    tri_i_chunk: int = 64
    tri_j_chunk: int = 64
    pair_interaction: str = "concat"  # Options: "concat", "add", "multiply"
    update_pair_relpos: bool = False # If True, update P even if it's only relpos initialization


class LN(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if x.dim() == 2:
        return x
    if mask is None:
        return x.mean(dim=1)
    while mask.dim() < x.dim():
        mask = mask.unsqueeze(-1)
    denom = mask.sum(dim=1).clamp(min=1)
    x_masked = torch.where(mask.to(dtype=torch.bool), x, torch.zeros_like(x))
    return x_masked.sum(dim=1) / denom


def _masked_fill_bias(mask: torch.Tensor, neg_inf: float = -1e9) -> torch.Tensor:
    mask = mask.to(dtype=torch.bool)
    return torch.where(
        mask,
        torch.zeros_like(mask, dtype=torch.float32),
        torch.full_like(mask, neg_inf, dtype=torch.float32),
    )


class PairInit(nn.Module):
    def __init__(
        self,
        cfg: PLTrigoConfig,
        D_esm: int = 640,
        D_lig_in: int = 256,
        Gp: int = 0,
        Gl: int = 0,
    ):
        super().__init__()
        self.cfg = cfg
        self.proj_s = nn.Linear(D_esm, cfg.Ct)
        self.proj_l = nn.Linear(D_lig_in, cfg.Ct)

        self.embed_pp = nn.Linear(Gp, cfg.Cz) if Gp > 0 else None
        self.embed_ll = nn.Linear(Gl, cfg.Cz) if Gl > 0 else None

        self.relpos_pp = nn.Embedding(2 * 2048 + 1, cfg.Cz)
        self.relpos_ll = nn.Embedding(2 * 512 + 1, cfg.Cz)

        self.z_si = nn.Linear(cfg.Ct, cfg.Cz)
        self.z_lj = nn.Linear(cfg.Ct, cfg.Cz)

        # Determine input dimension for z_mlp based on interaction mode
        if cfg.pair_interaction == "concat":
            z_in_dim = 3 * cfg.Cz
        elif cfg.pair_interaction in ["add", "multiply"]:
            z_in_dim = cfg.Cz
        else:
            raise ValueError(f"Unknown pair_interaction mode: {cfg.pair_interaction}")

        self.z_mlp = nn.Sequential(
            LN(z_in_dim),
            nn.Linear(z_in_dim, 2 * cfg.Cz),
            nn.GELU(),
            nn.Linear(2 * cfg.Cz, cfg.Cz),
        )

    def forward(
        self,
        S0: torch.Tensor,
        L0: torch.Tensor,
        Smask: torch.Tensor,
        Lmask: torch.Tensor,
        P_geom: Optional[torch.Tensor] = None,
        Q_geom: Optional[torch.Tensor] = None,
        ll_dist: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        S = self.proj_s(S0)
        L = self.proj_l(L0)

        B, Lp, _ = S.shape
        _, Ll, _ = L.shape

        if self.embed_pp is not None and P_geom is not None:
            P = self.embed_pp(P_geom)
        else:
            idx = torch.arange(Lp, device=S.device)
            rel = (idx[:, None] - idx[None, :]).clamp(-2048, 2048) + 2048
            P = self.relpos_pp(rel)[None, ...].expand(B, -1, -1, -1).contiguous()

        if self.embed_ll is not None and Q_geom is not None:
            Q = self.embed_ll(Q_geom)
        else:
            if ll_dist is None:
                dist = torch.zeros((B, Ll, Ll), device=L.device, dtype=torch.long)
            else:
                dist = ll_dist.clamp(-512, 512) + 512
            Q = self.relpos_ll(dist)

        Si = self.z_si(S)[:, :, None, :]
        Lj = self.z_lj(L)[:, None, :, :]

        if self.cfg.pair_interaction == "concat":
            # Expand for concat
            Si_exp = Si.expand(-1, -1, Ll, -1)
            Lj_exp = Lj.expand(-1, Lp, -1, -1)
            raw_z = torch.cat([Si_exp, Lj_exp, Si * Lj], dim=-1)
        elif self.cfg.pair_interaction == "add":
            raw_z = Si + Lj
        elif self.cfg.pair_interaction == "multiply":
            raw_z = Si * Lj
        else:
             # Should be caught by init, but just in case
            raise ValueError(f"Unknown pair_interaction mode: {self.cfg.pair_interaction}")

        Z = self.z_mlp(raw_z)

        return S, L, P, Q, Z


class PairTransition(nn.Module):
    def __init__(self, Cz: int, hidden_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ln = LN(Cz)
        self.fc1 = nn.Linear(Cz, hidden_mult * Cz)
        self.fc2 = nn.Linear(hidden_mult * Cz, Cz)
        self.drop = nn.Dropout(dropout)
        self.res_scale = ResScale()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        delta = self.drop(self.fc2(F.gelu(self.fc1(self.ln(X)))))
        return self.res_scale(X, delta)



class ResScale(nn.Module):
    def __init__(self, init_value: float = 0.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(init_value))

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        scale = torch.sigmoid(self.alpha)
        # Use out-of-place addition to be safe for Transition layers
        # where x is also used for computation.
        return x + delta * scale


class TriangleMultiplication(nn.Module):
    def __init__(self, Cz: int, Cmul: int, dropout: float = 0.1, outgoing: bool = True):
        super().__init__()
        self.outgoing = outgoing
        self.ln = LN(Cz)
        self.proj_a = nn.Linear(Cz, Cmul)
        self.proj_b = nn.Linear(Cz, Cmul)
        self.gate_a = nn.Linear(Cz, Cmul)
        self.gate_b = nn.Linear(Cz, Cmul)
        self.proj_out = nn.Linear(Cmul, Cz)
        self.drop = nn.Dropout(dropout)
        self.res_scale = ResScale()

    def forward(
        self,
        X: torch.Tensor,
        mask_2d: Optional[torch.Tensor] = None,
        i_chunk: int = 64,
        j_chunk: int = 64,
    ) -> torch.Tensor:
        B, L, _, Cz = X.shape
        
        # Optimization: Clone X to use as accumulator for in-place updates.
        # This avoids allocating a full-sized 'out' tensor.
        # Z = X.clone()
        # With ResScale, we want to accumulate delta * scale into Z.
        # But wait, ResScale takes (x, delta). 
        # If we do chunked update, we need to apply scale * drop(out_chunk) to Z.
        # So we can just use self.res_scale.alpha directly or modify the loop.
        
        Z = X.clone()
        scale = torch.sigmoid(self.res_scale.alpha)

        for i0 in range(0, L, i_chunk):
            i1 = min(L, i0 + i_chunk)
            
            # Slice and LN locally for A
            if self.outgoing:
                # A needs X[i0:i1, :]
                X_sub_i = X[:, i0:i1, :, :]
                Xn_sub_i = self.ln(X_sub_i)
                A_sub = torch.sigmoid(self.gate_a(Xn_sub_i)) * self.proj_a(Xn_sub_i)
                A_i = A_sub # shape: [B, chunk, L, Cmul]
            else:
                # A needs X[:, i0:i1, :].transpose(1, 2)
                X_sub_i = X[:, :, i0:i1, :].transpose(1, 2)
                Xn_sub_i = self.ln(X_sub_i)
                A_sub = torch.sigmoid(self.gate_a(Xn_sub_i)) * self.proj_a(Xn_sub_i)
                A_i = A_sub # shape: [B, chunk, L, Cmul]

            for j0 in range(0, L, j_chunk):
                j1 = min(L, j0 + j_chunk)
                
                # Slice and LN locally for B
                X_sub_j = X[:, :, j0:j1, :]
                Xn_sub_j = self.ln(X_sub_j)
                B_sub = torch.sigmoid(self.gate_b(Xn_sub_j)) * self.proj_b(Xn_sub_j)
                B_j = B_sub # shape: [B, L, chunk, Cmul]

                Xmul = torch.einsum("bikc,bkjc->bijc", A_i, B_j)
                out_chunk = self.proj_out(Xmul)
                
                if mask_2d is not None:
                    m = mask_2d[:, i0:i1, j0:j1].to(dtype=torch.bool).unsqueeze(-1)
                    out_chunk = torch.where(m, out_chunk, torch.zeros_like(out_chunk))
                
                # In-place accumulation to avoid extra memory allocation
                # Apply scale here
                delta = self.drop(out_chunk)
                Z[:, i0:i1, j0:j1, :].add_(delta * scale)

        return Z


class TriangleAttention(nn.Module):
    def __init__(self, Cz: int, heads: int = 4, dropout: float = 0.1, along_rows: bool = True):
        super().__init__()
        if Cz % heads != 0:
            raise ValueError(f"Cz {Cz} must be divisible by heads {heads}")
        self.along_rows = along_rows
        self.heads = heads
        self.dh = Cz // heads
        self.ln = LN(Cz)
        self.qkv = nn.Linear(Cz, 3 * Cz)
        self.proj = nn.Linear(Cz, Cz)
        self.drop = nn.Dropout(dropout)
        self.res_scale = ResScale()

    def forward(self, X: torch.Tensor, mask_2d: Optional[torch.Tensor] = None, q_chunk: int = 128) -> torch.Tensor:
        B, L, _, Cz = X.shape
        # Xn = self.ln(X) # Avoid full LN
        # out = torch.zeros_like(X) # Avoid full zero tensor
        
        # We need to clone X because standard backpropagation requires the original X 
        # for the gradient computation of the attention mechanism (Q, K, V projections).
        # However, we optimize by using in-place accumulation on 'res'.
        res = X.clone()
        scale = torch.sigmoid(self.res_scale.alpha)
        row_chunk = q_chunk

        if self.along_rows:
            for i0 in range(0, L, row_chunk):
                i1 = min(L, i0 + row_chunk)
                # Slice X and LN locally
                X_sub = X[:, i0:i1, :, :]
                block = self.ln(X_sub).reshape(B * (i1 - i0), L, Cz)
                
                qkv = self.qkv(block).view(B * (i1 - i0), L, 3, self.heads, self.dh)
                q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)

                if mask_2d is not None:
                    valid = mask_2d[:, i0:i1, :].reshape(B * (i1 - i0), L)
                    attn_mask = _masked_fill_bias(valid)[:, None, None, :]
                else:
                    attn_mask = None

                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
                y = y.transpose(1, 2).contiguous().view(B * (i1 - i0), L, Cz)
                y = self.proj(y).view(B, i1 - i0, L, Cz)
                # In-place update to save memory
                res[:, i0:i1, :, :].add_(self.drop(y) * scale)
        else:
            for j0 in range(0, L, row_chunk):
                j1 = min(L, j0 + row_chunk)
                # Slice X and LN locally
                X_sub = X[:, :, j0:j1, :]
                block = self.ln(X_sub).permute(0, 2, 1, 3).contiguous()
                block = block.reshape(B * (j1 - j0), L, Cz)
                
                qkv = self.qkv(block).view(B * (j1 - j0), L, 3, self.heads, self.dh)
                q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)

                if mask_2d is not None:
                    valid = mask_2d[:, :, j0:j1].permute(0, 2, 1).contiguous()
                    valid = valid.reshape(B * (j1 - j0), L)
                    attn_mask = _masked_fill_bias(valid)[:, None, None, :]
                else:
                    attn_mask = None

                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
                y = y.transpose(1, 2).contiguous().view(B * (j1 - j0), L, Cz)
                y = self.proj(y).view(B, j1 - j0, L, Cz).permute(0, 2, 1, 3).contiguous()
                # In-place update to save memory
                res[:, :, j0:j1, :].add_(self.drop(y) * scale)

        return res


class CrossTriangleMultiplication(nn.Module):
    def __init__(self, Cz: int, Cmul: int, dropout: float = 0.1, mode: str = "via_protein"):
        super().__init__()
        if mode not in ("via_protein", "via_ligand"):
            raise ValueError("mode must be 'via_protein' or 'via_ligand'")
        self.mode = mode
        self.ln_z = LN(Cz)
        self.ln_pq = LN(Cz)
        self.proj_a = nn.Linear(Cz, Cmul)
        self.proj_b = nn.Linear(Cz, Cmul)
        self.gate_a = nn.Linear(Cz, Cmul)
        self.gate_b = nn.Linear(Cz, Cmul)
        self.proj_out = nn.Linear(Cmul, Cz)
        self.drop = nn.Dropout(dropout)
        self.res_scale = ResScale()

    def forward(
        self,
        Z: torch.Tensor,
        P_or_Q: torch.Tensor,
        mask_z: Optional[torch.Tensor],
        i_chunk: int = 64,
        j_chunk: int = 64,
    ) -> torch.Tensor:
        B, Lp, Ll, Cz = Z.shape
        # Zn = self.ln_z(Z) # Removed full LN

        # Optimization: Clone Z to use as accumulator for in-place updates.
        Z_out = Z.clone()
        scale = torch.sigmoid(self.res_scale.alpha)

        if self.mode == "via_protein":
            # Pn = self.ln_pq(P_or_Q) # Removed full LN
            
            for i0 in range(0, Lp, i_chunk):
                i1 = min(Lp, i0 + i_chunk)
                
                # P_sub for A_i: slice P [B, i0:i1, :, :]
                P_slice = P_or_Q[:, i0:i1, :, :]
                Pn_sub = self.ln_pq(P_slice)
                A_i = torch.sigmoid(self.gate_a(Pn_sub)) * self.proj_a(Pn_sub)
                
                for j0 in range(0, Ll, j_chunk):
                    j1 = min(Ll, j0 + j_chunk)
                    
                    # Z_sub for B_j: slice Z [:, :, j0:j1, :]
                    
                    Z_slice = Z[:, :, j0:j1, :]
                    Zn_sub = self.ln_z(Z_slice)
                    B_j = torch.sigmoid(self.gate_b(Zn_sub)) * self.proj_b(Zn_sub)
                    
                    Xmul = torch.einsum("bikc,bkjc->bijc", A_i, B_j)
                    update_chunk = self.proj_out(Xmul)

                    if mask_z is not None:
                        m = mask_z[:, i0:i1, j0:j1].to(dtype=torch.bool).unsqueeze(-1)
                        update_chunk = torch.where(m, update_chunk, torch.zeros_like(update_chunk))

                    # In-place accumulation
                    Z_out[:, i0:i1, j0:j1, :].add_(self.drop(update_chunk) * scale)
        else:
            # Qn = self.ln_pq(P_or_Q) # Removed full LN
            
            for i0 in range(0, Lp, i_chunk):
                i1 = min(Lp, i0 + i_chunk)
                
                # Z_sub for A_i: slice Z [:, i0:i1, :, :]
                
                Z_slice = Z[:, i0:i1, :, :]
                Zn_sub = self.ln_z(Z_slice)
                A_i = torch.sigmoid(self.gate_a(Zn_sub)) * self.proj_a(Zn_sub)
                
                for j0 in range(0, Ll, j_chunk):
                    j1 = min(Ll, j0 + j_chunk)
                    
                    # Q_sub for B_j: slice Q [:, :, j0:j1, :]
                    Q_slice = P_or_Q[:, :, j0:j1, :]
                    Qn_sub = self.ln_pq(Q_slice)
                    B_j = torch.sigmoid(self.gate_b(Qn_sub)) * self.proj_b(Qn_sub)
                    
                    Xmul = torch.einsum("bilc,bljc->bijc", A_i, B_j)
                    update_chunk = self.proj_out(Xmul)

                    if mask_z is not None:
                        m = mask_z[:, i0:i1, j0:j1].to(dtype=torch.bool).unsqueeze(-1)
                        update_chunk = torch.where(m, update_chunk, torch.zeros_like(update_chunk))
                    
                    # In-place accumulation
                    Z_out[:, i0:i1, j0:j1, :].add_(self.drop(update_chunk) * scale)

        return Z_out


class AxialAttentionRect(nn.Module):
    def __init__(self, Cz: int, heads: int = 4, dropout: float = 0.1, axis: str = "protein"):
        super().__init__()
        if axis not in ("protein", "ligand"):
            raise ValueError("axis must be 'protein' or 'ligand'")
        if Cz % heads != 0:
            raise ValueError(f"Cz {Cz} must be divisible by heads {heads}")
        self.axis = axis
        self.heads = heads
        self.dh = Cz // heads
        self.ln = LN(Cz)
        self.qkv = nn.Linear(Cz, 3 * Cz)
        self.proj = nn.Linear(Cz, Cz)
        self.drop = nn.Dropout(dropout)
        self.res_scale = ResScale()

    def forward(self, Z: torch.Tensor, mask_z: Optional[torch.Tensor] = None, q_chunk: int = 128) -> torch.Tensor:
        B, Lp, Ll, Cz = Z.shape
        # Zn = self.ln(Z)
        # out = torch.zeros_like(Z)
        res = Z.clone()
        chunk = q_chunk
        scale = torch.sigmoid(self.res_scale.alpha)

        if self.axis == "protein":
            for j0 in range(0, Ll, chunk):
                j1 = min(Ll, j0 + chunk)
                # Zn slice
                Z_sub = Z[:, :, j0:j1, :]
                block = self.ln(Z_sub).permute(0, 2, 1, 3).contiguous()
                block = block.view(B * (j1 - j0), Lp, Cz)
                
                qkv = self.qkv(block).view(B * (j1 - j0), Lp, 3, self.heads, self.dh)
                q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)

                if mask_z is not None:
                    valid = mask_z[:, :, j0:j1].permute(0, 2, 1).contiguous()
                    valid = valid.view(B * (j1 - j0), Lp)
                    attn_mask = _masked_fill_bias(valid)[:, None, None, :]
                else:
                    attn_mask = None

                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
                y = y.transpose(1, 2).contiguous().view(B * (j1 - j0), Lp, Cz)
                y = self.proj(y).view(B, j1 - j0, Lp, Cz).permute(0, 2, 1, 3).contiguous()
                
                y_drop = self.drop(y)
                if mask_z is not None:
                    m = mask_z[:, :, j0:j1].to(dtype=torch.bool).unsqueeze(-1)
                    y_drop = torch.where(m, y_drop, torch.zeros_like(y_drop))
                
                # In-place accumulation
                res[:, :, j0:j1, :].add_(y_drop * scale)
        else:
            for i0 in range(0, Lp, chunk):
                i1 = min(Lp, i0 + chunk)
                # Zn slice
                Z_sub = Z[:, i0:i1, :, :]
                block = self.ln(Z_sub).reshape(B * (i1 - i0), Ll, Cz)
                
                qkv = self.qkv(block).view(B * (i1 - i0), Ll, 3, self.heads, self.dh)
                q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)

                if mask_z is not None:
                    valid = mask_z[:, i0:i1, :].reshape(B * (i1 - i0), Ll)
                    attn_mask = _masked_fill_bias(valid)[:, None, None, :]
                else:
                    attn_mask = None

                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
                y = y.transpose(1, 2).contiguous().view(B * (i1 - i0), Ll, Cz)
                y = self.proj(y).view(B, i1 - i0, Ll, Cz)
                
                y_drop = self.drop(y)
                if mask_z is not None:
                    m = mask_z[:, i0:i1, :].to(dtype=torch.bool).unsqueeze(-1)
                    y_drop = torch.where(m, y_drop, torch.zeros_like(y_drop))
                
                # In-place accumulation
                res[:, i0:i1, :, :].add_(y_drop * scale)

        return res


class TokenAttentionWithPairBias(nn.Module):
    def __init__(self, Ct: int, Cz: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        if Ct % heads != 0:
            raise ValueError(f"Ct {Ct} must be divisible by heads {heads}")
        self.heads = heads
        self.dh = Ct // heads
        self.ln_q = LN(Ct)
        self.ln_kv = LN(Ct)
        self.q_proj = nn.Linear(Ct, Ct)
        self.k_proj = nn.Linear(Ct, Ct)
        self.v_proj = nn.Linear(Ct, Ct)
        self.o_proj = nn.Linear(Ct, Ct)
        self.drop = nn.Dropout(dropout)
        self.res_scale = ResScale()

        self.pair_ln = LN(Cz)
        self.pair_bias = nn.Linear(Cz, heads)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        pair: torch.Tensor,
        q_mask: Optional[torch.Tensor] = None,
        kv_mask: Optional[torch.Tensor] = None,
        q_chunk: int = 256,
    ) -> torch.Tensor:
        B, Lq, Ct = q.shape
        _, Lk, _ = kv.shape

        qn = self.ln_q(q)
        kvn = self.ln_kv(kv)

        Q = self.q_proj(qn).view(B, Lq, self.heads, self.dh).transpose(1, 2)
        K = self.k_proj(kvn).view(B, Lk, self.heads, self.dh).transpose(1, 2)
        V = self.v_proj(kvn).view(B, Lk, self.heads, self.dh).transpose(1, 2)

        if kv_mask is not None:
            kv_bias = _masked_fill_bias(kv_mask)[:, None, None, :]
        else:
            kv_bias = None

        out = torch.zeros((B, self.heads, Lq, self.dh), device=q.device, dtype=q.dtype)

        for q0 in range(0, Lq, q_chunk):
            q1 = min(Lq, q0 + q_chunk)
            pb = self.pair_bias(self.pair_ln(pair[:, q0:q1, :, :])).permute(0, 3, 1, 2).contiguous()

            if kv_bias is not None:
                attn_mask = pb.to(torch.float32) + kv_bias
            else:
                attn_mask = pb.to(torch.float32)

            out[:, :, q0:q1, :] = F.scaled_dot_product_attention(
                Q[:, :, q0:q1, :], K, V, attn_mask=attn_mask, dropout_p=0.0
            )

        out = out.transpose(1, 2).contiguous().view(B, Lq, Ct)
        out = self.o_proj(out)
        out = self.drop(out)
        if q_mask is not None:
            m = q_mask.to(dtype=torch.bool).unsqueeze(-1)
            out = torch.where(m, out, torch.zeros_like(out))
        
        # Apply learnable scaling
        return out * torch.sigmoid(self.res_scale.alpha)


class TokenTransition(nn.Module):
    def __init__(self, Ct: int, mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ln = LN(Ct)
        self.fc1 = nn.Linear(Ct, mult * Ct)
        self.fc2 = nn.Linear(mult * Ct, Ct)
        self.drop = nn.Dropout(dropout)
        self.res_scale = ResScale()

    def forward(self, T: torch.Tensor) -> torch.Tensor:
        delta = self.drop(self.fc2(F.gelu(self.fc1(self.ln(T)))))
        return self.res_scale(T, delta)


class PLEvoformerBlock(nn.Module):
    def __init__(self, cfg: PLTrigoConfig):
        super().__init__()
        self.cfg = cfg

        self.pp_mul_out = TriangleMultiplication(cfg.Cz, cfg.Cmul, cfg.dropout, outgoing=True)
        self.pp_mul_in = TriangleMultiplication(cfg.Cz, cfg.Cmul, cfg.dropout, outgoing=False)
        self.pp_att_row = TriangleAttention(cfg.Cz, cfg.heads_z, cfg.dropout, along_rows=True)
        self.pp_att_col = TriangleAttention(cfg.Cz, cfg.heads_z, cfg.dropout, along_rows=False)
        self.pp_trans = PairTransition(cfg.Cz, hidden_mult=4, dropout=cfg.dropout)

        self.ll_mul_out = TriangleMultiplication(cfg.Cz, cfg.Cmul, cfg.dropout, outgoing=True)
        self.ll_mul_in = TriangleMultiplication(cfg.Cz, cfg.Cmul, cfg.dropout, outgoing=False)
        self.ll_att_row = TriangleAttention(cfg.Cz, cfg.heads_z, cfg.dropout, along_rows=True)
        self.ll_att_col = TriangleAttention(cfg.Cz, cfg.heads_z, cfg.dropout, along_rows=False)
        self.ll_trans = PairTransition(cfg.Cz, hidden_mult=4, dropout=cfg.dropout)

        self.z_mul_p = CrossTriangleMultiplication(cfg.Cz, cfg.Cmul, cfg.dropout, mode="via_protein")
        self.z_mul_l = CrossTriangleMultiplication(cfg.Cz, cfg.Cmul, cfg.dropout, mode="via_ligand")
        self.z_att_p = AxialAttentionRect(cfg.Cz, cfg.heads_z, cfg.dropout, axis="protein")
        self.z_att_l = AxialAttentionRect(cfg.Cz, cfg.heads_z, cfg.dropout, axis="ligand")
        self.z_trans = PairTransition(cfg.Cz, hidden_mult=4, dropout=cfg.dropout)

        self.s_self = TokenAttentionWithPairBias(cfg.Ct, cfg.Cz, cfg.heads_t, cfg.dropout)
        self.l_self = TokenAttentionWithPairBias(cfg.Ct, cfg.Cz, cfg.heads_t, cfg.dropout)
        self.s_cross = TokenAttentionWithPairBias(cfg.Ct, cfg.Cz, cfg.heads_t, cfg.dropout)
        self.l_cross = TokenAttentionWithPairBias(cfg.Ct, cfg.Cz, cfg.heads_t, cfg.dropout)

        self.s_trans = TokenTransition(cfg.Ct, 4, cfg.dropout)
        self.l_trans = TokenTransition(cfg.Ct, 4, cfg.dropout)

    def forward(
        self,
        S: torch.Tensor,
        L: torch.Tensor,
        P: torch.Tensor,
        Q: torch.Tensor,
        Z: torch.Tensor,
        Smask: torch.Tensor,
        Lmask: torch.Tensor,
        update_p: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg

        Pmask = Smask[:, :, None] & Smask[:, None, :]
        Qmask = Lmask[:, :, None] & Lmask[:, None, :]
        Zmask = Smask[:, :, None] & Lmask[:, None, :]

        if update_p:
            P = self.pp_mul_out(P, Pmask, cfg.tri_i_chunk, cfg.tri_j_chunk)
            P = self.pp_mul_in(P, Pmask, cfg.tri_i_chunk, cfg.tri_j_chunk)
            P = self.pp_att_row(P, Pmask, cfg.q_chunk_pair)
            P = self.pp_att_col(P, Pmask, cfg.q_chunk_pair)
            P = self.pp_trans(P)

        if L.shape[1] > 1:
            Q = self.ll_mul_out(Q, Qmask, cfg.tri_i_chunk, cfg.tri_j_chunk)
            Q = self.ll_mul_in(Q, Qmask, cfg.tri_i_chunk, cfg.tri_j_chunk)
            Q = self.ll_att_row(Q, Qmask, cfg.q_chunk_pair)
            Q = self.ll_att_col(Q, Qmask, cfg.q_chunk_pair)
            Q = self.ll_trans(Q)

        Z = self.z_mul_p(Z, P, Zmask, cfg.tri_i_chunk, cfg.tri_j_chunk)
        Z = self.z_mul_l(Z, Q, Zmask, cfg.tri_i_chunk, cfg.tri_j_chunk)
        Z = self.z_att_p(Z, Zmask, cfg.q_chunk_pair)
        Z = self.z_att_l(Z, Zmask, cfg.q_chunk_pair)
        Z = self.z_trans(Z)

        S = S + self.s_self(S, S, P, q_mask=Smask, kv_mask=Smask, q_chunk=cfg.q_chunk_token)
        S = S + self.s_cross(S, L, Z, q_mask=Smask, kv_mask=Lmask, q_chunk=cfg.q_chunk_token)
        S = self.s_trans(S)

        L = L + self.l_self(L, L, Q, q_mask=Lmask, kv_mask=Lmask, q_chunk=cfg.q_chunk_token)
        Zt = Z.transpose(1, 2).contiguous()
        L = L + self.l_cross(L, S, Zt, q_mask=Lmask, kv_mask=Smask, q_chunk=cfg.q_chunk_token)
        L = self.l_trans(L)

        return S, L, P, Q, Z


class GridPool(nn.Module):
    def __init__(self, Cz: int, Ct_out: int = 512):
        super().__init__()
        self.ln = LN(Cz)
        self.score = nn.Linear(Cz, 1)
        self.proj = nn.Linear(Cz, Ct_out)

    def forward(self, Z: torch.Tensor, Zmask: Optional[torch.Tensor]) -> torch.Tensor:
        Z = self.ln(Z)
        logits = self.score(Z).squeeze(-1)
        if Zmask is not None:
            logits = logits.masked_fill(~Zmask, -1e9)
        w = torch.softmax(logits.view(logits.size(0), -1), dim=-1)
        zflat = Z.view(Z.size(0), -1, Z.size(-1))
        pooled = torch.sum(w[:, :, None] * zflat, dim=1)
        return self.proj(pooled)


class PLEvoformerModel(nn.Module):
    def __init__(self, cfg: PLTrigoConfig, D_esm: int = 640, D_lig_in: int = 256, Gp: int = 0, Gl: int = 0):
        super().__init__()
        self.cfg = cfg
        self.init = PairInit(cfg, D_esm=D_esm, D_lig_in=D_lig_in, Gp=Gp, Gl=Gl)
        self.blocks = nn.ModuleList([PLEvoformerBlock(cfg) for _ in range(cfg.blocks)])
        self.pool = GridPool(cfg.Cz, Ct_out=cfg.Ct)

    def encode(
        self,
        seq_emb: torch.Tensor,
        lig_feat: torch.Tensor,
        lig_mask: Optional[torch.Tensor] = None,
        lig_global: Optional[torch.Tensor] = None,
        mutation: Optional[torch.Tensor] = None,
        struct_feat: Optional[torch.Tensor] = None,
        smiles_feat: Optional[torch.Tensor] = None,
        seq_tokens: Optional[torch.Tensor] = None,
        seq_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        _ = lig_global
        _ = mutation
        _ = smiles_feat
        
        # P updates logic:
        # If struct_feat (P_geom) is provided, we should probably update P.
        # If not, P is just relpos. 
        # User suggests: "If P_geom doesn't exist and only uses relpos, don't update P (treat as static bias)".
        # We use a config flag update_pair_relpos to allow overriding this behavior.
        update_p = (struct_feat is not None) or self.cfg.update_pair_relpos
        _ = struct_feat # struct_feat is not currently passed to init, but logic stands for future.

        S0 = seq_tokens if seq_tokens is not None else seq_emb
        if S0.dim() != 3:
            raise ValueError("PLEvoformerModel requires residue-level seq tokens; set --esm-residue-level.")
        L0 = lig_feat
        if L0.dim() == 2:
            L0 = L0.unsqueeze(1)
            if lig_mask is None:
                lig_mask = torch.ones((L0.size(0), 1), device=L0.device, dtype=torch.bool)

        if seq_mask is None:
            seq_mask = torch.ones((S0.size(0), S0.size(1)), device=S0.device, dtype=torch.bool)
        if lig_mask is None:
            lig_mask = torch.ones((L0.size(0), L0.size(1)), device=L0.device, dtype=torch.bool)

        S, L, P, Q, Z = self.init(S0, L0, seq_mask, lig_mask)

        for blk in self.blocks:
            if self.cfg.use_checkpoint and self.training:
                S, L, P, Q, Z = checkpoint(
                    lambda *args: blk(*args, seq_mask, lig_mask, update_p),
                    S,
                    L,
                    P,
                    Q,
                    Z,
                    use_reentrant=False,
                )
            else:
                S, L, P, Q, Z = blk(S, L, P, Q, Z, seq_mask, lig_mask, update_p)

        Zmask = seq_mask[:, :, None] & lig_mask[:, None, :]
        h = self.pool(Z, Zmask)
        seq_repr = masked_mean(S, seq_mask)
        lig_repr = masked_mean(L, lig_mask)
        return {"base": h, "seq_repr": seq_repr, "lig_repr": lig_repr, "pair_repr": Z}

    def forward(
        self,
        seq_emb: torch.Tensor,
        lig_feat: torch.Tensor,
        lig_mask: Optional[torch.Tensor] = None,
        lig_global: Optional[torch.Tensor] = None,
        mutation: Optional[torch.Tensor] = None,
        struct_feat: Optional[torch.Tensor] = None,
        smiles_feat: Optional[torch.Tensor] = None,
        seq_tokens: Optional[torch.Tensor] = None,
        seq_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.encode(
            seq_emb,
            lig_feat,
            lig_mask,
            lig_global,
            mutation,
            struct_feat,
            smiles_feat,
            seq_tokens=seq_tokens,
            seq_mask=seq_mask,
        )
        return out["base"]
