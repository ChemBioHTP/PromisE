import hashlib
import os
from typing import List, Optional, Sequence

import torch
from torch import nn

try:
    import esm
except ImportError as exc:
    raise ImportError("Please install fair-esm (pip install esm)") from exc


class ESM2Embedder:
    def __init__(
        self,
        model_name: str = "esm2_t30_150M_UR50D",
        cache_dir: str = "./esm_cache",
        device: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
        use_dataparallel: bool = True,
        chunk_size: int = 2,
        max_seq_len: Optional[int] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device != "cuda":
            print("Warning: CUDA not available, ESM will run on CPU.")
        self.dtype = dtype
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.chunk_size = max(1, int(chunk_size))

        loader = getattr(esm.pretrained, model_name)
        self.model, self.alphabet = loader()
        self.model.eval()
        self.model.to(self.device)
        self.n_devices = torch.cuda.device_count() if torch.cuda.is_available() else 1
        self.use_dp = use_dataparallel and self.n_devices > 1 and self.device == "cuda"
        if self.use_dp:
            self.model = nn.DataParallel(self.model)
        self.batch_converter = self.alphabet.get_batch_converter()
        self.repr_layer = self._get_model_attr("num_layers")
        self.embed_dim = self._get_model_attr("embed_dim")
        self.max_positions = getattr(self._get_model_attr_obj(), "max_positions", 1022)
        self.max_seq_len = int(max_seq_len) if max_seq_len is not None else None

    def _get_model_attr_obj(self):
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    def _get_model_attr(self, name: str):
        obj = self._get_model_attr_obj()
        return getattr(obj, name)

    def _cache_path(self, cache_key: str, tokens: bool = False) -> str:
        suffix = "_tok" if tokens else ""
        key = cache_key
        if self.max_seq_len is not None:
            key = f"{cache_key}|maxlen={self.max_seq_len}"
        digest = hashlib.md5((key + suffix).encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{digest}.pt")

    def encode_batch(
        self, sequences: Sequence[str], cache_keys: Optional[Sequence[str]] = None, return_tokens: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        keys = cache_keys or sequences
        embeddings: List[Optional[torch.Tensor]] = [None for _ in sequences]
        token_list: List[Optional[torch.Tensor]] = [None for _ in sequences] if return_tokens else []
        mask_list: List[Optional[torch.Tensor]] = [None for _ in sequences] if return_tokens else []
        pending = []
        pending_indices = []

        for i, (seq, key) in enumerate(zip(sequences, keys)):
            cache_file = self._cache_path(key, tokens=return_tokens)
            loaded = False
            if os.path.exists(cache_file):
                try:
                    cached = torch.load(cache_file, map_location="cpu")
                    if return_tokens:
                        if isinstance(cached, dict) and "pooled" in cached and "tokens" in cached and "mask" in cached:
                            embeddings[i] = cached["pooled"]
                            token_list[i] = cached["tokens"]
                            mask_list[i] = cached["mask"]
                            loaded = True
                    else:
                        if isinstance(cached, torch.Tensor):
                            embeddings[i] = cached
                            loaded = True
                        elif isinstance(cached, dict) and "pooled" in cached:
                            embeddings[i] = cached["pooled"]
                            loaded = True
                except Exception:
                    # corrupted cache, remove and recompute
                    try:
                        os.remove(cache_file)
                    except Exception:
                        pass
            if not loaded:
                seq_trimmed = seq.strip()
                max_allowed = (self.max_positions - 2) if self.max_positions else None
                if self.max_seq_len is not None:
                    max_allowed = max_allowed if max_allowed is not None else self.max_seq_len
                    max_allowed = min(max_allowed, self.max_seq_len)
                if max_allowed is not None and len(seq_trimmed) > max_allowed:
                    seq_trimmed = seq_trimmed[:max_allowed]
                pending.append(("seq{}".format(i), seq_trimmed))
                pending_indices.append(i)

            if len(pending) >= self.chunk_size:
                self._encode_and_store(
                    pending, pending_indices, embeddings, keys, return_tokens=return_tokens, token_list=token_list, mask_list=mask_list
                )
                pending = []
                pending_indices = []

        if pending:
            self._encode_and_store(
                pending, pending_indices, embeddings, keys, return_tokens=return_tokens, token_list=token_list, mask_list=mask_list
            )

        stacked = torch.stack([emb for emb in embeddings], dim=0)
        if not return_tokens:
            return stacked

        lengths = [t.size(0) if t is not None else 0 for t in token_list]
        max_len = max(lengths) if lengths else 0
        token_dim = self.embed_dim
        token_padded = torch.zeros((len(token_list), max_len, token_dim), dtype=self.dtype)
        token_mask = torch.zeros((len(token_list), max_len), dtype=torch.bool)
        for i, tok in enumerate(token_list):
            if tok is None:
                continue
            n = tok.size(0)
            token_padded[i, :n] = tok
            token_mask[i, :n] = True
        return stacked, token_padded, token_mask

    def _encode_and_store(
        self,
        items: List[tuple],
        indices: List[int],
        embeddings: List[Optional[torch.Tensor]],
        keys: Sequence[str],
        return_tokens: bool = False,
        token_list: Optional[List[Optional[torch.Tensor]]] = None,
        mask_list: Optional[List[Optional[torch.Tensor]]] = None,
    ):
        _, _, tokens = self.batch_converter(items)
        tokens = tokens.to(self.device)
        with torch.no_grad():
            model_to_use = self.model
            # avoid DP scatter issues when batch smaller than number of devices
            if self.use_dp and tokens.size(0) < self.n_devices:
                model_to_use = self._get_model_attr_obj()
            try:
                out = model_to_use(tokens, repr_layers=[self.repr_layer], return_contacts=False)
            except TypeError:
                # DP sometimes fails to scatter kwargs; retry on single device
                base_model = self._get_model_attr_obj()
                out = base_model(tokens, repr_layers=[self.repr_layer], return_contacts=False)
            reps = out["representations"][self.repr_layer]

        mask = (tokens != self.alphabet.padding_idx) & (tokens != self.alphabet.cls_idx)
        mask = mask & (tokens != self.alphabet.eos_idx)
        mask = mask.unsqueeze(-1)
        summed = (reps * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        batch_embeddings = (summed / lengths).to("cpu", dtype=self.dtype)

        for tensor_idx, emb_idx in enumerate(indices):
            emb = batch_embeddings[tensor_idx]
            embeddings[emb_idx] = emb
            cache_file = self._cache_path(keys[emb_idx], tokens=return_tokens)
            if return_tokens:
                tok_mask = mask[tensor_idx, :, 0].to("cpu")
                tok = reps[tensor_idx].to("cpu", dtype=self.dtype)[tok_mask]
                if token_list is not None:
                    token_list[emb_idx] = tok
                if mask_list is not None:
                    mask_list[emb_idx] = tok_mask
                torch.save({"pooled": emb, "tokens": tok, "mask": tok_mask}, cache_file)
            else:
                torch.save(emb, cache_file)
