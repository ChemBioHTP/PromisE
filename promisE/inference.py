from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from promisE.encoders import ESM2Embedder
from promisE.models import MinimalModelConfig, build_model, load_checkpoint


DEFAULT_CHECKPOINT = str(Path(__file__).resolve().parents[1] / "params" / "params.pt")


def _load_input(path: str) -> dict[str, Any]:
    p = Path(path)
    if p.suffix.lower() in {".json"}:
        return json.loads(p.read_text())
    raise ValueError("Only JSON input is supported. Please pass --input *.json")


def _validate_payload(payload: dict[str, Any]) -> tuple[str, list[str], str | None]:
    seq = payload.get("enzyme_sequence", "").strip()
    smiles = payload.get("substrate_panels", payload.get("iso_smiles", []))
    structure = payload.get("protein_structure", None)
    if not seq:
        raise ValueError("Missing `enzyme_sequence` in input json.")
    if not isinstance(smiles, list) or len(smiles) == 0:
        raise ValueError("`substrate_panels` must be a non-empty list of SMILES.")
    smiles = [str(s).strip() for s in smiles if str(s).strip()]
    if not smiles:
        raise ValueError("No valid SMILES found in `substrate_panels`.")
    return seq, smiles, structure


def run_inference(
    input_json: str,
    output_json: str,
    checkpoint: str = DEFAULT_CHECKPOINT,
    cache_dir: str = "./esm_cache_msi_local",
    esm_model: str = "esm2_t30_150M_UR50D",
    device: str | None = None,
) -> dict[str, Any]:
    payload = _load_input(input_json)
    sequence, smiles_list, structure_path = _validate_payload(payload)

    run_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    embedder = ESM2Embedder(
        model_name=esm_model,
        cache_dir=cache_dir,
        use_dataparallel=False,
        device=str(run_device),
        chunk_size=8,
        max_seq_len=512,
    )
    model = build_model(esm_embed_dim=embedder.embed_dim, cfg=MinimalModelConfig())
    model.to(run_device)
    load_checkpoint(model, checkpoint, run_device)
    model.eval()

    seq_batch = [sequence for _ in smiles_list]
    keys = [f"{sequence[:32]}::{s}" for s in smiles_list]
    with torch.no_grad():
        seq_emb, seq_tokens, seq_mask = embedder.encode_batch(seq_batch, cache_keys=keys, return_tokens=True)
        seq_emb = seq_emb.to(run_device)
        seq_tokens = seq_tokens.to(run_device)
        seq_mask = seq_mask.to(run_device)
        pred_msi, pred_logkcat = model(
            seq_emb=seq_emb,
            seq_tokens=seq_tokens,
            seq_mask=seq_mask,
            iso_smiles=smiles_list,
            struct_feat=None,
        )
        pred_msi = pred_msi.detach().cpu().numpy()
        pred_logkcat = pred_logkcat.detach().cpu().numpy()

    per_substrate = []
    for i, smi in enumerate(smiles_list):
        per_substrate.append(
            {
                "iso_smiles": smi,
                "pred_msi": float(pred_msi[i]),
                "pred_log_kcat": float(pred_logkcat[i]),
            }
        )

    out = {
        "checkpoint": checkpoint,
        "protein_structure": structure_path,
        "enzyme_sequence_length": len(sequence),
        "n_substrates": len(smiles_list),
        "panel_summary": {
            "msi_mean": float(np.mean(pred_msi)),
            "msi_std": float(np.std(pred_msi)),
            "log_kcat_mean": float(np.mean(pred_logkcat)),
            "log_kcat_std": float(np.std(pred_logkcat)),
        },
        "predictions": per_substrate,
    }
    Path(output_json).write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser("Minimal standalone PromisE inference")
    ap.add_argument("--input", required=True, help="Input JSON with sequence and substrate panels.")
    ap.add_argument("--output", default="predictions.json", help="Output JSON path.")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Path to params.pt")
    ap.add_argument("--cache-dir", default="./esm_cache_msi_local", help="ESM cache directory.")
    ap.add_argument("--esm-model", default="esm2_t30_150M_UR50D", help="ESM model name from fair-esm.")
    ap.add_argument("--device", default=None, help="cuda or cpu; default auto.")
    args = ap.parse_args()
    out = run_inference(
        input_json=args.input,
        output_json=args.output,
        checkpoint=args.checkpoint,
        cache_dir=args.cache_dir,
        esm_model=args.esm_model,
        device=args.device,
    )
    print(json.dumps(out["panel_summary"], indent=2))


if __name__ == "__main__":
    main()
