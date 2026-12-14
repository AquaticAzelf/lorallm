#!/usr/bin/env python3
"""SPIKE (throwaway, 2026-12-11) — neuron-level edit-spec applier + LoRA-delta census.

NOT part of the shipping pipeline. Does not import or alter merge_adapter.py;
it borrows its streaming shard-writer pattern. Main-agent review required
before any real use. See docs/history_summary.md (neuron spike condensed; full text in git history) §9.

Edit-spec JSON format (v0):
{
  "base": "<merged bf16 dir>",           # donor/recipient root for default ops
  "ops": [
    {"op": "transplant_triad", "layer": 7, "neuron": 1234,
     "from": "<donor bf16 dir>"},
    {"op": "scale_triad", "layer": 7, "neuron": 1234, "factor": 2.0,
     "parts": ["down"]},
    {"op": "zero_triad", "layer": 7, "neuron": 1234},
    {"op": "add_dt_bias", "layer": 0, "delta": 0.5},
    {"op": "add_a_log", "layer": 0, "delta": 0.6931},
    {"op": "project_out", "tensor": "model.language_model.layers.8.mlp.down_proj.weight",
     "u_file": "u_layer8.npy", "alpha": 0.3},
    {"op": "lerp_triad", "layer": 7, "neuron": 1234, "alpha": 0.5,
     "from": "<base bf16 dir>"},        # alpha: 1=current, 0=donor, -1=anti-mirror
    {"op": "scale_delta_components",
     "tensor": "model.language_model.layers.8.mlp.down_proj.weight",
     "adapter": "<adapter_dir>", "layer": 8, "proj": "down_proj",
     "lambdas": [0.3, 1.0, 1.0, 1.0], "base_from": "<base bf16 dir>"}
  ]
}

Commands:
  python scripts/neuron_edit.py census --adapter <adapter_dir> [--topk 256]
  python scripts/neuron_edit.py spectral --adapter <adapter_dir>
  python scripts/neuron_edit.py apply --spec spec.json --out <out_dir> [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

MLP_PREFIX = "model.language_model.layers.{layer}.mlp"


def _triad_keys(layer: int) -> dict[str, str]:
    p = MLP_PREFIX.format(layer=layer)
    return {
        "gate": f"{p}.gate_proj.weight",
        "up": f"{p}.up_proj.weight",
        "down": f"{p}.down_proj.weight",
    }


# ---------------------------------------------------------------- census ----
def census_delta_triads(adapter_dir: Path, topk: int = 256) -> dict:
    """Per-neuron LoRA-delta triad norms via the Gram trick (no full model).

    For a LoRA pair (A, B) with scaling s: ||s*B@A row i||^2 = s^2 * b_i^T (A A^T) b_i.
    Triad norm = sqrt(sum of squared norms over gate row, up row, down column).
    This is the ACTIVATION-FREE delta mass only; locus selection for the
    tournament must multiply by failure-trace activations (see report §9).
    """
    import torch
    from safetensors import safe_open

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / int(cfg["r"])
    if cfg.get("use_rslora"):
        scale = float(cfg["lora_alpha"]) / (int(cfg["r"]) ** 0.5)
    handle = safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt")
    keys = list(handle.keys())

    def find(layer: int, proj: str, ab: str) -> str:
        hits = [k for k in keys if f"layers.{layer}." in k and proj in k and f"lora_{ab}" in k]
        if len(hits) != 1:
            raise ValueError(f"expected 1 key layer={layer} {proj} lora_{ab}, got {hits}")
        return hits[0]

    layers: dict[int, dict] = {}
    global_all = []
    for layer in range(32):
        total = None
        for proj, kind in (("gate_proj", "row"), ("up_proj", "row"), ("down_proj", "col")):
            A = handle.get_tensor(find(layer, proj, "A")).float()
            B = handle.get_tensor(find(layer, proj, "B")).float()
            if kind == "row":
                gram = A @ A.T
                n2 = torch.einsum("ij,jk,ik->i", B, gram, B)
            else:
                gram = B.T @ B
                n2 = (gram @ A).pow(2).sum(0)
            n2 = (scale**2) * n2
            total = n2.clone() if total is None else total + n2
        norms = total.sqrt()
        global_all.append(norms)
        s = norms.sort(descending=True).values
        layers[layer] = {
            "mean": float(norms.mean()),
            "max": float(norms.max()),
            "top1pct_share": float(s[:92].sum() / s.sum()),
        }
    all_norms = torch.cat(global_all)
    s = all_norms.sort(descending=True).values
    return {
        "scaling": scale,
        "n_neurons": int(all_norms.numel()),
        "global_mean": float(all_norms.mean()),
        "global_max": float(all_norms.max()),
        "topk_share": {str(k): float(s[:k].sum() / s.sum())
                       for k in (256, 1024, 4096, 16384)},
        "per_layer": {str(k): v for k, v in layers.items()},
    }


def census_delta_spectrum(adapter_dir: Path) -> dict:
    """Per-matrix singular spectrum of the LoRA delta (QR trick, rank<=r).

    Returns energy shares of the top-1 / top-4 delta components. Round-2 run on
    control-1750 (96 MLP matrices): top-1 mean 66.5% energy, top-4 mean 83.7%.
    Motivates spectral grafting (report §10): scale/prune a few delta components
    per matrix (intruder-dimension logic, arXiv:2410.21228) instead of editing
    diffuse per-neuron rows.
    """
    import torch
    from safetensors import safe_open

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / int(cfg["r"])
    if cfg.get("use_rslora"):
        scale = float(cfg["lora_alpha"]) / (int(cfg["r"]) ** 0.5)
    handle = safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt")
    keys = list(handle.keys())

    def pair(layer: int, proj: str):
        ka = [k for k in keys if f"layers.{layer}." in k and proj in k and "lora_A" in k][0]
        kb = [k for k in keys if f"layers.{layer}." in k and proj in k and "lora_B" in k][0]
        return handle.get_tensor(ka).float(), handle.get_tensor(kb).float()

    rows = []
    for layer in range(32):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            sv = _delta_singular_values(pair(layer, proj)[0], pair(layer, proj)[1], scale)
            energy = sv.pow(2)
            rows.append({
                "layer": layer, "proj": proj,
                "top1_share": float(energy[0] / energy.sum()),
                "top4_share": float(energy[:4].sum() / energy.sum()),
            })
    import statistics

    return {
        "n_matrices": len(rows),
        "top1_mean": statistics.mean(r["top1_share"] for r in rows),
        "top1_median": statistics.median(r["top1_share"] for r in rows),
        "top4_mean": statistics.mean(r["top4_share"] for r in rows),
        "per_matrix": rows,
    }


def _delta_singular_values(A, B, scale: float):
    """Singular values of scale*B@A via QR of the thin factors (r x r core)."""
    import torch

    _, Ra = torch.linalg.qr(A.T)
    _, Rb = torch.linalg.qr(B)
    return torch.linalg.svdvals(Rb @ Ra.T) * scale


def _delta_components(A, B, scale: float):
    """Return (U, S, V) with scale*B@A ~= U @ diag(S) @ V.T, U/V orthonormal cols."""
    import torch

    Qb, Rb = torch.linalg.qr(B)
    Qa, Ra = torch.linalg.qr(A.T)
    U_core, S, Vh_core = torch.linalg.svd(Rb @ Ra.T)
    return Qb @ U_core, S * scale, Qa @ Vh_core.T


def census_by_activation(*args, **kwargs):  # SPIKE STUB — see report §10 mining v2
    """Activation/AtP-based locus census. Intentionally not runnable locally:
    needs GPU traces on Kaggle (forward hooks + one backward pass for AtP
    prefilter, then activation-patching confirmation of top-k). Protocol:
    report §10 flagship v2 mining. Kept as a named stub so specs referencing
    activation-mined loci fail loudly instead of silently using delta-only ranks.
    """
    raise NotImplementedError(
        "census_by_activation is a spike stub: implement on Kaggle per "
        "docs/history_summary.md (condensed) §10 (AtP prefilter "
        "+ activation-patching confirm). Delta-only census is `census`.")


# ------------------------------------------------------------------ apply ---
def _load_index(base_dir: Path) -> dict[str, str]:
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text())["weight_map"]
    from safetensors import safe_open

    single = base_dir / "model.safetensors"
    with safe_open(str(single), framework="pt") as handle:
        return {k: "model.safetensors" for k in handle.keys()}


def _ops_by_tensor(spec_ops: list[dict]) -> dict[str, list[dict]]:
    by_tensor: dict[str, list[dict]] = {}
    for op in spec_ops:
        kind = op["op"]
        if kind in ("transplant_triad", "scale_triad", "zero_triad", "lerp_triad"):
            triad = _triad_keys(int(op["layer"]))
            parts = op.get("parts", ["gate", "up", "down"])
            for part in parts:
                by_tensor.setdefault(triad[part], []).append(op)
        elif kind == "add_dt_bias":
            key = f"model.language_model.layers.{op['layer']}.linear_attn.dt_bias"
            by_tensor.setdefault(key, []).append(op)
        elif kind == "add_a_log":
            key = f"model.language_model.layers.{op['layer']}.linear_attn.A_log"
            by_tensor.setdefault(key, []).append(op)
        elif kind == "project_out":
            by_tensor.setdefault(op["tensor"], []).append(op)
        elif kind == "scale_delta_components":
            by_tensor.setdefault(op["tensor"], []).append(op)
        else:
            raise ValueError(f"unknown op: {kind}")
    return by_tensor


def _apply_ops_to_tensor(key, tensor, ops, donor_cache):
    import torch

    out = tensor
    for op in ops:
        kind = op["op"]
        triad = _triad_keys(int(op["layer"])) if "layer" in op else None
        neuron = int(op.get("neuron", -1))
        if kind == "transplant_triad":
            part = [p for p, k in triad.items() if k == key][0]
            donor = donor_cache[op["from"]][key]
            out = out.clone()
            if part in ("gate", "up"):
                out[neuron] = donor[neuron]
            else:
                out[:, neuron] = donor[:, neuron]
        elif kind == "scale_triad":
            factor = float(op["factor"])
            out = out.clone()
            if key == triad["down"]:
                out[:, neuron] = (out[:, neuron].float() * factor).to(out.dtype)
            else:
                out[neuron] = (out[neuron].float() * factor).to(out.dtype)
        elif kind == "zero_triad":
            out = out.clone()
            if key == triad["down"]:
                out[:, neuron] = 0
            else:
                out[neuron] = 0
        elif kind in ("add_dt_bias", "add_a_log"):
            out = (out.float() + float(op["delta"])).to(out.dtype)
        elif kind == "project_out":
            import numpy as np

            u = torch.tensor(np.load(op["u_file"]), dtype=torch.float32)
            u = u / u.norm()
            alpha = float(op["alpha"])
            W = out.float()
            out = (W - alpha * torch.outer(u, u @ W)).to(out.dtype)
        elif kind == "lerp_triad":
            # result = donor + alpha*(current-donor) on this triad part;
            # alpha=1 keeps current, 0 = donor allele, -1 = anti-mirror.
            alpha = float(op["alpha"])
            donor = donor_cache[op["from"]][key]
            out = out.clone()
            if key == triad["down"]:
                cur = out[:, neuron].float()
                don = donor[:, neuron].float()
                out[:, neuron] = (don + alpha * (cur - don)).to(out.dtype)
            else:
                cur = out[neuron].float()
                don = donor[neuron].float()
                out[neuron] = (don + alpha * (cur - don)).to(out.dtype)
        elif kind == "scale_delta_components":
            # W_new = W_base + sum_j lambda_j * sigma_j * u_j v_j^T  (adapter delta)
            import json as _json

            from safetensors import safe_open as _open

            adapter_dir = Path(op["adapter"])
            cfg = _json.loads((adapter_dir / "adapter_config.json").read_text())
            scale = float(cfg["lora_alpha"]) / int(cfg["r"])
            if cfg.get("use_rslora"):
                scale = float(cfg["lora_alpha"]) / (int(cfg["r"]) ** 0.5)
            layer, proj = int(op["layer"]), op["proj"]
            with _open(str(adapter_dir / "adapter_model.safetensors"),
                       framework="pt") as handle:
                keys = list(handle.keys())
                ka = [k for k in keys if f"layers.{layer}." in k and proj in k
                      and "lora_A" in k][0]
                kb = [k for k in keys if f"layers.{layer}." in k and proj in k
                      and "lora_B" in k][0]
                A = handle.get_tensor(ka).float()
                B = handle.get_tensor(kb).float()
            U, S, V = _delta_components(A, B, scale)
            lambdas = op["lambdas"]
            W = donor_cache[op["base_from"]][key].float().clone()
            for j, lam in enumerate(lambdas):
                if float(lam) != 1.0:
                    W = W + (float(lam) - 1.0) * float(S[j]) * torch.outer(U[:, j], V[:, j])
            out = W.to(out.dtype)
        else:  # pragma: no cover - validated earlier
            raise ValueError(kind)
    return out


def apply_spec(spec: dict, out_dir: Path, dry_run: bool = False) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    base_dir = Path(spec["base"])
    weight_map = _load_index(base_dir)
    by_tensor = _ops_by_tensor(spec["ops"])
    missing = set(by_tensor) - set(weight_map)
    if missing:
        raise ValueError(f"edit-spec tensors missing from base (first 5): {sorted(missing)[:5]}")
    if dry_run:
        return {"dry_run": True, "edited_tensors": len(by_tensor),
                "n_ops": len(spec["ops"]), "out_dir": str(out_dir)}

    donor_dirs = sorted(
        {op["from"] for op in spec["ops"] if op["op"] in ("transplant_triad", "lerp_triad")}
        | {op["base_from"] for op in spec["ops"] if op["op"] == "scale_delta_components"})
    donor_cache: dict[str, dict] = {}
    needed = {k for k, ops in by_tensor.items()
              if any(o["op"] in ("transplant_triad", "lerp_triad",
                                 "scale_delta_components") for o in ops)}
    for d in donor_dirs:
        dmap = _load_index(Path(d))
        cache = {}
        for shard in sorted(set(dmap[k] for k in needed if k in dmap)):
            with safe_open(str(Path(d) / shard), framework="pt") as handle:
                for k in needed:
                    if k in dmap and dmap[k] == shard:
                        cache[k] = handle.get_tensor(k)
        donor_cache[d] = cache

    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {s: safe_open(str(base_dir / s), framework="pt")
               for s in sorted(set(weight_map.values()))}
    try:
        by_shard: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            by_shard.setdefault(shard, []).append(k)
        out_map = {}
        for shard, shard_keys in sorted(by_shard.items()):
            tensors = {}
            for k in shard_keys:
                t = handles[shard].get_tensor(k)
                if k in by_tensor:
                    t = _apply_ops_to_tensor(k, t, by_tensor[k], donor_cache)
                tensors[k] = t
                out_map[k] = shard
            save_file(tensors, str(out_dir / shard), metadata={"format": "pt"})
    finally:
        del handles
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": out_map}, indent=2) + "\n")
    for name in ("config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "chat_template.jinja",
                 "processor_config.json", "special_tokens_map.json"):
        src = base_dir / name
        if src.is_file():
            shutil.copyfile(src, out_dir / name)
    report = {"n_ops": len(spec["ops"]), "edited_tensors": len(by_tensor),
              "spec_base": str(base_dir), "out_dir": str(out_dir)}
    (out_dir / "neuron_edit_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="SPIKE neuron edit-spec applier (see report §9)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census")
    c.add_argument("--adapter", type=Path, required=True)
    s = sub.add_parser("spectral")
    s.add_argument("--adapter", type=Path, required=True)
    a = sub.add_parser("apply")
    a.add_argument("--spec", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.cmd == "census":
        print(json.dumps(census_delta_triads(args.adapter), indent=2))
    elif args.cmd == "spectral":
        print(json.dumps(census_delta_spectrum(args.adapter), indent=2))
    else:
        spec = json.loads(args.spec.read_text())
        print(json.dumps(apply_spec(spec, args.out, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
