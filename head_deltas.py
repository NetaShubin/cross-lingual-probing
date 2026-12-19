# Per-head cosine distance ($\Delta W$) and candidate head selection ($\Delta W_{\text{EN}\to\text{RU}}$ vs. $\Delta W_{\text{RU}}$).

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def extract_per_head_vectors(state_dict: dict, num_layers: int = 12, num_heads: int = 12) -> Dict[Tuple[int, int], torch.Tensor]:
    """
    Extract a flattened parameter vector for each attention head (layer, head)
    combining Q, K, V, and output projection slices.
    """
    head_vecs: Dict[Tuple[int, int], torch.Tensor] = {}

    # Detect prefix ('encoder.roberta.' vs 'roberta.')
    sample_key = next(k for k in state_dict.keys() if "encoder.layer.0.attention.self.query.weight" in k or "layer.0.attention.self.query.weight" in k)
    prefix = sample_key.split("layer.0.attention.self.query.weight")[0]

    for l in range(num_layers):
        q_w = state_dict[f"{prefix}layer.{l}.attention.self.query.weight"]  # (H, H)
        k_w = state_dict[f"{prefix}layer.{l}.attention.self.key.weight"]    # (H, H)
        v_w = state_dict[f"{prefix}layer.{l}.attention.self.value.weight"]  # (H, H)
        o_w = state_dict[f"{prefix}layer.{l}.attention.output.dense.weight"]  # (H, H)

        hidden_size = q_w.shape[0]
        head_dim = hidden_size // num_heads

        # Q, K, V rows are grouped by head: [head_0_rows, head_1_rows, ...]
        q_heads = q_w.view(num_heads, head_dim, hidden_size)
        k_heads = k_w.view(num_heads, head_dim, hidden_size)
        v_heads = v_w.view(num_heads, head_dim, hidden_size)

        # Output projection maps concatenated head outputs (in_features = H) -> hidden_size
        # So columns h * head_dim : (h+1) * head_dim belong to head h
        o_heads = o_w.view(hidden_size, num_heads, head_dim).permute(1, 0, 2)

        for h in range(num_heads):
            vec = torch.cat(
                [
                    q_heads[h].reshape(-1),
                    k_heads[h].reshape(-1),
                    v_heads[h].reshape(-1),
                    o_heads[h].reshape(-1),
                ],
                dim=0,
            ).float()
            head_vecs[(l, h)] = vec

    return head_vecs


def cosine_distance(u: torch.Tensor, v: torch.Tensor) -> float:
    """Cosine distance in [0, 2]: 1 - cos_sim(u, v)."""
    sim = F.cosine_similarity(u.unsqueeze(0), v.unsqueeze(0), dim=-1).item()
    return float(1.0 - sim)


def compute_head_deltas(
    w0_path: str,
    wen_path: str,
    wen_ru_path: str,
    wru_path: str,
    num_layers: int = 12,
    num_heads: int = 12,
    z_threshold: float = 1.0,
) -> dict:
    """
    Compute per-head cosine distances for EN->RU adaptation vs. 0->RU control,
    and identify candidate heads with high delta_EN_RU relative to delta_RU.
    """
    sd_0 = torch.load(w0_path, map_location="cpu")
    sd_en = torch.load(wen_path, map_location="cpu")
    sd_en_ru = torch.load(wen_ru_path, map_location="cpu")
    sd_ru = torch.load(wru_path, map_location="cpu")

    vecs_0 = extract_per_head_vectors(sd_0, num_layers, num_heads)
    vecs_en = extract_per_head_vectors(sd_en, num_layers, num_heads)
    vecs_en_ru = extract_per_head_vectors(sd_en_ru, num_layers, num_heads)
    vecs_ru = extract_per_head_vectors(sd_ru, num_layers, num_heads)

    delta_en_ru = np.zeros((num_layers, num_heads), dtype=np.float64)
    delta_ru = np.zeros((num_layers, num_heads), dtype=np.float64)

    for l in range(num_layers):
        for h in range(num_heads):
            delta_en_ru[l, h] = cosine_distance(vecs_en[(l, h)], vecs_en_ru[(l, h)])
            delta_ru[l, h] = cosine_distance(vecs_0[(l, h)], vecs_ru[(l, h)])

    # Relative shift: positive means higher cosine shift during EN->RU than 0->RU
    rel_delta = delta_en_ru - delta_ru
    mean_rel = float(rel_delta.mean())
    std_rel = float(rel_delta.std()) + 1e-12
    z_rel = (rel_delta - mean_rel) / std_rel

    candidates: List[dict] = []
    for l in range(num_layers):
        for h in range(num_heads):
            if z_rel[l, h] >= z_threshold:
                candidates.append(
                    {
                        "layer": l,
                        "head": h,
                        "delta_en_ru": float(delta_en_ru[l, h]),
                        "delta_ru": float(delta_ru[l, h]),
                        "rel_delta": float(rel_delta[l, h]),
                        "z_rel": float(z_rel[l, h]),
                    }
                )

    candidates.sort(key=lambda item: item["z_rel"], reverse=True)

    print(f"Identified {len(candidates)} candidate heads (z_rel >= {z_threshold}):")
    for c in candidates[:15]:
        print(
            f"  Layer {c['layer']:2d}, Head {c['head']:2d} | "
            f"dW_EN->RU={c['delta_en_ru']:.6f} | dW_RU={c['delta_ru']:.6f} | "
            f"rel={c['rel_delta']:+.6f} (z={c['z_rel']:+.2f})"
        )

    return {
        "delta_en_ru": delta_en_ru,
        "delta_ru": delta_ru,
        "rel_delta": rel_delta,
        "z_rel": z_rel,
        "candidates": candidates,
    }