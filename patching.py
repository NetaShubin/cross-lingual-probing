from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import ExperimentConfig, seed_everything
from data_ud import UDDependencyDataset, build_label_vocab, collate_ud_batch, parse_conllu
from parser_model import XLMRBiaffineParser, evaluate_parser

HeadCoord = Tuple[int, int]  # (layer_idx, head_idx)


@dataclass
class EvalScores:
    uas: float
    las: float
    nsubj_f1: float
    obj_f1: float

    @classmethod
    def from_metrics(cls, metrics: Dict[str, float]) -> "EvalScores":
        return cls(
            uas=float(metrics["UAS"]),
            las=float(metrics["LAS"]),
            nsubj_f1=float(metrics["nsubj_F1"]),
            obj_f1=float(metrics["obj_F1"]),
        )

    def as_dict(self) -> Dict[str, float]:
        return {
            "LAS": self.las,
            "UAS": self.uas,
            "nsubj F1": self.nsubj_f1,
            "obj F1": self.obj_f1,
        }


@dataclass
class PatchPairSummary:
    pair_name: str
    scores_by_condition: Dict[str, EvalScores]
    patched_heads: List[HeadCoord]


def _get_head_dims(encoder: nn.Module) -> Tuple[int, int]:
    num_heads = int(encoder.config.num_attention_heads)
    hidden_size = int(encoder.config.hidden_size)
    head_dim = hidden_size // num_heads
    return num_heads, head_dim


def _attn_out_to_per_head(attn_out: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """Converts self-attention output to [B, T, num_heads, head_dim]."""
    if attn_out.dim() == 4:
        # [B, num_heads, T, head_dim] -> [B, T, num_heads, head_dim]
        return attn_out.detach().permute(0, 2, 1, 3).contiguous()
    if attn_out.dim() == 3:
        # [B, T, hidden_size] -> [B, T, num_heads, head_dim]
        bsz, seq_len, _ = attn_out.shape
        return attn_out.detach().view(bsz, seq_len, num_heads, head_dim).contiguous()
    raise ValueError(f"Unexpected self-attention output shape: {tuple(attn_out.shape)}")


def _per_head_to_attn_out(per_head: torch.Tensor, orig_dim: int) -> torch.Tensor:
    """Converts [B, T, num_heads, head_dim] back to matching 3D or 4D layout."""
    if orig_dim == 4:
        # [B, T, num_heads, head_dim] -> [B, num_heads, T, head_dim]
        return per_head.permute(0, 2, 1, 3).contiguous()
    if orig_dim == 3:
        # [B, T, num_heads, head_dim] -> [B, T, hidden_size]
        bsz, seq_len, num_heads, head_dim = per_head.shape
        return per_head.reshape(bsz, seq_len, num_heads * head_dim).contiguous()
    raise ValueError(f"Unsupported original tensor rank: {orig_dim}")


class HeadActivationCache:
    """Caches per-head attention outputs [B, T, num_heads, head_dim] from donor encoder."""

    def __init__(self, encoder: nn.Module, target_layers: Iterable[int]):
        self.encoder = encoder
        self.target_layers = sorted(set(target_layers))
        self.num_heads, self.head_dim = _get_head_dims(encoder)
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._batch_cache: Dict[int, torch.Tensor] = {}

    def _make_hook(self, layer_idx: int):
        def hook_fn(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output):
            attn_out = output[0] if isinstance(output, tuple) else output
            self._batch_cache[layer_idx] = _attn_out_to_per_head(
                attn_out, self.num_heads, self.head_dim
            )

        return hook_fn

    def __enter__(self) -> "HeadActivationCache":
        self.clear()
        layers = self.encoder.encoder.layer
        for layer_idx in self.target_layers:
            self_attn = layers[layer_idx].attention.self
            self._handles.append(self_attn.register_forward_hook(self._make_hook(layer_idx)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear()

    def begin_batch(self) -> None:
        self._batch_cache.clear()

    def get_head(self, layer_idx: int, head_idx: int) -> Optional[torch.Tensor]:
        layer_tensor = self._batch_cache.get(layer_idx)
        if layer_tensor is None:
            return None
        return layer_tensor[:, :, head_idx, :]  # [B, T, head_dim]

    def clear(self) -> None:
        self._batch_cache.clear()


class HeadActivationPatcher:
    """Overwrites selected (layer, head) slices in recipient encoder with cached donor slices."""

    def __init__(
        self,
        encoder: nn.Module,
        donor_lookup,
        heads_to_patch: Sequence[HeadCoord],
    ):
        self.encoder = encoder
        self.donor_lookup = donor_lookup
        self.num_heads, self.head_dim = _get_head_dims(encoder)
        self.heads_by_layer: Dict[int, List[int]] = defaultdict(list)
        for l_idx, h_idx in heads_to_patch:
            if h_idx not in self.heads_by_layer[l_idx]:
                self.heads_by_layer[l_idx].append(h_idx)
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, layer_idx: int, head_indices: List[int]):
        def hook_fn(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output):
            attn_out = output[0] if isinstance(output, tuple) else output
            orig_dim = attn_out.dim()
            per_head = _attn_out_to_per_head(attn_out, self.num_heads, self.head_dim).clone()
            _, seq_len, _, _ = per_head.shape

            for head_idx in head_indices:
                donor_head = self.donor_lookup(layer_idx, head_idx)
                if donor_head is not None:
                    t_copy = min(seq_len, donor_head.shape[1])
                    per_head[:, :t_copy, head_idx, :] = donor_head[:, :t_copy, :].to(
                        device=per_head.device,
                        dtype=per_head.dtype,
                    )

            patched_out = _per_head_to_attn_out(per_head, orig_dim).to(
                device=attn_out.device,
                dtype=attn_out.dtype,
            )
            if isinstance(output, tuple):
                return (patched_out,) + output[1:]
            return patched_out

        return hook_fn

    def __enter__(self) -> "HeadActivationPatcher":
        layers = self.encoder.encoder.layer
        for layer_idx, head_indices in self.heads_by_layer.items():
            self_attn = layers[layer_idx].attention.self
            self._handles.append(self_attn.register_forward_hook(self._make_hook(layer_idx, head_indices)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class _PatchedBatchLoader:
    """Wraps a DataLoader so each batch caches donor activations and patches recipient."""

    def __init__(
        self,
        dataloader: DataLoader,
        donor_model: XLMRBiaffineParser,
        recipient_model: XLMRBiaffineParser,
        heads_to_patch: Sequence[HeadCoord],
        device: torch.device,
    ):
        self.dataloader = dataloader
        self.donor_model = donor_model
        self.recipient_model = recipient_model
        self.heads_to_patch = list(heads_to_patch)
        self.device = device

    def __getattr__(self, name: str):
        return getattr(self.dataloader, name)

    def __iter__(self):
        donor_encoder = self.donor_model.encoder
        recipient_encoder = self.recipient_model.encoder
        target_layers = sorted({l for l, _ in self.heads_to_patch})
        active_donor_heads: Dict[Tuple[int, int], Optional[torch.Tensor]] = {}

        def donor_lookup(l_idx: int, h_idx: int) -> Optional[torch.Tensor]:
            return active_donor_heads.get((l_idx, h_idx))

        with HeadActivationCache(donor_encoder, target_layers) as cache, HeadActivationPatcher(
            recipient_encoder, donor_lookup, self.heads_to_patch
        ):
            for batch in self.dataloader:
                cache.begin_batch()
                _ = self.donor_model(
                    input_ids=batch["input_ids"].to(self.device),
                    attention_mask=batch["attention_mask"].to(self.device),
                    pool_weights=batch["pool_weights"].to(self.device),
                    word_mask=batch["word_mask"].to(self.device),
                    gold_heads=batch["gold_heads"].to(self.device),
                    gold_labels=batch["gold_labels"].to(self.device),
                )
                active_donor_heads.clear()
                for l_idx, h_idx in self.heads_to_patch:
                    active_donor_heads[(l_idx, h_idx)] = cache.get_head(l_idx, h_idx)

                yield batch


@torch.no_grad()
def evaluate_patched_parser(
    recipient_model: XLMRBiaffineParser,
    dataloader: DataLoader,
    id_to_label: dict,
    device: torch.device,
    donor_model: Optional[XLMRBiaffineParser] = None,
    heads_to_patch: Optional[Sequence[HeadCoord]] = None,
) -> EvalScores:
    recipient_model.eval().to(device)
    if donor_model is None or not heads_to_patch:
        metrics = evaluate_parser(recipient_model, dataloader, id_to_label, device)
        return EvalScores.from_metrics(metrics)

    donor_model.eval().to(device)
    wrapped_loader = _PatchedBatchLoader(
        dataloader=dataloader,
        donor_model=donor_model,
        recipient_model=recipient_model,
        heads_to_patch=heads_to_patch,
        device=device,
    )
    metrics = evaluate_parser(recipient_model, wrapped_loader, id_to_label, device)
    return EvalScores.from_metrics(metrics)


@torch.no_grad()
def run_clean_vs_patched_comparison(
    pair_name: str,
    clean_donor_model: XLMRBiaffineParser,
    unpatched_recipient_model: XLMRBiaffineParser,
    dataloader: DataLoader,
    id_to_label: dict,
    device: torch.device,
    heads_to_patch: Sequence[HeadCoord],
    clean_label: str,
    unpatched_label: str,
    patched_label: str,
) -> PatchPairSummary:
    clean_scores = evaluate_patched_parser(
        recipient_model=clean_donor_model,
        dataloader=dataloader,
        id_to_label=id_to_label,
        device=device,
    )
    unpatched_scores = evaluate_patched_parser(
        recipient_model=unpatched_recipient_model,
        dataloader=dataloader,
        id_to_label=id_to_label,
        device=device,
    )
    patched_scores = evaluate_patched_parser(
        recipient_model=unpatched_recipient_model,
        dataloader=dataloader,
        id_to_label=id_to_label,
        device=device,
        donor_model=clean_donor_model,
        heads_to_patch=heads_to_patch,
    )

    return PatchPairSummary(
        pair_name=pair_name,
        scores_by_condition={
            clean_label: clean_scores,
            unpatched_label: unpatched_scores,
            patched_label: patched_scores,
        },
        patched_heads=list(heads_to_patch),
    )


def plot_paired_experiments(
    left_summary: PatchPairSummary,
    right_summary: PatchPairSummary,
    out_path: str,
    metrics: Sequence[str] = ("LAS", "UAS", "nsubj F1", "obj F1"),
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)

    for ax, summary in zip(axes, (left_summary, right_summary)):
        conditions = list(summary.scores_by_condition.keys())
        x = np.arange(len(metrics))
        width = 0.8 / max(1, len(conditions))

        for idx, cond in enumerate(conditions):
            vals = [summary.scores_by_condition[cond].as_dict()[m] for m in metrics]
            offset = (idx - (len(conditions) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width, label=cond)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.6,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(list(metrics))
        ax.set_title(summary.pair_name)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    axes[0].set_ylabel("Score (%)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def _load_saved_checkpoint(
    ckpt_path: str, model_name: str, num_labels: int, device: torch.device
) -> XLMRBiaffineParser:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Expected existing checkpoint at: {ckpt_path}")
    model = XLMRBiaffineParser(model_name, num_labels=num_labels)
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def run_saved_checkpoints_patching(
    cfg: Optional[ExperimentConfig] = None,
    heads_to_patch: Optional[Sequence[HeadCoord]] = None,
) -> Tuple[PatchPairSummary, PatchPairSummary, str]:
    """Loads existing w_en.pt, w_en_to_ru.pt, and w_ru.pt and runs both comparisons."""
    if cfg is None:
        cfg = ExperimentConfig()
    if heads_to_patch is None:
        heads_to_patch = [(10, 3), (10, 7), (7, 2), (1, 8), (5, 6), (11, 1), (6, 6), (9, 9)]

    seed_everything(cfg.seed)
    device = torch.device(cfg.device)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    en_train_s = parse_conllu(cfg.en_train_path)
    ru_train_s = parse_conllu(cfg.ru_train_path)
    ru_test_s = parse_conllu(cfg.ru_test_path)

    label_vocab = build_label_vocab([en_train_s, ru_train_s])
    id_to_label = {v: k for k, v in label_vocab.items()}

    ru_test_ds = UDDependencyDataset(ru_test_s, tokenizer, label_vocab, max_seq_len=cfg.max_seq_len)
    ru_test_loader = DataLoader(
        ru_test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_ud_batch(b, pad_token_id=tokenizer.pad_token_id),
    )

    model_en = _load_saved_checkpoint(
        os.path.join(cfg.output_dir, "w_en.pt"), cfg.model_name, len(label_vocab), device
    )
    model_en_ru = _load_saved_checkpoint(
        os.path.join(cfg.output_dir, "w_en_to_ru.pt"), cfg.model_name, len(label_vocab), device
    )
    model_ru = _load_saved_checkpoint(
        os.path.join(cfg.output_dir, "w_ru.pt"), cfg.model_name, len(label_vocab), device
    )

    en_to_ru_vs_en = run_clean_vs_patched_comparison(
        pair_name="Clean en_to_ru vs. EN Patched (RU test)",
        clean_donor_model=model_en_ru,
        unpatched_recipient_model=model_en,
        dataloader=ru_test_loader,
        id_to_label=id_to_label,
        device=device,
        heads_to_patch=heads_to_patch,
        clean_label="Clean (en_to_ru)",
        unpatched_label="Unpatched (en)",
        patched_label="Patched (en + en_to_ru)",
    )

    ru_vs_en = run_clean_vs_patched_comparison(
        pair_name="Clean 0->RU vs. EN Patched (RU test)",
        clean_donor_model=model_ru,
        unpatched_recipient_model=model_en,
        dataloader=ru_test_loader,
        id_to_label=id_to_label,
        device=device,
        heads_to_patch=heads_to_patch,
        clean_label="Clean (ru)",
        unpatched_label="Unpatched (en)",
        patched_label="Patched (en + ru)",
    )

    for summary in (en_to_ru_vs_en, ru_vs_en):
        print(f"\n=== {summary.pair_name} ===")
        for cond, sc in summary.scores_by_condition.items():
            print(
                f"  {cond:24s} | LAS: {sc.las:6.2f} | UAS: {sc.uas:6.2f} | "
                f"nsubj F1: {sc.nsubj_f1:6.2f} | obj F1: {sc.obj_f1:6.2f}"
            )

    os.makedirs(cfg.output_dir, exist_ok=True)
    out_plot = os.path.join(cfg.output_dir, "patching_paired_comparison.png")
    plot_paired_experiments(en_to_ru_vs_en, ru_vs_en, out_path=out_plot)
    print(f"\nSaved plot to: {out_plot}")
    return en_to_ru_vs_en, ru_vs_en, out_plot


if __name__ == "__main__":
    run_saved_checkpoints_patching()
