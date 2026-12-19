# To generate the plots directly from the outputs of those modules

import os
from typing import Dict, Optional
import matplotlib.pyplot as plt
import numpy as np


def plot_parser_metrics(results: Dict[str, Dict[str, float]], out_path: str) -> None:
    """Plot UAS, LAS, nsubj F1, and obj F1 across training/evaluation runs."""
    run_names = list(results.keys())
    metric_keys = ["UAS", "LAS", "nsubj_F1", "obj_F1"]
    metric_labels = ["UAS", "LAS", "nsubj F1", "obj F1"]

    x = np.arange(len(run_names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (m_key, m_label) in enumerate(zip(metric_keys, metric_labels)):
        vals = [results[r].get(m_key, 0.0) for r in run_names]
        offset = (i - (len(metric_keys) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=m_label)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90 if len(run_names) > 4 else 0,
            )

    ax.set_ylabel("Score (%)")
    ax.set_title("Parser Accuracy Across Runs")
    ax.set_xticks(x)
    ax.set_xticklabels(run_names, rotation=20, ha="right")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def _draw_head_heatmap(ax, grid: np.ndarray, title: str, cmap: str = "viridis", vmin=None, vmax=None, fmt: str = ".3f"):
    im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Attention Head")
    ax.set_ylabel("Layer")
    ax.set_xticks(np.arange(grid.shape[1]))
    ax.set_yticks(np.arange(grid.shape[0]))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return im


def plot_head_deltas(deltas: dict, out_dir: str, z_threshold: float = 1.0) -> None:
    """Save 12x12 heatmaps for delta_EN->RU, delta_RU, z_rel, and scatter plot."""
    os.makedirs(out_dir, exist_ok=True)
    d_en_ru = deltas["delta_en_ru"]
    d_ru = deltas["delta_ru"]
    z_rel = deltas["z_rel"]

    # 1. Heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    shared_max = max(float(d_en_ru.max()), float(d_ru.max()), 1e-6)
    _draw_head_heatmap(axes[0], d_en_ru, "Cosine Delta: EN -> RU", cmap="magma", vmin=0.0, vmax=shared_max)
    _draw_head_heatmap(axes[1], d_ru, "Cosine Delta: 0 -> RU (Control)", cmap="magma", vmin=0.0, vmax=shared_max)
    max_abs_z = max(float(np.abs(z_rel).max()), 1.0)
    _draw_head_heatmap(axes[2], z_rel, "Relative Shift (z-score)", cmap="coolwarm", vmin=-max_abs_z, vmax=max_abs_z)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "head_deltas_heatmaps.png"), dpi=200)
    plt.close(fig)

    # 2. Scatter plot: delta_RU vs delta_EN->RU
    fig, ax = plt.subplots(figsize=(6.5, 6))
    is_cand = z_rel >= z_threshold

    ax.scatter(
        d_ru[~is_cand].ravel(),
        d_en_ru[~is_cand].ravel(),
        alpha=0.65,
        s=32,
        label="Other heads",
    )
    ax.scatter(
        d_ru[is_cand].ravel(),
        d_en_ru[is_cand].ravel(),
        color="crimson",
        edgecolor="black",
        s=55,
        zorder=4,
        label=f"Candidate heads (z >= {z_threshold})",
    )

    # Annotate candidate heads with (L, H)
    num_layers, num_heads = d_en_ru.shape
    for l in range(num_layers):
        for h in range(num_heads):
            if is_cand[l, h]:
                ax.annotate(
                    f"L{l}H{h}",
                    (d_ru[l, h], d_en_ru[l, h]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=7.5,
                )

    # Diagonal y = x reference line
    lims = [
        min(float(d_ru.min()), float(d_en_ru.min())),
        max(float(d_ru.max()), float(d_en_ru.max())),
    ]
    ax.plot(lims, lims, linestyle="--", color="gray", alpha=0.7, label="y = x")

    ax.set_xlabel("Cosine Delta (0 -> RU control)")
    ax.set_ylabel("Cosine Delta (EN -> RU adaptation)")
    ax.set_title("Per-Head Reconfiguration: EN -> RU vs. 0 -> RU")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "delta_scatter.png"), dpi=200)
    plt.close(fig)


def plot_probe_grids(ckpt_to_grid: Dict[str, np.ndarray], title_prefix: str, out_path: str) -> None:
    """Plot 12x12 linear probe accuracy grids across checkpoints on a shared scale."""
    names = list(ckpt_to_grid.keys())
    grids = [ckpt_to_grid[k] for k in names]
    vmin = min(float(g.min()) for g in grids)
    vmax = max(float(g.max()) for g in grids)

    cols = min(len(names), 4)
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.0 * rows), squeeze=False)

    for idx, name in enumerate(names):
        r, c = divmod(idx, cols)
        _draw_head_heatmap(
            axes[r][c],
            ckpt_to_grid[name],
            f"{title_prefix} | {name} (mean={ckpt_to_grid[name].mean():.1f}%)",
            cmap="YlGnBu",
            vmin=vmin,
            vmax=vmax,
        )

    # Hide unused axes if any
    for idx in range(len(names), rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_plots(
    results: Dict[str, Dict[str, float]],
    deltas: dict,
    probes: dict,
    out_dir: str,
    z_threshold: float = 1.0,
) -> None:
    """Generate all summary charts and 12x12 heatmaps."""
    os.makedirs(out_dir, exist_ok=True)
    plot_parser_metrics(results, os.path.join(out_dir, "parser_accuracy.png"))
    plot_head_deltas(deltas, out_dir, z_threshold=z_threshold)

    if "en_role" in probes and probes["en_role"]:
        plot_probe_grids(
            probes["en_role"],
            "EN Role (nsubj vs obj)",
            os.path.join(out_dir, "probe_heatmaps_en_role.png"),
        )
    if "ru_case" in probes and probes["ru_case"]:
        plot_probe_grids(
            probes["ru_case"],
            "RU Case (Nom vs Acc)",
            os.path.join(out_dir, "probe_heatmaps_ru_case.png"),
        )
    if "ru_role" in probes and probes["ru_role"]:
        plot_probe_grids(
            probes["ru_role"],
            "RU Role (nsubj vs obj)",
            os.path.join(out_dir, "probe_heatmaps_ru_role.png"),
        )
    print(f"Saved plots to {out_dir}")