# Per-head $(\ell, h)$ linear probes for English (nsubj vs. obj) and Russian (Case=Nom vs. Case=Acc and nsubj vs. obj).

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from config import ExperimentConfig
from parser_model import XLMRBiaffineParser


class PerHeadHookExtractor:
    """
    Captures per-head contextual representations (bsz, M_words, hidden_size)
    for every (layer, head) in a single forward pass per batch.
    """

    def __init__(self, model: XLMRBiaffineParser, num_layers: int = 12, num_heads: int = 12):
        self.model = model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_size = model.encoder.config.hidden_size
        self.head_dim = self.hidden_size // num_heads
        self._captured_self_out: Dict[int, torch.Tensor] = {}
        self._handles = []

    def _make_self_hook(self, layer_idx: int):
        def hook(_module, inp, _out):
            # In HF RoBERTa/XLM-R, BertSelfOutput.forward(hidden_states, input_tensor)
            # receives `hidden_states` of shape (bsz, seq_len, hidden_size) right after
            # concatenating all attention heads.
            self._captured_self_out[layer_idx] = inp[0].detach()
        return hook

    def __enter__(self):
        self._handles.clear()
        for l in range(self.num_layers):
            self._captured_self_out[l] = None
            target_mod = self.model.encoder.encoder.layer[l].attention.output
            self._handles.append(target_mod.register_forward_hook(self._make_self_hook(l)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @torch.no_grad()
    def extract_batch_word_head_reprs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pool_weights: torch.Tensor,
        max_words: int,
    ) -> torch.Tensor:
        """
        Returns tensor of shape (num_layers, num_heads, bsz, max_words, hidden_size).
        """
        self.model.eval()
        _ = self.model.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # Word-only pooling weights: (bsz, max_words, seq_len)
        word_pool = pool_weights[:, :max_words, :]
        bsz = input_ids.size(0)
        out_tensor = torch.zeros(
            (self.num_layers, self.num_heads, bsz, max_words, self.hidden_size),
            device=input_ids.device,
            dtype=torch.float32,
        )

        for l in range(self.num_layers):
            concat_heads = self._captured_self_out[l]  # (bsz, seq_len, H)
            seq_len = concat_heads.size(1)
            # Split into (bsz, seq_len, num_heads, head_dim)
            split_h = concat_heads.view(bsz, seq_len, self.num_heads, self.head_dim)

            o_weight = self.model.encoder.encoder.layer[l].attention.output.dense.weight  # (H, H)
            # o_slices: (num_heads, H, head_dim)
            o_slices = o_weight.view(self.hidden_size, self.num_heads, self.head_dim).permute(1, 0, 2)

            for h in range(self.num_heads):
                # Project head h to hidden_size: (bsz, seq_len, head_dim) @ (head_dim, H) -> (bsz, seq_len, H)
                head_tok_repr = torch.matmul(split_h[:, :, h, :], o_slices[h].t())
                # Pool to words: (bsz, max_words, H)
                head_word_repr = torch.bmm(word_pool, head_tok_repr)
                out_tensor[l, h] = head_word_repr

        return out_tensor


def collect_probe_examples(
    model: XLMRBiaffineParser,
    dataloader,
    device: str,
    mode: str,  # "role" (nsubj=1 vs obj=0) or "case" (Case=Nom=1 vs Case=Acc=0)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Collect per-(layer, head) word representations and binary labels for target tokens.
    Returns:
      X: (num_layers, num_heads, N_examples, hidden_size) on CPU
      y: (N_examples,) binary tensor on CPU
    """
    num_layers = model.encoder.config.num_hidden_layers
    num_heads = model.encoder.config.num_attention_heads

    all_x_batches = []
    all_y = []

    with PerHeadHookExtractor(model, num_layers=num_layers, num_heads=num_heads) as extractor:
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pool_weights = batch["pool_weights"].to(device)
            w_mask = batch["word_mask"]
            max_words = int(w_mask.size(1))

            # (L, H, bsz, max_words, D)
            reprs = extractor.extract_batch_word_head_reprs(
                input_ids, attention_mask, pool_weights, max_words=max_words
            ).cpu()

            selected_b = []
            selected_w = []
            selected_labels = []

            for b, item in enumerate(batch["raw_items"]):
                m = len(item["deprel_strs"])
                for w in range(m):
                    if mode == "role":
                        rel = item["deprel_strs"][w]
                        if rel == "nsubj":
                            selected_b.append(b)
                            selected_w.append(w)
                            selected_labels.append(1)
                        elif rel == "obj":
                            selected_b.append(b)
                            selected_w.append(w)
                            selected_labels.append(0)
                    elif mode == "case":
                        c = item["cases"][w]
                        if c == "Nom":
                            selected_b.append(b)
                            selected_w.append(w)
                            selected_labels.append(1)
                        elif c == "Acc":
                            selected_b.append(b)
                            selected_w.append(w)
                            selected_labels.append(0)
                    else:
                        raise ValueError(f"Unknown probe mode: {mode}")

            if selected_labels:
                b_idx = torch.tensor(selected_b, dtype=torch.long)
                w_idx = torch.tensor(selected_w, dtype=torch.long)
                # Gather along bsz and word dims -> (L, H, K, D)
                picked = reprs[:, :, b_idx, w_idx, :]
                all_x_batches.append(picked)
                all_y.append(torch.tensor(selected_labels, dtype=torch.float32))

    X = torch.cat(all_x_batches, dim=2)  # (L, H, total_N, D)
    y = torch.cat(all_y, dim=0)         # (total_N,)
    return X, y


def train_and_eval_binary_probe(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    cfg: ExperimentConfig,
) -> float:
    """Train a single logistic regression linear probe and return test accuracy (%)."""
    in_dim = x_train.size(-1)
    clf = nn.Linear(in_dim, 1).to(cfg.device)
    optimizer = torch.optim.AdamW(clf.parameters(), lr=cfg.probe_lr, weight_decay=cfg.probe_weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    ds = TensorDataset(x_train, y_train)
    loader = DataLoader(ds, batch_size=128, shuffle=True)

    clf.train()
    for _ in range(cfg.probe_epochs):
        for bx, by in loader:
            bx, by = bx.to(cfg.device), by.to(cfg.device)
            optimizer.zero_grad()
            logits = clf(bx).squeeze(-1)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    clf.eval()
    with torch.no_grad():
        logits = clf(x_test.to(cfg.device)).squeeze(-1)
        preds = (torch.sigmoid(logits) >= 0.5).float().cpu()
        acc = (preds == y_test).float().mean().item() * 100.0
    return acc


def run_head_probes_for_checkpoint(
    ckpt_path: str,
    train_loader,
    test_loader,
    mode: str,
    cfg: ExperimentConfig,
    num_labels: int,
) -> np.ndarray:
    """Return a (num_layers, num_heads) array of linear probe accuracies (%) for a checkpoint."""
    model = XLMRBiaffineParser(cfg.model_name, num_labels=num_labels)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.to(cfg.device)

    x_train_all, y_train = collect_probe_examples(model, train_loader, cfg.device, mode=mode)
    x_test_all, y_test = collect_probe_examples(model, test_loader, cfg.device, mode=mode)

    num_layers, num_heads, _, _ = x_train_all.shape
    acc_grid = np.zeros((num_layers, num_heads), dtype=np.float64)

    for l in range(num_layers):
        for h in range(num_heads):
            acc_grid[l, h] = train_and_eval_binary_probe(
                x_train_all[l, h], y_train, x_test_all[l, h], y_test, cfg
            )

    return acc_grid


def run_all_probes(run_bundle: dict, cfg: ExperimentConfig) -> dict:
    """
    Run required linear probes:
      - English (W_0 vs W_EN): nsubj vs obj
      - Russian (W_0, W_EN, W_EN->RU, W_RU): Case=Nom vs Case=Acc AND nsubj vs obj
    """
    ckpts = run_bundle["checkpoints"]
    loaders = run_bundle["loaders"]
    num_labels = len(run_bundle["label_vocab"])

    probe_results = {
        "en_role": {},
        "ru_case": {},
        "ru_role": {},
    }

    # English role probes: W_0 vs W_EN
    for tag in ["w0", "w_en"]:
        probe_results["en_role"][tag] = run_head_probes_for_checkpoint(
            ckpts[tag], loaders["en_train"], loaders["en_test"], mode="role", cfg=cfg, num_labels=num_labels
        )

    # Russian case & role probes: W_0, W_EN, W_EN->RU, W_RU
    for tag in ["w0", "w_en", "w_en_to_ru", "w_ru"]:
        probe_results["ru_case"][tag] = run_head_probes_for_checkpoint(
            ckpts[tag], loaders["ru_train"], loaders["ru_test"], mode="case", cfg=cfg, num_labels=num_labels
        )
        probe_results["ru_role"][tag] = run_head_probes_for_checkpoint(
            ckpts[tag], loaders["ru_train"], loaders["ru_test"], mode="role", cfg=cfg, num_labels=num_labels
        )

    # Print top-5 heads per setting for quick inspection
    for section, ckpt_map in probe_results.items():
        print(f"\n=== Top-5 Heads for {section} ===")
        for ckpt_name, grid in ckpt_map.items():
            flat_idx = np.argsort(grid.ravel())[::-1][:5]
            top_str = ", ".join(
                f"(L{idx // grid.shape[1]}, H{idx % grid.shape[1]}): {grid.ravel()[idx]:.1f}%"
                for idx in flat_idx
            )
            print(f"  {ckpt_name:10s} (mean={grid.mean():.1f}%): {top_str}")

    return probe_results