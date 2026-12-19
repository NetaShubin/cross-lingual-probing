# FacebookAI/xlm-roberta-base + Biaffine dependency parser + UAS/LAS/nsubj/obj evaluation.

from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class BiaffineScorer(nn.Module):
    """Bilinear + linear scorer: h_dep^T W h_head + U^T [h_dep; h_head] + b."""

    def __init__(self, in_dim: int, out_dim: int = 1, bias_x: bool = True, bias_y: bool = True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.bias_x = bias_x
        self.bias_y = bias_y

        d_x = in_dim + (1 if bias_x else 0)
        d_y = in_dim + (1 if bias_y else 0)
        self.weight = nn.Parameter(torch.Tensor(out_dim, d_x, d_y))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x: (bsz, M, in_dim) [dependents], y: (bsz, N_nodes, in_dim) [candidate heads]
        if self.bias_x:
            x = torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)
        if self.bias_y:
            y = torch.cat([y, torch.ones_like(y[..., :1])], dim=-1)

        # scores: (bsz, out_dim, M, N_nodes)
        scores = torch.einsum("bxi,oij,byj->boxy", x, self.weight, y)
        if self.out_dim == 1:
            return scores.squeeze(1)  # (bsz, M, N_nodes)
        return scores.permute(0, 2, 3, 1)  # (bsz, M, N_nodes, out_dim)


class XLMRBiaffineParser(nn.Module):
    def __init__(self, model_name: str, num_labels: int, arc_dim: int = 256, rel_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size

        self.drop = nn.Dropout(dropout)
        self.mlp_arc_dep = nn.Sequential(nn.Linear(hidden_size, arc_dim), nn.LeakyReLU(0.1))
        self.mlp_arc_head = nn.Sequential(nn.Linear(hidden_size, arc_dim), nn.LeakyReLU(0.1))
        self.mlp_rel_dep = nn.Sequential(nn.Linear(hidden_size, rel_dim), nn.LeakyReLU(0.1))
        self.mlp_rel_head = nn.Sequential(nn.Linear(hidden_size, rel_dim), nn.LeakyReLU(0.1))

        self.arc_scorer = BiaffineScorer(arc_dim, out_dim=1)
        self.rel_scorer = BiaffineScorer(rel_dim, out_dim=num_labels)

    def encode_words(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pool_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Return word + ROOT representations of shape (bsz, N_nodes, hidden_size)."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        tok_hidden = outputs.last_hidden_state  # (bsz, seq_len, hidden_size)
        # Pool subwords to word/ROOT nodes: (bsz, N_nodes, hidden_size)
        return torch.bmm(pool_weights, tok_hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pool_weights: torch.Tensor,
        word_mask: torch.Tensor,
        gold_heads: torch.Tensor,
        gold_labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        node_repr = self.encode_words(input_ids, attention_mask, pool_weights)
        bsz, max_words = word_mask.shape
        dep_repr = self.drop(node_repr[:, :max_words, :])
        head_repr = self.drop(node_repr)

        arc_scores = self.arc_scorer(self.mlp_arc_dep(dep_repr), self.mlp_arc_head(head_repr))
        rel_scores = self.rel_scorer(self.mlp_rel_dep(dep_repr), self.mlp_rel_head(head_repr))

        # Mask invalid candidate head positions (beyond pool_weights nonzero sum)
        valid_head_mask = (pool_weights.sum(dim=-1) > 0).unsqueeze(1).expand_as(arc_scores)
        masked_arc_scores = arc_scores.masked_fill(~valid_head_mask, -1e9)

        # Arc loss over valid dependent words
        active_dep = word_mask.view(-1)
        arc_loss = F.cross_entropy(
            masked_arc_scores.view(-1, masked_arc_scores.size(-1))[active_dep],
            gold_heads.view(-1)[active_dep],
        )

        # Label loss on gold head edges
        safe_gold_heads = gold_heads.clamp(min=0)
        batch_idx = torch.arange(bsz, device=input_ids.device).unsqueeze(1).expand_as(safe_gold_heads)
        word_idx = torch.arange(max_words, device=input_ids.device).unsqueeze(0).expand_as(safe_gold_heads)
        gold_edge_rel_logits = rel_scores[batch_idx, word_idx, safe_gold_heads]  # (bsz, M, num_labels)

        rel_loss = F.cross_entropy(
            gold_edge_rel_logits.view(-1, gold_edge_rel_logits.size(-1))[active_dep],
            gold_labels.view(-1)[active_dep],
        )

        pred_heads = masked_arc_scores.argmax(dim=-1)  # (bsz, M)
        pred_edge_rel_logits = rel_scores[batch_idx, word_idx, pred_heads]
        pred_labels = pred_edge_rel_logits.argmax(dim=-1)  # (bsz, M)

        return {
            "loss": arc_loss + rel_loss,
            "arc_loss": arc_loss,
            "rel_loss": rel_loss,
            "pred_heads": pred_heads,
            "pred_labels": pred_labels,
        }


@torch.no_grad()
def evaluate_parser(
    model: XLMRBiaffineParser,
    dataloader,
    id_to_label: Dict[int, str],
    device: str,
    focus_rels: List[str] = ("nsubj", "obj"),
) -> Dict[str, float]:
    """Compute overall UAS, LAS, and precision/recall/F1 for focus relations."""
    model.eval()
    total_tokens = 0
    correct_arcs = 0
    correct_labeled = 0

    # Per-relation counts (requiring both arc and label match for true positive)
    tp = {r: 0 for r in focus_rels}
    fp = {r: 0 for r in focus_rels}
    fn = {r: 0 for r in focus_rels}

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pool_weights = batch["pool_weights"].to(device)
        word_mask = batch["word_mask"].to(device)
        gold_heads = batch["gold_heads"].to(device)
        gold_labels = batch["gold_labels"].to(device)

        out = model(input_ids, attention_mask, pool_weights, word_mask, gold_heads, gold_labels)
        pred_heads = out["pred_heads"].cpu()
        pred_labels = out["pred_labels"].cpu()
        g_heads = gold_heads.cpu()
        g_labels = gold_labels.cpu()
        w_mask = word_mask.cpu()

        for b in range(w_mask.size(0)):
            m = int(w_mask[b].sum().item())
            for i in range(m):
                total_tokens += 1
                arc_ok = int(pred_heads[b, i].item()) == int(g_heads[b, i].item())
                p_rel = id_to_label.get(int(pred_labels[b, i].item()), "<unk>")
                g_rel = id_to_label.get(int(g_labels[b, i].item()), "<unk>")
                rel_ok = p_rel == g_rel

                if arc_ok:
                    correct_arcs += 1
                    if rel_ok:
                        correct_labeled += 1

                for r in focus_rels:
                    pred_is_r = arc_ok and (p_rel == r)
                    gold_is_r = g_rel == r
                    if pred_is_r and gold_is_r:
                        tp[r] += 1
                    elif pred_is_r and not gold_is_r:
                        fp[r] += 1
                    elif not pred_is_r and gold_is_r:
                        fn[r] += 1

    metrics = {
        "UAS": (correct_arcs / max(1, total_tokens)) * 100.0,
        "LAS": (correct_labeled / max(1, total_tokens)) * 100.0,
    }
    for r in focus_rels:
        prec = tp[r] / max(1, tp[r] + fp[r])
        rec = tp[r] / max(1, tp[r] + fn[r])
        f1 = (2 * prec * rec / max(1e-12, prec + rec)) * 100.0
        metrics[f"{r}_F1"] = f1

    return metrics