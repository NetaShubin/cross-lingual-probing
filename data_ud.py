# .conllu parser, label/case vocabularies, and subword-to-word alignment for XLM-RoBERTa

from dataclasses import dataclass
from typing import List, Dict, Optional
import torch
from torch.utils.data import Dataset


@dataclass
class UDSentence:
    words: List[str]          # Length N (1-indexed in UD, 0-indexed here)
    heads: List[int]          # Length N; head index in 0..N (0 = ROOT)
    deprels: List[str]        # Length N; e.g., "nsubj", "obj", "root"
    cases: List[Optional[str]]# Length N; e.g., "Nom", "Acc", or None


def parse_conllu(filepath: str) -> List[UDSentence]:
    """Parse a UD .conllu file into UDSentence objects."""
    sentences: List[UDSentence] = []
    words, heads, deprels, cases = [], [], [], []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if words:
                    sentences.append(UDSentence(words, heads, deprels, cases))
                    words, heads, deprels, cases = [], [], [], []
                continue
            if line.startswith("#"):
                continue

            cols = line.split("\t")
            if len(cols) < 10:
                continue

            token_id = cols[0]
            # Skip multi-word tokens ("1-2") and empty nodes ("1.1")
            if "-" in token_id or "." in token_id:
                continue

            form = cols[1]
            head_str = cols[6]
            deprel = cols[7].split(":")[0]  # Normalize e.g. "nsubj:pass" -> "nsubj" or keep full if desired
            feats_str = cols[5]

            if head_str == "_":
                continue

            case_val: Optional[str] = None
            if feats_str != "_":
                for feat in feats_str.split("|"):
                    if feat.startswith("Case="):
                        case_val = feat.split("=", 1)[1]
                        break

            words.append(form)
            heads.append(int(head_str))
            deprels.append(deprel)
            cases.append(case_val)

    if words:
        sentences.append(UDSentence(words, heads, deprels, cases))
    return sentences


def build_label_vocab(train_sents_list: List[List[UDSentence]]) -> Dict[str, int]:
    """Build a shared dependency label vocabulary across datasets."""
    vocab = {"<unk>": 0}
    for sents in train_sents_list:
        for s in sents:
            for rel in s.deprels:
                if rel not in vocab:
                    vocab[rel] = len(vocab)
    return vocab


class UDDependencyDataset(Dataset):
    """Tokenizes word lists and records subword spans for each word."""

    def __init__(
        self,
        sentences: List[UDSentence],
        tokenizer,
        label_vocab: Dict[str, int],
        max_seq_len: int = 128,
    ):
        self.samples = []
        unk_id = label_vocab["<unk>"]

        for sent in sentences:
            # is_split_into_words=True preserves exact word-to-subword mapping
            enc = tokenizer(
                sent.words,
                is_split_into_words=True,
                truncation=True,
                max_length=max_seq_len,
                return_tensors=None,
            )
            word_ids = enc.word_ids()

            # Group token indices per word index (0 .. len(words)-1)
            word_to_token_idxs: List[List[int]] = [[] for _ in range(len(sent.words))]
            for tok_idx, w_id in enumerate(word_ids):
                if w_id is not None and w_id < len(sent.words):
                    word_to_token_idxs[w_id].append(tok_idx)

            # Keep only words that have at least one subword inside max_seq_len
            valid_words = [
                i for i, idxs in enumerate(word_to_token_idxs) if len(idxs) > 0
            ]
            if len(valid_words) < 2:
                continue

            # Remap valid words to compact indices 0 .. M-1 (and ROOT = M)
            old_to_new = {old_i: new_i for new_i, old_i in enumerate(valid_words)}
            root_idx = len(valid_words)

            aligned_spans = [word_to_token_idxs[old_i] for old_i in valid_words]
            aligned_heads = []
            aligned_labels = []
            aligned_deprel_strs = []
            aligned_cases = []

            for old_i in valid_words:
                raw_head = sent.heads[old_i]  # 0 = ROOT, 1..N = 1-based word
                if raw_head == 0:
                    mapped_head = root_idx
                elif (raw_head - 1) in old_to_new:
                    mapped_head = old_to_new[raw_head - 1]
                else:
                    # Fallback if head was truncated
                    mapped_head = root_idx

                aligned_heads.append(mapped_head)
                aligned_labels.append(label_vocab.get(sent.deprels[old_i], unk_id))
                aligned_deprel_strs.append(sent.deprels[old_i])
                aligned_cases.append(sent.cases[old_i])

            self.samples.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "word_spans": aligned_spans,
                    "heads": aligned_heads,
                    "labels": aligned_labels,
                    "deprel_strs": aligned_deprel_strs,
                    "cases": aligned_cases,
                    "root_idx": root_idx,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def collate_ud_batch(batch: List[dict], pad_token_id: int = 1) -> dict:
    """Collate variable-length word/subword sequences into padded tensors."""
    max_tok_len = max(len(x["input_ids"]) for x in batch)
    max_words = max(len(x["word_spans"]) for x in batch)
    # Each item has an extra slot at index `root_idx` for ROOT representation
    max_nodes = max(x["root_idx"] + 1 for x in batch)

    bsz = len(batch)
    input_ids = torch.full((bsz, max_tok_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_tok_len), dtype=torch.long)

    # Word mask: 1 for real words (0..M-1), 0 for padding
    word_mask = torch.zeros((bsz, max_words), dtype=torch.bool)
    # Subword averaging matrix: (bsz, max_nodes, max_tok_len)
    pool_weights = torch.zeros((bsz, max_nodes, max_tok_len), dtype=torch.float)

    gold_heads = torch.full((bsz, max_words), -100, dtype=torch.long)
    gold_labels = torch.full((bsz, max_words), -100, dtype=torch.long)

    for b, item in enumerate(batch):
        t_len = len(item["input_ids"])
        input_ids[b, :t_len] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[b, :t_len] = torch.tensor(item["attention_mask"], dtype=torch.long)

        m = len(item["word_spans"])
        word_mask[b, :m] = True

        for w_idx, tok_idxs in enumerate(item["word_spans"]):
            weight = 1.0 / len(tok_idxs)
            for t_idx in tok_idxs:
                pool_weights[b, w_idx, t_idx] = weight

        # Use EOS/last non-pad token as a simple ROOT anchor representation
        r_idx = item["root_idx"]
        root_tok_idx = max(0, t_len - 1)
        pool_weights[b, r_idx, root_tok_idx] = 1.0

        gold_heads[b, :m] = torch.tensor(item["heads"], dtype=torch.long)
        gold_labels[b, :m] = torch.tensor(item["labels"], dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "word_mask": word_mask,
        "pool_weights": pool_weights,
        "gold_heads": gold_heads,
        "gold_labels": gold_labels,
        "raw_items": batch,
    }