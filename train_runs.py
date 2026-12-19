# Seeded W_0 creation and matched-step training for 0 -> EN, EN -> RU, and 0 -> RU.

import os
import copy
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from config import ExperimentConfig, seed_everything
from data_ud import parse_conllu, build_label_vocab, UDDependencyDataset, collate_ud_batch
from parser_model import XLMRBiaffineParser, evaluate_parser


def build_optimizer_and_scheduler(model: XLMRBiaffineParser, cfg: ExperimentConfig, total_steps: int):
    backbone_params = list(model.encoder.parameters())
    head_params = [
        p for n, p in model.named_parameters() if not n.startswith("encoder.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay},
            {"params": head_params, "lr": cfg.lr_parser_head, "weight_decay": cfg.weight_decay},
        ]
    )
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    return optimizer, scheduler


def train_for_steps(
    model: XLMRBiaffineParser,
    train_loader: DataLoader,
    dev_loader: DataLoader,
    id_to_label: dict,
    cfg: ExperimentConfig,
    max_steps: int,
    save_path: str,
    run_name: str,
) -> dict:
    """Train model for up to `max_steps` steps (cycling through train_loader)."""
    model.to(cfg.device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, max_steps)

    best_dev_las = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_metrics = {}

    step = 0
    model.train()
    while step < max_steps:
        for batch in train_loader:
            if step >= max_steps:
                break

            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(cfg.device),
                attention_mask=batch["attention_mask"].to(cfg.device),
                pool_weights=batch["pool_weights"].to(cfg.device),
                word_mask=batch["word_mask"].to(cfg.device),
                gold_heads=batch["gold_heads"].to(cfg.device),
                gold_labels=batch["gold_labels"].to(cfg.device),
            )
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % cfg.eval_every_steps == 0 or step == max_steps:
                dev_metrics = evaluate_parser(model, dev_loader, id_to_label, cfg.device)
                print(
                    f"[{run_name}] step {step}/{max_steps} | "
                    f"loss={loss.item():.4f} | "
                    f"dev UAS={dev_metrics['UAS']:.2f} LAS={dev_metrics['LAS']:.2f} "
                    f"nsubj_F1={dev_metrics['nsubj_F1']:.2f} obj_F1={dev_metrics['obj_F1']:.2f}"
                )
                if dev_metrics["LAS"] >= best_dev_las:
                    best_dev_las = dev_metrics["LAS"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_metrics = dev_metrics
                model.train()

    torch.save(best_state, save_path)
    model.load_state_dict(best_state)
    return best_metrics


def run_all_training_and_eval(cfg: ExperimentConfig) -> dict:
    os.makedirs(cfg.output_dir, exist_ok=True)
    seed_everything(cfg.seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    en_train_s = parse_conllu(cfg.en_train_path)
    en_dev_s = parse_conllu(cfg.en_dev_path)
    en_test_s = parse_conllu(cfg.en_test_path)

    ru_train_s = parse_conllu(cfg.ru_train_path)
    ru_dev_s = parse_conllu(cfg.ru_dev_path)
    ru_test_s = parse_conllu(cfg.ru_test_path)

    label_vocab = build_label_vocab([en_train_s, ru_train_s])
    id_to_label = {v: k for k, v in label_vocab.items()}

    def make_loader(sents, shuffle: bool):
        ds = UDDependencyDataset(sents, tokenizer, label_vocab, max_seq_len=cfg.max_seq_len)
        gen = torch.Generator().manual_seed(cfg.seed)
        return DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            generator=gen if shuffle else None,
            collate_fn=lambda b: collate_ud_batch(b, pad_token_id=tokenizer.pad_token_id),
        )

    en_train_loader = make_loader(en_train_s, shuffle=True)
    en_dev_loader = make_loader(en_dev_s, shuffle=False)
    en_test_loader = make_loader(en_test_s, shuffle=False)

    ru_train_loader = make_loader(ru_train_s, shuffle=True)
    ru_dev_loader = make_loader(ru_dev_s, shuffle=False)
    ru_test_loader = make_loader(ru_test_s, shuffle=False)

    # 1. Create and save exact starting checkpoint W_0 from seed
    seed_everything(cfg.seed)
    base_model = XLMRBiaffineParser(cfg.model_name, num_labels=len(label_vocab))
    w0_path = os.path.join(cfg.output_dir, "w0.pt")
    torch.save(base_model.state_dict(), w0_path)

    results = {}

    # 2. Run 0 -> EN (W_EN)
    model_en = XLMRBiaffineParser(cfg.model_name, num_labels=len(label_vocab))
    model_en.load_state_dict(torch.load(w0_path, map_location="cpu"))
    wen_path = os.path.join(cfg.output_dir, "w_en.pt")
    train_for_steps(
        model_en, en_train_loader, en_dev_loader, id_to_label, cfg,
        max_steps=cfg.en_max_steps, save_path=wen_path, run_name="0->EN"
    )
    model_en.to(cfg.device)
    results["0->EN (EN test)"] = evaluate_parser(model_en, en_test_loader, id_to_label, cfg.device)
    results["0->EN zero-shot (RU test)"] = evaluate_parser(model_en, ru_test_loader, id_to_label, cfg.device)

    # 3. Run EN -> RU (W_EN->RU) for exact `ru_adapt_steps`
    model_en_ru = XLMRBiaffineParser(cfg.model_name, num_labels=len(label_vocab))
    model_en_ru.load_state_dict(torch.load(wen_path, map_location="cpu"))
    wen_ru_path = os.path.join(cfg.output_dir, "w_en_to_ru.pt")
    train_for_steps(
        model_en_ru, ru_train_loader, ru_dev_loader, id_to_label, cfg,
        max_steps=cfg.ru_adapt_steps, save_path=wen_ru_path, run_name="EN->RU"
    )
    model_en_ru.to(cfg.device)
    results["EN->RU (RU test)"] = evaluate_parser(model_en_ru, ru_test_loader, id_to_label, cfg.device)

    # 4. Run 0 -> RU (W_RU) starting from W_0 for exact same `ru_adapt_steps`
    model_ru = XLMRBiaffineParser(cfg.model_name, num_labels=len(label_vocab))
    model_ru.load_state_dict(torch.load(w0_path, map_location="cpu"))
    wru_path = os.path.join(cfg.output_dir, "w_ru.pt")
    train_for_steps(
        model_ru, ru_train_loader, ru_dev_loader, id_to_label, cfg,
        max_steps=cfg.ru_adapt_steps, save_path=wru_path, run_name="0->RU"
    )
    model_ru.to(cfg.device)
    results["0->RU (RU test)"] = evaluate_parser(model_ru, ru_test_loader, id_to_label, cfg.device)

    print("\n=== Final Parser Evaluation Summary ===")
    for name, m in results.items():
        print(
            f"{name:26s} | UAS: {m['UAS']:6.2f} | LAS: {m['LAS']:6.2f} | "
            f"nsubj F1: {m['nsubj_F1']:6.2f} | obj F1: {m['obj_F1']:6.2f}"
        )

    return {
        "results": results,
        "checkpoints": {"w0": w0_path, "w_en": wen_path, "w_en_to_ru": wen_ru_path, "w_ru": wru_path},
        "label_vocab": label_vocab,
        "id_to_label": id_to_label,
        "tokenizer": tokenizer,
        "loaders": {
            "en_train": en_train_loader, "en_dev": en_dev_loader, "en_test": en_test_loader,
            "ru_train": ru_train_loader, "ru_dev": ru_dev_loader, "ru_test": ru_test_loader,
        },
    }


if __name__ == "__main__":
    cfg = ExperimentConfig()
    run_all_training_and_eval(cfg)